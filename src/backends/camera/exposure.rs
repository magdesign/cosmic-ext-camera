// SPDX-License-Identifier: GPL-3.0-only
//! Manual exposure shared between the UI and the capture thread.
//!
//! Two layers:
//! - The burst override: HDR+ bursts are taken darker than the auto
//!   exposure so that highlights stay below the sensor's clip level; the
//!   merge brings the brightness back. The UI sets the override for the
//!   burst, the capture thread puts it on every request it queues, and puts
//!   the user's settings back afterwards.
//! - The user's settings ([`UserControls`], the exposure picker): exposure
//!   time and gain (long exposures for night shots), exposure compensation,
//!   lens position and white balance lock. Sent once when they change, and
//!   again after a burst or a stream restart.

use std::sync::Mutex;

/// Sensor exposure applied to a request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ManualExposure {
    /// Exposure time in microseconds.
    pub exposure_us: u64,
    /// Analogue gain.
    pub analogue_gain: f32,
}

impl ManualExposure {
    /// Light reaching the output: exposure time times gain.
    pub fn product(&self) -> f64 {
        self.exposure_us as f64 * f64::from(self.analogue_gain)
    }

    /// The exposure `ev` stops below `self`. Gain goes down first, to the
    /// sensor's unity gain: the sensor then collects the same light and only
    /// gains headroom. Only the rest shortens the exposure time.
    pub fn darker_by(&self, ev: f32) -> Self {
        let ratio = 2f32.powf(ev.max(0.0));
        let analogue_gain = (self.analogue_gain / ratio).max(1.0).min(self.analogue_gain);
        let rest = ratio * analogue_gain / self.analogue_gain;
        let exposure_us = ((self.exposure_us as f32 / rest).round() as u64).max(1);
        Self {
            exposure_us,
            analogue_gain,
        }
    }

    /// Whether a frame's reported exposure matches this one within `tolerance`
    /// (relative, on exposure time times gain).
    pub fn matches(&self, other: &ManualExposure, tolerance: f64) -> bool {
        let target = self.product();
        target > 0.0 && ((other.product() - target) / target).abs() <= tolerance
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
enum State {
    /// Automatic exposure, nothing to send.
    #[default]
    Auto,
    /// Send this manual exposure on every request.
    Manual(ManualExposure),
    /// Send this manual exposure on one request, automatic exposure on the
    /// next: one frame is taken with it (a long exposure photo).
    ManualOnce(ManualExposure),
    /// Switch back to automatic exposure on the next request.
    RestoreAuto,
}

/// What the capture thread puts on the next request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExposureRequest {
    Manual(ManualExposure),
    Auto,
}

/// Longest manual exposure shown in the preview, µs. With a longer one the
/// preview stays automatic and only the photo is taken with it: frames of
/// seconds would freeze the preview and make every change wait for the
/// frame being exposed.
pub const PREVIEW_MAX_EXPOSURE_US: u64 = 250_000;

/// The user's camera settings (exposure picker). `None` means automatic.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UserControls {
    /// Exposure time in microseconds
    pub exposure_us: Option<u64>,
    /// Analogue gain
    pub analogue_gain: Option<f32>,
    /// Exposure compensation in EV (automatic exposure)
    pub exposure_value: f32,
    /// Lens position in dioptres (0 = infinity)
    pub lens_dioptres: Option<f32>,
    /// Keep the current white balance
    pub awb_locked: bool,
}

impl UserControls {
    /// Whether exposure time or gain is set by hand.
    pub fn manual_exposure(&self) -> bool {
        self.exposure_us.is_some() || self.analogue_gain.is_some()
    }
}

#[derive(Debug, Default)]
pub struct ExposureControl {
    state: Mutex<State>,
    /// The user's settings, and whether they still have to be sent
    user: Mutex<(UserControls, bool)>,
    /// The camera's default frame duration limits (µs), restored when the
    /// exposure time is automatic again
    default_frame_limits: Mutex<Option<[i64; 2]>>,
    /// Frames were lengthened for a long exposure: restore the defaults
    frames_lengthened: std::sync::atomic::AtomicBool,
}

impl ExposureControl {
    /// Use a manual exposure on the requests queued from now on.
    pub fn set_manual(&self, exposure: ManualExposure) {
        *self.state.lock().unwrap() = State::Manual(exposure);
    }

    /// Take one frame with a manual exposure: it goes on the next request
    /// only, the one after it returns to automatic exposure and the user's
    /// settings. A long exposure left on until its frame arrives would be
    /// repeated by the frames already under way, and the preview would
    /// stand still for two or three more exposures after the photo.
    pub fn set_manual_once(&self, exposure: ManualExposure) {
        *self.state.lock().unwrap() = State::ManualOnce(exposure);
    }

    /// Whether exposure is automatic, with nothing waiting to be sent, and
    /// not set by the user.
    pub fn is_auto(&self) -> bool {
        matches!(*self.state.lock().unwrap(), State::Auto)
            && !self.user.lock().unwrap().0.manual_exposure()
    }

    /// Use these settings from the next request on.
    pub fn set_user(&self, controls: UserControls) {
        *self.user.lock().unwrap() = (controls, true);
    }

    /// The user's settings.
    pub fn user(&self) -> UserControls {
        self.user.lock().unwrap().0
    }

    /// Send the user's settings again (a new stream starts with defaults).
    pub fn resend_user(&self) {
        self.user.lock().unwrap().1 = true;
    }

    /// Whether a burst override is being sent (it goes before the user's
    /// settings).
    pub fn burst_active(&self) -> bool {
        matches!(
            *self.state.lock().unwrap(),
            State::Manual(_) | State::ManualOnce(_)
        )
    }

    /// The camera's default frame duration limits, set by the capture thread.
    pub fn set_default_frame_limits(&self, limits: Option<[i64; 2]>) {
        *self.default_frame_limits.lock().unwrap() = limits;
    }

    pub fn default_frame_limits(&self) -> Option<[i64; 2]> {
        *self.default_frame_limits.lock().unwrap()
    }

    /// Note that frames were lengthened (true) or set back (false); returns
    /// the previous state.
    pub fn swap_frames_lengthened(&self, lengthened: bool) -> bool {
        self.frames_lengthened
            .swap(lengthened, std::sync::atomic::Ordering::AcqRel)
    }

    /// The user's settings, when they have to be sent; once.
    pub fn take_user_request(&self) -> Option<UserControls> {
        let mut user = self.user.lock().unwrap();
        std::mem::take(&mut user.1).then_some(user.0)
    }

    /// Return to automatic exposure.
    pub fn restore_auto(&self) {
        let mut state = self.state.lock().unwrap();
        if matches!(*state, State::Manual(_)) {
            *state = State::RestoreAuto;
        }
    }

    /// Controls for the next queued request, if any. The switch back to
    /// automatic exposure is sent once.
    pub fn take_request(&self) -> Option<ExposureRequest> {
        let mut state = self.state.lock().unwrap();
        match *state {
            State::Auto => None,
            State::Manual(exposure) => Some(ExposureRequest::Manual(exposure)),
            State::ManualOnce(exposure) => {
                *state = State::RestoreAuto;
                Some(ExposureRequest::Manual(exposure))
            }
            State::RestoreAuto => {
                *state = State::Auto;
                // the user's settings over the automatic exposure
                self.user.lock().unwrap().1 = true;
                Some(ExposureRequest::Auto)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn darker_lowers_gain_before_exposure_time() {
        let auto = ManualExposure {
            exposure_us: 20_000,
            analogue_gain: 4.0,
        };
        let dark = auto.darker_by(1.0);
        assert_eq!(dark.exposure_us, 20_000);
        assert!((dark.analogue_gain - 2.0).abs() < 1e-6);

        let auto = ManualExposure {
            exposure_us: 10_000,
            analogue_gain: 1.5,
        };
        let dark = auto.darker_by(1.5);
        assert!((dark.analogue_gain - 1.0).abs() < 1e-6);
        assert!((auto.product() / dark.product() - 2f64.powf(1.5)).abs() < 0.01);
    }

    #[test]
    fn darker_never_raises_gain() {
        let auto = ManualExposure {
            exposure_us: 1_000,
            analogue_gain: 0.8,
        };
        let dark = auto.darker_by(1.0);
        assert!((dark.analogue_gain - 0.8).abs() < 1e-6);
        assert_eq!(dark.exposure_us, 500);
    }

    #[test]
    fn user_settings_are_sent_once_and_again_after_a_burst() {
        let control = ExposureControl::default();
        assert!(control.take_user_request().is_none());

        let night = UserControls {
            exposure_us: Some(4_000_000),
            analogue_gain: Some(8.0),
            ..Default::default()
        };
        control.set_user(night);
        assert!(!control.is_auto());
        assert_eq!(control.take_user_request(), Some(night));
        assert!(control.take_user_request().is_none());

        control.set_manual(ManualExposure {
            exposure_us: 1_000,
            analogue_gain: 1.0,
        });
        control.restore_auto();
        assert_eq!(control.take_request(), Some(ExposureRequest::Auto));
        assert_eq!(control.take_user_request(), Some(night));
    }

    #[test]
    fn a_single_manual_frame_is_followed_by_automatic_exposure() {
        let control = ExposureControl::default();
        let long = ManualExposure {
            exposure_us: 8_000_000,
            analogue_gain: 8.0,
        };
        control.set_manual_once(long);
        assert!(!control.is_auto());
        assert_eq!(control.take_request(), Some(ExposureRequest::Manual(long)));
        assert_eq!(control.take_request(), Some(ExposureRequest::Auto));
        assert_eq!(control.take_request(), None);
        // the user's settings go out again after it
        assert!(control.take_user_request().is_some());
    }

    #[test]
    fn restore_is_sent_once_and_only_after_manual() {
        let control = ExposureControl::default();
        control.restore_auto();
        assert_eq!(control.take_request(), None);

        let exposure = ManualExposure {
            exposure_us: 5_000,
            analogue_gain: 2.0,
        };
        control.set_manual(exposure);
        assert_eq!(
            control.take_request(),
            Some(ExposureRequest::Manual(exposure))
        );
        assert_eq!(
            control.take_request(),
            Some(ExposureRequest::Manual(exposure))
        );
        control.restore_auto();
        assert_eq!(control.take_request(), Some(ExposureRequest::Auto));
        assert_eq!(control.take_request(), None);
    }
}
