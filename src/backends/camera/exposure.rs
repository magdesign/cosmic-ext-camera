// SPDX-License-Identifier: GPL-3.0-only
//! Manual exposure override shared between the UI and the capture thread.
//!
//! HDR+ bursts are taken darker than the auto exposure so that highlights
//! stay below the sensor's clip level; the merge brings the brightness back.
//! The UI sets the override for the burst, the capture thread puts it on
//! every request it queues, and puts automatic exposure back afterwards.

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
    /// Switch back to automatic exposure on the next request.
    RestoreAuto,
}

/// What the capture thread puts on the next request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExposureRequest {
    Manual(ManualExposure),
    Auto,
}

#[derive(Debug, Default)]
pub struct ExposureControl {
    state: Mutex<State>,
}

impl ExposureControl {
    /// Use a manual exposure on the requests queued from now on.
    pub fn set_manual(&self, exposure: ManualExposure) {
        *self.state.lock().unwrap() = State::Manual(exposure);
    }

    /// Whether exposure is automatic, with nothing waiting to be sent.
    pub fn is_auto(&self) -> bool {
        matches!(*self.state.lock().unwrap(), State::Auto)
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
            State::RestoreAuto => {
                *state = State::Auto;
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
