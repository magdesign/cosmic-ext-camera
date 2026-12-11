// SPDX-License-Identifier: GPL-3.0-only

//! Geographic location for photos, from GeoClue.
//!
//! Location is only asked for while the user has it switched on (the
//! satellite button in the top bar, off by default). A position goes into
//! a photo only when it is recent and accurate enough to be a satellite fix
//! ([`fresh_fix`]): a stale or coarse position (network based) is worse than
//! none in a photo's metadata.
//!
//! GeoClue must allow the application (`io.github.cosmic_utils.camera`);
//! without an agent that asks the user, it needs an entry in GeoClue's
//! configuration.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use futures::StreamExt;
use tokio::sync::{mpsc, watch};
use tracing::{debug, info, warn};

/// Positions older than this are not written into photos.
const MAX_AGE: Duration = Duration::from_secs(120);
/// Positions less accurate than this (metres) are not written into photos.
const MAX_ACCURACY_M: f64 = 100.0;
/// GeoClue's accuracy level "exact" (satellite navigation).
const ACCURACY_EXACT: u32 = 8;
/// GeoClue reports an unknown altitude as this (`-G_MAXDOUBLE`).
const UNKNOWN_ALTITUDE: f64 = -1.0e300;

const DESKTOP_ID: &str = "io.github.cosmic_utils.camera";

/// One position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fix {
    pub latitude: f64,
    pub longitude: f64,
    /// metres above sea level, if known
    pub altitude: Option<f64>,
    /// radius of the accuracy circle, metres
    pub accuracy: f64,
    /// when the position was measured, UTC
    pub time: chrono::DateTime<chrono::Utc>,
    /// when it arrived here
    pub received: Instant,
}

impl Fix {
    /// Recent and accurate enough to put into a photo.
    pub fn is_fresh(&self) -> bool {
        self.received.elapsed() <= MAX_AGE && self.accuracy <= MAX_ACCURACY_M
    }
}

static LAST_FIX: Mutex<Option<Fix>> = Mutex::new(None);

/// The last position, if it is fresh (see [`Fix::is_fresh`]).
pub fn fresh_fix() -> Option<Fix> {
    LAST_FIX
        .lock()
        .ok()
        .and_then(|fix| *fix)
        .filter(Fix::is_fresh)
}

#[zbus::proxy(
    interface = "org.freedesktop.GeoClue2.Manager",
    default_service = "org.freedesktop.GeoClue2",
    default_path = "/org/freedesktop/GeoClue2/Manager"
)]
trait Manager {
    fn get_client(&self) -> zbus::Result<zbus::OwnedObjectPath>;
}

#[zbus::proxy(
    interface = "org.freedesktop.GeoClue2.Client",
    default_service = "org.freedesktop.GeoClue2"
)]
trait Client {
    fn start(&self) -> zbus::Result<()>;
    fn stop(&self) -> zbus::Result<()>;

    #[zbus(property)]
    fn set_desktop_id(&self, id: &str) -> zbus::Result<()>;
    #[zbus(property)]
    fn set_requested_accuracy_level(&self, level: u32) -> zbus::Result<()>;
    #[zbus(property)]
    fn set_distance_threshold(&self, metres: u32) -> zbus::Result<()>;

    #[zbus(signal)]
    fn location_updated(
        &self,
        old: zbus::ObjectPath<'_>,
        new: zbus::ObjectPath<'_>,
    ) -> zbus::Result<()>;
}

#[zbus::proxy(
    interface = "org.freedesktop.GeoClue2.Location",
    default_service = "org.freedesktop.GeoClue2"
)]
trait Location {
    #[zbus(property)]
    fn latitude(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn longitude(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn altitude(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn accuracy(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn timestamp(&self) -> zbus::Result<(u64, u64)>;
}

/// Follow the location while `enabled` is true. The receiver gets every
/// position (and `None` when location is switched off or fails).
pub fn start(mut enabled: watch::Receiver<bool>) -> mpsc::UnboundedReceiver<Option<Fix>> {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        loop {
            // wait until location is switched on
            while !*enabled.borrow_and_update() {
                if enabled.changed().await.is_err() {
                    return;
                }
            }

            let mut off = enabled.clone();
            tokio::select! {
                result = follow(&tx) => {
                    if let Err(e) = result {
                        warn!(error = %e, "Location unavailable");
                    }
                    // GeoClue gone or refused: wait for the next switch
                    if enabled.changed().await.is_err() {
                        return;
                    }
                }
                _ = async { while *off.borrow_and_update() { if off.changed().await.is_err() { break; } } } => {
                    info!("Location switched off");
                }
            }

            if let Ok(mut fix) = LAST_FIX.lock() {
                *fix = None;
            }
            if tx.send(None).is_err() {
                return;
            }
        }
    });
    rx
}

async fn follow(tx: &mpsc::UnboundedSender<Option<Fix>>) -> zbus::Result<()> {
    let connection = zbus::Connection::system().await?;
    let manager = ManagerProxy::new(&connection).await?;
    let path = manager.get_client().await?;
    let client = ClientProxy::builder(&connection)
        .path(path)
        .build()
        .await?;

    client.set_desktop_id(DESKTOP_ID).await?;
    client.set_requested_accuracy_level(ACCURACY_EXACT).await?;
    client.set_distance_threshold(0).await?;

    let mut updates = client.receive_location_updated().await?;
    client.start().await?;
    info!("Location started (GeoClue)");

    while let Some(update) = updates.next().await {
        let Ok(args) = update.args() else { continue };
        match read_location(&connection, &args.new).await {
            Ok(fix) => {
                debug!(
                    accuracy = fix.accuracy,
                    fresh = fix.is_fresh(),
                    "Location updated"
                );
                if let Ok(mut last) = LAST_FIX.lock() {
                    *last = Some(fix);
                }
                if tx.send(Some(fix)).is_err() {
                    break;
                }
            }
            Err(e) => warn!(error = %e, "Failed to read location"),
        }
    }

    let _ = client.stop().await;
    Ok(())
}

async fn read_location(
    connection: &zbus::Connection,
    path: &zbus::ObjectPath<'_>,
) -> zbus::Result<Fix> {
    let location = LocationProxy::builder(connection)
        .path(path.to_owned())
        .build()
        .await?;
    let altitude = location.altitude().await?;
    let (secs, usecs) = location.timestamp().await?;
    let time = chrono::DateTime::from_timestamp(
        i64::try_from(secs).unwrap_or(0),
        u32::try_from(usecs.min(999_999) * 1000).unwrap_or(0),
    )
    .unwrap_or_else(chrono::Utc::now);

    Ok(Fix {
        latitude: location.latitude().await?,
        longitude: location.longitude().await?,
        altitude: (altitude.is_finite() && altitude > UNKNOWN_ALTITUDE).then_some(altitude),
        accuracy: location.accuracy().await?,
        time,
        received: Instant::now(),
    })
}

/// Degrees as degrees, minutes and seconds (EXIF GPS coordinates), all
/// positive; the hemisphere goes into the reference tag.
pub fn to_dms(degrees: f64) -> (u32, u32, f64) {
    let total = degrees.abs();
    let d = total.trunc();
    let minutes = (total - d) * 60.0;
    let m = minutes.trunc();
    let s = (minutes - m) * 60.0;
    (d as u32, m as u32, s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fix(accuracy: f64, age: Duration) -> Fix {
        Fix {
            latitude: 60.17,
            longitude: 24.94,
            altitude: None,
            accuracy,
            time: chrono::Utc::now(),
            received: Instant::now() - age,
        }
    }

    #[test]
    fn only_recent_accurate_fixes_are_fresh() {
        assert!(fix(8.0, Duration::from_secs(5)).is_fresh());
        assert!(!fix(8.0, Duration::from_secs(600)).is_fresh());
        assert!(!fix(2000.0, Duration::from_secs(5)).is_fresh());
    }

    #[test]
    fn degrees_to_degrees_minutes_seconds() {
        let (d, m, s) = to_dms(60.1699);
        assert_eq!((d, m), (60, 10));
        assert!((s - 11.64).abs() < 0.01);
        let (d, m, _) = to_dms(-24.5);
        assert_eq!((d, m), (24, 30));
    }
}
