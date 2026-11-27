// SPDX-License-Identifier: GPL-3.0-only

//! Physical device orientation from iio-sensor-proxy.
//!
//! Phones are often used with the screen rotation locked (or rotated by
//! hand), so the compositor's output transform does not tell how the device
//! is held. Photos should be stored upright relative to gravity, so the
//! accelerometer orientation published by iio-sensor-proxy
//! (`net.hadess.SensorProxy.AccelerometerOrientation`) is followed here.
//!
//! Without iio-sensor-proxy, an accelerometer, or permission to claim it,
//! the stream reports `None` and callers fall back to the display
//! orientation.

use futures::StreamExt;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tracing::{debug, info, warn};

use super::display_orientation::DisplayOrientation;

#[zbus::proxy(
    interface = "net.hadess.SensorProxy",
    default_service = "net.hadess.SensorProxy",
    default_path = "/net/hadess/SensorProxy"
)]
trait SensorProxy {
    fn claim_accelerometer(&self) -> zbus::Result<()>;
    fn release_accelerometer(&self) -> zbus::Result<()>;

    #[zbus(property)]
    fn has_accelerometer(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn accelerometer_orientation(&self) -> zbus::Result<String>;
}

/// Map an iio-sensor-proxy orientation to the screen rotation that would
/// show the scene upright, matching how compositors that follow the
/// accelerometer rotate the output (mutter: left-up is 90 degrees).
pub fn from_accelerometer(orientation: &str) -> Option<DisplayOrientation> {
    match orientation {
        "normal" => Some(DisplayOrientation::Rotate0),
        "left-up" => Some(DisplayOrientation::Rotate90),
        "bottom-up" => Some(DisplayOrientation::Rotate180),
        "right-up" => Some(DisplayOrientation::Rotate270),
        _ => None,
    }
}

/// Follow the accelerometer orientation. The receiver gets every change
/// (`None` while it is unknown, or once if no accelerometer is available).
pub fn start() -> UnboundedReceiver<Option<DisplayOrientation>> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(async move {
        if let Err(e) = watch(&tx).await {
            debug!(error = %e, "Device orientation unavailable, using display orientation");
            let _ = tx.send(None);
        }
    });
    rx
}

async fn watch(tx: &UnboundedSender<Option<DisplayOrientation>>) -> zbus::Result<()> {
    let connection = zbus::Connection::system().await?;
    let proxy = SensorProxyProxy::new(&connection).await?;

    if !proxy.has_accelerometer().await? {
        info!("No accelerometer, photo orientation follows the display");
        let _ = tx.send(None);
        return Ok(());
    }

    // The proxy only reports an orientation while a client holds a claim.
    proxy.claim_accelerometer().await?;
    info!("Accelerometer claimed, photos follow the device orientation");

    let mut changes = proxy.receive_accelerometer_orientation_changed().await;
    let mut current = from_accelerometer(&proxy.accelerometer_orientation().await?);
    let mut open = tx.send(current).is_ok();

    while open && let Some(change) = changes.next().await {
        match change.get().await {
            Ok(value) => {
                let orientation = from_accelerometer(&value);
                if orientation != current {
                    debug!(%value, ?orientation, "Device orientation changed");
                    current = orientation;
                    open = tx.send(current).is_ok();
                }
            }
            Err(e) => warn!(error = %e, "Failed to read device orientation"),
        }
    }

    // Dropping the connection releases the claim as well; be explicit.
    let _ = proxy.release_accelerometer().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DisplayOrientation, from_accelerometer};

    #[test]
    fn maps_iio_sensor_proxy_orientations() {
        assert_eq!(from_accelerometer("normal"), Some(DisplayOrientation::Rotate0));
        assert_eq!(from_accelerometer("left-up"), Some(DisplayOrientation::Rotate90));
        assert_eq!(from_accelerometer("bottom-up"), Some(DisplayOrientation::Rotate180));
        assert_eq!(from_accelerometer("right-up"), Some(DisplayOrientation::Rotate270));
        assert_eq!(from_accelerometer("undefined"), None);
    }
}
