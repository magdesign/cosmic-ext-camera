//! NetworkManager D-Bus integration for WiFi connections
//!
//! This module provides WiFi connection functionality via NetworkManager's D-Bus API,
//! which works in both native and flatpak environments (with appropriate D-Bus permissions).

use std::collections::HashMap;
use tracing::{error, info};
use zbus::{ObjectPath, OwnedObjectPath, Variant};

/// The magi network menu: when it is installed, Wi-Fi QR codes connect
/// through it, so a scanned network behaves like one picked in the menu
/// (saved connections reused, wrong passwords removed, same notifications)
const MAGI_NETWORK_MENU: &str = "magi_menu_networks.sh";

/// Connect to a WiFi network from a QR code
///
/// # Arguments
/// * `ssid` - The network SSID
/// * `password` - Optional password (None for open networks)
/// * `security` - Security type (e.g., "WPA", "WPA2", "WPA3", "WEP", "OPEN")
/// * `hidden` - Whether the network is hidden
pub async fn connect_wifi(
    ssid: String,
    password: Option<String>,
    security: String,
    hidden: bool,
) -> Result<(), String> {
    if let Some(menu) = find_in_path(MAGI_NETWORK_MENU) {
        return connect_wifi_magi(&menu, &ssid, password.as_deref(), &security, hidden).await;
    }
    let result = connect_wifi_dbus(ssid.clone(), password, security, hidden).await;
    match &result {
        Ok(()) => notify(&format!("Connected to {ssid}"), "").await,
        Err(e) => notify(&format!("Connecting to {ssid} failed"), e).await,
    }
    result
}

fn find_in_path(name: &str) -> Option<std::path::PathBuf> {
    std::env::var_os("PATH")?
        .to_str()?
        .split(':')
        .map(|dir| std::path::Path::new(dir).join(name))
        .find(|path| path.is_file())
}

/// Security as the magi menu takes it (nmcli style; "nopass" = open)
fn magi_security(security: &str) -> &'static str {
    match security.to_uppercase().as_str() {
        "OPEN" | "NOPASS" | "NONE" | "" => "nopass",
        "WEP" => "WEP",
        "WPA3" | "SAE" => "WPA3",
        "ENTERPRISE" | "WPA-EAP" => "WPA2 802.1X",
        _ => "WPA2",
    }
}

/// `magi_menu_networks.sh connectwifi SSID SECURITY [hidden]`, with the
/// password in MAGI_WIFI_PASSWORD (arguments are visible to every process).
/// The menu shows the notifications itself.
async fn connect_wifi_magi(
    menu: &std::path::Path,
    ssid: &str,
    password: Option<&str>,
    security: &str,
    hidden: bool,
) -> Result<(), String> {
    info!(ssid = %ssid, menu = %menu.display(), "Connecting to WiFi via the magi network menu");
    let mut command = tokio::process::Command::new(menu);
    command
        .arg("connectwifi")
        .arg(ssid)
        .arg(magi_security(security));
    if hidden {
        command.arg("hidden");
    }
    match password {
        Some(p) if !p.is_empty() => command.env("MAGI_WIFI_PASSWORD", p),
        _ => command.env_remove("MAGI_WIFI_PASSWORD"),
    };
    let status = command
        .status()
        .await
        .map_err(|e| format!("Could not run {}: {}", menu.display(), e))?;
    if status.success() {
        Ok(())
    } else {
        error!(ssid = %ssid, %status, "magi network menu could not connect");
        Err(format!("{MAGI_NETWORK_MENU} failed: {status}"))
    }
}

/// Desktop notification (org.freedesktop.Notifications); errors only logged
async fn notify(summary: &str, body: &str) {
    let result: Result<(), zbus::Error> = async {
        let connection = zbus::Connection::session().await?;
        let hints: HashMap<&str, Variant> = HashMap::new();
        connection
            .call_method(
                Some("org.freedesktop.Notifications"),
                "/org/freedesktop/Notifications",
                Some("org.freedesktop.Notifications"),
                "Notify",
                &(
                    "Camera",
                    0u32,
                    "",
                    summary,
                    body,
                    Vec::<&str>::new(),
                    hints,
                    5000i32,
                ),
            )
            .await?;
        Ok(())
    }
    .await;
    if let Err(e) = result {
        error!(error = %e, "Could not show a notification");
    }
}

/// Connect through NetworkManager's D-Bus API (no magi menu, e.g. flatpak):
/// saved connections of the same SSID are replaced by the QR code's settings,
/// so scanning again does not pile up duplicates, and the result is the
/// final state of the activation, not just its start
async fn connect_wifi_dbus(
    ssid: String,
    password: Option<String>,
    security: String,
    hidden: bool,
) -> Result<(), String> {
    info!(
        ssid = %ssid,
        security = %security,
        hidden,
        has_password = password.is_some(),
        "Connecting to WiFi via NetworkManager D-Bus"
    );

    // Connect to the system bus
    let connection = zbus::Connection::system()
        .await
        .map_err(|e| format!("Failed to connect to system D-Bus: {}", e))?;

    for old in saved_connections_for_ssid(&connection, ssid.as_bytes()).await {
        info!(connection = %old, ssid = %ssid, "Replacing saved WiFi connection");
        let _ = connection
            .call_method(
                Some("org.freedesktop.NetworkManager"),
                old.as_str(),
                Some("org.freedesktop.NetworkManager.Settings.Connection"),
                "Delete",
                &(),
            )
            .await;
    }

    // Build connection settings
    let settings = build_connection_settings(&ssid, password.as_deref(), &security, hidden);

    // Find a suitable WiFi device
    let device_path = find_wifi_device(&connection).await?;

    // Use AddAndActivateConnection to add and connect in one step
    let nm_proxy = zbus::Proxy::new(
        &connection,
        "org.freedesktop.NetworkManager",
        "/org/freedesktop/NetworkManager",
        "org.freedesktop.NetworkManager",
    )
    .await
    .map_err(|e| format!("Failed to create NetworkManager proxy: {}", e))?;

    // Call AddAndActivateConnection(settings, device_path, specific_object)
    // specific_object is "/" for no specific access point
    let no_specific_object = ObjectPath::try_from("/").unwrap();
    let result: Result<(OwnedObjectPath, OwnedObjectPath), _> = nm_proxy
        .call(
            "AddAndActivateConnection",
            &(settings, &device_path, &no_specific_object),
        )
        .await;

    let (connection_path, active_connection_path) = result.map_err(|e| {
        error!(ssid = %ssid, error = %e, "Failed to activate WiFi connection");
        format!("Failed to connect to WiFi: {}", e)
    })?;

    if wait_activated(&connection, &active_connection_path).await {
        info!(connection = %connection_path, ssid = %ssid, "WiFi connection activated successfully");
        Ok(())
    } else {
        // like the magi menu: a failed connection (wrong password) is not kept
        let _ = connection
            .call_method(
                Some("org.freedesktop.NetworkManager"),
                connection_path.as_str(),
                Some("org.freedesktop.NetworkManager.Settings.Connection"),
                "Delete",
                &(),
            )
            .await;
        error!(ssid = %ssid, "WiFi connection did not come up");
        Err(
            "The network did not accept the connection (wrong password or out of range)"
                .to_string(),
        )
    }
}

/// Saved NetworkManager connections whose Wi-Fi SSID is `ssid`
async fn saved_connections_for_ssid(
    connection: &zbus::Connection,
    ssid: &[u8],
) -> Vec<OwnedObjectPath> {
    let Ok(reply) = connection
        .call_method(
            Some("org.freedesktop.NetworkManager"),
            "/org/freedesktop/NetworkManager/Settings",
            Some("org.freedesktop.NetworkManager.Settings"),
            "ListConnections",
            &(),
        )
        .await
    else {
        return Vec::new();
    };
    let Ok(paths) = reply.body().deserialize::<Vec<OwnedObjectPath>>() else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for path in paths {
        let Ok(reply) = connection
            .call_method(
                Some("org.freedesktop.NetworkManager"),
                path.as_str(),
                Some("org.freedesktop.NetworkManager.Settings.Connection"),
                "GetSettings",
                &(),
            )
            .await
        else {
            continue;
        };
        let Ok(settings) = reply
            .body()
            .deserialize::<HashMap<String, HashMap<String, zbus::OwnedVariant>>>()
        else {
            continue;
        };
        let same = settings
            .get("802-11-wireless")
            .and_then(|w| w.get("ssid"))
            .and_then(|v| v.try_clone().ok())
            .and_then(|v| Vec::<u8>::try_from(v).ok())
            .is_some_and(|saved| saved == ssid);
        if same {
            found.push(path);
        }
    }
    found
}

/// Waits (up to 45 s) until an active connection is activated (true) or
/// deactivated / gone (false). States: 2 = activated, 3/4 = deactivating/ed
async fn wait_activated(connection: &zbus::Connection, active: &OwnedObjectPath) -> bool {
    let Ok(proxy) = zbus::Proxy::new(
        connection,
        "org.freedesktop.NetworkManager",
        active.as_str(),
        "org.freedesktop.NetworkManager.Connection.Active",
    )
    .await
    else {
        return false;
    };
    for _ in 0..90 {
        match proxy.get_property::<u32>("State").await {
            Ok(2) => return true,
            Ok(3) | Ok(4) | Err(_) => return false,
            Ok(_) => tokio::time::sleep(std::time::Duration::from_millis(500)).await,
        }
    }
    false
}

/// Build the connection settings dictionary for NetworkManager
fn build_connection_settings<'a>(
    ssid: &'a str,
    password: Option<&'a str>,
    security: &str,
    hidden: bool,
) -> HashMap<&'a str, HashMap<&'a str, Variant<'a>>> {
    let mut settings: HashMap<&str, HashMap<&str, Variant>> = HashMap::new();

    // Connection settings
    let mut connection: HashMap<&str, Variant> = HashMap::new();
    connection.insert("type", Variant::new("802-11-wireless"));
    connection.insert("id", Variant::new(ssid));
    // Generate a UUID for the connection
    let uuid_str = uuid::Uuid::new_v4().to_string();
    connection.insert("uuid", Variant::new(uuid_str));
    settings.insert("connection", connection);

    // Wireless settings
    let mut wireless: HashMap<&str, Variant> = HashMap::new();
    // SSID must be sent as bytes
    wireless.insert("ssid", Variant::new(ssid.as_bytes().to_vec()));
    wireless.insert("mode", Variant::new("infrastructure"));
    if hidden {
        wireless.insert("hidden", Variant::new(true));
    }
    settings.insert("802-11-wireless", wireless);

    // Security settings (if not open network)
    let key_mgmt = match security.to_uppercase().as_str() {
        "OPEN" | "NOPASS" => None,
        "WEP" => Some("none"), // WEP uses "none" for key-mgmt but sets wep keys
        "WPA" | "WPA2" | "WPA/WPA2" => Some("wpa-psk"),
        "WPA3" | "SAE" => Some("sae"),
        "ENTERPRISE" | "WPA-EAP" => Some("wpa-eap"),
        _ => Some("wpa-psk"), // Default to WPA-PSK
    };

    if let Some(km) = key_mgmt {
        let mut wireless_security: HashMap<&str, Variant> = HashMap::new();
        wireless_security.insert("key-mgmt", Variant::new(km));
        wireless_security.insert("auth-alg", Variant::new("open"));

        if let Some(pwd) = password {
            if km == "none" {
                // WEP key
                wireless_security.insert("wep-key0", Variant::new(pwd));
                wireless_security.insert("wep-key-type", Variant::new(1u32)); // 1 = passphrase
            } else {
                // WPA/WPA2/WPA3 PSK
                wireless_security.insert("psk", Variant::new(pwd));
            }
        }

        settings.insert("802-11-wireless-security", wireless_security);

        // Tell wireless settings about security
        if let Some(w) = settings.get_mut("802-11-wireless") {
            w.insert("security", Variant::new("802-11-wireless-security"));
        }
    }

    // IPv4 settings - auto
    let mut ipv4: HashMap<&str, Variant> = HashMap::new();
    ipv4.insert("method", Variant::new("auto"));
    settings.insert("ipv4", ipv4);

    // IPv6 settings - auto
    let mut ipv6: HashMap<&str, Variant> = HashMap::new();
    ipv6.insert("method", Variant::new("auto"));
    settings.insert("ipv6", ipv6);

    settings
}

/// Find the first available WiFi device
async fn find_wifi_device(connection: &zbus::Connection) -> Result<OwnedObjectPath, String> {
    let nm_proxy = zbus::Proxy::new(
        connection,
        "org.freedesktop.NetworkManager",
        "/org/freedesktop/NetworkManager",
        "org.freedesktop.NetworkManager",
    )
    .await
    .map_err(|e| format!("Failed to create NetworkManager proxy: {}", e))?;

    // Get all devices
    let devices: Vec<OwnedObjectPath> = nm_proxy
        .call("GetDevices", &())
        .await
        .map_err(|e| format!("Failed to get devices: {}", e))?;

    // Find a WiFi device (DeviceType 2 = WiFi)
    for device_path in devices {
        let device_proxy = zbus::Proxy::new(
            connection,
            "org.freedesktop.NetworkManager",
            device_path.as_str(),
            "org.freedesktop.NetworkManager.Device",
        )
        .await
        .map_err(|e| format!("Failed to create device proxy: {}", e))?;

        let device_type: u32 = device_proxy.get_property("DeviceType").await.unwrap_or(0);

        // DeviceType 2 = NM_DEVICE_TYPE_WIFI
        if device_type == 2 {
            info!(device = %device_path, "Found WiFi device");
            return Ok(device_path);
        }
    }

    Err("No WiFi device found".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magi_security_names() {
        assert_eq!(magi_security("Open"), "nopass");
        assert_eq!(magi_security("WPA/WPA2"), "WPA2");
        assert_eq!(magi_security("WPA3"), "WPA3");
        assert_eq!(magi_security("WEP"), "WEP");
    }

    #[test]
    fn connection_settings_keep_network_manager_wire_types() {
        for (security, key_mgmt, password_key) in [
            ("OPEN", None, None),
            ("WPA2", Some("wpa-psk"), Some("psk")),
            ("WPA3", Some("sae"), Some("psk")),
            ("WEP", Some("none"), Some("wep-key0")),
        ] {
            for hidden in [false, true] {
                let settings =
                    build_connection_settings("Test WiFi", Some("test-key"), security, hidden);
                let device =
                    ObjectPath::try_from("/org/freedesktop/NetworkManager/Devices/1").unwrap();
                let specific_object = ObjectPath::try_from("/").unwrap();
                let message = zbus::Message::method_call(
                    "/org/freedesktop/NetworkManager",
                    "AddAndActivateConnection",
                )
                .build(&(settings, &device, &specific_object))
                .unwrap();
                let body = message.body();
                assert_eq!(body.signature().to_string(), "(a{sa{sv}}oo)");
                let (settings, decoded_device, decoded_specific): (
                    HashMap<String, HashMap<String, zbus::OwnedVariant>>,
                    OwnedObjectPath,
                    OwnedObjectPath,
                ) = body.deserialize().unwrap();
                assert_eq!(decoded_device.as_str(), device.as_str());
                assert_eq!(decoded_specific.as_str(), "/");
                assert_eq!(
                    <&str>::try_from(&settings["connection"]["id"]).unwrap(),
                    "Test WiFi"
                );
                assert_eq!(
                    Vec::<u8>::try_from(settings["802-11-wireless"]["ssid"].try_clone().unwrap())
                        .unwrap(),
                    b"Test WiFi"
                );
                assert_eq!(settings["802-11-wireless"].contains_key("hidden"), hidden);
                if hidden {
                    assert!(bool::try_from(&settings["802-11-wireless"]["hidden"]).unwrap());
                }
                if let Some(key_mgmt) = key_mgmt {
                    let security = &settings["802-11-wireless-security"];
                    assert_eq!(<&str>::try_from(&security["key-mgmt"]).unwrap(), key_mgmt);
                    assert_eq!(
                        <&str>::try_from(&security[password_key.unwrap()]).unwrap(),
                        "test-key"
                    );
                    if key_mgmt == "none" {
                        assert_eq!(u32::try_from(&security["wep-key-type"]).unwrap(), 1);
                    }
                } else {
                    assert!(!settings.contains_key("802-11-wireless-security"));
                    assert!(!settings["802-11-wireless"].contains_key("security"));
                }
            }
        }
    }
}
