// SPDX-License-Identifier: GPL-3.0-only

//! Client for the LibreTranslate server already running on this machine.
//!
//! The endpoint is found, in this order, from `LIBRETRANSLATE_URL`, from the
//! port mapping of the podman container `libretranslate`, or the default
//! `http://127.0.0.1:5000`. A stopped `libretranslate` container is started;
//! no other server is ever started and nothing is sent anywhere else: only
//! plain HTTP to a loopback address is accepted.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

const DEFAULT_URL: &str = "http://127.0.0.1:5000";
const CONTAINER: &str = "libretranslate";
/// LibreTranslate loads its models at start; on a phone that takes a while.
const START_TIMEOUT: Duration = Duration::from_secs(120);

/// A language the server offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Language {
    pub code: String,
    pub name: String,
    /// target codes this language translates into
    pub targets: Vec<String>,
}

/// The server and what it can do.
#[derive(Debug, Clone)]
pub struct Backend {
    pub addr: SocketAddr,
    pub host: String,
    pub languages: Vec<Language>,
}

/// One translated text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Translation {
    pub text: String,
    /// detected source language, empty when the server did not say
    pub source: String,
}

/// Find, if needed start, and query the LibreTranslate server. Blocking:
/// run it on a blocking thread. `on_starting` is called before a stopped
/// container is started.
pub fn connect(on_starting: impl FnOnce()) -> Result<Backend, String> {
    let url = endpoint_url();
    let (addr, host) = parse_loopback_url(&url)?;
    let mut backend = Backend {
        addr,
        host,
        languages: Vec::new(),
    };
    match languages(&backend) {
        Ok(langs) => {
            backend.languages = langs;
            return Ok(backend);
        }
        Err(e) if !container_exists() => {
            return Err(format!("LibreTranslate not reachable at {url} ({e})"));
        }
        Err(_) => {}
    }
    on_starting();
    let status = std::process::Command::new("podman")
        .args(["start", CONTAINER])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map_err(|e| format!("podman: {e}"))?;
    if !status.success() {
        return Err(format!("could not start the {CONTAINER} container"));
    }
    let deadline = Instant::now() + START_TIMEOUT;
    loop {
        match languages(&backend) {
            Ok(langs) => {
                backend.languages = langs;
                return Ok(backend);
            }
            Err(e) if Instant::now() >= deadline => {
                return Err(format!("LibreTranslate did not come up at {url} ({e})"));
            }
            Err(_) => std::thread::sleep(Duration::from_secs(1)),
        }
    }
}

fn endpoint_url() -> String {
    if let Ok(url) = std::env::var("LIBRETRANSLATE_URL")
        && !url.trim().is_empty()
    {
        return url.trim().to_string();
    }
    // "127.0.0.1:5000" (one line per mapping)
    if let Ok(out) = std::process::Command::new("podman")
        .args(["port", CONTAINER, "5000/tcp"])
        .stderr(std::process::Stdio::null())
        .output()
        && out.status.success()
        && let Some(line) = String::from_utf8_lossy(&out.stdout).lines().next()
    {
        let hostport = line.trim().replace("0.0.0.0", "127.0.0.1");
        if !hostport.is_empty() {
            return format!("http://{hostport}");
        }
    }
    DEFAULT_URL.to_string()
}

fn container_exists() -> bool {
    std::process::Command::new("podman")
        .args(["container", "exists", CONTAINER])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Accepts `http://host:port[/]` where host resolves to a loopback address.
fn parse_loopback_url(url: &str) -> Result<(SocketAddr, String), String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("{url}: only http:// on this machine is supported"))?;
    let hostport = rest.split('/').next().unwrap_or_default();
    let with_port = if hostport.rsplit_once(':').is_some_and(|(_, p)| p.parse::<u16>().is_ok()) {
        hostport.to_string()
    } else {
        format!("{hostport}:80")
    };
    let addr = with_port
        .to_socket_addrs()
        .map_err(|e| format!("{url}: {e}"))?
        .find(|a| a.ip().is_loopback())
        .ok_or_else(|| format!("{url}: not an address on this machine, not used"))?;
    Ok((addr, hostport.to_string()))
}

pub fn languages(backend: &Backend) -> Result<Vec<Language>, String> {
    let body = request(backend, "GET", "/languages", None, Duration::from_secs(3))?;
    let value: serde_json::Value =
        serde_json::from_slice(&body).map_err(|e| format!("bad /languages answer: {e}"))?;
    let list = value
        .as_array()
        .ok_or_else(|| "bad /languages answer".to_string())?;
    let mut langs: Vec<Language> = list
        .iter()
        .filter_map(|l| {
            Some(Language {
                code: l.get("code")?.as_str()?.to_string(),
                name: l.get("name")?.as_str()?.to_string(),
                targets: l
                    .get("targets")
                    .and_then(|t| t.as_array())
                    .map(|t| {
                        t.iter()
                            .filter_map(|c| c.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default(),
            })
        })
        .collect();
    if langs.is_empty() {
        return Err("LibreTranslate offers no languages".into());
    }
    langs.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(langs)
}

/// Language of one text as LibreTranslate detects it, with its
/// confidence (0..100; "" if none). Done per text: with several texts in
/// one request the server detects a single language for all of them.
pub fn detect(backend: &Backend, text: &str) -> Result<(String, f32), String> {
    let body = serde_json::json!({ "q": text });
    let answer = request(
        backend,
        "POST",
        "/detect",
        Some(body.to_string().as_bytes()),
        Duration::from_secs(10),
    )?;
    let value: serde_json::Value =
        serde_json::from_slice(&answer).map_err(|e| format!("bad /detect answer: {e}"))?;
    if let Some(err) = value.get("error").and_then(|e| e.as_str()) {
        return Err(err.to_string());
    }
    let first = value.get(0);
    Ok((
        first
            .and_then(|d| d.get("language"))
            .and_then(|l| l.as_str())
            .unwrap_or_default()
            .to_string(),
        first
            .and_then(|d| d.get("confidence"))
            .and_then(|c| c.as_f64())
            .unwrap_or(0.0) as f32,
    ))
}

/// Translate several texts in one request. `source` is a language code or
/// "auto".
pub fn translate(
    backend: &Backend,
    texts: &[String],
    source: &str,
    target: &str,
) -> Result<Vec<Translation>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let body = serde_json::json!({
        "q": texts,
        "source": source,
        "target": target,
        "format": "text",
    });
    let answer = request(
        backend,
        "POST",
        "/translate",
        Some(body.to_string().as_bytes()),
        Duration::from_secs(20),
    )?;
    let value: serde_json::Value =
        serde_json::from_slice(&answer).map_err(|e| format!("bad /translate answer: {e}"))?;
    if let Some(err) = value.get("error").and_then(|e| e.as_str()) {
        return Err(err.to_string());
    }
    let texts_out = value
        .get("translatedText")
        .and_then(|t| t.as_array())
        .ok_or_else(|| "bad /translate answer".to_string())?;
    let detected = value.get("detectedLanguage");
    let source_of = |i: usize| -> String {
        let d = match detected {
            Some(serde_json::Value::Array(a)) => a.get(i),
            Some(d) => Some(d),
            None => None,
        };
        d.and_then(|d| d.get("language"))
            .and_then(|l| l.as_str())
            .unwrap_or_default()
            .to_string()
    };
    if texts_out.len() != texts.len() {
        return Err("LibreTranslate returned a different number of texts".into());
    }
    Ok(texts_out
        .iter()
        .enumerate()
        .map(|(i, t)| Translation {
            text: t.as_str().unwrap_or_default().to_string(),
            source: if source == "auto" {
                source_of(i)
            } else {
                source.to_string()
            },
        })
        .collect())
}

/// Minimal HTTP/1.1 client for the local server: one request per
/// connection, `Content-Length` or chunked answers.
fn request(
    backend: &Backend,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    timeout: Duration,
) -> Result<Vec<u8>, String> {
    let mut stream = TcpStream::connect_timeout(&backend.addr, Duration::from_secs(2))
        .map_err(|e| e.to_string())?;
    stream.set_read_timeout(Some(timeout)).ok();
    stream.set_write_timeout(Some(timeout)).ok();
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nAccept: application/json\r\n",
        backend.host
    );
    if let Some(body) = body {
        head.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        ));
    }
    head.push_str("\r\n");
    stream
        .write_all(head.as_bytes())
        .and_then(|()| stream.write_all(body.unwrap_or_default()))
        .map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    parse_response(&raw)
}

/// Split an HTTP response into status and body. Bodies of 4xx answers are
/// returned too: LibreTranslate explains the error in them.
pub(crate) fn parse_response(raw: &[u8]) -> Result<Vec<u8>, String> {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "truncated HTTP answer".to_string())?;
    let head = String::from_utf8_lossy(&raw[..split]);
    let body = &raw[split + 4..];
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| "bad HTTP status line".to_string())?;
    let chunked = head.lines().any(|l| {
        let l = l.to_ascii_lowercase();
        l.starts_with("transfer-encoding:") && l.contains("chunked")
    });
    let body = if chunked { dechunk(body)? } else { body.to_vec() };
    if status >= 500 {
        return Err(format!("LibreTranslate error {status}"));
    }
    Ok(body)
}

fn dechunk(mut data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let line_end = data
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "bad chunked answer".to_string())?;
        let size_text = String::from_utf8_lossy(&data[..line_end]);
        let size = usize::from_str_radix(size_text.split(';').next().unwrap_or("").trim(), 16)
            .map_err(|_| "bad chunk size".to_string())?;
        data = &data[line_end + 2..];
        if size == 0 {
            return Ok(out);
        }
        if data.len() < size + 2 {
            return Err("truncated chunked answer".into());
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size + 2..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responses_with_length_and_chunks() {
        let plain = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n[]";
        assert_eq!(parse_response(plain).unwrap(), b"[]");
        let chunked =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\n{\"a\"\r\n3\r\n:1}\r\n0\r\n\r\n";
        assert_eq!(parse_response(chunked).unwrap(), b"{\"a\":1}");
        let error = b"HTTP/1.1 400 BAD REQUEST\r\n\r\n{\"error\":\"xx is not supported\"}";
        assert!(parse_response(error).unwrap().starts_with(b"{\"error\""));
        assert!(parse_response(b"HTTP/1.1 502 Bad Gateway\r\n\r\n").is_err());
        assert!(parse_response(b"garbage").is_err());
    }

    #[test]
    fn only_local_endpoints_are_accepted() {
        assert!(parse_loopback_url("http://127.0.0.1:5000").is_ok());
        assert!(parse_loopback_url("http://127.0.0.1:5000/").is_ok());
        assert!(parse_loopback_url("https://127.0.0.1:5000").is_err());
        assert!(parse_loopback_url("http://192.0.2.1:5000").is_err());
    }
}
