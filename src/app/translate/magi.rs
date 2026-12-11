// SPDX-License-Identifier: GPL-3.0-only

//! Client for the magi translate engine (`magi_translate_engine.py`), the
//! offline translator of magi's Translate script: Helsinki-NLP OPUS-MT
//! models on CTranslate2, one per direction.
//!
//! Only what is installed is used. The languages and pairs are those whose
//! models are in `$XDG_DATA_HOME/magi/translate/mt`; nothing is ever
//! downloaded from here. Languages are added and removed in the Translate
//! script (scripts menu, "Add language"). A pair without its own model is
//! not translated (no detour through English).
//!
//! The engine listens on `$XDG_RUNTIME_DIR/magi-translate.sock` (one JSON
//! request and one answer per connection). It is started when it is not
//! running, and exits by itself after ten minutes without use.
//!
//! The language of a text is detected here, with whatlang, among the
//! installed languages only.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Loading Python and CTranslate2 takes a few seconds on a phone.
const START_TIMEOUT: Duration = Duration::from_secs(30);
const ENGINE: &str = "magi_translate_engine.py";

/// An installed language.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Language {
    /// ISO 639-1 code, as in the model names
    pub code: String,
    pub name: String,
    /// codes this language has a model into
    pub targets: Vec<String>,
}

/// The engine and what is installed.
#[derive(Debug, Clone)]
pub struct Backend {
    pub socket: PathBuf,
    pub languages: Vec<Language>,
}

/// One translated text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Translation {
    pub text: String,
    /// detected source language
    pub source: String,
}

fn data_dir() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_default()
        .join("magi/translate")
}

fn socket_path() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("magi-translate.sock")
}

fn engine_script() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("MAGI_TRANSLATE_ENGINE") {
        return Some(PathBuf::from(p));
    }
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    [PathBuf::from("/usr/bin").join(ENGINE), home.join(".local/bin").join(ENGINE)]
        .into_iter()
        .find(|p| p.is_file())
}

/// Installed directions, from the model directories `mt/opus-mt-SRC-DST`
/// (only complete ones: a model being converted has no model.bin yet).
pub fn installed_pairs(data: &Path) -> Vec<(String, String)> {
    let Ok(dir) = std::fs::read_dir(data.join("mt")) else {
        return Vec::new();
    };
    let mut pairs: Vec<(String, String)> = dir
        .filter_map(|e| e.ok())
        .filter(|e| e.path().join("model.bin").is_file())
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            parse_pair(&name)
        })
        .collect();
    pairs.sort();
    pairs
}

fn parse_pair(dir_name: &str) -> Option<(String, String)> {
    let rest = dir_name.strip_prefix("opus-mt-")?;
    let (src, dst) = rest.split_once('-')?;
    let ok = |c: &str| !c.is_empty() && c.len() <= 3 && c.chars().all(|ch| ch.is_ascii_lowercase());
    (ok(src) && ok(dst)).then(|| (src.to_string(), dst.to_string()))
}

/// The installed languages and their targets, sorted by name.
pub fn languages_of(pairs: &[(String, String)]) -> Vec<Language> {
    let mut langs: Vec<Language> = Vec::new();
    for (src, dst) in pairs {
        for code in [src, dst] {
            if !langs.iter().any(|l| &l.code == code) {
                langs.push(Language {
                    code: code.clone(),
                    name: language_name(code).to_string(),
                    targets: Vec::new(),
                });
            }
        }
        if let Some(l) = langs.iter_mut().find(|l| &l.code == src) {
            l.targets.push(dst.clone());
        }
    }
    langs.sort_by(|a, b| a.name.cmp(&b.name));
    langs
}

/// Find the installed languages and make sure the engine runs. Blocking:
/// run it on a blocking thread. `on_starting` is called before the engine
/// is started.
pub fn connect(on_starting: impl FnOnce()) -> Result<Backend, String> {
    let data = data_dir();
    let pairs = installed_pairs(&data);
    if pairs.is_empty() {
        return Err("No languages installed: add them in Translate (scripts menu)".into());
    }
    let backend = Backend {
        socket: socket_path(),
        languages: languages_of(&pairs),
    };
    if request(&backend, &serde_json::json!({ "op": "ping" }), Duration::from_secs(2)).is_ok() {
        return Ok(backend);
    }
    let python = data.join("venv/bin/python");
    let script = engine_script().ok_or_else(|| format!("{ENGINE} is not installed"))?;
    if !python.is_file() {
        return Err("The translator is not installed: open Translate (scripts menu)".into());
    }
    on_starting();
    // its own process group: it outlives the camera and frees its memory
    // by itself when unused
    Command::new(&python)
        .arg(&script)
        .arg("serve")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
        .map_err(|e| format!("could not start the translate engine: {e}"))?;
    let deadline = Instant::now() + START_TIMEOUT;
    loop {
        std::thread::sleep(Duration::from_millis(200));
        match request(&backend, &serde_json::json!({ "op": "ping" }), Duration::from_secs(2)) {
            Ok(_) => return Ok(backend),
            Err(e) if Instant::now() >= deadline => {
                return Err(format!("the translate engine did not start ({e})"));
            }
            Err(_) => {}
        }
    }
}

/// Load the model of one direction ahead of the first text.
pub fn warm(backend: &Backend, source: &str, target: &str) -> Result<(), String> {
    let req = serde_json::json!({
        "op": "warm", "src": source, "dst": target, "speech": false,
    });
    request(backend, &req, Duration::from_secs(60)).map(|_| ())
}

/// Translate texts from `source` into `target`, one request per text (the
/// engine splits each into sentences: OPUS-MT drops a short first
/// sentence when it gets several at once).
pub fn translate(
    backend: &Backend,
    texts: &[String],
    source: &str,
    target: &str,
) -> Result<Vec<Translation>, String> {
    texts
        .iter()
        .map(|text| {
            // one line: the engine translates line by line
            let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
            let req = serde_json::json!({
                "op": "translate", "src": source, "dst": target, "text": line,
            });
            let result = request(backend, &req, Duration::from_secs(30))?;
            Ok(Translation {
                text: result.as_str().unwrap_or_default().to_string(),
                source: source.to_string(),
            })
        })
        .collect()
}

fn request(
    backend: &Backend,
    req: &serde_json::Value,
    timeout: Duration,
) -> Result<serde_json::Value, String> {
    let mut stream = UnixStream::connect(&backend.socket)
        .map_err(|e| format!("translate engine not running ({e})"))?;
    stream.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    stream.set_write_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    let mut line = req.to_string();
    line.push('\n');
    stream
        .write_all(line.as_bytes())
        .map_err(|e| format!("translate engine: {e}"))?;
    let mut answer = String::new();
    BufReader::new(stream)
        .read_line(&mut answer)
        .map_err(|e| format!("translate engine: {e}"))?;
    parse_answer(&answer)
}

pub(crate) fn parse_answer(answer: &str) -> Result<serde_json::Value, String> {
    if answer.trim().is_empty() {
        return Err("no answer from the translate engine".into());
    }
    let value: serde_json::Value =
        serde_json::from_str(answer).map_err(|e| format!("bad answer from the translate engine: {e}"))?;
    if value.get("ok").and_then(|v| v.as_bool()) == Some(true) {
        Ok(value.get("result").cloned().unwrap_or(serde_json::Value::Null))
    } else {
        Err(value
            .get("error")
            .and_then(|e| e.as_str())
            .unwrap_or("translate engine error")
            .to_string())
    }
}

/// whatlang's language for an ISO 639-1 code (None: it cannot detect it).
fn whatlang_lang(code: &str) -> Option<whatlang::Lang> {
    let three = match code {
        "af" => "afr",
        "ar" => "ara",
        "bg" => "bul",
        "ca" => "cat",
        "cs" => "ces",
        "cy" => "cym",
        "da" => "dan",
        "de" => "deu",
        "el" => "ell",
        "en" => "eng",
        "es" => "spa",
        "et" => "est",
        "fa" => "pes",
        "fi" => "fin",
        "fr" => "fra",
        "he" => "heb",
        "hi" => "hin",
        "hu" => "hun",
        "hy" => "hye",
        "id" => "ind",
        "it" => "ita",
        "ja" => "jpn",
        "ko" => "kor",
        "lt" => "lit",
        "lv" => "lav",
        "ml" => "mal",
        "mr" => "mar",
        "nl" => "nld",
        "no" | "nb" => "nob",
        "pl" => "pol",
        "pt" => "por",
        "ro" => "ron",
        "ru" => "rus",
        "sk" => "slk",
        "sl" => "slv",
        "sr" => "srp",
        "sv" => "swe",
        "th" => "tha",
        "tr" => "tur",
        "uk" => "ukr",
        "ur" => "urd",
        "vi" => "vie",
        "zh" => "cmn",
        _ => return None,
    };
    whatlang::Lang::from_code(three)
}

fn code_of(lang: whatlang::Lang) -> Option<&'static str> {
    // the inverse of whatlang_lang, over the codes it knows
    const CODES: &[&str] = &[
        "af", "ar", "bg", "ca", "cs", "cy", "da", "de", "el", "en", "es", "et", "fa", "fi", "fr",
        "he", "hi", "hu", "hy", "id", "it", "ja", "ko", "lt", "lv", "ml", "mr", "nl", "no", "pl",
        "pt", "ro", "ru", "sk", "sl", "sr", "sv", "th", "tr", "uk", "ur", "vi", "zh",
    ];
    CODES.iter().copied().find(|c| whatlang_lang(c) == Some(lang))
}

/// Language detection among the installed languages.
pub struct Detector {
    inner: Option<whatlang::Detector>,
}

impl Detector {
    pub fn new(languages: &[Language]) -> Self {
        let allow: Vec<whatlang::Lang> =
            languages.iter().filter_map(|l| whatlang_lang(&l.code)).collect();
        Self {
            inner: (!allow.is_empty()).then(|| whatlang::Detector::with_allowlist(allow)),
        }
    }

    /// The language of a text and how sure (0..100); ("", 0) if unknown.
    pub fn detect(&self, text: &str) -> (String, f32) {
        let Some(info) = self.inner.as_ref().and_then(|d| d.detect(text)) else {
            return (String::new(), 0.0);
        };
        match code_of(info.lang()) {
            Some(code) => (code.to_string(), (info.confidence() * 100.0) as f32),
            None => (String::new(), 0.0),
        }
    }
}

/// The name a language has in itself (as in the Translate script).
pub fn language_name(code: &str) -> &str {
    match code {
        "af" => "Afrikaans",
        "ar" => "العربية",
        "bg" => "Български",
        "ca" => "Català",
        "cs" => "Čeština",
        "cy" => "Cymraeg",
        "da" => "Dansk",
        "de" => "Deutsch",
        "el" => "Ελληνικά",
        "en" => "English",
        "es" => "Español",
        "et" => "Eesti",
        "eu" => "Euskara",
        "fi" => "Suomi",
        "fr" => "Français",
        "he" => "עברית",
        "hi" => "हिन्दी",
        "hu" => "Magyar",
        "hy" => "Հայերեն",
        "id" => "Bahasa Indonesia",
        "is" => "Íslenska",
        "it" => "Italiano",
        "lt" => "Lietuvių",
        "lv" => "Latviešu",
        "ml" => "മലയാളം",
        "mr" => "मराठी",
        "nl" => "Nederlands",
        "no" => "Norsk",
        "pl" => "Polski",
        "pt" => "Português",
        "ro" => "Română",
        "ru" => "Русский",
        "sk" => "Slovenčina",
        "sq" => "Shqip",
        "sv" => "Svenska",
        "tr" => "Türkçe",
        "uk" => "Українська",
        "ur" => "اردو",
        "vi" => "Tiếng Việt",
        "zh" => "中文",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    #[test]
    fn model_directories_name_the_pairs() {
        assert_eq!(parse_pair("opus-mt-en-fi"), Some(("en".into(), "fi".into())));
        assert_eq!(parse_pair("opus-mt-en-fi.part"), None);
        assert_eq!(parse_pair("whisper"), None);
        assert_eq!(parse_pair("opus-mt-en"), None);
    }

    #[test]
    fn languages_list_their_targets() {
        let langs = languages_of(&pairs(&[("en", "fi"), ("fi", "en"), ("de", "fi")]));
        let names: Vec<&str> = langs.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(names, ["Deutsch", "English", "Suomi"]);
        let de = langs.iter().find(|l| l.code == "de").unwrap();
        assert_eq!(de.targets, ["fi"]);
        let fi = langs.iter().find(|l| l.code == "fi").unwrap();
        assert_eq!(fi.targets, ["en"]);
    }

    #[test]
    fn answers_of_the_engine() {
        assert_eq!(parse_answer("{\"ok\": true, \"result\": \"Hei\"}\n").unwrap(), "Hei");
        assert_eq!(
            parse_answer("{\"ok\": false, \"error\": \"RuntimeError: no translation model en-xx\"}").unwrap_err(),
            "RuntimeError: no translation model en-xx"
        );
        assert!(parse_answer("").is_err());
    }

    #[test]
    fn detection_only_among_installed_languages() {
        let langs = languages_of(&pairs(&[("en", "fi"), ("fi", "en")]));
        let d = Detector::new(&langs);
        assert_eq!(d.detect("immuniteetin tueksi päivittäin").0, "fi");
        assert_eq!(d.detect("for your daily immune support").0, "en");
        // German text can only come out as one of the installed two
        let (lang, _) = d.detect("guten morgen, wo ist die apotheke");
        assert!(lang == "fi" || lang == "en" || lang.is_empty());
    }

    #[test]
    fn every_whatlang_code_maps_back() {
        for code in ["fi", "en", "de", "pt", "zh", "no", "fa"] {
            let lang = whatlang_lang(code).unwrap();
            assert_eq!(code_of(lang), Some(code));
        }
        assert!(whatlang_lang("eu").is_none());
    }
}
