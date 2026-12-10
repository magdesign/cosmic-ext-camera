// SPDX-License-Identifier: GPL-3.0-only

//! Live camera translation: OCR of the preview frame, source language
//! detection and translation by the local LibreTranslate server, and an
//! overlay that puts the translation over the original text.
//!
//! - [`paddle`] / [`paddle_post`]: PaddleOCR PP-OCRv6 small on ONNX
//!   Runtime, the reader when its models and the library are installed
//! - [`layout`]: geometry and text logic, and the tesseract fallback's
//!   parsing (all tested on their own)
//! - [`libretranslate`]: the local server
//! - [`overlay`]: the widget drawn over the preview
//!
//! OCR runs on the CPU (ONNX Runtime has no GPU backend for the Adreno
//! GPUs on mainline Linux). It skips frames that look the same as the last
//! one it read and never reads more than one frame at a time. Measured on
//! camera frames of signs and packaging, PP-OCRv6 small read 89 % of the
//! words, tesseract about 20 %.

pub mod layout;
pub mod libretranslate;
pub mod overlay;
pub mod paddle;
pub mod paddle_post;

use crate::app::frame_processor::FrameRegion;
use crate::backends::camera::types::{CameraFrame, SensorRotation};
use layout::{Quarter, Rect};
use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

/// Longest side of the image of the first, quick pass that finds where
/// text is (about 0.6 s at 1280x800 on SDM845). The regions it finds are
/// then read at full resolution.
const OCR_MAX_DIMENSION: u32 = 1280;
/// Longest side of the image PP-OCR reads (the measured size).
const PADDLE_MAX_DIMENSION: u32 = 1344;
/// Text regions read at full resolution per frame, and in parallel.
const MAX_REGIONS: usize = 8;
const PARALLEL_READS: usize = 3;
/// Line height (pixels) tesseract reads best; smaller text is enlarged.
const GOOD_LINE_HEIGHT: f32 = 32.0;
/// Frames whose coarse signature differs less than this (mean, 0..255) from
/// the last frame that was read are not read again.
const UNCHANGED_DISTANCE: f32 = 3.0;
/// At most this many blocks are translated per frame (largest first).
const MAX_BLOCKS: usize = 24;
/// Cached translations kept at most (cleared, not evicted, when full).
const CACHE_LIMIT: usize = 2000;
/// Detections less sure than this (0..100) count as unknown language.
const MIN_DETECT_CONFIDENCE: f32 = 50.0;
/// Pause between two frames: leaves the CPU to the preview.
pub const MIN_INTERVAL: Duration = Duration::from_millis(400);
/// An empty result only clears the overlay after this long.
pub const KEEP_EMPTY: Duration = Duration::from_millis(2500);

impl From<SensorRotation> for Quarter {
    fn from(r: SensorRotation) -> Self {
        match r {
            SensorRotation::None => Quarter::Deg0,
            SensorRotation::Rotate90 => Quarter::Deg90,
            SensorRotation::Rotate180 => Quarter::Deg180,
            SensorRotation::Rotate270 => Quarter::Deg270,
        }
    }
}

/// A translated text and where its original is.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslatedBlock {
    /// box of the original text in frame coordinates
    pub region: FrameRegion,
    pub original: String,
    pub translated: String,
    /// detected source language
    pub source: String,
    /// lines of the original text
    pub lines: u32,
}

/// What one pass over a frame produced.
#[derive(Debug, Clone)]
pub enum Outcome {
    /// The frame looks like the last one read: keep what is shown.
    Unchanged,
    /// Blocks to show (empty: no text found). `error` is set when the
    /// translation failed; the blocks then carry no translation.
    Blocks {
        blocks: Vec<TranslatedBlock>,
        error: Option<String>,
    },
    /// OCR itself failed.
    Failed(String),
}

/// State shared by the translation passes: the server, the OCR languages,
/// the translation cache and the signature of the last frame read.
#[derive(Default)]
pub struct Engine {
    backend: Mutex<Option<libretranslate::Backend>>,
    /// PP-OCRv6, or why it could not be loaded (then tesseract reads)
    paddle: Mutex<Option<Result<paddle::PaddleOcr, String>>>,
    ocr_languages: Mutex<Option<String>>,
    cache: Mutex<HashMap<(String, String), libretranslate::Translation>>,
    /// detected language per lower-cased text ("" = could not be told)
    languages: Mutex<HashMap<String, String>>,
    last_signature: Mutex<Vec<u8>>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine").finish_non_exhaustive()
    }
}

impl Engine {
    pub fn set_backend(&self, backend: libretranslate::Backend) {
        *self.backend.lock().unwrap() = Some(backend);
    }

    pub fn has_backend(&self) -> bool {
        self.backend.lock().unwrap().is_some()
    }

    /// Read the next frame even if it looks like the last one (after a
    /// target change, a camera switch, or turning translation on).
    pub fn forget_frame(&self) {
        self.last_signature.lock().unwrap().clear();
    }

    fn ocr_languages(&self) -> Result<String, String> {
        let mut cached = self.ocr_languages.lock().unwrap();
        if let Some(langs) = cached.as_ref() {
            return Ok(langs.clone());
        }
        let offered: Vec<String> = self
            .backend
            .lock()
            .unwrap()
            .as_ref()
            .map(|b| b.languages.iter().map(|l| l.code.clone()).collect())
            .unwrap_or_default();
        let langs = installed_ocr_languages(&offered)?;
        info!(languages = %langs, "Translation OCR languages");
        *cached = Some(langs.clone());
        Ok(langs)
    }

    /// Read and translate one frame. Blocking: run on a blocking thread.
    pub fn process(&self, frame: &CameraFrame, rotation: SensorRotation, target: &str) -> Outcome {
        let start = Instant::now();
        let (gray, width, height) =
            crate::app::frame_processor::tasks::qr_detector::convert_to_gray(frame);
        let quarter = Quarter::from(rotation);
        // full resolution, upright; and a small copy for finding the text
        let (full, fw, fh) = layout::upright_gray(&gray, width, height, quarter, u32::MAX);
        drop(gray);
        if fw == 0 {
            return Outcome::Failed("frame data shorter than its size".into());
        }
        let (upright, uw, uh) =
            layout::upright_gray(&full, fw, fh, Quarter::Deg0, OCR_MAX_DIMENSION);

        let signature = layout::signature(&upright, uw, uh);
        {
            let mut last = self.last_signature.lock().unwrap();
            if layout::signature_distance(&signature, &last) < UNCHANGED_DISTANCE {
                return Outcome::Unchanged;
            }
            *last = signature;
        }

        let (mut blocks, find_time) = match self.read_paddle(&full, fw, fh) {
            Some(Ok(mut lines)) => {
                // language per line, so that paragraphs do not mix languages
                let backend = self.backend.lock().unwrap().clone();
                if let Some(backend) = backend {
                    for line in &mut lines {
                        if layout::enough_for_language(&line.text) {
                            line.lang = self.language(&backend, &line.text).unwrap_or_default();
                        }
                    }
                }
                (paddle_post::group_lines(&lines), start.elapsed())
            }
            Some(Err(e)) => {
                self.forget_frame();
                return Outcome::Failed(e);
            }
            None => match self.read_tesseract(full, fw, fh, upright, uw, uh) {
                Ok((blocks, find_time)) => (blocks, find_time),
                Err(e) => {
                    // read this frame again next time
                    self.forget_frame();
                    return Outcome::Failed(e);
                }
            },
        };
        let ocr_time = start.elapsed();
        blocks.retain(|b| layout::looks_like_words(&b.text));
        for b in &blocks {
            debug!(text = %b.text, "OCR block");
        }
        blocks.sort_by(|a, b| {
            (b.rect.width * b.rect.height).total_cmp(&(a.rect.width * a.rect.height))
        });
        blocks.truncate(MAX_BLOCKS);

        let (translations, error) = self.translate(&blocks, target);
        let mut out = Vec::with_capacity(blocks.len());
        for (block, translation) in blocks.iter().zip(translations) {
            let Some(t) = translation else { continue };
            debug!(source = %t.source, text = %t.text, "Translated");
            // already in the target language: nothing to cover
            if t.source == target || same_text(&t.text, &block.text) {
                continue;
            }
            let r: Rect = layout::upright_to_frame(block.rect, quarter);
            out.push(TranslatedBlock {
                region: FrameRegion {
                    x: r.x,
                    y: r.y,
                    width: r.width,
                    height: r.height,
                },
                original: block.text.clone(),
                translated: t.text,
                source: t.source,
                lines: block.lines,
            });
        }
        debug!(
            find_ms = find_time.as_millis(),
            ocr_ms = ocr_time.as_millis(),
            total_ms = start.elapsed().as_millis(),
            found = blocks.len(),
            shown = out.len(),
            "Translation pass"
        );
        Outcome::Blocks { blocks: out, error }
    }

    /// PP-OCRv6 when its models and ONNX Runtime are there (loaded on first
    /// use; None means: use tesseract). Reads the frame at most 1344 pixels
    /// long, the size it was measured at.
    fn read_paddle(&self, full: &[u8], fw: u32, fh: u32) -> Option<Result<Vec<paddle_post::Line>, String>> {
        let mut slot = self.paddle.lock().unwrap();
        let ocr = slot.get_or_insert_with(|| {
            let loaded = paddle::PaddleOcr::load();
            if let Err(e) = &loaded {
                info!(reason = %e, "PP-OCR unavailable, reading with tesseract");
            }
            loaded
        });
        let ocr = ocr.as_mut().ok()?;
        let (mut img, w, h) = layout::upright_gray(full, fw, fh, Quarter::Deg0, PADDLE_MAX_DIMENSION);
        paddle::prepare(&mut img);
        if let Ok(path) = std::env::var("CAMERA_TRANSLATE_DUMP") {
            let mut data = format!("P5\n{w} {h}\n255\n").into_bytes();
            data.extend_from_slice(&img);
            let _ = std::fs::write(path, data);
        }
        Some(ocr.lines(&img, w as usize, h as usize))
    }

    /// Language of a text ("" when it cannot be told with confidence),
    /// cached. Detected on the lower-cased text: in capitals LibreTranslate
    /// takes most languages for English ("IMMUNITEETIN TUEKSI": English,
    /// 29 %; in lower case: Finnish, 100 %).
    fn language(&self, backend: &libretranslate::Backend, text: &str) -> Result<String, String> {
        let key = text.to_lowercase();
        if let Some(lang) = self.languages.lock().unwrap().get(&key) {
            return Ok(lang.clone());
        }
        let (lang, confidence) = libretranslate::detect(backend, &key)?;
        let lang = if confidence >= MIN_DETECT_CONFIDENCE { lang } else { String::new() };
        let mut cache = self.languages.lock().unwrap();
        if cache.len() >= CACHE_LIMIT {
            cache.clear();
        }
        cache.insert(key, lang.clone());
        Ok(lang)
    }

    /// tesseract in two stages: find text at low resolution, read the
    /// regions at full resolution.
    fn read_tesseract(
        &self,
        mut full: Vec<u8>,
        fw: u32,
        fh: u32,
        mut upright: Vec<u8>,
        uw: u32,
        uh: u32,
    ) -> Result<(Vec<layout::TextBlock>, Duration), String> {
        let start = Instant::now();
        layout::stretch_contrast(&mut upright);
        layout::stretch_contrast(&mut full);
        let langs = self.ocr_languages()?;
        let tsv = run_tesseract(&upright, uw, uh, &langs, "3")?;
        let regions = layout::candidate_regions(&layout::parse_tsv(&tsv), uw, uh, MAX_REGIONS);
        let find_time = start.elapsed();
        let dump = std::env::var("CAMERA_TRANSLATE_DUMP").ok();
        Ok((read_regions(&full, fw, fh, &regions, &langs, dump.as_deref()), find_time))
    }

    /// Translations for the blocks, from the cache or one request for the
    /// rest. A block without translation gets None.
    fn translate(
        &self,
        blocks: &[layout::TextBlock],
        target: &str,
    ) -> (Vec<Option<libretranslate::Translation>>, Option<String>) {
        let mut result: Vec<Option<libretranslate::Translation>> = {
            let cache = self.cache.lock().unwrap();
            blocks
                .iter()
                .map(|b| cache.get(&(target.to_string(), b.text.clone())).cloned())
                .collect()
        };
        let mut missing: Vec<(String, String)> = Vec::new();
        for (b, r) in blocks.iter().zip(&result) {
            if r.is_none() && !missing.iter().any(|(t, _)| *t == b.text) {
                missing.push((b.text.clone(), b.lang.clone()));
            }
        }
        if missing.is_empty() {
            return (result, None);
        }
        let Some(backend) = self.backend.lock().unwrap().clone() else {
            return (result, Some("LibreTranslate is not connected".into()));
        };
        let mut done: Vec<(String, libretranslate::Translation)> = Vec::new();
        let mut error = None;
        // one detection per text, then one request per source language
        let mut by_source: Vec<(String, Vec<String>)> = Vec::new();
        for (text, known) in missing {
            let source = if !known.is_empty() {
                known
            } else {
                match self.language(&backend, &text) {
                    Ok(s) if !s.is_empty() => s,
                    Ok(_) => "auto".to_string(),
                    Err(e) => {
                        error = Some(e);
                        break;
                    }
                }
            };
            if source == target {
                // already in the target language: cached, never shown
                done.push((
                    text.clone(),
                    libretranslate::Translation {
                        text,
                        source,
                    },
                ));
                continue;
            }
            match by_source.iter_mut().find(|(s, _)| *s == source) {
                Some((_, texts)) => texts.push(text),
                None => by_source.push((source, vec![text])),
            }
        }
        if error.is_none() {
            for (source, texts) in &by_source {
                // capitals translate as badly as they are detected: send
                // them in lower case and put the result back in capitals
                let sent: Vec<String> = texts
                    .iter()
                    .map(|t| if layout::all_caps(t) { t.to_lowercase() } else { t.clone() })
                    .collect();
                match libretranslate::translate(&backend, &sent, source, target) {
                    Ok(translations) => {
                        done.extend(texts.iter().cloned().zip(translations).map(|(t, mut tr)| {
                            if layout::all_caps(&t) {
                                tr.text = tr.text.to_uppercase();
                            }
                            (t, tr)
                        }));
                    }
                    Err(e) => {
                        warn!(error = %e, source = %source, "Translation failed");
                        error = Some(e);
                    }
                }
            }
        }
        if error.is_some() {
            // the same frame must be tried again once the server answers
            self.forget_frame();
        }
        let mut cache = self.cache.lock().unwrap();
        if cache.len() + done.len() > CACHE_LIMIT {
            cache.clear();
        }
        for (text, t) in done {
            cache.insert((target.to_string(), text), t);
        }
        for (b, r) in blocks.iter().zip(result.iter_mut()) {
            if r.is_none() {
                *r = cache.get(&(target.to_string(), b.text.clone())).cloned();
            }
        }
        (result, error)
    }
}

fn same_text(a: &str, b: &str) -> bool {
    let norm = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    norm(a) == norm(b)
}

/// Tesseract model for a LibreTranslate language code.
fn tesseract_code(code: &str) -> Option<&'static str> {
    Some(match code {
        "en" => "eng",
        "fi" => "fin",
        "de" => "deu",
        "sv" => "swe",
        "fr" => "fra",
        "es" => "spa",
        "it" => "ita",
        "pt" => "por",
        "nl" => "nld",
        "pl" => "pol",
        "cs" => "ces",
        "da" => "dan",
        "nb" => "nor",
        "et" => "est",
        "hu" => "hun",
        "tr" => "tur",
        "ru" => "rus",
        "uk" => "ukr",
        "el" => "ell",
        "ar" => "ara",
        "he" => "heb",
        "ja" => "jpn",
        "ko" => "kor",
        "zh" | "zh-Hans" => "chi_sim",
        "zh-Hant" => "chi_tra",
        _ => return None,
    })
}

/// Tesseract languages to read with: the installed ones that LibreTranslate
/// can translate from (a model for a language that cannot be translated
/// only turns poorly read text into that script), at most three because
/// each one costs time. All installed ones when none of them match.
fn installed_ocr_languages(offered: &[String]) -> Result<String, String> {
    let out = Command::new("tesseract")
        .arg("--list-langs")
        .stderr(Stdio::null())
        .output()
        .map_err(|e| format!("tesseract is not installed ({e})"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut langs: Vec<&str> = text
        .lines()
        .skip(1)
        .map(str::trim)
        .filter(|l| !l.is_empty() && *l != "osd" && *l != "equ")
        .collect();
    if langs.is_empty() {
        return Err("tesseract has no language data installed".into());
    }
    let wanted: Vec<&str> = offered.iter().filter_map(|c| tesseract_code(c)).collect();
    if langs.iter().any(|l| wanted.contains(l)) {
        langs.retain(|l| wanted.contains(l));
    }
    // English first: it is the most common text on signs and labels
    langs.sort_by_key(|l| (*l != "eng", *l));
    langs.truncate(3);
    Ok(langs.join("+"))
}

/// Read each region at full resolution (enlarged when its text is small),
/// a few at a time on separate cores. Returns the text blocks with boxes in
/// normalised coordinates of the full image.
fn read_regions(
    full: &[u8],
    width: u32,
    height: u32,
    regions: &[(Rect, f32)],
    langs: &str,
    dump: Option<&str>,
) -> Vec<layout::TextBlock> {
    let read_one = |(i, &(region, line)): (usize, &(Rect, f32))| -> Vec<layout::TextBlock> {
        let line_px = line * height as f32;
        let (crop, cw, ch) = if line_px >= 2.0 * GOOD_LINE_HEIGHT {
            // big text: halving it averages out the sensor grain
            let (c, w, h) = layout::crop_scaled(full, width, height, region, 1);
            layout::upright_gray(&c, w, h, Quarter::Deg0, (w.max(h) / 2).max(1))
        } else {
            let scale = (GOOD_LINE_HEIGHT / line_px.max(1.0)).round().clamp(1.0, 3.0) as u32;
            layout::crop_scaled(full, width, height, region, scale)
        };
        if cw == 0 {
            return Vec::new();
        }
        if let Some(path) = dump {
            let mut data = format!("P5\n{cw} {ch}\n255\n").into_bytes();
            data.extend_from_slice(&crop);
            let _ = std::fs::write(format!("{path}-{i}.pgm"), data);
        }
        // a region is a block of text: one uniform block (psm 6) reads it
        // without tesseract hunting for layout again
        let tsv = match run_tesseract(&crop, cw, ch, langs, "6") {
            Ok(t) => t,
            Err(e) => {
                warn!(error = %e, "Reading a text region failed");
                return Vec::new();
            }
        };
        layout::group_blocks(&layout::parse_tsv(&tsv), cw, ch)
            .into_iter()
            .map(|mut b| {
                // crop coordinates -> full image
                b.rect = Rect {
                    x: region.x + b.rect.x * region.width,
                    y: region.y + b.rect.y * region.height,
                    width: b.rect.width * region.width,
                    height: b.rect.height * region.height,
                };
                b.line_height *= region.height;
                b
            })
            .collect()
    };
    let mut blocks = Vec::new();
    let numbered: Vec<(usize, &(Rect, f32))> = regions.iter().enumerate().collect();
    for chunk in numbered.chunks(PARALLEL_READS) {
        std::thread::scope(|s| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|&r| s.spawn(move || read_one(r)))
                .collect();
            for h in handles {
                blocks.extend(h.join().unwrap_or_default());
            }
        });
    }
    blocks
}

/// Run tesseract on a greyscale image (as PGM on stdin), TSV on stdout.
fn run_tesseract(
    gray: &[u8],
    width: u32,
    height: u32,
    langs: &str,
    psm: &str,
) -> Result<String, String> {
    let mut child = Command::new("tesseract")
        .args(["stdin", "stdout", "-l", langs, "--psm", psm, "tsv"])
        // one thread: the preview and the camera need the other cores
        .env("OMP_THREAD_LIMIT", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("tesseract is not installed ({e})"))?;
    {
        let mut stdin = child.stdin.take().ok_or("tesseract stdin")?;
        let header = format!("P5\n{width} {height}\n255\n");
        stdin
            .write_all(header.as_bytes())
            .and_then(|()| stdin.write_all(gray))
            .map_err(|e| format!("tesseract: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("tesseract: {e}"))?;
    if !out.status.success() {
        return Err(format!("tesseract failed ({})", out.status));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Runs one translation pass at a time, and none sooner than MIN_INTERVAL
/// after the last one.
#[derive(Debug, Default)]
pub struct Scheduler {
    busy: bool,
    last_done: Option<Instant>,
    generation: u64,
}

impl Scheduler {
    pub fn try_start(&mut self, now: Instant) -> Option<u64> {
        if self.busy
            || self
                .last_done
                .is_some_and(|t| now.duration_since(t) < MIN_INTERVAL)
        {
            return None;
        }
        self.busy = true;
        Some(self.generation)
    }

    /// True when the result belongs to the current generation.
    pub fn finish(&mut self, generation: u64, now: Instant) -> bool {
        self.busy = false;
        self.last_done = Some(now);
        generation == self.generation
    }

    /// Results of passes still running are dropped.
    pub fn invalidate(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.last_done = None;
    }
}

/// Run one pass on a blocking thread.
pub async fn process(
    engine: Arc<Engine>,
    frame: Arc<CameraFrame>,
    rotation: SensorRotation,
    target: String,
) -> Outcome {
    tokio::task::spawn_blocking(move || engine.process(&frame, rotation, &target))
        .await
        .unwrap_or_else(|e| Outcome::Failed(format!("translation task failed: {e}")))
}

/// Connect to the server on a blocking thread.
pub async fn connect(engine: Arc<Engine>) -> Result<Vec<libretranslate::Language>, String> {
    tokio::task::spawn_blocking(move || {
        let backend = libretranslate::connect(|| info!("Starting the libretranslate container"))?;
        let langs = backend.languages.clone();
        engine.set_backend(backend);
        Ok(langs)
    })
    .await
    .unwrap_or_else(|e| Err(format!("connection task failed: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_runs_one_pass_at_a_time() {
        let mut s = Scheduler::default();
        let t0 = Instant::now();
        let g = s.try_start(t0).unwrap();
        assert!(s.try_start(t0).is_none());
        assert!(s.finish(g, t0));
        assert!(s.try_start(t0 + Duration::from_millis(100)).is_none());
        let g = s.try_start(t0 + MIN_INTERVAL).unwrap();
        s.invalidate();
        assert!(!s.finish(g, t0 + MIN_INTERVAL));
        assert!(s.try_start(t0 + MIN_INTERVAL).is_some());
    }

    #[test]
    fn same_text_ignores_case_and_punctuation() {
        assert!(same_text("Hello, World!", "hello world"));
        assert!(!same_text("Hello", "Hei"));
    }
}
