// SPDX-License-Identifier: GPL-3.0-only

//! Live camera translation: OCR of the preview frame, source language
//! detection among the installed languages, translation by magi's offline
//! translate engine, and an overlay that puts the translation over the
//! original text.
//!
//! - [`paddle`] / [`paddle_post`]: PaddleOCR PP-OCRv6 small on ONNX
//!   Runtime (the system's `onnxruntime` and the models in
//!   `cosmic-ext-camera/ocr`); without them there is no translation
//! - [`layout`]: geometry and text logic (tested on its own)
//! - [`magi`]: the translate engine and the installed languages (never
//!   downloads any; they are added in magi's Translate script)
//! - [`overlay`]: the widget drawn over the preview
//!
//! OCR runs on the CPU (ONNX Runtime has no GPU backend for the Adreno
//! GPUs on mainline Linux). It skips frames that look the same as the last
//! one it read and never reads more than one frame at a time. Measured on
//! camera frames of signs and packaging, PP-OCRv6 small read 89 % of the
//! words (tesseract, used before, about 20 %).

pub mod layout;
pub mod magi;
pub mod overlay;
pub mod paddle;
pub mod paddle_post;

use crate::app::frame_processor::FrameRegion;
use crate::backends::camera::types::{CameraFrame, SensorRotation};
use layout::{Quarter, Rect};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

/// Longest side of the small copy of the frame used to tell whether it
/// changed.
const SIGNATURE_MAX_DIMENSION: u32 = 1280;
/// Longest side of the image PP-OCR reads (the measured size).
const PADDLE_MAX_DIMENSION: u32 = 1344;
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

/// State shared by the translation passes: the engine, the OCR, the
/// translation cache and the signature of the last frame read.
#[derive(Default)]
pub struct Engine {
    backend: Mutex<Option<magi::Backend>>,
    /// language detection among the installed languages
    detector: Mutex<Option<magi::Detector>>,
    /// PP-OCRv6, or why it could not be loaded
    paddle: Mutex<Option<Result<paddle::PaddleOcr, String>>>,
    cache: Mutex<HashMap<(String, String), magi::Translation>>,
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
    pub fn set_backend(&self, backend: magi::Backend) {
        *self.detector.lock().unwrap() = Some(magi::Detector::new(&backend.languages));
        *self.backend.lock().unwrap() = Some(backend);
    }

    /// Load the models into `target` ahead of the first text (the first
    /// translation otherwise waits for them).
    pub fn warm(&self, target: &str) {
        let Some(backend) = self.backend.lock().unwrap().clone() else {
            return;
        };
        for lang in &backend.languages {
            if lang.targets.iter().any(|t| t == target)
                && let Err(e) = magi::warm(&backend, &lang.code, target)
            {
                warn!(error = %e, source = %lang.code, "Loading a translation model failed");
            }
        }
    }

    pub fn has_backend(&self) -> bool {
        self.backend.lock().unwrap().is_some()
    }

    /// Read the next frame even if it looks like the last one (after a
    /// target change, a camera switch, or turning translation on).
    pub fn forget_frame(&self) {
        self.last_signature.lock().unwrap().clear();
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
            layout::upright_gray(&full, fw, fh, Quarter::Deg0, SIGNATURE_MAX_DIMENSION);

        let signature = layout::signature(&upright, uw, uh);
        {
            let mut last = self.last_signature.lock().unwrap();
            if layout::signature_distance(&signature, &last) < UNCHANGED_DISTANCE {
                return Outcome::Unchanged;
            }
            *last = signature;
        }

        drop(upright);
        let (mut blocks, find_time) = match self.read_paddle(&full, fw, fh) {
            Ok(mut lines) => {
                // language per line, so that paragraphs do not mix languages
                for line in &mut lines {
                    if layout::enough_for_language(&line.text) {
                        line.lang = self.language(&line.text);
                    }
                }
                (paddle_post::group_lines(&lines), start.elapsed())
            }
            Err(e) => {
                // read this frame again next time
                self.forget_frame();
                return Outcome::Failed(e);
            }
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

    /// PP-OCRv6 (loaded on first use; an error when its models or ONNX
    /// Runtime are missing).
    fn read_paddle(&self, full: &[u8], fw: u32, fh: u32) -> Result<Vec<paddle_post::Line>, String> {
        let mut slot = self.paddle.lock().unwrap();
        let ocr = slot.get_or_insert_with(|| {
            let loaded = paddle::PaddleOcr::load();
            if let Err(e) = &loaded {
                warn!(reason = %e, "PP-OCR unavailable, no translation");
            }
            loaded
        });
        let ocr = ocr.as_mut().map_err(|e| e.clone())?;
        read_lines(ocr, full, fw, fh)
    }

    /// Language of a text among the installed ones ("" when it cannot be
    /// told with confidence), cached. Detected on the lower-cased text:
    /// text in capitals is told apart much worse.
    fn language(&self, text: &str) -> String {
        let key = text.to_lowercase();
        if let Some(lang) = self.languages.lock().unwrap().get(&key) {
            return lang.clone();
        }
        let (lang, confidence) = match self.detector.lock().unwrap().as_ref() {
            Some(d) => d.detect(&key),
            None => (String::new(), 0.0),
        };
        let lang = if confidence >= MIN_DETECT_CONFIDENCE { lang } else { String::new() };
        let mut cache = self.languages.lock().unwrap();
        if cache.len() >= CACHE_LIMIT {
            cache.clear();
        }
        cache.insert(key, lang.clone());
        lang
    }

    /// Translations for the blocks, from the cache or one request for the
    /// rest. A block without translation gets None.
    fn translate(
        &self,
        blocks: &[layout::TextBlock],
        target: &str,
    ) -> (Vec<Option<magi::Translation>>, Option<String>) {
        let mut result: Vec<Option<magi::Translation>> = {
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
            return (result, Some("The translate engine is not connected".into()));
        };
        let mut done: Vec<(String, magi::Translation)> = Vec::new();
        let mut error = None;
        // one detection per text, then one request per source language
        let mut by_source: Vec<(String, Vec<String>)> = Vec::new();
        for (text, known) in missing {
            let source = if !known.is_empty() { known } else { self.language(&text) };
            let has_model = backend
                .languages
                .iter()
                .any(|l| l.code == source && l.targets.iter().any(|t| t == target));
            if source == target || !has_model {
                // already in the target language, or unknown, or no model
                // into the target installed: cached, never shown
                done.push((text.clone(), magi::Translation { text, source }));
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
                match magi::translate(&backend, &sent, source, target) {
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

/// Read an upright greyscale image with PP-OCRv6, at most 1344 pixels
/// long (the size it was measured at).
fn read_lines(
    ocr: &mut paddle::PaddleOcr,
    gray: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<paddle_post::Line>, String> {
    let (mut img, w, h) = layout::upright_gray(gray, width, height, Quarter::Deg0, PADDLE_MAX_DIMENSION);
    paddle::prepare(&mut img);
    if let Ok(path) = std::env::var("CAMERA_TRANSLATE_DUMP") {
        let mut data = format!("P5\n{w} {h}\n255\n").into_bytes();
        data.extend_from_slice(&img);
        let _ = std::fs::write(path, data);
    }
    ocr.lines(&img, w as usize, h as usize)
}

/// The text of an image file, one paragraph per line, top to bottom
/// (`camera ocr FILE`, used by magi's ocrTranslate script).
pub fn read_image_file(path: &std::path::Path) -> Result<Vec<String>, String> {
    // by content: temporary files have no extension
    let img = image::ImageReader::open(path)
        .and_then(|r| r.with_guessed_format())
        .map_err(|e| format!("{}: {e}", path.display()))?
        .decode()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .into_luma8();
    let (w, h) = img.dimensions();
    let mut ocr = paddle::PaddleOcr::load()?;
    let lines = read_lines(&mut ocr, img.as_raw(), w, h)?;
    let mut blocks = paddle_post::group_lines(&lines);
    blocks.sort_by(|a, b| a.rect.y.total_cmp(&b.rect.y).then(a.rect.x.total_cmp(&b.rect.x)));
    Ok(blocks.into_iter().map(|b| b.text).collect())
}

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
pub async fn connect(engine: Arc<Engine>) -> Result<Vec<magi::Language>, String> {
    tokio::task::spawn_blocking(move || {
        let backend = magi::connect(|| info!("Starting the translate engine"))?;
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
