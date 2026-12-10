// SPDX-License-Identifier: GPL-3.0-only

//! PaddleOCR PP-OCRv6 "small" on ONNX Runtime.
//!
//! ONNX Runtime is loaded at run time from the system (Fedora package
//! `onnxruntime`), so the camera works without it; the models are looked
//! up in `$CAMERA_OCR_MODELS`, then in `cosmic-ext-camera/ocr` under the
//! XDG data directories. When either is missing the translation reads with
//! tesseract instead.

use super::layout::{self, TextBlock};
use super::paddle_post::{self as post, DbParams, Line};
use ort::session::Session;
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tracing::info;

const DET_MODEL: &str = "PP-OCRv6_det_small.onnx";
const REC_MODEL: &str = "PP-OCRv6_rec_small.onnx";
/// Shorter side of the detection input (RapidOCR default).
const DET_LIMIT_SIDE: usize = 736;
/// Lines whose characters are on average less likely than this are
/// dropped (RapidOCR text_score).
const MIN_TEXT_SCORE: f32 = 0.5;
/// Threads for each model run. The big cores; the preview keeps the rest.
const THREADS: usize = 4;

pub struct PaddleOcr {
    det: Session,
    rec: Session,
    /// recognition classes 1..: characters, then a space
    chars: Vec<String>,
}

/// The ONNX Runtime library, loaded once per process.
fn environment() -> Result<&'static ort::environment::Environment, String> {
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let lib = std::env::var("ORT_DYLIB_PATH").unwrap_or_else(|_| "libonnxruntime.so.1".into());
        ort::init_from(&lib)
            .map_err(|e| format!("ONNX Runtime ({lib}) not available: {e}"))?
            .with_name("camera-ocr")
            .build()
            .map_err(|e| format!("ONNX Runtime: {e}"))
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn model_dir() -> Option<PathBuf> {
    let has_models = |d: &Path| d.join(DET_MODEL).is_file() && d.join(REC_MODEL).is_file();
    if let Ok(dir) = std::env::var("CAMERA_OCR_MODELS") {
        let dir = PathBuf::from(dir);
        if has_models(&dir) {
            return Some(dir);
        }
    }
    let home = std::env::var("XDG_DATA_HOME")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("HOME").ok().map(|h| format!("{h}/.local/share")));
    let system = std::env::var("XDG_DATA_DIRS")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "/usr/local/share:/usr/share".into());
    home.into_iter()
        .chain(system.split(':').map(str::to_string))
        .map(|d| PathBuf::from(d).join("cosmic-ext-camera/ocr"))
        .find(|d| has_models(d))
}

impl PaddleOcr {
    /// Load both models. Err explains what is missing.
    pub fn load() -> Result<Self, String> {
        let dir = model_dir().ok_or_else(|| {
            format!("PP-OCR models ({DET_MODEL}, {REC_MODEL}) not found in cosmic-ext-camera/ocr")
        })?;
        let env = environment()?;
        let session = |name: &str| -> Result<Session, String> {
            let err = |e: &dyn std::fmt::Display| format!("{name}: {e}");
            let builder = Session::builder(env).map_err(|e| err(&e))?;
            let builder = builder.with_intra_threads(THREADS).map_err(|e| err(&e))?;
            let mut builder = builder.with_inter_threads(1).map_err(|e| err(&e))?;
            builder.commit_from_file(dir.join(name)).map_err(|e| err(&e))
        };
        let det = session(DET_MODEL)?;
        let rec = session(REC_MODEL)?;
        let chars: Vec<String> = rec
            .metadata()
            .ok()
            .and_then(|m| m.custom("character"))
            .ok_or_else(|| format!("{REC_MODEL} has no character list"))?
            .lines()
            .map(str::to_string)
            .collect();
        info!(dir = %dir.display(), characters = chars.len(), "PP-OCRv6 loaded");
        Ok(Self { det, rec, chars })
    }

    /// Read the text of a prepared greyscale image (see
    /// [`post::prepare`]); paragraphs with boxes in normalised
    /// coordinates of that image.
    pub fn read(&mut self, gray: &[u8], w: usize, h: usize) -> Result<Vec<TextBlock>, String> {
        let lines = self.lines(gray, w, h)?;
        Ok(post::group_lines(&lines))
    }

    /// The recognised lines, in reading order, language not yet known.
    pub fn lines(&mut self, gray: &[u8], w: usize, h: usize) -> Result<Vec<Line>, String> {
        // detection
        let (dw, dh) = post::det_input_size(w, h, DET_LIMIT_SIDE);
        let resized = post::resize_gray(gray, w, h, dw, dh);
        let mut input = Vec::new();
        post::to_tensor(&resized, &mut input);
        let tensor = Tensor::from_array((vec![1i64, 3, dh as i64, dw as i64], input))
            .map_err(|e| e.to_string())?;
        let outputs = self
            .det
            .run(ort::inputs![tensor])
            .map_err(|e| format!("detection: {e}"))?;
        let (shape, prob) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (ph, pw) = (shape[2] as usize, shape[3] as usize);
        let boxes = post::db_boxes(prob, pw, ph, w, h, &DbParams::default());
        drop(outputs);

        // recognition, in batches of lines of similar width (as RapidOCR)
        let crops: Vec<(Vec<u8>, usize, usize)> =
            boxes.iter().map(|b| post::crop_line(gray, w, h, b)).collect();
        let mut order: Vec<usize> = (0..crops.len()).filter(|&i| crops[i].1 > 0).collect();
        order.sort_by(|&a, &b| {
            let r = |i: usize| crops[i].1 as f32 / crops[i].2.max(1) as f32;
            r(a).total_cmp(&r(b))
        });
        let mut lines = Vec::new();
        for batch in order.chunks(post::REC_BATCH) {
            let items: Vec<(&[u8], usize, usize)> = batch
                .iter()
                .map(|&i| (crops[i].0.as_slice(), crops[i].1, crops[i].2))
                .collect();
            let (data, width) = post::rec_batch(&items);
            let tensor = Tensor::from_array((
                vec![items.len() as i64, 3, post::REC_HEIGHT as i64, width as i64],
                data,
            ))
            .map_err(|e| e.to_string())?;
            let outputs = self
                .rec
                .run(ort::inputs![tensor])
                .map_err(|e| format!("recognition: {e}"))?;
            let (shape, probs) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            let (steps, classes) = (shape[1] as usize, shape[2] as usize);
            for (k, &i) in batch.iter().enumerate() {
                let one = &probs[k * steps * classes..(k + 1) * steps * classes];
                let (text, score) = post::ctc_decode(one, steps, classes, &self.chars);
                if score >= MIN_TEXT_SCORE && !text.trim().is_empty() {
                    lines.push(Line {
                        lang: String::new(),
                        text,
                        rect: post::line_rect(&boxes[i], w, h),
                    });
                }
            }
        }
        Ok(lines)
    }
}

/// Brighten and, for light text on a dark background, invert: what made
/// the models read the dark box at all in the measurement.
pub fn prepare(gray: &mut [u8]) {
    if gray.is_empty() {
        return;
    }
    let mean = gray.iter().map(|&v| v as u64).sum::<u64>() / gray.len() as u64;
    layout::stretch_contrast(gray);
    if mean < 110 {
        for v in gray.iter_mut() {
            *v = 255 - *v;
        }
    }
}
