// SPDX-License-Identifier: GPL-3.0-only
//! Face metering: exposure and white balance for the face in the picture.
//!
//! A selfie in front of a window or under a lamp is exposed and balanced
//! for the bright background, and the face comes out dark and off-colour.
//! The capture thread hands preview frames to a detector thread here, a few
//! times per second, and puts the rectangle of the largest face on its
//! requests as `draft::MeteringRegion` (ID 10016) of the magdesign libcamera
//! fork. The software ISP then exposes mostly for that region and takes the
//! light on it for the white balance. Without a face nothing is sent and the
//! whole picture is metered, as before; a libcamera without the control
//! ignores it.
//!
//! The detector is rustface (the SeetaFace cascade, no neural network
//! runtime). It only knows upright faces, and frames arrive as the sensor
//! is mounted, so the detector tries the four quarter turns, one per frame
//! until it has found a face, and then stays with that turn.

use super::types::{CameraFrame, PixelFormat};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

const MODEL: &[u8] = include_bytes!("../../../resources/face/seeta_fd_frontal_v1.0.bin");

/// Time between two frames handed to the detector.
const DETECT_INTERVAL: Duration = Duration::from_millis(400);
/// Longer side of the image the detector works on, in pixels.
const DETECT_SIZE: usize = 320;
/// Frames in a row without a face before the region is given up.
const MISSES_TO_CLEAR: u32 = 3;
/// Share of the new position in the reported region; the rest is the last
/// one, so that the exposure does not follow every jitter of the detector.
const SMOOTHING: f32 = 0.5;

/// The quarter turn that showed the last face upright. The camera stream is
/// restarted often (mode changes, after every HDR photo) and the phone is
/// rarely turned in between, so a new detector starts with it and has the
/// face in its first frame instead of its fourth.
static LAST_TURN: AtomicU8 = AtomicU8::new(0);

/// The last face of the stream before: (region, when). A restarted stream
/// meters for it from its first request, instead of balancing for the
/// background until the detector has found the face again.
static LAST_REGION: Mutex<Option<(Region, Instant)>> = Mutex::new(None);
/// How long that region is taken for the place of the face.
const LAST_REGION_MAX_AGE: Duration = Duration::from_secs(5);

/// x, y, width, height as fractions of the frame as the sensor delivers it.
pub type Region = [f32; 4];

/// A greyscale image in sensor orientation.
struct Job {
    gray: Vec<u8>,
    width: usize,
    height: usize,
}

#[derive(Default)]
struct Shared {
    region: Option<Region>,
    /// Counts every change of `region`.
    version: u64,
}

pub struct FaceMetering {
    job_tx: SyncSender<Job>,
    shared: Arc<Mutex<Shared>>,
    last_offer: Option<Instant>,
    sent_version: u64,
}

impl std::fmt::Debug for FaceMetering {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaceMetering").finish_non_exhaustive()
    }
}

impl FaceMetering {
    /// Start the detector thread. None when the model cannot be read.
    pub fn new() -> Option<Self> {
        let model = match rustface::read_model(MODEL) {
            Ok(model) => model,
            Err(error) => {
                warn!(%error, "Face detection model unreadable, no face metering");
                return None;
            }
        };
        let recent = LAST_REGION
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .filter(|(_, at)| at.elapsed() < LAST_REGION_MAX_AGE)
            .map(|(region, _)| region);
        let shared = Arc::new(Mutex::new(Shared {
            region: recent,
            version: u64::from(recent.is_some()),
        }));
        // One frame waits at most: a busy detector drops the next offers.
        let (job_tx, job_rx) = sync_channel::<Job>(1);
        let worker_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("face-metering".into())
            .spawn(move || {
                let mut detector = rustface::create_detector_with_model(model);
                detector.set_min_face_size(40);
                detector.set_score_thresh(2.0);
                detector.set_pyramid_scale_factor(0.8);
                detector.set_slide_window_step(4, 4);
                let mut turn = LAST_TURN.load(Ordering::Relaxed) % 4;
                // With a region from the stream before, stay with its turn
                // for the first misses instead of dropping it at once.
                let mut found_turn = recent.is_some();
                let mut misses = 0u32;
                while let Ok(job) = job_rx.recv() {
                    let (gray, w, h) = rotate(&job.gray, job.width, job.height, turn);
                    let faces = detector.detect(&rustface::ImageData::new(&gray, w as u32, h as u32));
                    let largest = faces
                        .iter()
                        .max_by_key(|face| face.bbox().width() * face.bbox().height());
                    let mut state = worker_shared.lock().unwrap_or_else(|e| e.into_inner());
                    match largest {
                        Some(face) => {
                            let b = face.bbox();
                            let region = unrotate(
                                [b.x() as f32, b.y() as f32, b.width() as f32, b.height() as f32],
                                job.width as f32,
                                job.height as f32,
                                turn,
                            );
                            let region = match state.region {
                                Some(last) => std::array::from_fn(|i| {
                                    last[i] + (region[i] - last[i]) * SMOOTHING
                                }),
                                None => region,
                            };
                            if !found_turn {
                                info!(turn, score = face.score(), "Face found, metering for it");
                            }
                            found_turn = true;
                            LAST_TURN.store(turn, Ordering::Relaxed);
                            misses = 0;
                            state.region = Some(region);
                            state.version += 1;
                            *LAST_REGION.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some((region, Instant::now()));
                        }
                        None => {
                            misses += 1;
                            if !found_turn || misses >= MISSES_TO_CLEAR {
                                if state.region.take().is_some() {
                                    state.version += 1;
                                    debug!("Face lost, metering the whole picture");
                                }
                                found_turn = false;
                                turn = (turn + 1) % 4;
                            }
                        }
                    }
                }
            })
            .ok()?;
        Some(Self {
            job_tx,
            shared,
            last_offer: None,
            sent_version: 0,
        })
    }

    /// Hand a preview frame to the detector when it is due and idle.
    pub fn offer(&mut self, frame: &CameraFrame) {
        let now = Instant::now();
        if self
            .last_offer
            .is_some_and(|last| now.duration_since(last) < DETECT_INTERVAL)
        {
            return;
        }
        let Some(job) = grey_thumbnail(frame) else {
            return;
        };
        match self.job_tx.try_send(job) {
            Ok(()) => self.last_offer = Some(now),
            Err(TrySendError::Full(_)) => {}
            Err(TrySendError::Disconnected(_)) => {}
        }
    }

    /// The region to put on the next request when it changed since the last
    /// call: the face, or an empty region for "no face any more".
    pub fn take_update(&mut self) -> Option<Region> {
        let state = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        if state.version == self.sent_version {
            return None;
        }
        self.sent_version = state.version;
        Some(state.region.unwrap_or([0.0; 4]))
    }
}

/// Offset of a luminance-like byte in a pixel and bytes per pixel, for the
/// formats whose first plane can be read that way.
fn luma_layout(format: PixelFormat) -> Option<(usize, usize)> {
    Some(match format {
        PixelFormat::RGBA => (1, 4),
        PixelFormat::RGB24 => (1, 3),
        PixelFormat::NV12 | PixelFormat::NV21 | PixelFormat::I420 | PixelFormat::Gray8 => (0, 1),
        PixelFormat::YUYV | PixelFormat::YVYU => (0, 2),
        PixelFormat::UYVY | PixelFormat::VYUY => (1, 2),
        _ => return None,
    })
}

/// The frame as a small greyscale image, every n-th pixel.
fn grey_thumbnail(frame: &CameraFrame) -> Option<Job> {
    let (offset, bytes) = luma_layout(frame.format)?;
    let (width, height, stride) = (
        frame.width as usize,
        frame.height as usize,
        frame.stride as usize,
    );
    let data: &[u8] = frame.data.as_ref();
    if width < 64 || height < 64 || stride < width * bytes || data.len() < stride * height {
        return None;
    }
    let step = width.max(height).div_ceil(DETECT_SIZE).max(1);
    let (out_w, out_h) = (width / step, height / step);
    let mut gray = Vec::with_capacity(out_w * out_h);
    for y in 0..out_h {
        let row = &data[y * step * stride..];
        gray.extend((0..out_w).map(|x| row[x * step * bytes + offset]));
    }
    stretch_contrast(&mut gray);
    Some(Job {
        gray,
        width: out_w,
        height: out_h,
    })
}

/// Spread the grey values between the darkest and the brightest percent
/// over the full range: in a dark room the preview is nearly black until
/// the exposure has followed, and the detector finds nothing in it.
fn stretch_contrast(gray: &mut [u8]) {
    let mut histogram = [0usize; 256];
    for &value in gray.iter() {
        histogram[value as usize] += 1;
    }
    let skip = gray.len() / 100;
    let mut count = 0;
    let low = (0..256usize)
        .find(|&i| {
            count += histogram[i];
            count > skip
        })
        .unwrap_or(0);
    count = 0;
    let high = (0..256usize)
        .rev()
        .find(|&i| {
            count += histogram[i];
            count > skip
        })
        .unwrap_or(255);
    if high <= low + 8 || (low == 0 && high == 255) {
        return;
    }
    let scale = 255.0 / (high - low) as f32;
    let table: [u8; 256] =
        std::array::from_fn(|i| ((i.saturating_sub(low)) as f32 * scale).min(255.0) as u8);
    for value in gray.iter_mut() {
        *value = table[*value as usize];
    }
}

/// Turn a greyscale image clockwise by `turn` quarter turns.
fn rotate(gray: &[u8], w: usize, h: usize, turn: u8) -> (Vec<u8>, usize, usize) {
    match turn % 4 {
        0 => (gray.to_vec(), w, h),
        // (x, y) -> (h - 1 - y, x)
        1 => {
            let mut out = vec![0; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[x * h + (h - 1 - y)] = gray[y * w + x];
                }
            }
            (out, h, w)
        }
        2 => (gray.iter().rev().copied().collect(), w, h),
        // (x, y) -> (y, w - 1 - x)
        _ => {
            let mut out = vec![0; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[(w - 1 - x) * h + y] = gray[y * w + x];
                }
            }
            (out, h, w)
        }
    }
}

/// A rectangle [x, y, width, height] found in the image turned by `turn`
/// quarter turns, as fractions of the unturned image of `w` x `h` pixels.
fn unrotate(rect: [f32; 4], w: f32, h: f32, turn: u8) -> Region {
    let [x, y, bw, bh] = rect;
    let [x, y, bw, bh] = match turn % 4 {
        0 => [x, y, bw, bh],
        1 => [y, h - (x + bw), bh, bw],
        2 => [w - (x + bw), h - (y + bh), bw, bh],
        _ => [w - (y + bh), x, bh, bw],
    };
    let x0 = (x / w).clamp(0.0, 1.0);
    let y0 = (y / h).clamp(0.0, 1.0);
    let x1 = ((x + bw) / w).clamp(0.0, 1.0);
    let y1 = ((y + bh) / h).clamp(0.0, 1.0);
    [x0, y0, x1 - x0, y1 - y0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_and_its_inverse_agree() {
        // 4x3 image with one marked pixel at (3, 1)
        let (w, h) = (4usize, 3usize);
        let mut gray = vec![0u8; w * h];
        gray[w + 3] = 255;
        for turn in 0..4u8 {
            let (out, ow, oh) = rotate(&gray, w, h, turn);
            let at = out.iter().position(|&v| v == 255).unwrap();
            let (x, y) = ((at % ow) as f32, (at / ow) as f32);
            assert_eq!((ow, oh), if turn % 2 == 0 { (w, h) } else { (h, w) });
            let region = unrotate([x, y, 1.0, 1.0], w as f32, h as f32, turn);
            let expect = [3.0 / 4.0, 1.0 / 3.0, 1.0 / 4.0, 1.0 / 3.0];
            for i in 0..4 {
                assert!((region[i] - expect[i]).abs() < 1e-6, "turn {turn}: {region:?}");
            }
        }
    }

    #[test]
    fn dark_images_are_stretched() {
        let mut gray: Vec<u8> = (0..1000).map(|i| 10 + (i % 20) as u8).collect();
        stretch_contrast(&mut gray);
        assert_eq!(*gray.iter().min().unwrap(), 0);
        assert_eq!(*gray.iter().max().unwrap(), 255);
        // nothing to gain: left alone
        let mut flat = vec![100u8; 1000];
        stretch_contrast(&mut flat);
        assert!(flat.iter().all(|&v| v == 100));
    }

    #[test]
    fn regions_stay_inside_the_frame() {
        let region = unrotate([-10.0, 90.0, 50.0, 50.0], 100.0, 100.0, 0);
        assert_eq!(region, [0.0, 0.9, 0.4, 0.1]);
    }
}
