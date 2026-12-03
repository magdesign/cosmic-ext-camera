// SPDX-License-Identifier: GPL-3.0-only
//! Noise model of RAW Bayer planes for the burst merge.
//!
//! Sensor noise variance grows linearly with the signal (HDR+ Section 5):
//! σ² = shot · x + read², photon shot noise plus a constant read noise. The
//! merge needs it in the units of its input (black-to-white normalized
//! planes) to tell noise from misalignment: a difference between frames
//! above the noise is a moved or misaligned structure, which must not be
//! averaged in, or parts of other frames appear as ghosts.
//!
//! Both terms are measured on the reference frame: the noise at several
//! signal levels comes from differences of horizontally adjacent
//! same-colour samples (whose lower quartiles ignore most edges and
//! texture), and a
//! straight line through the variances gives the two terms.

/// Noise variance σ² = `shot` · signal + `read`², signal and σ black-to-white
/// normalized.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseModel {
    pub shot: f32,
    pub read: f32,
}

impl NoiseModel {
    pub fn variance(&self, signal: f32) -> f32 {
        self.shot * signal.max(0.0) + self.read * self.read
    }
}

/// Signal level bins of the measurement, uniform in the square root of the
/// signal (photon noise), which puts most of them into the shadows.
const BINS: usize = 16;
/// Bins with fewer samples are ignored.
const MIN_SAMPLES: usize = 256;
/// Smallest read noise, one 10-bit level.
const MIN_READ: f32 = 1.0 / 1023.0;

/// Measure the noise model of half-resolution Bayer planes packed as RGBA
/// f32 (`width` x `height` x 4), black-to-white normalized.
pub fn measure(planes: &[f32], width: usize, height: usize) -> NoiseModel {
    let fallback = NoiseModel {
        shot: 0.0,
        read: MIN_READ,
    };
    if width < 3 || height < 2 || planes.len() != width * height * 4 {
        return fallback;
    }
    let row = |y: usize| &planes[y * width * 4..(y + 1) * width * 4];
    let mut bins: Vec<Vec<f32>> = vec![Vec::new(); BINS];
    // Every other row pair; the level comes from the row below, whose noise
    // is independent of the pair (judged on the pair itself, quiet pairs
    // would land in lower bins and bias the noise low).
    for y in (0..height - 1).step_by(2) {
        let (r, below) = (row(y), row(y + 1));
        for i in 0..r.len() - 4 {
            let level = 0.5 * (below[i] + below[i + 4]);
            if !(0.0..0.95).contains(&level) {
                continue;
            }
            let bin = ((level.sqrt() * BINS as f32) as usize).min(BINS - 1);
            bins[bin].push((r[i + 4] - r[i]).abs());
        }
    }

    // (signal, variance, weight) per usable bin.
    let points: Vec<(f32, f32, f32)> = bins
        .iter_mut()
        .enumerate()
        .filter(|(_, d)| d.len() >= MIN_SAMPLES)
        .map(|(b, d)| {
            // The lower quartile of |difference| is 0.3186 standard
            // deviations of it, and edges and texture hardly reach it.
            let q = d.len() / 4;
            let quartile = *d.select_nth_unstable_by(q, f32::total_cmp).1;
            let sd = quartile / 0.3186 / std::f32::consts::SQRT_2;
            let centre = (b as f32 + 0.5) / BINS as f32;
            (centre * centre, sd * sd, (d.len() as f32).sqrt())
        })
        .collect();
    if points.is_empty() {
        return fallback;
    }

    // Weighted least squares line through the variances.
    let (sw, sx, sy, sxx, sxy) = points.iter().fold((0.0, 0.0, 0.0, 0.0, 0.0), |a, &(x, y, w)| {
        (a.0 + w, a.1 + w * x, a.2 + w * y, a.3 + w * x * x, a.4 + w * x * y)
    });
    let det = sw * sxx - sx * sx;
    let (mut shot, mut read2) = if det > 1e-12 {
        ((sw * sxy - sx * sy) / det, (sy * sxx - sx * sxy) / det)
    } else {
        (0.0, sy / sw)
    };
    if shot < 0.0 {
        shot = 0.0;
        read2 = sy / sw;
    }
    if read2 < MIN_READ * MIN_READ {
        // Refit the slope alone through the floor.
        read2 = MIN_READ * MIN_READ;
        shot = if sxx > 0.0 {
            ((sxy - read2 * sx) / sxx).max(0.0)
        } else {
            0.0
        };
    }
    NoiseModel {
        shot,
        read: read2.sqrt(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Planes with signal `base(x, y)` plus Gaussian-ish noise of the model.
    fn planes(w: usize, h: usize, model: NoiseModel, base: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        let mut seed = 12345u64;
        let mut gauss = move || {
            // Sum of 12 uniforms minus 6: unit variance.
            (0..12)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 40) as f32 / (1u64 << 24) as f32
                })
                .sum::<f32>()
                - 6.0
        };
        (0..w * h * 4)
            .map(|i| {
                let s = base(i / 4 % w, i / 4 / w);
                s + model.variance(s).sqrt() * gauss()
            })
            .collect()
    }

    #[test]
    fn recovers_shot_and_read_noise() {
        let truth = NoiseModel {
            shot: 0.0008,
            read: 0.004,
        };
        let (w, h) = (256, 256);
        // A ramp over all levels.
        let p = planes(w, h, truth, |x, _| (x as f32 / w as f32).powi(2) * 0.9);
        let m = measure(&p, w, h);
        assert!((m.shot / truth.shot - 1.0).abs() < 0.2, "{m:?}");
        assert!((m.read / truth.read - 1.0).abs() < 0.2, "{m:?}");
    }

    #[test]
    fn texture_barely_raises_the_estimate() {
        let truth = NoiseModel {
            shot: 0.0005,
            read: 0.003,
        };
        let (w, h) = (256, 256);
        // Stripes every 16 samples, a strong edge every few columns.
        let p = planes(w, h, truth, |x, y| {
            0.1 + 0.2 * ((x / 16 + y / 64) % 2) as f32 + 0.1 * (y as f32 / h as f32)
        });
        let m = measure(&p, w, h);
        let ratio = m.variance(0.2) / truth.variance(0.2);
        assert!((0.7..1.5).contains(&ratio), "{m:?} {ratio}");
    }
}
