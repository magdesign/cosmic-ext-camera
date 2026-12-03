// SPDX-License-Identifier: GPL-3.0-only
//! Defect pixel correction of RAW Bayer bursts.
//!
//! Hot pixels sit at the same place in every frame of a burst. Aligned to
//! a steady scene they do not average out: the merge keeps them as detail,
//! and demosaicing, sharpening and local tone mapping spread them into
//! coloured clusters in the shadows. The IMX363 of the Poco F1 has some 900
//! of them at gain 4 and 50 ms, nearly all single pixels.
//!
//! They are found on the mean of all frames, before alignment: hot pixels
//! are fixed to the sensor and keep their level there, while the noise
//! drops and hand shake blurs the scene. A sample of the mean far above all
//! eight neighbours of its own colour (or far below them) is a defect, with
//! "far" scaled to the measured noise, which grows with the gain. Lens blur
//! spreads real detail over more than the two-pixel spacing of same-colour
//! samples. In every frame, defects take the mean of those neighbours.

/// A sample of the mean counts as defect when it exceeds its brightest
/// same-colour neighbour by this factor plus the margin (or falls below the
/// darkest one by the reverse).
const FACTOR: f32 = 1.5;
/// Margin in noise standard deviations of the mean.
const NOISE_MARGIN: f32 = 6.0;
/// Smallest margin, black-to-white normalized (4 of 959 levels at 10 bits).
const MIN_MARGIN: f32 = 0.004;

const NEIGHBOURS: [(isize, isize); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
];

/// Correct defect samples of the frames of a burst, each half-resolution
/// Bayer planes packed as RGBA f32 (`width` x `height` x 4, each channel one
/// colour), black-to-white normalized and not yet aligned. Returns the
/// number of defect samples per frame.
pub(crate) fn correct_burst(frames: &mut [&mut [f32]], width: usize, height: usize) -> usize {
    let len = width * height * 4;
    if width < 3 || height < 3 || frames.is_empty() || frames.iter().any(|f| f.len() != len) {
        return 0;
    }
    let mut mean = vec![0.0f32; len];
    for frame in frames.iter() {
        mean.iter_mut().zip(frame.iter()).for_each(|(m, v)| *m += v);
    }
    let n = frames.len() as f32;
    mean.iter_mut().for_each(|m| *m /= n);

    let margin = (NOISE_MARGIN * noise_sd(&mean, width, height)).max(MIN_MARGIN);
    let defects = find(&mean, width, height, margin);
    for frame in frames.iter_mut() {
        for &index in &defects {
            if let Some(v) = neighbour_mean(frame, width, height, index) {
                frame[index] = v;
            }
        }
    }
    defects.len()
}

/// Same-colour neighbours of sample `index` that lie inside the planes (not
/// replicated: a border sample would be its own neighbour).
fn neighbours(
    planes: &[f32],
    width: usize,
    height: usize,
    index: usize,
) -> impl Iterator<Item = f32> + '_ {
    let (pixel, c) = (index / 4, index % 4);
    let (x, y) = ((pixel % width) as isize, (pixel / width) as isize);
    NEIGHBOURS.iter().filter_map(move |&(dx, dy)| {
        let (nx, ny) = (x + dx, y + dy);
        (nx >= 0 && ny >= 0 && (nx as usize) < width && (ny as usize) < height)
            .then(|| planes[(ny as usize * width + nx as usize) * 4 + c])
    })
}

fn neighbour_mean(planes: &[f32], width: usize, height: usize, index: usize) -> Option<f32> {
    let (sum, count) = neighbours(planes, width, height, index)
        .fold((0.0, 0), |(s, n), v| (s + v, n + 1));
    (count > 0).then(|| sum / count as f32)
}

/// Noise standard deviation of the darkest fifth of the planes, from the
/// median absolute difference of horizontally adjacent same-colour samples
/// (on every fourth row). Which samples are dark is judged on the row below,
/// whose noise is independent: judged on the pair itself, quiet pairs would
/// be favoured and the noise underestimated.
fn noise_sd(planes: &[f32], width: usize, height: usize) -> f32 {
    let row = |y: usize| &planes[y * width * 4..(y + 1) * width * 4];
    let rows = || (0..height.saturating_sub(1)).step_by(4);
    let mut levels: Vec<f32> = rows().flat_map(|y| row(y + 1).iter().copied()).collect();
    if levels.is_empty() {
        return 0.0;
    }
    let fifth = levels.len() / 5;
    let dark = *levels.select_nth_unstable_by(fifth, f32::total_cmp).1;
    let mut diffs: Vec<f32> = rows()
        .flat_map(|y| {
            let (r, below) = (row(y), row(y + 1));
            (0..r.len() - 4)
                .filter(move |&i| below[i] <= dark && below[i + 4] <= dark)
                .map(move |i| (r[i + 4] - r[i]).abs())
        })
        .collect();
    if diffs.is_empty() {
        return 0.0;
    }
    let mid = diffs.len() / 2;
    let mad = *diffs.select_nth_unstable_by(mid, f32::total_cmp).1;
    1.4826 * mad / std::f32::consts::SQRT_2
}

/// Indices of the defect samples of `planes`, found on all cores.
fn find(planes: &[f32], width: usize, height: usize, margin: f32) -> Vec<usize> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk_rows = height.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..height)
            .step_by(chunk_rows)
            .map(|first| {
                scope.spawn(move || {
                    let rows = first * width * 4..(first + chunk_rows).min(height) * width * 4;
                    rows.filter(|&index| is_defect(planes, width, height, index, margin))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    })
}

fn is_defect(planes: &[f32], width: usize, height: usize, index: usize, margin: f32) -> bool {
    let v = planes[index];
    // A defect must pass the test against every neighbour, so most samples
    // are ruled out by the first one or two.
    let (mut hot, mut cold) = (true, true);
    for n in neighbours(planes, width, height, index) {
        hot &= v > FACTOR * n.max(0.0) + margin;
        cold &= n > 0.0 && v < n / FACTOR - margin;
        if !hot && !cold {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn burst(frames: usize, w: usize, h: usize, base: impl Fn(usize, usize) -> f32) -> Vec<Vec<f32>> {
        let mut seed = 7u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            ((seed >> 16) % 1000) as f32 / 1000.0 - 0.5
        };
        (0..frames)
            .map(|_| {
                (0..h * w * 4)
                    .map(|i| base(i / 4 % w, i / 4 / w) + 0.01 * noise())
                    .collect()
            })
            .collect()
    }

    fn run(frames: &mut [Vec<f32>], w: usize, h: usize) -> usize {
        let mut refs: Vec<&mut [f32]> = frames.iter_mut().map(|f| f.as_mut_slice()).collect();
        correct_burst(&mut refs, w, h)
    }

    #[test]
    fn hot_and_cold_samples_are_replaced_in_every_frame() {
        let (w, h) = (24, 16);
        let i = |x: usize, y: usize, c: usize| (y * w + x) * 4 + c;
        let mut frames = burst(4, w, h, |x, _| if x < 12 { 0.02 } else { 0.5 });
        for f in frames.iter_mut() {
            f[i(5, 5, 0)] = 0.4; // hot red
            f[i(0, 0, 3)] = 0.3; // hot green in the corner
            f[i(18, 8, 2)] = 0.1; // cold blue
        }
        assert_eq!(run(&mut frames, w, h), 3);
        for f in &frames {
            assert!((f[i(5, 5, 0)] - 0.02).abs() < 0.01);
            assert!((f[i(0, 0, 3)] - 0.02).abs() < 0.01);
            assert!((f[i(18, 8, 2)] - 0.5).abs() < 0.01);
        }
    }

    #[test]
    fn noise_spikes_edges_and_soft_peaks_are_kept() {
        let (w, h) = (32, 32);
        let mut frames = burst(4, w, h, |x, _| if x < 16 { 0.01 } else { 0.6 });
        // A noise spike (several times the noise) in one frame only: the
        // merge handles it.
        frames[1][(4 * w + 4) * 4] = 0.06;
        // A highlight two samples wide (lens blur), next to the edge.
        for f in frames.iter_mut() {
            for (x, y) in [(8, 8), (9, 8), (8, 9), (9, 9)] {
                f[(y * w + x) * 4 + 1] = 0.8;
            }
        }
        let expected = frames.clone();
        assert_eq!(run(&mut frames, w, h), 0);
        assert_eq!(frames, expected);
    }

    #[test]
    fn margin_follows_noise() {
        let (w, h) = (64, 64);
        let quiet = burst(1, w, h, |_, _| 0.05).remove(0);
        let loud: Vec<f32> = quiet.iter().map(|v| 0.05 + 4.0 * (v - 0.05)).collect();
        let (q, l) = (noise_sd(&quiet, w, h), noise_sd(&loud, w, h));
        assert!(q > 0.0 && (l / q - 4.0).abs() < 0.5, "{q} {l}");
    }
}
