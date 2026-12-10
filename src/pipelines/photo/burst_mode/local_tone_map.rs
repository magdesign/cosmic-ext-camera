// SPDX-License-Identifier: GPL-3.0-only
//! Local tone mapping of the merged RAW burst (HDR+ paper, Section 6).
//!
//! The merged image is scene-linear at the burst exposure, which is darker
//! than the auto exposure. One global curve cannot show both a bright window
//! and a dark room, so render the luminance at several synthetic exposures
//! and blend them with exposure fusion (Mertens et al.): Laplacian pyramids
//! of the exposures, weighted per level by Gaussian pyramids of how well
//! exposed each pixel is. Global contrast, which fusion flattens, comes back
//! with a black/white point and an S-curve; sharpening and saturation finish.
//!
//! Works on luminance at half resolution; the result is applied to the
//! full-resolution colour image as a per-pixel gain, so hues are kept.
//!
//! Before that, chroma noise is removed: the merge leaves coarse colour
//! blotches in the shadows, which the gain and saturation would amplify.
//! The half-resolution colour planes go through a guided filter (He et al.)
//! steered by the square root of luminance, so colour follows luminance
//! edges; every full-resolution pixel keeps its own luminance and takes its
//! colour ratios from the filtered image.

/// Luminance weights of linear sRGB / Rec. 709 primaries.
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// Linear level where the highlight shoulder starts (see tonemap.wgsl).
const SHOULDER_KNEE: f32 = 0.6;
/// Output gamma of the camera ISP curve.
const GAMMA: f32 = 2.2;

/// Strengths of the local tone mapping.
#[derive(Debug, Clone, Copy)]
pub struct LocalToneMap {
    /// Synthetic exposures in stops relative to the auto exposure.
    pub stops: [f32; 3],
    /// Width of the well-exposedness weight around mid grey (display 0..1).
    pub sigma: f32,
    /// Blend of fused over plain luminance, 0..1.
    pub strength: f32,
    /// S-curve after the black/white point, 0..1.
    pub contrast: f32,
    /// Display luminance fractions mapped to black and white.
    pub black_fraction: f32,
    pub white_fraction: f32,
    /// Unsharp mask amount on display luminance.
    pub sharpen: f32,
    /// Saturation factor around luminance.
    pub saturation: f32,
    /// Blend of denoised over original chroma, 0..1 (0 disables).
    pub chroma_denoise: f32,
    /// Guided filter radius at half resolution.
    pub chroma_radius: usize,
}

impl Default for LocalToneMap {
    fn default() -> Self {
        Self {
            stops: [-1.5, 0.0, 2.0],
            sigma: 0.2,
            strength: 1.0,
            // 0.5 made the shadows too heavy: dark clothes and hair lost
            // their detail
            contrast: 0.35,
            black_fraction: 0.002,
            white_fraction: 0.997,
            sharpen: 0.6,
            saturation: 1.25,
            chroma_denoise: 1.0,
            chroma_radius: 8,
        }
    }
}

/// Single-channel f32 image.
#[derive(Clone)]
struct Plane {
    w: usize,
    h: usize,
    px: Vec<f32>,
}

impl Plane {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            px: vec![0.0; w * h],
        }
    }

    fn at(&self, x: isize, y: isize) -> f32 {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        self.px[y * self.w + x]
    }

    /// Bilinear sample of this plane at pixel (`col`, `row`) of a plane
    /// twice its size.
    fn sample_2x(&self, col: usize, row: usize) -> f32 {
        let gx = (col as f32 + 0.5) / 2.0 - 0.5;
        let gy = (row as f32 + 0.5) / 2.0 - 0.5;
        let (x0, y0) = (gx.floor(), gy.floor());
        let (fx, fy) = (gx - x0, gy - y0);
        let (x0, y0) = (x0 as isize, y0 as isize);
        (self.at(x0, y0) * (1.0 - fx) + self.at(x0 + 1, y0) * fx) * (1.0 - fy)
            + (self.at(x0, y0 + 1) * (1.0 - fx) + self.at(x0 + 1, y0 + 1) * fx) * fy
    }

    fn map(&self, f: impl Fn(f32) -> f32) -> Plane {
        Plane {
            w: self.w,
            h: self.h,
            px: self.px.iter().map(|&v| f(v)).collect(),
        }
    }

    fn zip(&self, other: &Plane, f: impl Fn(f32, f32) -> f32) -> Plane {
        Plane {
            w: self.w,
            h: self.h,
            px: self.px.iter().zip(&other.px).map(|(&a, &b)| f(a, b)).collect(),
        }
    }
}

/// Fill `out` (rows of `width` values) row by row on all CPU cores.
fn par_rows(out: &mut [f32], width: usize, row: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = out.len() / width.max(1);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk_rows = rows.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (chunk_index, chunk) in out.chunks_mut(chunk_rows * width).enumerate() {
            let row = &row;
            scope.spawn(move || {
                for (i, line) in chunk.chunks_mut(width).enumerate() {
                    row(chunk_index * chunk_rows + i, line);
                }
            });
        }
    });
}

/// Highlight shoulder: brighten by `gain`, roll [knee, gain] into [knee, 1].
fn shoulder(y: f32, gain: f32) -> f32 {
    let y = y.max(0.0) * gain;
    if gain <= 1.0 || y <= SHOULDER_KNEE {
        return y;
    }
    let span = 1.0 - SHOULDER_KNEE;
    let t = (y - SHOULDER_KNEE) / span;
    let tw = (gain - SHOULDER_KNEE) / span;
    SHOULDER_KNEE + span * t * (1.0 + t / (tw * tw)) / (1.0 + t)
}

fn encode(x: f32) -> f32 {
    x.clamp(0.0, 1.0).powf(1.0 / GAMMA)
}

/// Binomial [1 4 6 4 1] / 16 blur, then every second pixel.
fn pyr_down(src: &Plane) -> Plane {
    const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let (dw, dh) = (src.w.div_ceil(2), src.h.div_ceil(2));
    let mut tmp = Plane::new(dw, src.h);
    par_rows(&mut tmp.px, dw, |y, line| {
        for (x, v) in line.iter_mut().enumerate() {
            let cx = 2 * x as isize;
            *v = (0..5)
                .map(|k| K[k] * src.at(cx + k as isize - 2, y as isize))
                .sum();
        }
    });
    let mut dst = Plane::new(dw, dh);
    par_rows(&mut dst.px, dw, |y, line| {
        let cy = 2 * y as isize;
        for (x, v) in line.iter_mut().enumerate() {
            *v = (0..5)
                .map(|k| K[k] * tmp.at(x as isize, cy + k as isize - 2))
                .sum();
        }
    });
    dst
}

/// Inverse of `pyr_down` to `w` x `h`: zero insertion and the same kernel.
fn pyr_up(src: &Plane, w: usize, h: usize) -> Plane {
    // Even outputs take taps 1, 6, 1 of the coarse neighbours, odd ones 4, 4.
    fn interp(get: impl Fn(isize) -> f32, i: usize) -> f32 {
        let c = (i / 2) as isize;
        if i % 2 == 0 {
            (get(c - 1) + 6.0 * get(c) + get(c + 1)) / 8.0
        } else {
            (get(c) + get(c + 1)) / 2.0
        }
    }
    let mut tmp = Plane::new(w, src.h);
    par_rows(&mut tmp.px, w, |y, line| {
        for (x, v) in line.iter_mut().enumerate() {
            *v = interp(|i| src.at(i, y as isize), x);
        }
    });
    let mut dst = Plane::new(w, h);
    par_rows(&mut dst.px, w, |y, line| {
        for (x, v) in line.iter_mut().enumerate() {
            *v = interp(|i| tmp.at(x as isize, i), y);
        }
    });
    dst
}

fn gaussian_pyramid(base: Plane, levels: usize) -> Vec<Plane> {
    let mut pyr = vec![base];
    for _ in 0..levels {
        let next = pyr_down(pyr.last().unwrap());
        pyr.push(next);
    }
    pyr
}

fn laplacian_pyramid(base: Plane, levels: usize) -> Vec<Plane> {
    let gauss = gaussian_pyramid(base, levels);
    let mut lap = Vec::with_capacity(levels + 1);
    for i in 0..levels {
        let up = pyr_up(&gauss[i + 1], gauss[i].w, gauss[i].h);
        let mut l = gauss[i].clone();
        l.px.iter_mut().zip(&up.px).for_each(|(a, b)| *a -= b);
        lap.push(l);
    }
    lap.push(gauss[levels].clone());
    lap
}

/// Exposure fusion of the luminance `y` (linear, burst exposure), in display
/// values 0..1.
fn fuse(y: &Plane, exposure_gain: f32, params: &LocalToneMap) -> Plane {
    let levels = (y.w.min(y.h).max(16) as f32).log2() as usize - 3;
    let exposures: Vec<Plane> = params
        .stops
        .iter()
        .map(|stops| {
            let gain = exposure_gain * 2f32.powf(*stops);
            Plane {
                w: y.w,
                h: y.h,
                px: y.px.iter().map(|&v| encode(shoulder(v, gain))).collect(),
            }
        })
        .collect();

    let two_sigma2 = 2.0 * params.sigma * params.sigma;
    let mut weights: Vec<Plane> = exposures
        .iter()
        .map(|e| Plane {
            w: e.w,
            h: e.h,
            px: e
                .px
                .iter()
                .map(|&v| (-(v - 0.5) * (v - 0.5) / two_sigma2).exp() + 1e-6)
                .collect(),
        })
        .collect();
    for i in 0..y.px.len() {
        let sum: f32 = weights.iter().map(|w| w.px[i]).sum();
        weights.iter_mut().for_each(|w| w.px[i] /= sum);
    }

    let mut fused: Option<Vec<Plane>> = None;
    for (exposure, weight) in exposures.into_iter().zip(weights) {
        let lap = laplacian_pyramid(exposure, levels);
        let gauss = gaussian_pyramid(weight, levels);
        let part: Vec<Plane> = lap
            .into_iter()
            .zip(gauss)
            .map(|(mut l, g)| {
                l.px.iter_mut().zip(&g.px).for_each(|(a, b)| *a *= b);
                l
            })
            .collect();
        fused = Some(match fused {
            None => part,
            Some(mut acc) => {
                for (a, p) in acc.iter_mut().zip(&part) {
                    a.px.iter_mut().zip(&p.px).for_each(|(x, y)| *x += y);
                }
                acc
            }
        });
    }
    let mut fused = fused.expect("three exposures");
    let mut img = fused.pop().expect("coarsest level");
    while let Some(level) = fused.pop() {
        let mut up = pyr_up(&img, level.w, level.h);
        up.px.iter_mut().zip(&level.px).for_each(|(a, b)| *a += b);
        img = up;
    }
    img.px.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    img
}

/// Value below which `fraction` of the samples lie (on a sparse sample).
fn percentile(values: &[f32], fraction: f32) -> f32 {
    let step = (values.len() / 200_000).max(1);
    let mut sample: Vec<f32> = values.iter().step_by(step).copied().collect();
    sample.sort_by(f32::total_cmp);
    let index = ((sample.len() - 1) as f32 * fraction.clamp(0.0, 1.0)).round() as usize;
    sample[index]
}

/// Separable Gaussian blur.
fn blur(src: &Plane, sigma: f32) -> Plane {
    let radius = (3.0 * sigma).ceil() as isize;
    let kernel: Vec<f32> = (-radius..=radius)
        .map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let norm: f32 = kernel.iter().sum();
    let mut tmp = Plane::new(src.w, src.h);
    par_rows(&mut tmp.px, src.w, |y, line| {
        for (x, v) in line.iter_mut().enumerate() {
            *v = kernel
                .iter()
                .enumerate()
                .map(|(k, w)| w * src.at(x as isize + k as isize - radius, y as isize))
                .sum::<f32>()
                / norm;
        }
    });
    let mut dst = Plane::new(src.w, src.h);
    par_rows(&mut dst.px, src.w, |y, line| {
        for (x, v) in line.iter_mut().enumerate() {
            *v = kernel
                .iter()
                .enumerate()
                .map(|(k, w)| w * tmp.at(x as isize, y as isize + k as isize - radius))
                .sum::<f32>()
                / norm;
        }
    });
    dst
}

/// Mean over a (2r+1)^2 window, edges replicated.
fn box_mean(src: &Plane, r: usize) -> Plane {
    let r = r as isize;
    let norm = (2 * r + 1) as f32;
    let mut tmp = Plane::new(src.w, src.h);
    par_rows(&mut tmp.px, src.w, |y, line| {
        let y = y as isize;
        let mut sum: f32 = (-r..=r).map(|k| src.at(k, y)).sum();
        for (x, v) in line.iter_mut().enumerate() {
            *v = sum / norm;
            let x = x as isize;
            sum += src.at(x + r + 1, y) - src.at(x - r, y);
        }
    });
    let mut dst = Plane::new(src.w, src.h);
    par_rows(&mut dst.px, src.w, |y, line| {
        let y = y as isize;
        for (x, v) in line.iter_mut().enumerate() {
            let x = x as isize;
            *v = (-r..=r).map(|k| tmp.at(x, y + k)).sum::<f32>() / norm;
        }
    });
    dst
}

/// 2x2 means.
fn downsample(src: &Plane) -> Plane {
    let mut dst = Plane::new((src.w / 2).max(1), (src.h / 2).max(1));
    let w = dst.w;
    par_rows(&mut dst.px, w, |y, line| {
        for (x, v) in line.iter_mut().enumerate() {
            let (x, y) = (2 * x as isize, 2 * y as isize);
            *v = (src.at(x, y) + src.at(x + 1, y) + src.at(x, y + 1) + src.at(x + 1, y + 1)) / 4.0;
        }
    });
    dst
}

/// Fast guided filter of each of `inputs` with `guide` (He et al. 2010,
/// 2015): the linear coefficients are fitted at half the resolution of the
/// planes with radius `r / 2`, then upsampled and applied at full guide
/// resolution.
fn guided_filter(guide: &Plane, inputs: &[&Plane], r: usize, eps: f32) -> Vec<Plane> {
    let r = (r / 2).max(1);
    let small = downsample(guide);
    let mean_i = box_mean(&small, r);
    let var_i = box_mean(&small.map(|v| v * v), r).zip(&mean_i, |ii, m| (ii - m * m).max(0.0));
    inputs
        .iter()
        .map(|p| {
            let p = downsample(p);
            let mean_p = box_mean(&p, r);
            let cov = box_mean(&small.zip(&p, |i, v| i * v), r);
            let mut a = Plane::new(small.w, small.h);
            let mut b = Plane::new(small.w, small.h);
            for k in 0..a.px.len() {
                a.px[k] = (cov.px[k] - mean_i.px[k] * mean_p.px[k]) / (var_i.px[k] + eps);
                b.px[k] = mean_p.px[k] - a.px[k] * mean_i.px[k];
            }
            let (a, b) = (box_mean(&a, r), box_mean(&b, r));
            let mut q = Plane::new(guide.w, guide.h);
            par_rows(&mut q.px, guide.w, |y, line| {
                for (x, v) in line.iter_mut().enumerate() {
                    *v = a.sample_2x(x, y) * guide.px[y * guide.w + x] + b.sample_2x(x, y);
                }
            });
            q
        })
        .collect()
}

/// Noise standard deviation of `p`: MAD of the difference to its 3x3 mean.
fn noise_sd(p: &Plane) -> f32 {
    let local = box_mean(p, 1);
    let residual: Vec<f32> = p.px.iter().zip(&local.px).map(|(a, b)| (a - b).abs()).collect();
    // A 3x3 mean keeps 1/9 of the noise, so the residual sd is sqrt(8/9) of it.
    percentile(&residual, 0.5) * 1.4826 / (8.0f32 / 9.0).sqrt()
}

/// Colour ratios (channel over luminance) of the half-resolution colour
/// planes `rgb`, after guided filtering with sqrt(luminance) as the guide.
fn denoised_ratios(rgb: &[Plane; 3], y: &Plane, radius: usize) -> [Plane; 3] {
    // Shot noise makes sqrt(luminance) noise roughly level-independent, so
    // one eps fits shadows and highlights.
    let guide = y.map(f32::sqrt);
    let sd = noise_sd(&guide);
    let eps = (3.0 * sd).powi(2).max(1e-8);
    let filtered = guided_filter(&guide, &[&rgb[0], &rgb[1], &rgb[2]], radius, eps);
    let luma = filtered[0]
        .zip(&filtered[1], |r, g| LUMA[0] * r + LUMA[1] * g)
        .zip(&filtered[2], |rg, b| (rg + LUMA[2] * b).max(0.0));
    let floor = 1e-6;
    let ratio = |c: &Plane| c.zip(&luma, |c, l| if l > floor { (c / l).clamp(0.0, 8.0) } else { 1.0 });
    [ratio(&filtered[0]), ratio(&filtered[1]), ratio(&filtered[2])]
}

/// Tone map `rgba` (linear RGBA f32 at the burst exposure, `width` x
/// `height`) in place to linear values at display brightness: the output
/// only needs clipping and the ISP gamma. `exposure_gain` is auto over burst
/// exposure.
pub fn apply(rgba: &mut [f32], width: usize, height: usize, exposure_gain: f32, params: &LocalToneMap) {
    if width < 32 || height < 32 || rgba.len() != width * height * 4 {
        return;
    }
    let luma = |p: &[f32]| (LUMA[0] * p[0] + LUMA[1] * p[1] + LUMA[2] * p[2]).max(0.0);

    // Half-resolution colour and luminance (2x2 means).
    let (hw, hh) = (width / 2, height / 2);
    let mut y = Plane::new(hw, hh);
    let mut rgb = [Plane::new(hw, hh), Plane::new(hw, hh), Plane::new(hw, hh)];
    for j in 0..hh {
        for i in 0..hw {
            let mut sum = [0.0f32; 3];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let o = ((2 * j + dy) * width + 2 * i + dx) * 4;
                sum.iter_mut().zip(&rgba[o..o + 3]).for_each(|(s, c)| *s += c);
            }
            for (plane, s) in rgb.iter_mut().zip(sum) {
                plane.px[j * hw + i] = s / 4.0;
            }
            y.px[j * hw + i] = luma(&sum) / 4.0;
        }
    }
    let ratios = (params.chroma_denoise > 0.0).then(|| denoised_ratios(&rgb, &y, params.chroma_radius));

    // Fused display luminance, blended with the plain shoulder curve.
    let fused = fuse(&y, exposure_gain, params);
    let mut display = Plane::new(hw, hh);
    for i in 0..y.px.len() {
        let plain = encode(shoulder(y.px[i], exposure_gain));
        display.px[i] = plain + params.strength * (fused.px[i] - plain);
    }

    // Global contrast: black/white point, then an S-curve around mid grey.
    let lo = percentile(&display.px, params.black_fraction);
    let hi = percentile(&display.px, params.white_fraction).max(lo + 1e-3);
    for v in &mut display.px {
        let d = ((*v - lo) / (hi - lo)).clamp(0.0, 1.0);
        let s = d * d * (3.0 - 2.0 * d);
        *v = d + params.contrast * (s - d);
    }

    // Sharpening (unsharp mask on display luminance).
    if params.sharpen > 0.0 {
        let soft = blur(&display, 1.2);
        for (v, b) in display.px.iter_mut().zip(&soft.px) {
            *v = (*v + params.sharpen * (*v - b)).clamp(0.0, 1.0);
        }
    }

    // Per-pixel gain: target linear luminance over merged luminance.
    let gain = Plane {
        w: hw,
        h: hh,
        px: display
            .px
            .iter()
            .zip(&y.px)
            .map(|(d, &l)| d.powf(GAMMA) / l.max(1e-4))
            .collect(),
    };

    // Apply at full resolution, bilinear in the half-resolution gain map.
    par_rows(rgba, width * 4, |row, line| {
        for col in 0..width {
            let px = &mut line[col * 4..col * 4 + 3];
            if let Some(ratios) = &ratios {
                // Own luminance, denoised colour.
                let l = luma(px);
                for (c, ratio) in px.iter_mut().zip(ratios) {
                    *c += params.chroma_denoise * (l * ratio.sample_2x(col, row) - *c);
                }
            }
            let g = gain.sample_2x(col, row);
            px.iter_mut().for_each(|c| *c *= g);
            let l = luma(px);
            px.iter_mut()
                .for_each(|c| *c = (l + params.saturation * (*c - l)).max(0.0));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pyramid_round_trip_is_lossless() {
        let mut p = Plane::new(37, 23);
        for (i, v) in p.px.iter_mut().enumerate() {
            *v = ((i * 7919) % 101) as f32 / 100.0;
        }
        let lap = laplacian_pyramid(p.clone(), 3);
        let mut levels = lap;
        let mut img = levels.pop().unwrap();
        while let Some(level) = levels.pop() {
            let mut up = pyr_up(&img, level.w, level.h);
            up.px.iter_mut().zip(&level.px).for_each(|(a, b)| *a += b);
            img = up;
        }
        for (a, b) in img.px.iter().zip(&p.px) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn chroma_noise_is_removed_and_colour_edges_kept() {
        // Grey left half, red right half (darker luminance, so the edge is in
        // the guide), with per-pixel chroma noise.
        let (w, h) = (128, 64);
        let mut rgba = vec![0.0f32; w * h * 4];
        let mut seed = 12345u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            ((seed >> 16) % 1000) as f32 / 1000.0 - 0.5
        };
        for y in 0..h {
            for x in 0..w {
                let base = if x < w / 2 { [0.02, 0.02, 0.02] } else { [0.03, 0.004, 0.004] };
                let o = (y * w + x) * 4;
                for c in 0..3 {
                    rgba[o + c] = base[c] * (1.0 + 0.6 * noise());
                }
                rgba[o + 3] = 1.0;
            }
        }
        let chroma_sd = |rgba: &[f32], x0: usize, x1: usize| {
            let v: Vec<f32> = (16..48)
                .flat_map(|y| (x0..x1).map(move |x| (y * w + x) * 4))
                .map(|o| rgba[o] / (rgba[o..o + 3].iter().sum::<f32>() + 1e-9))
                .collect();
            let m = v.iter().sum::<f32>() / v.len() as f32;
            (v.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / v.len() as f32).sqrt()
        };
        let before = chroma_sd(&rgba, 8, 48);
        let params = LocalToneMap {
            saturation: 1.0,
            ..LocalToneMap::default()
        };
        apply(&mut rgba, w, h, 1.0, &params);
        let after = chroma_sd(&rgba, 8, 48);
        assert!(after < before * 0.4, "chroma sd {before} -> {after}");
        // Red stays red right next to the edge, grey stays grey.
        let px = |x: usize| &rgba[(32 * w + x) * 4..(32 * w + x) * 4 + 3];
        let red = px(w / 2 + 2);
        assert!(red[0] > 3.0 * red[1], "red edge bled: {red:?}");
        let grey = px(w / 2 - 3);
        assert!(grey[0] < 1.5 * grey[1], "grey edge bled: {grey:?}");
        assert!(rgba.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dark_regions_are_lifted_and_bright_ones_kept() {
        // Left half a dark room (a ramp, so the black point does not take
        // all of it), right half a bright window, at burst exposure.
        let (w, h) = (128, 64);
        let mut rgba = vec![0.0f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let v = if x < w / 2 {
                    0.001 + 0.008 * x as f32 / (w / 2) as f32
                } else {
                    0.3
                };
                let o = (y * w + x) * 4;
                rgba[o..o + 3].fill(v);
                rgba[o + 3] = 1.0;
            }
        }
        // Ramp value at x = w / 4: 0.005.
        let plain_dark = shoulder(0.005, 2.83);
        // Fusion alone: the black point and S-curve darken the lowest tones
        // on purpose, which in this half-dark scene outweighs the lift.
        let params = LocalToneMap {
            contrast: 0.0,
            black_fraction: 0.0,
            ..LocalToneMap::default()
        };
        apply(&mut rgba, w, h, 2.83, &params);
        let dark = rgba[(h / 2 * w + w / 4) * 4];
        let bright = rgba[(h / 2 * w + 7 * w / 8) * 4];
        assert!(dark > plain_dark, "dark {dark} not above plain {plain_dark}");
        assert!(bright > dark && bright <= 1.0);
        assert!(rgba.iter().all(|v| v.is_finite()));
    }
}
