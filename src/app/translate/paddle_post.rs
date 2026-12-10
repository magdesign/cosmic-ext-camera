// SPDX-License-Identifier: GPL-3.0-only

//! Image and tensor handling around the PaddleOCR (PP-OCR) models, kept
//! free of the inference runtime so it can be tested on its own:
//!
//! - text detection ("DB"): input resize and normalisation, and turning
//!   the probability map into rotated text-line boxes
//! - text recognition: cutting each line out straight, resizing it to the
//!   model's height, and decoding the CTC output into text
//! - grouping lines into paragraphs for translation
//!
//! It follows RapidOCR's implementation (Apache-2.0), which the PP-OCRv6
//! models were measured with, step by step; OpenCV calls are replaced by
//! plain Rust equivalents.

use super::layout::{Rect, TextBlock};

/// A point in image pixels.
pub type Pt = (f32, f32);

// ---------------------------------------------------------------------
// shared image helpers

/// Bilinear resize of a greyscale image (as OpenCV INTER_LINEAR: pixel
/// centres aligned).
pub fn resize_gray(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    let mut out = vec![0u8; ow * oh];
    if w == 0 || h == 0 || ow == 0 || oh == 0 || src.len() < w * h {
        return out;
    }
    let (sx, sy) = (w as f32 / ow as f32, h as f32 / oh as f32);
    for oy in 0..oh {
        let fy = ((oy as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = fy as usize;
        let y1 = (y0 + 1).min(h - 1);
        let ty = fy - y0 as f32;
        for ox in 0..ow {
            let fx = ((ox as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = fx as usize;
            let x1 = (x0 + 1).min(w - 1);
            let tx = fx - x0 as f32;
            let p = |x: usize, y: usize| src[y * w + x] as f32;
            let top = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * tx;
            let bottom = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * tx;
            out[oy * ow + ox] = (top + (bottom - top) * ty).round() as u8;
        }
    }
    out
}

/// Grey image as a 1x3xHxW tensor normalised to -1..1, the input both
/// PP-OCR models expect.
pub fn to_tensor(gray: &[u8], into: &mut Vec<f32>) {
    let n = gray.len();
    into.reserve(3 * n);
    let plane: Vec<f32> = gray.iter().map(|&v| v as f32 / 127.5 - 1.0).collect();
    for _ in 0..3 {
        into.extend_from_slice(&plane);
    }
}

// ---------------------------------------------------------------------
// detection

/// Input size for the detection model: the shorter side at least
/// `limit_side` (RapidOCR "min" mode), both sides multiples of 32.
pub fn det_input_size(w: usize, h: usize, limit_side: usize) -> (usize, usize) {
    let ratio = if w.min(h) < limit_side {
        limit_side as f32 / w.min(h).max(1) as f32
    } else {
        1.0
    };
    let round32 = |v: usize| (((v as f32 * ratio) as usize as f32 / 32.0).round() as usize * 32).max(32);
    (round32(w), round32(h))
}

/// A text line found by detection: corners clockwise from top-left, in
/// pixels of the image handed to detection.
#[derive(Debug, Clone, PartialEq)]
pub struct LineBox {
    pub points: [Pt; 4],
    pub score: f32,
}

/// DB post-processing parameters (RapidOCR defaults for PP-OCRv6).
pub struct DbParams {
    pub thresh: f32,
    pub box_thresh: f32,
    pub unclip_ratio: f32,
    pub max_candidates: usize,
}

impl Default for DbParams {
    fn default() -> Self {
        Self {
            thresh: 0.3,
            box_thresh: 0.5,
            unclip_ratio: 1.6,
            max_candidates: 1000,
        }
    }
}

/// Turn the detection probability map (`pw` x `ph`) into line boxes in an
/// image of `dest_w` x `dest_h`.
pub fn db_boxes(prob: &[f32], pw: usize, ph: usize, dest_w: usize, dest_h: usize, p: &DbParams) -> Vec<LineBox> {
    if prob.len() < pw * ph || pw == 0 || ph == 0 {
        return Vec::new();
    }
    // threshold, then dilate with a 2x2 kernel (anchor at its centre, as
    // cv2.dilate: a pixel is set if it or its left/upper neighbours are)
    let bin: Vec<bool> = prob[..pw * ph].iter().map(|&v| v > p.thresh).collect();
    let mut mask = vec![false; pw * ph];
    for y in 0..ph {
        for x in 0..pw {
            let mut v = bin[y * pw + x];
            if x > 0 {
                v |= bin[y * pw + x - 1];
            }
            if y > 0 {
                v |= bin[(y - 1) * pw + x];
                if x > 0 {
                    v |= bin[(y - 1) * pw + x - 1];
                }
            }
            mask[y * pw + x] = v;
        }
    }

    let mut boxes = Vec::new();
    for pixels in components(&mask, pw, ph).into_iter().take(p.max_candidates) {
        let hull = convex_hull(&pixels);
        let Some(rect) = min_area_rect(&hull) else {
            continue;
        };
        if rect.w.min(rect.h) < 3.0 {
            continue;
        }
        let corners = mini_box(&rect);
        let score = box_score(prob, pw, ph, &corners);
        if score < p.box_thresh {
            continue;
        }
        // unclip: offsetting a rectangle outwards by d keeps its centre and
        // angle and grows both sides by 2d (round joins do not reach beyond
        // the enclosing rectangle)
        let area = rect.w * rect.h;
        let length = 2.0 * (rect.w + rect.h);
        let d = area * p.unclip_ratio / length.max(1e-6);
        let grown = RotRect {
            w: rect.w + 2.0 * d,
            h: rect.h + 2.0 * d,
            ..rect
        };
        if grown.w.min(grown.h) < 5.0 {
            continue;
        }
        let corners = mini_box(&grown);
        let scale = |q: Pt| -> Pt {
            (
                (q.0 / pw as f32 * dest_w as f32).round().clamp(0.0, dest_w as f32),
                (q.1 / ph as f32 * dest_h as f32).round().clamp(0.0, dest_h as f32),
            )
        };
        let mut pts = order_clockwise(corners.map(scale));
        for q in &mut pts {
            q.0 = q.0.clamp(0.0, (dest_w - 1) as f32).trunc();
            q.1 = q.1.clamp(0.0, (dest_h - 1) as f32).trunc();
        }
        let width = dist(pts[0], pts[1]) as i32;
        let height = dist(pts[0], pts[3]) as i32;
        if width <= 3 || height <= 3 {
            continue;
        }
        boxes.push(LineBox { points: pts, score });
    }
    // reading order: top to bottom, then left to right on the same line
    boxes.sort_by(|a, b| {
        let (ay, by) = (a.points[0].1, b.points[0].1);
        if (ay - by).abs() < 10.0 {
            a.points[0].0.total_cmp(&b.points[0].0)
        } else {
            ay.total_cmp(&by)
        }
    });
    boxes
}

fn dist(a: Pt, b: Pt) -> f32 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

/// 8-connected components of a mask, as lists of pixel coordinates.
fn components(mask: &[bool], w: usize, h: usize) -> Vec<Vec<(i32, i32)>> {
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !mask[start] || seen[start] {
            continue;
        }
        let mut pixels = Vec::new();
        seen[start] = true;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            pixels.push((x, y));
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if mask[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        out.push(pixels);
    }
    out
}

/// Convex hull (Andrew's monotone chain), counter-clockwise.
fn convex_hull(points: &[(i32, i32)]) -> Vec<Pt> {
    let mut pts: Vec<(i32, i32)> = points.to_vec();
    pts.sort_unstable();
    pts.dedup();
    if pts.len() < 3 {
        return pts.iter().map(|&(x, y)| (x as f32, y as f32)).collect();
    }
    let cross = |o: (i32, i32), a: (i32, i32), b: (i32, i32)| -> i64 {
        (a.0 - o.0) as i64 * (b.1 - o.1) as i64 - (a.1 - o.1) as i64 * (b.0 - o.0) as i64
    };
    let mut hull: Vec<(i32, i32)> = Vec::with_capacity(pts.len() * 2);
    for &p in &pts {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0 {
            hull.pop();
        }
        hull.push(p);
    }
    let lower = hull.len() + 1;
    for &p in pts.iter().rev().skip(1) {
        while hull.len() >= lower && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0 {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop();
    hull.iter().map(|&(x, y)| (x as f32, y as f32)).collect()
}

/// A rotated rectangle: centre, side lengths along `axis` (unit vector)
/// and its normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotRect {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub axis: Pt,
}

impl RotRect {
    pub fn corners(&self) -> [Pt; 4] {
        let (ux, uy) = self.axis;
        let (vx, vy) = (-uy, ux);
        let (hw, hh) = (self.w / 2.0, self.h / 2.0);
        [
            (self.cx - ux * hw - vx * hh, self.cy - uy * hw - vy * hh),
            (self.cx + ux * hw - vx * hh, self.cy + uy * hw - vy * hh),
            (self.cx + ux * hw + vx * hh, self.cy + uy * hw + vy * hh),
            (self.cx - ux * hw + vx * hh, self.cy - uy * hw + vy * hh),
        ]
    }
}

/// Smallest-area rectangle around a convex polygon (rotating calipers:
/// one side of it lies on a hull edge). A single point or a segment give
/// a rectangle with a zero side.
pub fn min_area_rect(hull: &[Pt]) -> Option<RotRect> {
    match hull.len() {
        0 => return None,
        1 => {
            return Some(RotRect {
                cx: hull[0].0,
                cy: hull[0].1,
                w: 0.0,
                h: 0.0,
                axis: (1.0, 0.0),
            });
        }
        _ => {}
    }
    let mut best: Option<(f32, RotRect)> = None;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let len = dist(a, b);
        if len < 1e-6 {
            continue;
        }
        let u = ((b.0 - a.0) / len, (b.1 - a.1) / len);
        let v = (-u.1, u.0);
        let (mut umin, mut umax, mut vmin, mut vmax) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &p in hull {
            let pu = p.0 * u.0 + p.1 * u.1;
            let pv = p.0 * v.0 + p.1 * v.1;
            umin = umin.min(pu);
            umax = umax.max(pu);
            vmin = vmin.min(pv);
            vmax = vmax.max(pv);
        }
        let area = (umax - umin) * (vmax - vmin);
        if best.as_ref().is_none_or(|(b, _)| area < *b) {
            let (cu, cv) = ((umin + umax) / 2.0, (vmin + vmax) / 2.0);
            best = Some((
                area,
                RotRect {
                    cx: cu * u.0 + cv * v.0,
                    cy: cu * u.1 + cv * v.1,
                    w: umax - umin,
                    h: vmax - vmin,
                    axis: u,
                },
            ));
        }
    }
    best.map(|(_, r)| r)
}

/// RapidOCR's get_mini_boxes: corners sorted by x, then the two left ones
/// and the two right ones by y, as top-left, top-right, bottom-right,
/// bottom-left.
fn mini_box(r: &RotRect) -> [Pt; 4] {
    let mut pts = r.corners();
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (i1, i4) = if pts[1].1 > pts[0].1 { (0, 1) } else { (1, 0) };
    let (i2, i3) = if pts[3].1 > pts[2].1 { (2, 3) } else { (3, 2) };
    [pts[i1], pts[i2], pts[i3], pts[i4]]
}

/// Corners as top-left, top-right, bottom-right, bottom-left.
fn order_clockwise(pts: [Pt; 4]) -> [Pt; 4] {
    let mut by_x = pts;
    by_x.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut left, mut right) = ([by_x[0], by_x[1]], [by_x[2], by_x[3]]);
    left.sort_by(|a, b| a.1.total_cmp(&b.1));
    right.sort_by(|a, b| a.1.total_cmp(&b.1));
    [left[0], right[0], right[1], left[1]]
}

/// Mean probability inside a quadrilateral ("fast" box score).
fn box_score(prob: &[f32], w: usize, h: usize, q: &[Pt; 4]) -> f32 {
    let xmin = (q.iter().map(|p| p.0).fold(f32::MAX, f32::min).floor().max(0.0) as usize).min(w - 1);
    let xmax = (q.iter().map(|p| p.0).fold(f32::MIN, f32::max).ceil().max(0.0) as usize).min(w - 1);
    let ymin = (q.iter().map(|p| p.1).fold(f32::MAX, f32::min).floor().max(0.0) as usize).min(h - 1);
    let ymax = (q.iter().map(|p| p.1).fold(f32::MIN, f32::max).ceil().max(0.0) as usize).min(h - 1);
    // fillPoly works on the truncated integer corners
    let qi: Vec<Pt> = q.iter().map(|p| (p.0.trunc(), p.1.trunc())).collect();
    let inside = |x: f32, y: f32| -> bool {
        // point in convex polygon: same side of every edge (or on it)
        let mut sign = 0.0f32;
        for i in 0..4 {
            let (a, b) = (qi[i], qi[(i + 1) % 4]);
            let c = (b.0 - a.0) * (y - a.1) - (b.1 - a.1) * (x - a.0);
            if c.abs() < 1e-6 {
                continue;
            }
            if sign == 0.0 {
                sign = c.signum();
            } else if c.signum() != sign {
                return false;
            }
        }
        true
    };
    let (mut sum, mut n) = (0.0f64, 0u32);
    for y in ymin..=ymax {
        for x in xmin..=xmax {
            if inside(x as f32, y as f32) {
                sum += prob[y * w + x] as f64;
                n += 1;
            }
        }
    }
    if n == 0 { 0.0 } else { (sum / n as f64) as f32 }
}

// ---------------------------------------------------------------------
// recognition

/// Cut a line out of the image along its box, straightened (bilinear
/// sampling, edges repeated). Lines much taller than wide are turned a
/// quarter left, as RapidOCR does for vertical text.
pub fn crop_line(gray: &[u8], w: usize, h: usize, b: &LineBox) -> (Vec<u8>, usize, usize) {
    let [p0, p1, p2, p3] = b.points;
    let cw = dist(p0, p1).max(dist(p2, p3)) as usize;
    let ch = dist(p0, p3).max(dist(p1, p2)) as usize;
    if cw == 0 || ch == 0 || w == 0 || h == 0 || gray.len() < w * h {
        return (Vec::new(), 0, 0);
    }
    let sample = |x: f32, y: f32| -> f32 {
        let x = x.clamp(0.0, (w - 1) as f32);
        let y = y.clamp(0.0, (h - 1) as f32);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (tx, ty) = (x - x0 as f32, y - y0 as f32);
        let p = |x: usize, y: usize| gray[y * w + x] as f32;
        let top = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * tx;
        let bottom = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * tx;
        top + (bottom - top) * ty
    };
    let mut out = vec![0u8; cw * ch];
    for y in 0..ch {
        let v = y as f32 / ch as f32;
        for x in 0..cw {
            let u = x as f32 / cw as f32;
            // bilinear blend of the four corners
            let sx = (1.0 - u) * (1.0 - v) * p0.0 + u * (1.0 - v) * p1.0 + u * v * p2.0 + (1.0 - u) * v * p3.0;
            let sy = (1.0 - u) * (1.0 - v) * p0.1 + u * (1.0 - v) * p1.1 + u * v * p2.1 + (1.0 - u) * v * p3.1;
            out[y * cw + x] = sample(sx, sy).round() as u8;
        }
    }
    if ch as f32 / cw as f32 >= 1.5 {
        // np.rot90: a quarter turn counter-clockwise
        let mut rot = vec![0u8; cw * ch];
        for ny in 0..cw {
            for nx in 0..ch {
                rot[ny * ch + nx] = out[nx * cw + (cw - 1 - ny)];
            }
        }
        return (rot, ch, cw);
    }
    (out, cw, ch)
}

/// Recognition input height and default width.
pub const REC_HEIGHT: usize = 48;
pub const REC_WIDTH: usize = 320;
/// Lines recognised per model run.
pub const REC_BATCH: usize = 6;

/// One batch of line crops as a Nx3x48xW tensor: each resized to the
/// height keeping its aspect, padded with zeros on the right. Returns the
/// tensor data and W.
pub fn rec_batch(crops: &[(&[u8], usize, usize)]) -> (Vec<f32>, usize) {
    let max_ratio = crops
        .iter()
        .map(|&(_, w, h)| w as f32 / h.max(1) as f32)
        .fold(REC_WIDTH as f32 / REC_HEIGHT as f32, f32::max);
    let width = (REC_HEIGHT as f32 * max_ratio) as usize;
    let mut data = vec![0f32; crops.len() * 3 * REC_HEIGHT * width];
    for (n, &(img, w, h)) in crops.iter().enumerate() {
        let ratio = w as f32 / h.max(1) as f32;
        let rw = ((REC_HEIGHT as f32 * ratio).ceil() as usize).clamp(1, width);
        let resized = resize_gray(img, w, h, rw, REC_HEIGHT);
        for c in 0..3 {
            let plane = (n * 3 + c) * REC_HEIGHT * width;
            for y in 0..REC_HEIGHT {
                for x in 0..rw {
                    data[plane + y * width + x] = resized[y * rw + x] as f32 / 127.5 - 1.0;
                }
            }
        }
    }
    (data, width)
}

/// Greedy CTC decoding of one line: the most likely class per time step,
/// repeats collapsed, class 0 (blank) dropped. `chars[i]` is class i + 1;
/// the last class is a space. Returns the text and the mean probability
/// of its characters.
pub fn ctc_decode(probs: &[f32], steps: usize, classes: usize, chars: &[String]) -> (String, f32) {
    let mut text = String::new();
    let (mut sum, mut n) = (0f32, 0u32);
    let mut last = usize::MAX;
    for t in 0..steps {
        let row = &probs[t * classes..(t + 1) * classes];
        let (best, p) = row
            .iter()
            .enumerate()
            .fold((0, f32::MIN), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
        if best != 0 && best != last {
            match chars.get(best - 1) {
                Some(c) => text.push_str(c),
                None => text.push(' '),
            }
            sum += p;
            n += 1;
        }
        last = best;
    }
    let score = if n == 0 { 0.0 } else { sum / n as f32 };
    (text, score)
}

// ---------------------------------------------------------------------
// lines to paragraphs

/// A recognised line: text and its box in normalised image coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub text: String,
    pub rect: Rect,
    /// language of the line when it could be told, else empty
    pub lang: String,
}

/// Axis-aligned normalised box around a line box.
pub fn line_rect(b: &LineBox, w: usize, h: usize) -> Rect {
    let xs = b.points.map(|p| p.0);
    let ys = b.points.map(|p| p.1);
    let x0 = xs.iter().copied().fold(f32::MAX, f32::min);
    let x1 = xs.iter().copied().fold(f32::MIN, f32::max);
    let y0 = ys.iter().copied().fold(f32::MAX, f32::min);
    let y1 = ys.iter().copied().fold(f32::MIN, f32::max);
    Rect {
        x: x0 / w as f32,
        y: y0 / h as f32,
        width: (x1 - x0) / w as f32,
        height: (y1 - y0) / h as f32,
    }
}

/// Join lines into paragraphs: a line belongs to the paragraph above it
/// when it starts within 0.8 line heights below, overlaps it sideways, its
/// text is of similar size and it is not in another language (a German
/// and an English paragraph set close together stay apart). Hyphenation at
/// line ends is removed.
pub fn group_lines(lines: &[Line]) -> Vec<TextBlock> {
    let mut sorted: Vec<&Line> = lines.iter().filter(|l| !l.text.trim().is_empty()).collect();
    sorted.sort_by(|a, b| a.rect.y.total_cmp(&b.rect.y));
    struct Para {
        text: String,
        rect: Rect,
        lines: u32,
        last: Rect,
        heights: f32,
        lang: String,
    }
    let mut paras: Vec<Para> = Vec::new();
    for l in sorted {
        let h = l.rect.height;
        let found = paras.iter_mut().rev().find(|p| {
            let gap = l.rect.y - p.last.bottom();
            let overlap = l.rect.right().min(p.last.right()) - l.rect.x.max(p.last.x);
            let size = h / p.last.height.max(1e-6);
            let same_lang = p.lang.is_empty() || l.lang.is_empty() || p.lang == l.lang;
            gap < 0.8 * p.last.height.max(h)
                && gap > -0.6 * h
                && overlap > 0.0
                && (0.6..1.7).contains(&size)
                && same_lang
        });
        match found {
            Some(p) => {
                if p.text.ends_with('-') && !p.text.ends_with(" -") {
                    p.text.pop();
                } else {
                    p.text.push(' ');
                }
                p.text.push_str(l.text.trim());
                p.rect = p.rect.union(&l.rect);
                p.last = l.rect;
                p.lines += 1;
                p.heights += h;
                if p.lang.is_empty() {
                    p.lang = l.lang.clone();
                }
            }
            None => paras.push(Para {
                text: l.text.trim().to_string(),
                rect: l.rect,
                lines: 1,
                last: l.rect,
                heights: h,
                lang: l.lang.clone(),
            }),
        }
    }
    paras
        .into_iter()
        .map(|p| TextBlock {
            lang: p.lang,
            line_height: p.heights / p.lines as f32,
            text: p.text,
            rect: p.rect,
            lines: p.lines,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn det_size_rounds_to_32_and_enforces_the_short_side() {
        assert_eq!(det_input_size(1080, 1290, 736), (1088, 1280));
        assert_eq!(det_input_size(400, 800, 736), (736, 1472));
    }

    #[test]
    fn min_area_rect_of_a_tilted_rectangle() {
        // a 40 x 10 rectangle turned by 30 degrees around (100, 100)
        let (c, s) = (30f32.to_radians().cos(), 30f32.to_radians().sin());
        let r = RotRect {
            cx: 100.0,
            cy: 100.0,
            w: 40.0,
            h: 10.0,
            axis: (c, s),
        };
        let pts: Vec<(i32, i32)> = (0..=40)
            .flat_map(|i| (0..=10).map(move |j| (i, j)))
            .map(|(i, j)| {
                let (u, v) = (i as f32 - 20.0, j as f32 - 5.0);
                ((100.0 + u * c - v * s).round() as i32, (100.0 + u * s + v * c).round() as i32)
            })
            .collect();
        let m = min_area_rect(&convex_hull(&pts)).unwrap();
        let (long, short) = (m.w.max(m.h), m.w.min(m.h));
        assert!((long - r.w).abs() < 2.0 && (short - r.h).abs() < 2.0, "{m:?}");
        assert!((m.cx - 100.0).abs() < 1.0 && (m.cy - 100.0).abs() < 1.0);
    }

    #[test]
    fn db_finds_a_line_and_grows_it() {
        let (w, h) = (64usize, 32usize);
        let mut prob = vec![0.0f32; w * h];
        for y in 12..18 {
            for x in 10..50 {
                prob[y * w + x] = 0.9;
            }
        }
        let boxes = db_boxes(&prob, w, h, w * 2, h * 2, &DbParams::default());
        assert_eq!(boxes.len(), 1, "{boxes:?}");
        let b = &boxes[0];
        // the dilated border row and column have zero probability
        assert!(b.score > 0.7, "{b:?}");
        // the 40 x 6 area at twice the size, grown by the unclip distance
        let [tl, tr, br, bl] = b.points;
        assert!(tl.0 < 20.0 && tr.0 > 98.0 && tl.1 < 24.0 && bl.1 > 35.0, "{b:?}");
        assert!((tl.1 - tr.1).abs() < 1.0 && (bl.1 - br.1).abs() < 1.0);
    }

    #[test]
    fn faint_and_tiny_spots_are_not_lines() {
        let (w, h) = (32usize, 32usize);
        let mut prob = vec![0.0f32; w * h];
        prob[5 * w + 5] = 0.9;
        for y in 10..20 {
            for x in 10..20 {
                prob[y * w + x] = 0.35;
            }
        }
        assert!(db_boxes(&prob, w, h, w, h, &DbParams::default()).is_empty());
    }

    #[test]
    fn crops_are_straight_and_vertical_lines_turned() {
        let (w, h) = (10usize, 10usize);
        let gray: Vec<u8> = (0..100).map(|i| i as u8).collect();
        let b = LineBox {
            points: [(2.0, 3.0), (6.0, 3.0), (6.0, 5.0), (2.0, 5.0)],
            score: 1.0,
        };
        let (c, cw, ch) = crop_line(&gray, w, h, &b);
        assert_eq!((cw, ch), (4, 2));
        assert_eq!(c[0], 32);
        assert_eq!(c[cw + 3], 45);
        let tall = LineBox {
            points: [(2.0, 1.0), (4.0, 1.0), (4.0, 9.0), (2.0, 9.0)],
            score: 1.0,
        };
        let (_, tw, th) = crop_line(&gray, w, h, &tall);
        assert_eq!((tw, th), (8, 2));
    }

    #[test]
    fn rec_batch_pads_to_the_widest_line() {
        let a = vec![255u8; 20 * 10];
        let b = vec![0u8; 100 * 10];
        let (data, width) = rec_batch(&[(&a, 20, 10), (&b, 100, 10)]);
        assert_eq!(width, 480);
        assert_eq!(data.len(), 2 * 3 * REC_HEIGHT * width);
        // first line: 96 px of white (1.0), then zero padding
        assert_eq!(data[0], 1.0);
        assert_eq!(data[95], 1.0);
        assert_eq!(data[96], 0.0);
        // second line is black (-1.0) all the way
        let second = 3 * REC_HEIGHT * width;
        assert_eq!(data[second + 479], -1.0);
    }

    #[test]
    fn ctc_collapses_repeats_and_drops_blanks() {
        let chars: Vec<String> = ["a", "b"].iter().map(|s| s.to_string()).collect();
        // classes: blank, a, b, space
        let p = |i: usize| -> Vec<f32> { (0..4).map(|c| if c == i { 0.9 } else { 0.03 }).collect() };
        let probs: Vec<f32> = [1, 1, 0, 1, 2, 3, 2].iter().flat_map(|&i| p(i)).collect();
        let (text, score) = ctc_decode(&probs, 7, 4, &chars);
        assert_eq!(text, "aab b");
        assert!((score - 0.9).abs() < 1e-5);
    }

    #[test]
    fn lines_become_paragraphs() {
        let l = |text: &str, x: f32, y: f32, w: f32| Line {
            lang: String::new(),
            text: text.into(),
            rect: Rect {
                x,
                y,
                width: w,
                height: 0.03,
            },
        };
        let lines = [
            l("Pumpakärnor har en", 0.2, 0.10, 0.4),
            l("mjuk nötsmak som", 0.22, 0.135, 0.36),
            l("kom-", 0.2, 0.17, 0.1),
            l("mer fram", 0.2, 0.205, 0.2),
            l("200 KAPS", 0.6, 0.6, 0.2),
            l("FRO", 0.9, 0.12, 0.05),
        ];
        let blocks = group_lines(&lines);
        assert_eq!(blocks.len(), 3, "{blocks:?}");
        assert_eq!(blocks[0].text, "Pumpakärnor har en mjuk nötsmak som kommer fram");
        assert_eq!(blocks[0].lines, 4);
    }

    #[test]
    fn paragraphs_do_not_mix_languages() {
        let l = |text: &str, y: f32, lang: &str| Line {
            text: text.into(),
            rect: Rect {
                x: 0.1,
                y,
                width: 0.6,
                height: 0.03,
            },
            lang: lang.into(),
        };
        let lines = [
            l("in weltweit einzigartiger Qualität.", 0.10, "de"),
            l("Founded as long ago as 1761, the", 0.14, "en"),
            l("Faber-Castell company", 0.175, ""),
        ];
        let blocks = group_lines(&lines);
        assert_eq!(blocks.len(), 2, "{blocks:?}");
        assert_eq!(blocks[1].text, "Founded as long ago as 1761, the Faber-Castell company");
        assert_eq!(blocks[1].lang, "en");
    }
}
