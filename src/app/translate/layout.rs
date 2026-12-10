// SPDX-License-Identifier: GPL-3.0-only

//! Pure geometry and text logic for camera translation: turning the camera
//! frame upright for OCR, grouping tesseract's words into readable blocks,
//! mapping their boxes back to frame coordinates, change detection between
//! frames and fitting the translated text into its box on screen.
//!
//! Nothing here depends on the rest of the crate, so it is tested on its own.

/// Quarter turn applied to the camera frame to show it on screen, in the
/// same sense as `SensorRotation`: a frame point `(x, y)` (normalised)
/// appears on screen at
/// - `Deg90`: `(y, 1 - x)`
/// - `Deg180`: `(1 - x, 1 - y)`
/// - `Deg270`: `(1 - y, x)`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quarter {
    #[default]
    Deg0,
    Deg90,
    Deg180,
    Deg270,
}

impl Quarter {
    pub fn swaps_dimensions(self) -> bool {
        matches!(self, Quarter::Deg90 | Quarter::Deg270)
    }
}

/// A box in normalised coordinates (0..1) of some image.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    pub fn right(&self) -> f32 {
        self.x + self.width
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.height
    }

    pub fn union(&self, other: &Rect) -> Rect {
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        Rect {
            x,
            y,
            width: self.right().max(other.right()) - x,
            height: self.bottom().max(other.bottom()) - y,
        }
    }

    pub fn intersects(&self, other: &Rect) -> bool {
        self.x < other.right()
            && other.x < self.right()
            && self.y < other.bottom()
            && other.y < self.bottom()
    }
}

/// Rotate (and downscale by an integer step) a greyscale frame so that it
/// looks the way the preview shows it, without the mirror: text is upright
/// and reads left to right. Returns the image and its size.
pub fn upright_gray(
    gray: &[u8],
    width: u32,
    height: u32,
    quarter: Quarter,
    max_dimension: u32,
) -> (Vec<u8>, u32, u32) {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || gray.len() < w * h {
        return (Vec::new(), 0, 0);
    }
    let step = (width.max(height).div_ceil(max_dimension.max(1))).max(1) as usize;
    // source size after the integer downscale
    let (sw, sh) = (w / step, h / step);
    let (ow, oh) = if quarter.swaps_dimensions() {
        (sh, sw)
    } else {
        (sw, sh)
    };
    let mut out = vec![0u8; ow * oh];
    // Box filter over step x step keeps thin strokes of small text visible
    // better than plain subsampling.
    let sample = |fx: usize, fy: usize| -> u8 {
        if step == 1 {
            return gray[fy * w + fx];
        }
        let (x0, y0) = (fx * step, fy * step);
        let mut sum = 0u32;
        for yy in y0..y0 + step {
            let row = &gray[yy * w + x0..yy * w + x0 + step];
            sum += row.iter().map(|&v| v as u32).sum::<u32>();
        }
        (sum / (step * step) as u32) as u8
    };
    for oy in 0..oh {
        for ox in 0..ow {
            // inverse of the screen mapping documented on Quarter
            let (fx, fy) = match quarter {
                Quarter::Deg0 => (ox, oy),
                Quarter::Deg90 => (sw - 1 - oy, ox),
                Quarter::Deg180 => (sw - 1 - ox, sh - 1 - oy),
                Quarter::Deg270 => (oy, sh - 1 - ox),
            };
            out[oy * ow + ox] = sample(fx, fy);
        }
    }
    (out, ow as u32, oh as u32)
}

/// Stretch the brightness so that the darkest and the brightest 1 % of the
/// pixels become black and white. Camera frames of signs in dim light use a
/// narrow band of grey; tesseract's binarisation needs the contrast.
pub fn stretch_contrast(gray: &mut [u8]) {
    if gray.is_empty() {
        return;
    }
    let mut hist = [0u32; 256];
    for &v in gray.iter() {
        hist[v as usize] += 1;
    }
    let cut = (gray.len() / 100) as u32;
    let mut acc = 0u32;
    let lo = (0..256).find(|&i| {
        acc += hist[i];
        acc > cut
    });
    acc = 0;
    let hi = (0..256).rev().find(|&i| {
        acc += hist[i];
        acc > cut
    });
    let (Some(lo), Some(hi)) = (lo, hi) else { return };
    if hi <= lo + 8 {
        // flat image: nothing to stretch, and noise would be amplified
        return;
    }
    let span = (hi - lo) as u32;
    let mut lut = [0u8; 256];
    for (i, v) in lut.iter_mut().enumerate() {
        *v = ((i.clamp(lo, hi) - lo) as u32 * 255 / span) as u8;
    }
    for v in gray.iter_mut() {
        *v = lut[*v as usize];
    }
}

/// Map a box of the upright image back to frame coordinates (inverse of the
/// screen mapping; the caller applies rotation and mirror again for display).
pub fn upright_to_frame(r: Rect, quarter: Quarter) -> Rect {
    match quarter {
        Quarter::Deg0 => r,
        Quarter::Deg90 => Rect {
            x: 1.0 - r.y - r.height,
            y: r.x,
            width: r.height,
            height: r.width,
        },
        Quarter::Deg180 => Rect {
            x: 1.0 - r.x - r.width,
            y: 1.0 - r.y - r.height,
            width: r.width,
            height: r.height,
        },
        Quarter::Deg270 => Rect {
            x: r.y,
            y: 1.0 - r.x - r.width,
            width: r.height,
            height: r.width,
        },
    }
}

/// The screen mapping itself, for tests and for code that has a frame box.
pub fn frame_to_upright(r: Rect, quarter: Quarter) -> Rect {
    match quarter {
        Quarter::Deg0 => r,
        Quarter::Deg90 => Rect {
            x: r.y,
            y: 1.0 - r.x - r.width,
            width: r.height,
            height: r.width,
        },
        Quarter::Deg180 => Rect {
            x: 1.0 - r.x - r.width,
            y: 1.0 - r.y - r.height,
            width: r.width,
            height: r.height,
        },
        Quarter::Deg270 => Rect {
            x: 1.0 - r.y - r.height,
            y: r.x,
            width: r.height,
            height: r.width,
        },
    }
}

/// Coarse picture of a frame for change detection: mean brightness of a
/// SIGNATURE_COLS x SIGNATURE_ROWS grid.
pub const SIGNATURE_COLS: usize = 16;
pub const SIGNATURE_ROWS: usize = 12;

pub fn signature(gray: &[u8], width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    if w < SIGNATURE_COLS || h < SIGNATURE_ROWS || gray.len() < w * h {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(SIGNATURE_COLS * SIGNATURE_ROWS);
    for gy in 0..SIGNATURE_ROWS {
        let (y0, y1) = (gy * h / SIGNATURE_ROWS, (gy + 1) * h / SIGNATURE_ROWS);
        for gx in 0..SIGNATURE_COLS {
            let (x0, x1) = (gx * w / SIGNATURE_COLS, (gx + 1) * w / SIGNATURE_COLS);
            let mut sum = 0u64;
            // every 4th pixel is plenty for a mean
            let mut n = 0u64;
            for y in (y0..y1).step_by(4) {
                for x in (x0..x1).step_by(4) {
                    sum += gray[y * w + x] as u64;
                    n += 1;
                }
            }
            out.push((sum / n.max(1)) as u8);
        }
    }
    out
}

/// Mean absolute difference of two signatures, 255 when they cannot be
/// compared (so a missing signature always counts as "changed").
pub fn signature_distance(a: &[u8], b: &[u8]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 255.0;
    }
    let sum: u32 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x as i32 - y as i32).unsigned_abs())
        .sum();
    sum as f32 / a.len() as f32
}

/// One word from tesseract's TSV output, box in upright image pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrWord {
    pub block: u32,
    pub par: u32,
    pub line: u32,
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
    pub conf: f32,
    pub text: String,
}

/// Parse `tesseract ... tsv`. Only level 5 (word) rows with text are kept.
pub fn parse_tsv(tsv: &str) -> Vec<OcrWord> {
    let mut words = Vec::new();
    for line in tsv.lines().skip(1) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 12 || cols[0] != "5" {
            continue;
        }
        let text = cols[11].trim();
        if text.is_empty() {
            continue;
        }
        let num = |i: usize| cols[i].trim().parse::<u32>().ok();
        let (Some(block), Some(par), Some(line), Some(left), Some(top), Some(width), Some(height)) =
            (num(2), num(3), num(4), num(6), num(7), num(8), num(9))
        else {
            continue;
        };
        let conf = cols[10].trim().parse::<f32>().unwrap_or(-1.0);
        words.push(OcrWord {
            block,
            par,
            line,
            left,
            top,
            width,
            height,
            conf,
            text: text.to_string(),
        });
    }
    words
}

/// A paragraph of recognised text with its box in upright image
/// coordinates (normalised) and its number of lines.
#[derive(Debug, Clone, PartialEq)]
pub struct TextBlock {
    pub text: String,
    /// source language when already known, else empty
    pub lang: String,
    pub rect: Rect,
    pub lines: u32,
    /// height of a text line in the upright image, normalised
    pub line_height: f32,
}

/// Words below this confidence are noise far more often than text.
pub const MIN_WORD_CONF: f32 = 45.0;
/// A block needs this many letters to be worth translating.
pub const MIN_BLOCK_LETTERS: usize = 3;

pub fn letters(s: &str) -> usize {
    s.chars().filter(|c| c.is_alphabetic()).count()
}

/// Written in capitals? Every word of three letters or more is, and
/// there is one; units such as "50µg" or "ml" do not count.
pub fn all_caps(s: &str) -> bool {
    let words: Vec<&str> = s.split_whitespace().filter(|w| letters(w) >= 3).collect();
    !words.is_empty() && words.iter().all(|w| !w.chars().any(|c| c.is_lowercase()))
}

/// Enough text for a language to be told from it: two words of two
/// letters or more and eight letters in all. Single words, often brand
/// names, are detected as just about any language.
pub fn enough_for_language(s: &str) -> bool {
    s.split_whitespace().filter(|w| letters(w) >= 2).count() >= 2 && letters(s) >= 8
}

/// Does this look like words rather than OCR noise? Noise comes out as
/// runs of single letters and digits ("4 a väk N a a 5. i e"): at least
/// half of the tokens must be words of two letters or more, and one of
/// them at least three letters long.
pub fn looks_like_words(text: &str) -> bool {
    let tokens: Vec<usize> = text.split_whitespace().map(letters).collect();
    if tokens.is_empty() {
        return false;
    }
    let words = tokens.iter().filter(|&&n| n >= 2).count();
    words * 2 >= tokens.len() && tokens.iter().any(|&n| n >= 3)
}

/// Group words into paragraphs (tesseract's block + paragraph), drop noise
/// and join the lines, removing hyphenation at line ends.
pub fn group_blocks(words: &[OcrWord], image_width: u32, image_height: u32) -> Vec<TextBlock> {
    let (iw, ih) = (image_width.max(1) as f32, image_height.max(1) as f32);
    let mut blocks: Vec<TextBlock> = Vec::new();
    let mut key: Option<(u32, u32)> = None;
    let mut cur_line: Option<u32> = None;
    let mut text = String::new();
    let mut rect: Option<Rect> = None;
    let mut lines = 0u32;
    let mut line_heights = 0f32;
    let mut conf_sum = 0f32;
    let mut conf_n = 0u32;

    let mut flush = |text: &mut String,
                     rect: &mut Option<Rect>,
                     lines: &mut u32,
                     line_heights: &mut f32,
                     conf_sum: &mut f32,
                     conf_n: &mut u32| {
        let t = text.trim().to_string();
        if let Some(r) = rect.take()
            && letters(&t) >= MIN_BLOCK_LETTERS
            && looks_like_words(&t)
            && *conf_n > 0
            && *conf_sum / *conf_n as f32 >= MIN_WORD_CONF + 5.0
        {
            let n = (*lines).max(1);
            blocks.push(TextBlock {
                lang: String::new(),
                text: t,
                rect: r,
                lines: n,
                line_height: *line_heights / n as f32,
            });
        }
        text.clear();
        *rect = None;
        *lines = 0;
        *line_heights = 0.0;
        *conf_sum = 0.0;
        *conf_n = 0;
    };

    for w in words {
        if w.conf < MIN_WORD_CONF || !w.text.chars().any(|c| c.is_alphanumeric()) {
            continue;
        }
        if key != Some((w.block, w.par)) {
            flush(
                &mut text,
                &mut rect,
                &mut lines,
                &mut line_heights,
                &mut conf_sum,
                &mut conf_n,
            );
            key = Some((w.block, w.par));
            cur_line = None;
        }
        if cur_line != Some(w.line) {
            if cur_line.is_some() {
                if text.ends_with('-') && !text.ends_with(" -") {
                    text.pop();
                } else {
                    text.push(' ');
                }
            }
            cur_line = Some(w.line);
            lines += 1;
            line_heights += w.height as f32 / ih;
        } else {
            text.push(' ');
        }
        text.push_str(&w.text);
        let r = Rect {
            x: w.left as f32 / iw,
            y: w.top as f32 / ih,
            width: w.width as f32 / iw,
            height: w.height as f32 / ih,
        };
        rect = Some(rect.map_or(r, |old| old.union(&r)));
        conf_sum += w.conf;
        conf_n += 1;
    }
    flush(
        &mut text,
        &mut rect,
        &mut lines,
        &mut line_heights,
        &mut conf_sum,
        &mut conf_n,
    );
    blocks
}

/// Where text probably is: the boxes of tesseract's blocks on a quick
/// low-resolution pass, counting every word that has a letter or digit
/// whatever its confidence (small text is read badly at low resolution, but
/// found). Normalised, padded, merged where they overlap, largest first.
pub fn candidate_regions(
    words: &[OcrWord],
    image_width: u32,
    image_height: u32,
    max: usize,
) -> Vec<(Rect, f32)> {
    let (iw, ih) = (image_width.max(1) as f32, image_height.max(1) as f32);
    // (rect, summed line height, words)
    let mut blocks: Vec<(u32, Rect, f32, u32)> = Vec::new();
    for w in words {
        if w.conf < 0.0 || !w.text.chars().any(|c| c.is_alphanumeric()) {
            continue;
        }
        let r = Rect {
            x: w.left as f32 / iw,
            y: w.top as f32 / ih,
            width: w.width as f32 / iw,
            height: w.height as f32 / ih,
        };
        match blocks.iter_mut().find(|b| b.0 == w.block) {
            Some(b) => {
                b.1 = b.1.union(&r);
                b.2 += r.height;
                b.3 += 1;
            }
            None => blocks.push((w.block, r, r.height, 1)),
        }
    }
    // pad by half a line so that ascenders, descenders and accents are in
    let mut regions: Vec<(Rect, f32)> = blocks
        .iter()
        .map(|&(_, r, heights, n)| {
            let line = heights / n as f32;
            let pad = line * 0.6;
            let x = (r.x - pad).max(0.0);
            let y = (r.y - pad).max(0.0);
            (
                Rect {
                    x,
                    y,
                    width: (r.right() + pad).min(1.0) - x,
                    height: (r.bottom() + pad).min(1.0) - y,
                },
                line,
            )
        })
        .collect();
    // merge overlapping regions so no text is read twice
    let mut merged = true;
    while merged {
        merged = false;
        'outer: for i in 0..regions.len() {
            for j in i + 1..regions.len() {
                if regions[i].0.intersects(&regions[j].0) {
                    let (rj, lj) = regions.remove(j);
                    let (ri, li) = regions[i];
                    regions[i] = (ri.union(&rj), li.min(lj));
                    merged = true;
                    break 'outer;
                }
            }
        }
    }
    regions.sort_by(|a, b| (b.0.width * b.0.height).total_cmp(&(a.0.width * a.0.height)));
    regions.truncate(max);
    regions
}

/// Cut a normalised region out of a greyscale image, scaled by an integer
/// factor (1 = as is; 2 or 3 enlarge small text with linear
/// interpolation, which tesseract reads far better than tiny glyphs).
pub fn crop_scaled(gray: &[u8], width: u32, height: u32, r: Rect, scale: u32) -> (Vec<u8>, u32, u32) {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || gray.len() < w * h {
        return (Vec::new(), 0, 0);
    }
    let x0 = ((r.x * width as f32).floor().max(0.0) as usize).min(w - 1);
    let y0 = ((r.y * height as f32).floor().max(0.0) as usize).min(h - 1);
    let x1 = ((r.right() * width as f32).ceil() as usize).clamp(x0 + 1, w);
    let y1 = ((r.bottom() * height as f32).ceil() as usize).clamp(y0 + 1, h);
    let (cw, ch) = (x1 - x0, y1 - y0);
    let s = scale.max(1) as usize;
    let (ow, oh) = (cw * s, ch * s);
    let mut out = vec![0u8; ow * oh];
    for oy in 0..oh {
        // source position of this output pixel's centre
        let fy = ((oy as f32 + 0.5) / s as f32 - 0.5).max(0.0);
        let sy = (fy as usize).min(ch - 1);
        let sy1 = (sy + 1).min(ch - 1);
        let ty = fy - sy as f32;
        for ox in 0..ow {
            let fx = ((ox as f32 + 0.5) / s as f32 - 0.5).max(0.0);
            let sx = (fx as usize).min(cw - 1);
            let sx1 = (sx + 1).min(cw - 1);
            let tx = fx - sx as f32;
            let p = |x: usize, y: usize| gray[(y0 + y) * w + x0 + x] as f32;
            let top = p(sx, sy) * (1.0 - tx) + p(sx1, sy) * tx;
            let bottom = p(sx, sy1) * (1.0 - tx) + p(sx1, sy1) * tx;
            out[oy * ow + ox] = (top * (1.0 - ty) + bottom * ty).round() as u8;
        }
    }
    (out, ow as u32, oh as u32)
}

/// Font size (pixels) for `text` so that it wraps into a box of `w` x `h`
/// pixels. Average glyph width is taken as 0.52 of the size and the line
/// height as 1.25 of it. The result stays between `min` and `max`.
pub fn fit_font_size(text: &str, w: f32, h: f32, min: f32, max: f32) -> f32 {
    let chars = text.chars().count().max(1) as f32;
    if w <= 0.0 || h <= 0.0 {
        return min;
    }
    // area needed per character at size s: 0.52 s * 1.25 s
    let mut size = (w * h / (chars * 0.52 * 1.25)).sqrt();
    // line breaks waste space at word ends; shrink until the lines fit
    for _ in 0..12 {
        let per_line = (w / (0.52 * size)).floor().max(1.0);
        let lines = wrapped_lines(text, per_line as usize);
        if lines as f32 * 1.25 * size <= h || size <= min {
            break;
        }
        size *= 0.92;
    }
    size.clamp(min, max.max(min))
}

/// Number of lines `text` takes when wrapped at word boundaries to
/// `per_line` characters.
pub fn wrapped_lines(text: &str, per_line: usize) -> usize {
    let per_line = per_line.max(1);
    let mut lines = 1;
    let mut used = 0;
    for word in text.split_whitespace() {
        let len = word.chars().count();
        if used == 0 {
            used = len;
        } else if used + 1 + len <= per_line {
            used += 1 + len;
        } else {
            lines += 1;
            used = len;
        }
        while used > per_line {
            lines += 1;
            used -= per_line;
        }
    }
    lines
}

/// Push boxes down (in order of their top edge) until none overlaps the
/// ones placed before it. Boxes keep their x and size. Returns the new
/// rectangles in the original order.
pub fn resolve_overlaps(rects: &[Rect], gap: f32) -> Vec<Rect> {
    let mut order: Vec<usize> = (0..rects.len()).collect();
    order.sort_by(|&a, &b| rects[a].y.total_cmp(&rects[b].y));
    let mut placed: Vec<Rect> = Vec::with_capacity(rects.len());
    let mut out = rects.to_vec();
    for i in order {
        let mut r = rects[i];
        // at most one pass per placed box is needed: each move goes down
        for _ in 0..=placed.len() {
            let Some(hit) = placed.iter().find(|p| p.intersects(&r)) else {
                break;
            };
            r.y = hit.bottom() + gap;
        }
        placed.push(r);
        out[i] = r;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Rect, b: Rect) -> bool {
        (a.x - b.x).abs() < 1e-5
            && (a.y - b.y).abs() < 1e-5
            && (a.width - b.width).abs() < 1e-5
            && (a.height - b.height).abs() < 1e-5
    }

    #[test]
    fn upright_and_frame_mappings_are_inverse() {
        let r = Rect {
            x: 0.1,
            y: 0.2,
            width: 0.3,
            height: 0.15,
        };
        for q in [Quarter::Deg0, Quarter::Deg90, Quarter::Deg180, Quarter::Deg270] {
            assert!(close(upright_to_frame(frame_to_upright(r, q), q), r), "{q:?}");
            assert!(close(frame_to_upright(upright_to_frame(r, q), q), r), "{q:?}");
        }
    }

    // The mapping must match the one the QR overlay (transform_region) uses
    // for SensorRotation::Rotate90: (x, y, w, h) -> (y, 1 - x - w, h, w).
    #[test]
    fn rotate90_matches_the_preview_transform() {
        let r = Rect {
            x: 0.1,
            y: 0.2,
            width: 0.3,
            height: 0.4,
        };
        let s = frame_to_upright(r, Quarter::Deg90);
        assert!(close(
            s,
            Rect {
                x: 0.2,
                y: 0.6,
                width: 0.4,
                height: 0.3
            }
        ));
    }

    // A marker pixel must land where the box mapping says it does.
    #[test]
    fn upright_image_agrees_with_the_box_mapping() {
        let (w, h) = (8u32, 4u32);
        let (mx, my) = (6usize, 1usize);
        let mut gray = vec![0u8; (w * h) as usize];
        gray[my * w as usize + mx] = 255;
        for q in [Quarter::Deg0, Quarter::Deg90, Quarter::Deg180, Quarter::Deg270] {
            let (img, ow, oh) = upright_gray(&gray, w, h, q, 64);
            let pos = img.iter().position(|&v| v == 255).unwrap();
            let (px, py) = ((pos % ow as usize) as f32, (pos / ow as usize) as f32);
            let marker = Rect {
                x: mx as f32 / w as f32,
                y: my as f32 / h as f32,
                width: 1.0 / w as f32,
                height: 1.0 / h as f32,
            };
            let expect = frame_to_upright(marker, q);
            assert!((px / ow as f32 - expect.x).abs() < 1e-5, "{q:?} x");
            assert!((py / oh as f32 - expect.y).abs() < 1e-5, "{q:?} y");
        }
    }

    #[test]
    fn upright_downscales_by_integer_steps() {
        let gray = vec![100u8; 1920 * 1080];
        let (img, w, h) = upright_gray(&gray, 1920, 1080, Quarter::Deg90, 1280);
        assert_eq!((w, h), (540, 960));
        assert!(img.iter().all(|&v| v == 100));
        assert_eq!(upright_gray(&gray, 1920, 1080, Quarter::Deg0, 2000).1, 1920);
    }

    #[test]
    fn short_or_empty_frames_do_not_panic() {
        assert_eq!(upright_gray(&[1, 2, 3], 4, 4, Quarter::Deg90, 100).1, 0);
        assert!(signature(&[0; 10], 4, 4).is_empty());
        assert_eq!(signature_distance(&[], &[]), 255.0);
    }

    #[test]
    fn contrast_is_stretched_but_flat_images_are_left_alone() {
        let mut g: Vec<u8> = (0..1000).map(|i| 100 + (i % 40) as u8).collect();
        stretch_contrast(&mut g);
        assert_eq!(*g.iter().min().unwrap(), 0);
        assert_eq!(*g.iter().max().unwrap(), 255);
        let mut flat = vec![120u8; 1000];
        flat[0] = 124;
        stretch_contrast(&mut flat);
        assert_eq!(flat[1], 120);
    }

    #[test]
    fn candidates_cover_blocks_and_merge_overlaps() {
        let tsv = "h
5\t1\t1\t1\t1\t1\t100\t100\t200\t20\t30\tfuzzy
5\t1\t1\t1\t2\t1\t100\t130\t180\t20\t10\twords
5\t1\t2\t1\t1\t1\t150\t140\t50\t20\t60\toverlap
5\t1\t3\t1\t1\t1\t700\t800\t100\t40\t90\tALONE
5\t1\t4\t1\t1\t1\t10\t10\t10\t10\t95\t~~~
";
        let regions = candidate_regions(&parse_tsv(tsv), 1000, 1000, 8);
        assert_eq!(regions.len(), 2, "{regions:?}");
        let (big, line) = regions[0];
        assert!(big.x < 0.1 && big.right() > 0.28 && big.y < 0.1 && big.bottom() > 0.15);
        assert!((line - 0.02).abs() < 1e-4);
        assert!(regions[1].0.x < 0.7 && regions[1].0.right() > 0.8);
    }

    #[test]
    fn crops_are_cut_and_enlarged() {
        let (w, h) = (10u32, 10u32);
        let gray: Vec<u8> = (0..100).map(|i| i as u8).collect();
        let r = Rect {
            x: 0.2,
            y: 0.3,
            width: 0.3,
            height: 0.2,
        };
        let (c, cw, ch) = crop_scaled(&gray, w, h, r, 1);
        assert_eq!((cw, ch), (3, 2));
        assert_eq!(c, vec![32, 33, 34, 42, 43, 44]);
        let (c2, cw2, ch2) = crop_scaled(&gray, w, h, r, 2);
        assert_eq!((cw2, ch2), (6, 4));
        assert_eq!(c2[0], 32);
        assert_eq!(c2[cw2 as usize * 3 + 5], 44);
        // a region partly outside the image is clipped, not a panic
        let edge = Rect {
            x: 0.9,
            y: 0.9,
            width: 0.5,
            height: 0.5,
        };
        assert_eq!(crop_scaled(&gray, w, h, edge, 3).1, 3);
    }

    #[test]
    fn signature_sees_changes() {
        let a = vec![50u8; 320 * 240];
        let mut b = a.clone();
        for v in &mut b[..320 * 120] {
            *v = 200;
        }
        let (sa, sb) = (signature(&a, 320, 240), signature(&b, 320, 240));
        assert_eq!(signature_distance(&sa, &sa), 0.0);
        assert!(signature_distance(&sa, &sb) > 50.0);
    }

    const TSV: &str = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext
1\t1\t0\t0\t0\t0\t0\t0\t1000\t500\t-1\t
5\t1\t1\t1\t1\t1\t100\t50\t200\t40\t96.0\tTervetuloa
5\t1\t1\t1\t1\t2\t320\t50\t180\t40\t95.0\tkaup-
5\t1\t1\t1\t2\t1\t100\t100\t120\t40\t94.0\tpaan
5\t1\t2\t1\t1\t1\t600\t300\t60\t20\t20.0\t~=~
5\t1\t3\t1\t1\t1\t600\t400\t100\t30\t91.0\tALE
5\t1\t3\t1\t1\t2\t710\t400\t90\t30\t90.0\t-30%
";

    #[test]
    fn tsv_words_group_into_blocks() {
        let words = parse_tsv(TSV);
        assert_eq!(words.len(), 6);
        let blocks = group_blocks(&words, 1000, 500);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].text, "Tervetuloa kauppaan");
        assert_eq!(blocks[0].lines, 2);
        assert!(close(
            blocks[0].rect,
            Rect {
                x: 0.1,
                y: 0.1,
                width: 0.4,
                height: 0.18
            }
        ));
        assert_eq!(blocks[1].text, "ALE -30%");
    }

    #[test]
    fn noise_only_blocks_are_dropped() {
        let tsv = "h\n5\t1\t1\t1\t1\t1\t0\t0\t10\t10\t90\tab\n5\t1\t2\t1\t1\t1\t0\t0\t10\t10\t30\tLowConfidence\n";
        assert!(group_blocks(&parse_tsv(tsv), 100, 100).is_empty());
    }

    #[test]
    fn noise_is_told_from_words() {
        assert!(!looks_like_words("4 a väk N a a 5. i e ä 5 a 4 K 4"));
        assert!(!looks_like_words("un a"));
        assert!(looks_like_words("TASTY!"));
        assert!(looks_like_words("Pumpakärnor har en mjuk nötsmak"));
        assert!(looks_like_words("Aukioloajat: ma-pe 8-21, la 9-18"));
    }

    #[test]
    fn caps_and_language_hints() {
        assert!(all_caps("50μg IMMUNITEETIN TUEKSI"));
        assert!(!all_caps("D-vitamiini"));
        assert!(!all_caps("50 %"));
        assert!(all_caps("TASTY! 200 ml"));
        assert!(!all_caps("Made in GERMANY"));
        assert!(!enough_for_language("VIDA"));
        assert!(!enough_for_language("D-vitamiini"));
        assert!(enough_for_language("IMMUNITEETIN TUEKSI"));
    }

    #[test]
    fn font_size_fits_the_box() {
        let text = "Remember to bring your shopping cart with you";
        let (w, h) = (300.0, 60.0);
        let s = fit_font_size(text, w, h, 8.0, 60.0);
        let per_line = (w / (0.52 * s)).floor() as usize;
        assert!(wrapped_lines(text, per_line) as f32 * 1.25 * s <= h + 0.01);
        assert!(s > 8.0);
        assert_eq!(fit_font_size("x", 1000.0, 1000.0, 8.0, 40.0), 40.0);
        assert_eq!(fit_font_size(&"long ".repeat(200), 50.0, 10.0, 11.0, 40.0), 11.0);
    }

    #[test]
    fn wrapping_counts_lines() {
        assert_eq!(wrapped_lines("aa bb cc", 5), 2);
        assert_eq!(wrapped_lines("aaaaaaaaaa", 4), 3);
        assert_eq!(wrapped_lines("", 4), 1);
    }

    #[test]
    fn overlapping_boxes_are_pushed_apart() {
        let rects = [
            Rect {
                x: 0.0,
                y: 0.5,
                width: 0.5,
                height: 0.2,
            },
            Rect {
                x: 0.1,
                y: 0.1,
                width: 0.5,
                height: 0.5,
            },
            Rect {
                x: 0.8,
                y: 0.55,
                width: 0.1,
                height: 0.1,
            },
        ];
        let out = resolve_overlaps(&rects, 0.01);
        for i in 0..out.len() {
            for j in 0..out.len() {
                if i != j {
                    assert!(!out[i].intersects(&out[j]), "{i} {j}: {out:?}");
                }
            }
        }
        // the topmost box and the one beside the others stay where they were
        assert!(close(out[1], rects[1]));
        assert!(close(out[2], rects[2]));
        assert!((out[0].y - 0.61).abs() < 1e-5);
    }
}
