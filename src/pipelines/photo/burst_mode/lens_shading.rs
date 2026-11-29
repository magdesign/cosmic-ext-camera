// SPDX-License-Identifier: GPL-3.0-only

//! Lens shading correction for the RAW (Bayer) burst pipeline.
//!
//! Photos from the processed stream get libcamera's lens shading correction
//! (LSC) in the software ISP; RAW frames do not, so burst photos were darker
//! and differently tinted towards the corners. This applies the same tables
//! the software ISP uses: the `Lsc` algorithm (`type: table`) of the sensor's
//! tuning file, a grid of per-colour gains (gain * 64, as UQ2.6) over the
//! sensor, interpolated linearly between the sets by colour temperature.
//!
//! The grid spans the whole sensor (grid point i at i / (n - 1)), which is
//! where the calibration belongs. libcamera's GPU debayer stretches the same
//! grid over the region it outputs instead, the first 2520 rows of the IMX363
//! for the 16:10 preview, so single photos are slightly off vertically.

use super::bayer_planes::BayerPlanes;
use std::path::{Path, PathBuf};

/// One gain table set for one colour temperature.
#[derive(Debug, Clone, PartialEq)]
struct LscSet {
    ct: u32,
    r: Vec<f32>,
    g: Vec<f32>,
    b: Vec<f32>,
}

/// Per-colour gain grids, `grid` x `grid` points over the sensor.
#[derive(Debug, Clone, PartialEq)]
pub struct LensShading {
    grid: usize,
    r: Vec<f32>,
    g: Vec<f32>,
    b: Vec<f32>,
}

/// Table value (UQ2.6, as uploaded to the software ISP's texture) to gain.
/// The shader reads byte / 255 and multiplies by 4.
fn table_gain(value: f32) -> f32 {
    value * 4.0 / 255.0
}

fn indent(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

/// Parse the `Lsc` sets of a libcamera software ISP tuning file.
///
/// Only the subset of YAML these files use: block mappings and flow
/// sequences of numbers, possibly over several lines.
fn parse_lsc_sets(text: &str) -> Option<Vec<LscSet>> {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.iter().position(|l| l.trim() == "- Lsc:")?;
    let algo_indent = indent(lines[start]);
    let mut sets: Vec<LscSet> = Vec::new();
    let mut i = start + 1;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if !trimmed.is_empty() && !trimmed.starts_with('#') && indent(line) <= algo_indent {
            break; // Next algorithm
        }
        if let Some(kind) = trimmed.strip_prefix("type:")
            && kind.trim() != "table"
        {
            return None;
        }
        if let Some(ct) = trimmed.strip_prefix("- ct:") {
            sets.push(LscSet {
                ct: ct.trim().parse().ok()?,
                r: Vec::new(),
                g: Vec::new(),
                b: Vec::new(),
            });
        } else if let Some((key, rest)) = trimmed.split_once(':')
            && matches!(key, "r" | "g" | "b")
            && rest.trim_start().starts_with('[')
        {
            // Collect the flow sequence up to its closing bracket.
            let mut list = rest.trim().to_string();
            while !list.contains(']') {
                i += 1;
                list.push(' ');
                list.push_str(lines.get(i)?.trim());
            }
            let inner = list.split_once('[')?.1.split_once(']')?.0;
            let values: Vec<f32> = inner
                .split(',')
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(|v| v.parse::<f32>().ok().map(table_gain))
                .collect::<Option<_>>()?;
            let set = sets.last_mut()?;
            match key {
                "r" => set.r = values,
                "g" => set.g = values,
                _ => set.b = values,
            }
        }
        i += 1;
    }
    if sets.is_empty() {
        return None;
    }
    let len = sets[0].r.len();
    let grid = (len as f64).sqrt().round() as usize;
    let complete = |s: &LscSet| s.r.len() == len && s.g.len() == len && s.b.len() == len;
    if grid < 2 || grid * grid != len || !sets.iter().all(complete) {
        return None;
    }
    sets.sort_by_key(|s| s.ct);
    Some(sets)
}

impl LensShading {
    /// Gains for colour temperature `ct` (the nearest set outside the
    /// calibrated range, linear interpolation inside, like libcamera).
    pub fn from_tuning(text: &str, ct: Option<u32>) -> Option<Self> {
        let sets = parse_lsc_sets(text)?;
        let grid = (sets[0].r.len() as f64).sqrt().round() as usize;
        let ct = ct.unwrap_or(5000);
        let upper = sets.iter().position(|s| s.ct >= ct);
        let (a, b, t) = match upper {
            None => (sets.len() - 1, sets.len() - 1, 0.0),
            Some(0) => (0, 0, 0.0),
            Some(u) => {
                let (lo, hi) = (&sets[u - 1], &sets[u]);
                (u - 1, u, (ct - lo.ct) as f32 / (hi.ct - lo.ct) as f32)
            }
        };
        let mix = |x: &[f32], y: &[f32]| -> Vec<f32> {
            x.iter().zip(y).map(|(p, q)| p + (q - p) * t).collect()
        };
        Some(Self {
            grid,
            r: mix(&sets[a].r, &sets[b].r),
            g: mix(&sets[a].g, &sets[b].g),
            b: mix(&sets[a].b, &sets[b].b),
        })
    }

    /// Tuning file directories, searched like libcamera's IPA does.
    fn tuning_dirs() -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = std::env::var("LIBCAMERA_IPA_CONFIG_PATH")
            .map(|paths| {
                paths
                    .split(':')
                    .filter(|p| !p.is_empty())
                    .map(|p| Path::new(p).join("softisp"))
                    .collect()
            })
            .unwrap_or_default();
        dirs.push("/usr/share/libcamera/ipa/softisp".into());
        dirs.push("/usr/local/share/libcamera/ipa/softisp".into());
        dirs
    }

    /// Load the tables for a sensor, e.g. "sony,imx363" or "imx363".
    pub fn for_sensor(sensor_model: &str, ct: Option<u32>) -> Option<Self> {
        let name = sensor_model
            .rsplit(',')
            .next()?
            .trim()
            .to_ascii_lowercase();
        if name.is_empty() || name.contains('/') {
            return None;
        }
        Self::tuning_dirs().into_iter().find_map(|dir| {
            let text = std::fs::read_to_string(dir.join(format!("{name}.yaml"))).ok()?;
            Self::from_tuning(&text, ct)
        })
    }

    /// Interpolation position along one axis for a sensor coordinate.
    fn axis(&self, pos: f32, size: u32) -> (usize, usize, f32) {
        let span = (self.grid - 1) as f32;
        let g = (pos / (size.max(2) - 1) as f32 * span).clamp(0.0, span);
        let i0 = (g.floor() as usize).min(self.grid - 2);
        (i0, i0 + 1, g - i0 as f32)
    }

    /// Multiply black-normalized Bayer planes of a `full_w` x `full_h` sensor
    /// image by the gains, clipping at sensor white as the software ISP does.
    pub(crate) fn apply(&self, planes: &mut BayerPlanes, full_w: u32, full_h: u32) {
        let (w, h) = (planes.width as usize, planes.height as usize);
        // Each plane pixel is one 2x2 CFA quad; sample at the quad centre.
        let cols: Vec<_> = (0..w)
            .map(|x| self.axis(2.0 * x as f32 + 0.5, full_w))
            .collect();
        let n = self.grid;
        let sample = |table: &[f32], (y0, y1, fy): (usize, usize, f32), (x0, x1, fx): (usize, usize, f32)| {
            let top = table[y0 * n + x0] * (1.0 - fx) + table[y0 * n + x1] * fx;
            let bottom = table[y1 * n + x0] * (1.0 - fx) + table[y1 * n + x1] * fx;
            top * (1.0 - fy) + bottom * fy
        };
        for y in 0..h {
            let row = self.axis(2.0 * y as f32 + 0.5, full_h);
            let line = &mut planes.data[y * w * 4..(y + 1) * w * 4];
            for (x, px) in line.chunks_exact_mut(4).enumerate() {
                let col = cols[x];
                let (gr, gg, gb) = (
                    sample(&self.r, row, col),
                    sample(&self.g, row, col),
                    sample(&self.b, row, col),
                );
                // RGBA = R, Gr, B, Gb
                px[0] = (px[0] * gr).min(1.0);
                px[1] = (px[1] * gg).min(1.0);
                px[2] = (px[2] * gb).min(1.0);
                px[3] = (px[3] * gg).min(1.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TUNING: &str = "version: 1
algorithms:
  - BlackLevel:
  - Lsc:
      type: table
      sets:
        - ct: 3000
          r: [ 128, 64,
               64, 64 ]
          g: [ 64, 64, 64, 64 ]
          b: [ 64, 64, 64, 255 ]
        - ct: 6000
          r: [ 192, 64, 64, 64 ]
          g: [ 64, 64, 64, 64 ]
          b: [ 64, 64, 64, 64 ]
  - Ccm:
      ccms:
        - ct: 5000
          r: [ 1, 2, 3 ]
";

    #[test]
    fn parses_sets_and_stops_at_the_next_algorithm() {
        let sets = parse_lsc_sets(TUNING).unwrap();
        assert_eq!(sets.len(), 2);
        assert_eq!(sets[0].ct, 3000);
        assert_eq!(sets[0].r, vec![table_gain(128.0), table_gain(64.0), table_gain(64.0), table_gain(64.0)]);
        assert!((table_gain(64.0) - 1.0039).abs() < 1e-3);
    }

    #[test]
    fn interpolates_and_clamps_colour_temperature() {
        let mid = LensShading::from_tuning(TUNING, Some(4500)).unwrap();
        assert!((mid.r[0] - table_gain(160.0)).abs() < 1e-5);
        let cold = LensShading::from_tuning(TUNING, Some(9000)).unwrap();
        assert!((cold.r[0] - table_gain(192.0)).abs() < 1e-5);
        let warm = LensShading::from_tuning(TUNING, Some(2000)).unwrap();
        assert!((warm.b[3] - table_gain(255.0)).abs() < 1e-5);
    }

    #[test]
    fn non_table_lsc_is_ignored() {
        assert!(LensShading::from_tuning(&TUNING.replace("type: table", "type: polynomial"), None).is_none());
        assert!(LensShading::from_tuning("algorithms:\n  - Awb:\n", None).is_none());
    }

    #[test]
    fn applies_gains_over_the_whole_sensor_and_clips_at_white() {
        let lsc = LensShading::from_tuning(TUNING, Some(3000)).unwrap();
        // 2x2 grid: red gain 2 at the top-left corner, 1 elsewhere.
        let mut planes = BayerPlanes {
            data: vec![0.25; 2 * 2 * 4],
            width: 2,
            height: 2,
            colour_gains: None,
            colour_correction_matrix: None,
            bit_depth: 10,
            pattern: 0,
        };
        planes.data[0] = 0.6;
        lsc.apply(&mut planes, 4, 4);
        // Top-left quad centre (0.5, 0.5) of a 4x4 sensor: 1/6 of the way.
        let expected_r = 0.6 * (table_gain(128.0) * (5.0 / 6.0) * (5.0 / 6.0)
            + table_gain(64.0) * (1.0 - (5.0 / 6.0) * (5.0 / 6.0)));
        assert!((planes.data[0] - expected_r).abs() < 1e-5, "{}", planes.data[0]);
        // Bottom-right blue gain ~4 clips at white.
        let br = (1 * 2 + 1) * 4;
        assert!(planes.data[br + 2] > 0.25 && planes.data[br + 2] <= 1.0);
        // Greens use the green table on both sites.
        assert!((planes.data[1] - planes.data[3]).abs() < 1e-6);
    }
}
