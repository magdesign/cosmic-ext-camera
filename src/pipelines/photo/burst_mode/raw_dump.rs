// SPDX-License-Identifier: GPL-3.0-only

//! Raw burst dumps for offline tuning.
//!
//! A dump directory holds `frame_NNN.raw` (the RAW buffer exactly as captured,
//! including row padding) and `frame_NNN.txt` (`key=value` lines with the
//! geometry and the metadata the Bayer pipeline uses). `camera process
//! burst-mode <dir>` reloads such a directory and runs the same Bayer-domain
//! pipeline as the app, so merge and finishing changes can be compared on
//! identical input.

use crate::backends::camera::types::{
    CameraFrame, FrameData, FrameMetadata, PixelFormat, RawLayout,
};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn format_name(format: PixelFormat) -> Option<&'static str> {
    Some(match format {
        PixelFormat::BayerRGGB => "RGGB",
        PixelFormat::BayerBGGR => "BGGR",
        PixelFormat::BayerGRBG => "GRBG",
        PixelFormat::BayerGBRG => "GBRG",
        _ => return None,
    })
}

fn parse_format(name: &str) -> Option<PixelFormat> {
    Some(match name {
        "RGGB" => PixelFormat::BayerRGGB,
        "BGGR" => PixelFormat::BayerBGGR,
        "GRBG" => PixelFormat::BayerGRBG,
        "GBRG" => PixelFormat::BayerGBRG,
        _ => return None,
    })
}

fn layout_name(layout: RawLayout) -> String {
    match layout {
        RawLayout::U8 => "u8".into(),
        RawLayout::Unpacked16 { bits } => format!("u16:{bits}"),
        RawLayout::Csi2 { bits } => format!("csi2:{bits}"),
    }
}

fn parse_layout(text: &str) -> Option<RawLayout> {
    if text == "u8" {
        return Some(RawLayout::U8);
    }
    let (kind, bits) = text.split_once(':')?;
    let bits = bits.parse().ok()?;
    match kind {
        "u16" => Some(RawLayout::Unpacked16 { bits }),
        "csi2" => Some(RawLayout::Csi2 { bits }),
        _ => None,
    }
}

fn join<T: std::fmt::Display>(values: impl IntoIterator<Item = T>) -> String {
    values
        .into_iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn parse_floats<const N: usize>(text: &str) -> Option<[f32; N]> {
    let values: Vec<f32> = text
        .split(',')
        .map(|v| v.trim().parse().ok())
        .collect::<Option<_>>()?;
    values.try_into().ok()
}

/// Text sidecar for one frame.
fn describe(frame: &CameraFrame) -> Result<String, String> {
    let format = format_name(frame.format).ok_or("Only Bayer frames can be dumped")?;
    let mut text = String::new();
    let _ = writeln!(text, "width={}", frame.width);
    let _ = writeln!(text, "height={}", frame.height);
    let _ = writeln!(text, "stride={}", frame.stride);
    let _ = writeln!(text, "format={format}");
    if let Some(meta) = &frame.libcamera_metadata {
        if let Some(layout) = meta.raw_layout {
            let _ = writeln!(text, "layout={}", layout_name(layout));
        }
        if let Some(v) = meta.black_level {
            let _ = writeln!(text, "black_level={v}");
        }
        if let Some(v) = meta.sensor_black_levels {
            let _ = writeln!(text, "sensor_black_levels={}", join(v));
        }
        if let Some(v) = meta.sensor_white_levels {
            let _ = writeln!(text, "sensor_white_levels={}", join(v));
        }
        if let Some(v) = meta.colour_gains {
            let _ = writeln!(text, "colour_gains={}", join(v));
        }
        if let Some(m) = meta.colour_correction_matrix {
            let _ = writeln!(text, "ccm={}", join(m.iter().flatten()));
        }
        if let Some(v) = meta.exposure_time {
            let _ = writeln!(text, "exposure_time={v}");
        }
        if let Some(v) = meta.analogue_gain {
            let _ = writeln!(text, "analogue_gain={v}");
        }
        if let Some(v) = meta.lens_position {
            let _ = writeln!(text, "lens_position={v}");
        }
        if let Some(v) = meta.colour_temperature {
            let _ = writeln!(text, "colour_temperature={v}");
        }
    }
    Ok(text)
}

/// Write `frames` into `dir` (created if needed), with the sensor model
/// (device tree compatible, e.g. "sony,imx363") and the exposure gain of a
/// burst taken darker than the auto exposure in `info.txt`.
pub fn dump_frames(
    frames: &[Arc<CameraFrame>],
    dir: &Path,
    sensor_model: Option<&str>,
    exposure_gain: f32,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("Failed to create {dir:?}: {e}"))?;
    let mut info = String::new();
    if let Some(model) = sensor_model {
        info.push_str(&format!("sensor_model={model}\n"));
    }
    info.push_str(&format!("exposure_gain={exposure_gain}\n"));
    std::fs::write(dir.join("info.txt"), info)
        .map_err(|e| format!("Failed to write info.txt: {e}"))?;
    for (i, frame) in frames.iter().enumerate() {
        let text = describe(frame)?;
        let base = dir.join(format!("frame_{i:03}"));
        std::fs::write(base.with_extension("raw"), &frame.data[..])
            .and_then(|()| std::fs::write(base.with_extension("txt"), text))
            .map_err(|e| format!("Failed to write frame {i}: {e}"))?;
    }
    Ok(())
}

/// Sensor model recorded with a dump, if any.
pub fn sensor_model(dir: &Path) -> Option<String> {
    std::fs::read_to_string(dir.join("info.txt"))
        .ok()?
        .lines()
        .find_map(|l| l.strip_prefix("sensor_model=").map(str::to_owned))
}

/// Exposure gain recorded with a dump; 1.0 for dumps without one.
pub fn exposure_gain(dir: &Path) -> f32 {
    std::fs::read_to_string(dir.join("info.txt"))
        .ok()
        .and_then(|info| {
            info.lines()
                .find_map(|l| l.strip_prefix("exposure_gain=")?.parse::<f32>().ok())
        })
        .filter(|gain| gain.is_finite() && *gain >= 1.0)
        .unwrap_or(1.0)
}

/// Whether `dir` looks like a raw dump.
pub fn is_dump_dir(dir: &Path) -> bool {
    dir.join("frame_000.raw").is_file() && dir.join("frame_000.txt").is_file()
}

fn parse_frame(text: &str, data: Vec<u8>) -> Result<CameraFrame, String> {
    let mut meta = FrameMetadata::default();
    let (mut width, mut height, mut stride, mut format) = (None, None, None, None);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| format!("Malformed line {line:?}"))?;
        let bad = || format!("Bad value for {key}: {value:?}");
        match key {
            "width" => width = Some(value.parse::<u32>().map_err(|_| bad())?),
            "height" => height = Some(value.parse::<u32>().map_err(|_| bad())?),
            "stride" => stride = Some(value.parse::<u32>().map_err(|_| bad())?),
            "format" => format = Some(parse_format(value).ok_or_else(bad)?),
            "layout" => meta.raw_layout = Some(parse_layout(value).ok_or_else(bad)?),
            "black_level" => meta.black_level = Some(value.parse().map_err(|_| bad())?),
            "sensor_black_levels" => {
                meta.sensor_black_levels = Some(parse_floats(value).ok_or_else(bad)?)
            }
            "sensor_white_levels" => {
                meta.sensor_white_levels = Some(parse_floats(value).ok_or_else(bad)?)
            }
            "colour_gains" => meta.colour_gains = Some(parse_floats(value).ok_or_else(bad)?),
            "ccm" => {
                let m: [f32; 9] = parse_floats(value).ok_or_else(bad)?;
                meta.colour_correction_matrix =
                    Some([[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]]);
            }
            "exposure_time" => meta.exposure_time = Some(value.parse().map_err(|_| bad())?),
            "analogue_gain" => meta.analogue_gain = Some(value.parse().map_err(|_| bad())?),
            "lens_position" => meta.lens_position = Some(value.parse().map_err(|_| bad())?),
            "colour_temperature" => {
                meta.colour_temperature = Some(value.parse().map_err(|_| bad())?)
            }
            _ => {} // Unknown keys are ignored so dumps stay readable by newer builds.
        }
    }
    let (width, height, stride, format) = match (width, height, stride, format) {
        (Some(w), Some(h), Some(s), Some(f)) => (w, h, s, f),
        _ => return Err("Missing width, height, stride or format".into()),
    };
    if (data.len() as u64) < u64::from(stride) * u64::from(height) {
        return Err("RAW data shorter than stride * height".into());
    }
    Ok(CameraFrame {
        width,
        height,
        data: FrameData::from_copied(Arc::from(data.into_boxed_slice())),
        format,
        stride,
        yuv_planes: None,
        captured_at: Instant::now(),
        sensor_timestamp_ns: None,
        libcamera_metadata: Some(meta),
    })
}

/// Load all frames of a dump directory, in frame order.
pub fn load_frames(dir: &Path) -> Result<Vec<Arc<CameraFrame>>, String> {
    let mut frames = Vec::new();
    for i in 0.. {
        let base = dir.join(format!("frame_{i:03}"));
        let (raw, txt) = (base.with_extension("raw"), base.with_extension("txt"));
        if !raw.is_file() {
            break;
        }
        let text = std::fs::read_to_string(&txt).map_err(|e| format!("{txt:?}: {e}"))?;
        let data = std::fs::read(&raw).map_err(|e| format!("{raw:?}: {e}"))?;
        let frame = parse_frame(&text, data).map_err(|e| format!("{txt:?}: {e}"))?;
        frames.push(Arc::new(frame));
    }
    if frames.is_empty() {
        return Err(format!("No frame_000.raw in {dir:?}"));
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dump_round_trips_geometry_and_metadata() {
        let dir = std::env::temp_dir().join(format!("raw-dump-{}", uuid::Uuid::new_v4()));
        let meta = FrameMetadata {
            raw_layout: Some(RawLayout::Csi2 { bits: 10 }),
            black_level: Some(0.0625),
            sensor_black_levels: Some([0.0625; 4]),
            colour_gains: Some([2.1, 1.5]),
            colour_correction_matrix: Some([[1.5, -0.6, 0.1], [-0.1, 1.2, -0.1], [0.0, -0.7, 1.7]]),
            exposure_time: Some(20000),
            analogue_gain: Some(2.5),
            colour_temperature: Some(4800),
            ..Default::default()
        };
        let frame = CameraFrame {
            width: 4,
            height: 2,
            data: FrameData::from_copied(Arc::from(vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])),
            format: PixelFormat::BayerRGGB,
            stride: 6,
            yuv_planes: None,
            captured_at: Instant::now(),
            sensor_timestamp_ns: None,
            libcamera_metadata: Some(meta.clone()),
        };
        dump_frames(&[Arc::new(frame)], &dir, Some("sony,imx363"), 2.5).unwrap();
        assert!(is_dump_dir(&dir));
        assert_eq!(sensor_model(&dir).as_deref(), Some("sony,imx363"));
        assert_eq!(exposure_gain(&dir), 2.5);
        let loaded = load_frames(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(loaded.len(), 1);
        let f = &loaded[0];
        assert_eq!((f.width, f.height, f.stride, f.format), (4, 2, 6, PixelFormat::BayerRGGB));
        assert_eq!(&f.data[..], &[1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        let m = f.libcamera_metadata.as_ref().unwrap();
        assert_eq!(m.raw_layout, meta.raw_layout);
        assert_eq!(m.colour_gains, meta.colour_gains);
        assert_eq!(m.colour_correction_matrix, meta.colour_correction_matrix);
        assert_eq!(m.sensor_black_levels, meta.sensor_black_levels);
        assert_eq!((m.exposure_time, m.analogue_gain), (Some(20000), Some(2.5)));
        assert_eq!(m.colour_temperature, Some(4800));
    }

    #[test]
    fn non_bayer_frames_are_refused() {
        let frame = CameraFrame {
            width: 1,
            height: 1,
            data: FrameData::from_copied(Arc::from(vec![0u8; 4])),
            format: PixelFormat::RGBA,
            stride: 4,
            yuv_planes: None,
            captured_at: Instant::now(),
            sensor_timestamp_ns: None,
            libcamera_metadata: None,
        };
        assert!(describe(&frame).is_err());
    }
}
