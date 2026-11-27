// SPDX-License-Identifier: GPL-3.0-only

//! Pixel format mapping between libcamera DRM fourcc and internal PixelFormat types.

use crate::backends::camera::types::PixelFormat;
use drm_fourcc::DrmFourcc;
use tracing::debug;

/// Map libcamera PixelFormat (DRM fourcc) to our PixelFormat enum
///
/// DRM fourcc names describe MSB-to-LSB bit order in a 32-bit word.
/// On little-endian (ARM, x86), the memory byte order is reversed:
///   DRM ABGR8888 → memory R,G,B,A → PixelFormat::RGBA
///   DRM ARGB8888 → memory B,G,R,A → PixelFormat::BGRA
///   DRM RGBA8888 → memory A,B,G,R → PixelFormat::ABGR
pub(crate) fn map_pixel_format(pf: libcamera::pixel_format::PixelFormat) -> Option<PixelFormat> {
    match DrmFourcc::try_from(pf.fourcc()) {
        Ok(DrmFourcc::Abgr8888) | Ok(DrmFourcc::Xbgr8888) => Some(PixelFormat::RGBA),
        Ok(DrmFourcc::Argb8888) | Ok(DrmFourcc::Xrgb8888) => Some(PixelFormat::BGRA),
        Ok(DrmFourcc::Rgba8888) => Some(PixelFormat::ABGR),
        Ok(DrmFourcc::Nv12) => Some(PixelFormat::NV12),
        Ok(DrmFourcc::Nv21) => Some(PixelFormat::NV21),
        Ok(DrmFourcc::Yuv420) => Some(PixelFormat::I420),
        Ok(DrmFourcc::Yuyv) => Some(PixelFormat::YUYV),
        Ok(DrmFourcc::Uyvy) => Some(PixelFormat::UYVY),
        Ok(DrmFourcc::Yvyu) => Some(PixelFormat::YVYU),
        Ok(DrmFourcc::Vyuy) => Some(PixelFormat::VYUY),
        Ok(DrmFourcc::Rgb888) | Ok(DrmFourcc::Bgr888) => Some(PixelFormat::RGB24),
        // Single-channel 8-bit luma (DRM R8 ≡ V4L2 GREY / Y8). Used by IR and
        // monochrome sensors — e.g. the laptop "Integrated I" face-auth camera
        // that surfaces alongside the regular RGB webcam. Issue #406.
        Ok(DrmFourcc::R8) => Some(PixelFormat::Gray8),
        _ => map_grayscale_or_bayer_format(pf),
    }
}

/// Layout of a monochrome format with more than 8 bits per pixel. Such a
/// stream (for example from an IR sensor, which the software ISP passes
/// through unprocessed) is unpacked to `Gray8` before use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MonoLayout {
    /// MIPI CSI-2 packed 10 bit: 4 pixels in 5 bytes, MSBs first
    Csi2Packed10,
    /// MIPI CSI-2 packed 12 bit: 2 pixels in 3 bytes, MSBs first
    Csi2Packed12,
    /// Little endian 16 bit containers holding `bits` significant bits
    Unpacked { bits: u32 },
}

/// Detect monochrome formats deeper than 8 bits (libcamera R10, R10_CSI2P,
/// R12, R12_CSI2P, R16).
///
/// Matches libcamera's own format name: `PixelFormat::info()` relies on a
/// table in libcamera-rs that does not know the CSI-2 packed mono formats.
pub(crate) fn mono_layout(pf: libcamera::pixel_format::PixelFormat) -> Option<MonoLayout> {
    match pf.to_string().as_str() {
        "R10_CSI2P" => Some(MonoLayout::Csi2Packed10),
        "R12_CSI2P" => Some(MonoLayout::Csi2Packed12),
        "R10" => Some(MonoLayout::Unpacked { bits: 10 }),
        "R12" => Some(MonoLayout::Unpacked { bits: 12 }),
        "R16" => Some(MonoLayout::Unpacked { bits: 16 }),
        _ => None,
    }
}

/// Unpack a deep monochrome frame to 8 bit grey (the 8 most significant
/// bits), with a stride of `width`. Returns None if `src` is too short for
/// the given geometry.
pub(crate) fn unpack_mono_to_gray8(
    src: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    layout: MonoLayout,
) -> Option<Vec<u8>> {
    let row_bytes = match layout {
        MonoLayout::Csi2Packed10 => width.div_ceil(4) * 5,
        MonoLayout::Csi2Packed12 => width.div_ceil(2) * 3,
        MonoLayout::Unpacked { .. } => width * 2,
    };
    if width == 0
        || height == 0
        || stride < row_bytes
        || src.len() < stride * (height - 1) + row_bytes
    {
        return None;
    }

    let mut out = Vec::with_capacity(width * height);
    for row in src.chunks(stride).take(height) {
        let row_start = out.len();
        match layout {
            MonoLayout::Csi2Packed10 => {
                for group in row[..row_bytes].chunks_exact(5) {
                    out.extend_from_slice(&group[..4]);
                }
            }
            MonoLayout::Csi2Packed12 => {
                for group in row[..row_bytes].chunks_exact(3) {
                    out.extend_from_slice(&group[..2]);
                }
            }
            MonoLayout::Unpacked { bits } => {
                let shift = bits.saturating_sub(8);
                for px in row[..row_bytes].chunks_exact(2) {
                    let value = u16::from_le_bytes([px[0], px[1]]) >> shift;
                    out.push(value.min(255) as u8);
                }
            }
        }
        // Packed groups can cover a few pixels past the width.
        out.truncate(row_start + width);
    }
    (out.len() == width * height).then_some(out)
}

/// Fallback for formats `DrmFourcc::try_from` didn't recognise — covers V4L2
/// grayscale fourccs ("GREY", "Y8  ") that aren't part of the DRM table, plus
/// all Bayer variants.
fn map_grayscale_or_bayer_format(pf: libcamera::pixel_format::PixelFormat) -> Option<PixelFormat> {
    let bytes = pf.fourcc().to_le_bytes();
    match &bytes {
        b"GREY" | b"Y8  " => return Some(PixelFormat::Gray8),
        _ => {}
    }
    map_bayer_format(pf)
}

/// Map Bayer pixel formats from fourcc bytes or format info
fn map_bayer_format(pf: libcamera::pixel_format::PixelFormat) -> Option<PixelFormat> {
    // Use format info name as the most reliable approach
    if let Some(info) = pf.info() {
        let name = info.name.to_lowercase();
        if name.contains("rggb") {
            return Some(PixelFormat::BayerRGGB);
        } else if name.contains("bggr") {
            return Some(PixelFormat::BayerBGGR);
        } else if name.contains("grbg") {
            return Some(PixelFormat::BayerGRBG);
        } else if name.contains("gbrg") {
            return Some(PixelFormat::BayerGBRG);
        }
    }

    // Fallback: check raw fourcc bytes for common patterns
    let bytes = pf.fourcc().to_le_bytes();
    match &bytes {
        [b'R', b'G', ..] => Some(PixelFormat::BayerRGGB),
        [b'B', b'G', ..] => Some(PixelFormat::BayerBGGR),
        [b'G', b'R', ..] => Some(PixelFormat::BayerGRBG),
        [b'G', b'B', ..] => Some(PixelFormat::BayerGBRG),
        // CSI-2 packed formats: pRAA = SRGGB10_CSI2P, etc.
        [b'p', b'R', ..] => Some(PixelFormat::BayerRGGB),
        [b'p', b'B', ..] => Some(PixelFormat::BayerBGGR),
        [b'p', b'g', ..] => Some(PixelFormat::BayerGRBG),
        [b'p', b'G', ..] => Some(PixelFormat::BayerGBRG),
        _ => {
            debug!(
                fourcc = format!("0x{:08x}", pf.fourcc()),
                bytes = ?bytes,
                "Unknown pixel format"
            );
            None
        }
    }
}

/// Get a human-readable name for a libcamera pixel format
pub(crate) fn pixel_format_name(pf: libcamera::pixel_format::PixelFormat) -> String {
    if let Some(info) = pf.info() {
        return info.name.clone();
    }
    if let Ok(drm) = DrmFourcc::try_from(pf.fourcc()) {
        return format!("{:?}", drm);
    }
    // Decode fourcc bytes as ASCII, map Bayer fourccs to canonical names
    let bytes = pf.fourcc().to_le_bytes();
    if bytes.iter().all(|b| b.is_ascii_graphic()) {
        let fourcc_str: String = bytes.iter().map(|&b| b as char).collect();
        return v4l2_bayer_fourcc_name(&fourcc_str).unwrap_or(fourcc_str);
    }
    format!("0x{:08x}", pf.fourcc())
}

/// Check if a libcamera pixel format is a Bayer (raw) format
pub(crate) fn is_bayer_format(pf: libcamera::pixel_format::PixelFormat) -> bool {
    if let Some(info) = pf.info() {
        matches!(
            info.colour_encoding,
            libcamera::pixel_format::ColourEncoding::Raw
        )
    } else {
        // Fallback: check fourcc bytes for common Bayer patterns
        let bytes = pf.fourcc().to_le_bytes();
        matches!(
            &bytes,
            [b'R', b'G', ..]
                | [b'B', b'G', ..]
                | [b'G', b'R', ..]
                | [b'G', b'B', ..]
                | [b'p', b'R', ..]
                | [b'p', b'B', ..]
                | [b'p', b'g', ..]
                | [b'p', b'G', ..]
        )
    }
}

/// Map V4L2 Bayer fourcc strings to libcamera-style canonical names
fn v4l2_bayer_fourcc_name(fourcc: &str) -> Option<String> {
    let name = match fourcc {
        // 10-bit unpacked
        "RG10" => "SRGGB10",
        "BG10" => "SBGGR10",
        "GR10" => "SGRBG10",
        "GB10" => "SGBRG10",
        // 10-bit CSI-2 packed
        "pRAA" => "SRGGB10_CSI2P",
        "pBAA" => "SBGGR10_CSI2P",
        "pgAA" => "SGRBG10_CSI2P",
        "pGAA" => "SGBRG10_CSI2P",
        // 12-bit unpacked
        "RG12" => "SRGGB12",
        "BG12" => "SBGGR12",
        "GR12" => "SGRBG12",
        "GB12" => "SGBRG12",
        // 12-bit CSI-2 packed
        "pRCC" => "SRGGB12_CSI2P",
        "pBCC" => "SBGGR12_CSI2P",
        "pgCC" => "SGRBG12_CSI2P",
        "pGCC" => "SGBRG12_CSI2P",
        // 8-bit
        "RGGB" => "SRGGB8",
        "BGGR" => "SBGGR8",
        "GRBG" => "SGRBG8",
        "GBRG" => "SGBRG8",
        // 16-bit
        "RG16" => "SRGGB16",
        "BG16" => "SBGGR16",
        "GR16" => "SGRBG16",
        "GB16" => "SGBRG16",
        _ => return None,
    };
    Some(name.to_string())
}

#[cfg(test)]
mod tests {
    use super::{MonoLayout, unpack_mono_to_gray8};

    #[test]
    fn csi2_packed10_keeps_msbs_and_drops_stride_padding() {
        // 6 pixels per row: two 5 byte groups (8 pixels) plus 2 padding bytes.
        let row = [1, 2, 3, 4, 0xff, 5, 6, 7, 8, 0xff, 0xee, 0xee];
        let src = [row, row].concat();
        let out = unpack_mono_to_gray8(&src, 6, 2, 12, MonoLayout::Csi2Packed10).unwrap();
        assert_eq!(out, [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn csi2_packed12_keeps_msbs() {
        let src = [10, 20, 0xff, 30, 40, 0xff];
        let out = unpack_mono_to_gray8(&src, 4, 1, 6, MonoLayout::Csi2Packed12).unwrap();
        assert_eq!(out, [10, 20, 30, 40]);
    }

    #[test]
    fn unpacked_10bit_shifts_to_8bit() {
        // 1023 -> 255, 512 -> 128, 4 -> 1
        let src = [0xff, 0x03, 0x00, 0x02, 0x04, 0x00];
        let out = unpack_mono_to_gray8(&src, 3, 1, 6, MonoLayout::Unpacked { bits: 10 }).unwrap();
        assert_eq!(out, [255, 128, 1]);
    }

    #[test]
    fn short_buffer_is_rejected() {
        let src = [0u8; 9];
        assert!(unpack_mono_to_gray8(&src, 8, 2, 10, MonoLayout::Csi2Packed10).is_none());
    }
}
