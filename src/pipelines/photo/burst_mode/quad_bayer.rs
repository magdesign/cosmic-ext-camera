// SPDX-License-Identifier: GPL-3.0-only

//! Quad Bayer sensors in the RAW burst pipeline.
//!
//! On a Quad Bayer sensor every colour filter covers a 2x2 block of pixels,
//! so the colour pattern repeats every 4x4 pixels, not every 2x2. The kernel
//! has no format for that and reports the frames as plain Bayer (RGGB, ...).
//! Read as Bayer, every "colour" is a mix of all three, and the white balance
//! gains then turn the grey result magenta.
//!
//! libcamera's software ISP knows these sensors (its sensor CFA layout table)
//! and adds up each 2x2 block into one pixel before the debayer. This does
//! the same for RAW frames: the result is a real Bayer frame of half the
//! width and height, with the same colour order, which the burst pipeline
//! takes as it is.

use crate::backends::camera::types::{CameraFrame, FrameData, RawLayout};

/// Whether the sensor (e.g. "sony,imx371" or "imx371") has a Quad Bayer
/// colour filter. The same sensors as in libcamera's sensor CFA layout table.
pub fn is_quad_bayer_sensor(sensor_model: &str) -> bool {
    let name = sensor_model
        .rsplit(',')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    matches!(name.as_str(), "imx371")
}

/// Read one row of `width` RAW samples into `out`.
fn unpack_row(row: &[u8], layout: RawLayout, width: usize, out: &mut [u16]) {
    match layout {
        RawLayout::Csi2 { bits: 10 } => {
            // 4 pixels in 5 bytes: the top 8 bits each, then 2 low bits each
            for (group, px) in row.chunks_exact(5).zip(out.chunks_exact_mut(4)) {
                let low = group[4];
                for i in 0..4 {
                    px[i] = (u16::from(group[i]) << 2) | u16::from((low >> (2 * i)) & 3);
                }
            }
        }
        RawLayout::Csi2 { bits: 12 } => {
            // 2 pixels in 3 bytes: the top 8 bits each, then 4 low bits each
            for (group, px) in row.chunks_exact(3).zip(out.chunks_exact_mut(2)) {
                px[0] = (u16::from(group[0]) << 4) | u16::from(group[2] & 0xf);
                px[1] = (u16::from(group[1]) << 4) | u16::from(group[2] >> 4);
            }
        }
        _ => {
            for (bytes, px) in row.chunks_exact(2).zip(out.iter_mut()).take(width) {
                *px = u16::from_le_bytes([bytes[0], bytes[1]]);
            }
        }
    }
}

/// Add up the 2x2 same-colour blocks of a Quad Bayer RAW frame: a Bayer
/// frame of half the size, unpacked, with two more bits per sample.
pub(crate) fn collapse_frame(frame: &CameraFrame) -> Result<CameraFrame, String> {
    if !frame.format.is_bayer() {
        return Err(format!("Quad Bayer: expected a RAW frame, got {:?}", frame.format));
    }
    let layout = frame
        .libcamera_metadata
        .as_ref()
        .and_then(|m| m.raw_layout)
        .ok_or("Quad Bayer: unknown RAW packing")?;
    let (bits, row_bytes) = match layout {
        RawLayout::Csi2 { bits: 10 } => (10, frame.width as usize / 4 * 5),
        RawLayout::Csi2 { bits: 12 } => (12, frame.width as usize / 2 * 3),
        RawLayout::Unpacked16 { bits } if (8..=14).contains(&bits) => {
            (bits, frame.width as usize * 2)
        }
        other => return Err(format!("Quad Bayer: unsupported RAW packing {other:?}")),
    };
    let (width, height) = (frame.width as usize, frame.height as usize);
    if width < 4 || height < 4 || width % 4 != 0 || height % 4 != 0 {
        return Err("Quad Bayer: dimensions must be multiples of 4".into());
    }
    let stride = frame.stride as usize;
    let data: &[u8] = frame.data.as_ref();
    if stride < row_bytes || data.len() < stride * (height - 1) + row_bytes {
        return Err("Quad Bayer: RAW buffer is too small".into());
    }

    // The sum of four samples, scaled so that four times the input maximum
    // is exactly the output maximum.
    let in_max = (1u32 << bits) - 1;
    let out_bits = bits + 2;
    let out_max = (1u32 << out_bits) - 1;
    let (out_w, out_h) = (width / 2, height / 2);
    let mut out = vec![0u8; out_w * out_h * 2];
    let mut top = vec![0u16; width];
    let mut bottom = vec![0u16; width];
    for (y, out_row) in out.chunks_exact_mut(out_w * 2).enumerate() {
        let offset = 2 * y * stride;
        unpack_row(&data[offset..offset + row_bytes], layout, width, &mut top);
        let offset = offset + stride;
        unpack_row(&data[offset..offset + row_bytes], layout, width, &mut bottom);
        for (x, px) in out_row.chunks_exact_mut(2).enumerate() {
            let sum = u32::from(top[2 * x])
                + u32::from(top[2 * x + 1])
                + u32::from(bottom[2 * x])
                + u32::from(bottom[2 * x + 1]);
            let value = (sum * out_max + 2 * in_max) / (4 * in_max);
            px.copy_from_slice(&(value.min(out_max) as u16).to_le_bytes());
        }
    }

    let mut metadata = frame.libcamera_metadata.clone();
    if let Some(meta) = metadata.as_mut() {
        meta.raw_layout = Some(RawLayout::Unpacked16 { bits: out_bits });
    }
    Ok(CameraFrame {
        width: out_w as u32,
        height: out_h as u32,
        data: FrameData::from_owned_vec(out),
        format: frame.format,
        stride: (out_w * 2) as u32,
        yuv_planes: None,
        captured_at: frame.captured_at,
        sensor_timestamp_ns: frame.sensor_timestamp_ns,
        libcamera_metadata: metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::camera::types::{FrameMetadata, PixelFormat};
    use std::time::Instant;

    fn frame(width: u32, height: u32, stride: u32, layout: RawLayout, data: Vec<u8>) -> CameraFrame {
        CameraFrame {
            width,
            height,
            data: FrameData::from_owned_vec(data),
            format: PixelFormat::BayerRGGB,
            stride,
            yuv_planes: None,
            captured_at: Instant::now(),
            sensor_timestamp_ns: None,
            libcamera_metadata: Some(FrameMetadata {
                raw_layout: Some(layout),
                ..Default::default()
            }),
        }
    }

    fn samples(frame: &CameraFrame) -> Vec<u16> {
        let data: &[u8] = frame.data.as_ref();
        data.chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect()
    }

    #[test]
    fn sensor_names() {
        assert!(is_quad_bayer_sensor("sony,imx371"));
        assert!(is_quad_bayer_sensor("IMX371"));
        assert!(!is_quad_bayer_sensor("sony,imx363"));
        assert!(!is_quad_bayer_sensor(""));
    }

    #[test]
    fn blocks_become_bayer_pixels() {
        // One 4x4 tile, 10 bit in 16: R block 100, G blocks 200, B block 50
        let tile: [u16; 16] = [
            100, 100, 200, 200, 100, 100, 200, 200, 200, 200, 50, 50, 200, 200, 50, 50,
        ];
        let data = tile.iter().flat_map(|v| v.to_le_bytes()).collect();
        let input = frame(4, 4, 8, RawLayout::Unpacked16 { bits: 10 }, data);
        let out = collapse_frame(&input).unwrap();
        assert_eq!((out.width, out.height, out.stride), (2, 2, 4));
        assert_eq!(
            out.libcamera_metadata.as_ref().unwrap().raw_layout,
            Some(RawLayout::Unpacked16 { bits: 12 })
        );
        // 4 * v * 4095 / (4 * 1023), rounded
        assert_eq!(samples(&out), vec![400, 801, 801, 200]);
    }

    #[test]
    fn white_stays_white_and_packed_rows_are_read() {
        // CSI-2 RAW10, one 4x4 tile of full-scale pixels, stride with padding
        let mut data = Vec::new();
        for _ in 0..4 {
            data.extend_from_slice(&[0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 0]);
        }
        let input = frame(4, 4, 8, RawLayout::Csi2 { bits: 10 }, data);
        let out = collapse_frame(&input).unwrap();
        assert_eq!(samples(&out), vec![4095; 4]);

        // low bits: pixels 1, 2, 3, 0 in the first row, zero elsewhere
        let mut data = vec![0u8; 32];
        data[4] = 0b00_11_10_01;
        let input = frame(4, 4, 8, RawLayout::Csi2 { bits: 10 }, data);
        let out = collapse_frame(&input).unwrap();
        // (1 + 2) and (3 + 0), each * 4095 / 4092 rounded
        assert_eq!(samples(&out), vec![3, 3, 0, 0]);
    }

    #[test]
    fn bad_input_is_refused() {
        let ok = vec![0u8; 32];
        assert!(collapse_frame(&frame(6, 4, 12, RawLayout::Unpacked16 { bits: 10 }, vec![0; 48])).is_err());
        assert!(collapse_frame(&frame(4, 4, 8, RawLayout::U8, ok.clone())).is_err());
        assert!(collapse_frame(&frame(4, 4, 8, RawLayout::Unpacked16 { bits: 10 }, vec![0; 16])).is_err());
        let mut no_layout = frame(4, 4, 8, RawLayout::Unpacked16 { bits: 10 }, ok);
        no_layout.libcamera_metadata = None;
        assert!(collapse_frame(&no_layout).is_err());
    }
}
