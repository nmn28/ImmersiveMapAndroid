// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A drawn frame as a video encoder takes it: RGBA rows to 4:2:0 YUV, BT.709
//! in the limited range, which is what an encoder of HD video is told its
//! input is. The luma is a byte a pixel, the chroma a byte for every two by
//! two pixels, their mean. And the pictures laid over a frame before that:
//! the app's annotations, which the map itself does not draw.

/// The BT.709 weights of red, green and blue in the luma.
const KR: f32 = 0.2126;
const KG: f32 = 0.7152;
const KB: f32 = 0.0722;

/// How the two chroma planes lie after the luma.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaLayout {
    /// The whole U plane, then the whole V plane (I420).
    Planar,
    /// U and V in turn, a pair for every two by two pixels (NV12).
    Interleaved,
}

/// A picture laid over a frame at a place of the map: an annotation.
#[derive(Debug, Clone)]
pub struct FramePicture {
    /// Premultiplied RGBA rows from the top.
    pub rgba: Vec<u8>,
    /// Pixels a row.
    pub width: usize,
    /// From the place's pixel in the frame to the picture's top left corner, pixels.
    pub offset: [f64; 2],
}

/// The bytes of a `width` by `height` frame in 4:2:0: the luma, then the chroma.
pub fn frame_len(width: usize, height: usize) -> usize {
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    width * height + 2 * chroma_width * chroma_height
}

/// Writes `rgba`, `width` by `height` pixels in rows from the top, into
/// `out` as 4:2:0 YUV. `out` is resized to the frame. An `rgba` shorter
/// than the frame leaves `out` empty.
pub fn rgba_to_yuv420(rgba: &[u8], width: usize, height: usize, layout: ChromaLayout, out: &mut Vec<u8>) {
    out.clear();
    if width == 0 || height == 0 || rgba.len() < width * height * 4 {
        return;
    }
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    out.resize(frame_len(width, height), 0);
    let (luma, chroma) = out.split_at_mut(width * height);
    for (row, pixels) in luma.chunks_exact_mut(width).zip(rgba.chunks_exact(width * 4)) {
        for (y, pixel) in row.iter_mut().zip(pixels.as_chunks::<4>().0) {
            let (r, g, b) = (f32::from(pixel[0]), f32::from(pixel[1]), f32::from(pixel[2]));
            // 16 for black, 235 for white.
            *y = (16.5 + (KR * r + KG * g + KB * b) * (219.0 / 255.0)) as u8;
        }
    }
    let plane = chroma_width * chroma_height;
    for chroma_row in 0..chroma_height {
        let top = chroma_row * 2;
        let bottom = (top + 1).min(height - 1);
        for chroma_column in 0..chroma_width {
            let left = chroma_column * 2;
            let right = (left + 1).min(width - 1);
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            for (row, column) in [(top, left), (top, right), (bottom, left), (bottom, right)] {
                let pixel = &rgba[(row * width + column) * 4..];
                r += f32::from(pixel[0]);
                g += f32::from(pixel[1]);
                b += f32::from(pixel[2]);
            }
            let (r, g, b) = (r * 0.25, g * 0.25, b * 0.25);
            let y = KR * r + KG * g + KB * b;
            // 128 for grey, 16 to 240 over the range of the difference.
            let u = (128.5 + (b - y) / (2.0 * (1.0 - KB)) * (224.0 / 255.0)) as u8;
            let v = (128.5 + (r - y) / (2.0 * (1.0 - KR)) * (224.0 / 255.0)) as u8;
            let index = chroma_row * chroma_width + chroma_column;
            match layout {
                ChromaLayout::Planar => {
                    chroma[index] = u;
                    chroma[plane + index] = v;
                }
                ChromaLayout::Interleaved => {
                    chroma[index * 2] = u;
                    chroma[index * 2 + 1] = v;
                }
            }
        }
    }
}

/// Lays `sprite`, premultiplied RGBA of `sprite_width` pixels a row, over
/// `frame` with its top left corner at (`x`, `y`) pixels of the frame, at
/// `opacity`. What falls outside the frame is not drawn.
#[allow(clippy::too_many_arguments)]
pub fn blend_premultiplied(frame: &mut [u8], frame_width: usize, frame_height: usize, sprite: &[u8], sprite_width: usize, x: i64, y: i64, opacity: f32) {
    if sprite_width == 0 || frame.len() < frame_width * frame_height * 4 {
        return;
    }
    let sprite_height = sprite.len() / (sprite_width * 4);
    let opacity = (opacity.clamp(0.0, 1.0) * 256.0) as u32;
    if opacity == 0 {
        return;
    }
    let first = (-x).clamp(0, sprite_width as i64) as usize;
    let last = (frame_width as i64 - x).clamp(0, sprite_width as i64) as usize;
    if first >= last {
        return;
    }
    for sprite_row in 0..sprite_height {
        let row = y + sprite_row as i64;
        if row < 0 || row >= frame_height as i64 {
            continue;
        }
        let source = &sprite[(sprite_row * sprite_width + first) * 4..(sprite_row * sprite_width + last) * 4];
        let start = (row as usize * frame_width + (x + first as i64) as usize) * 4;
        let target = &mut frame[start..start + source.len()];
        for (under, over) in target.as_chunks_mut::<4>().0.iter_mut().zip(source.as_chunks::<4>().0) {
            let alpha = (u32::from(over[3]) * opacity) >> 8;
            let keep = 255 - alpha;
            for channel in 0..3 {
                let above = (u32::from(over[channel]) * opacity) >> 8;
                under[channel] = (above + (u32::from(under[channel]) * keep + 127) / 255).min(255) as u8;
            }
            under[3] = (alpha + (u32::from(under[3]) * keep + 127) / 255).min(255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn converted(pixel: [u8; 4], layout: ChromaLayout) -> Vec<u8> {
        let rgba: Vec<u8> = std::iter::repeat_n(pixel, 6).flatten().collect();
        let mut out = Vec::new();
        rgba_to_yuv420(&rgba, 3, 2, layout, &mut out);
        out
    }

    #[test]
    fn black_white_and_the_primaries_have_their_limited_range_values() {
        // Luma, U, V of BT.709 in the limited range.
        for (pixel, expected) in [([0, 0, 0, 255], [16, 128, 128]), ([255, 255, 255, 255], [235, 128, 128]), ([255, 0, 0, 255], [63, 102, 240]), ([0, 255, 0, 255], [173, 42, 26]), ([0, 0, 255, 255], [32, 240, 118])] {
            let out = converted(pixel, ChromaLayout::Planar);
            assert_eq!(out.len(), frame_len(3, 2));
            assert!(out[..6].iter().all(|&y| y == expected[0]), "{pixel:?} luma {:?}", &out[..6]);
            // An odd width has a chroma column of its last pixels alone.
            assert_eq!(&out[6..8], [expected[1]; 2], "{pixel:?} U");
            assert_eq!(&out[8..10], [expected[2]; 2], "{pixel:?} V");
        }
    }

    #[test]
    fn the_chroma_is_planar_or_in_pairs() {
        let planar = converted([255, 0, 0, 255], ChromaLayout::Planar);
        let pairs = converted([255, 0, 0, 255], ChromaLayout::Interleaved);
        assert_eq!(&planar[6..], [102, 102, 240, 240]);
        assert_eq!(&pairs[6..], [102, 240, 102, 240]);
        let mut out = vec![1, 2, 3];
        rgba_to_yuv420(&[0; 8], 3, 2, ChromaLayout::Planar, &mut out);
        assert!(out.is_empty(), "a frame that is not whole");
    }

    #[test]
    fn a_sprite_is_laid_over_the_frame_and_cut_at_its_edges() {
        let mut frame = vec![0u8; 4 * 4 * 4];
        for pixel in frame.as_chunks_mut::<4>().0 {
            pixel.copy_from_slice(&[100, 100, 100, 255]);
        }
        // Two by two: opaque red, and half transparent white (premultiplied).
        let sprite = [255, 0, 0, 255, 128, 128, 128, 128, 255, 0, 0, 255, 128, 128, 128, 128];
        blend_premultiplied(&mut frame, 4, 4, &sprite, 2, 3, -1, 1.0);
        // Only the sprite's bottom left pixel falls in the frame, at its top right.
        assert_eq!(&frame[3 * 4..4 * 4], [255, 0, 0, 255]);
        assert_eq!(&frame[2 * 4..3 * 4], [100, 100, 100, 255]);
        blend_premultiplied(&mut frame, 4, 4, &sprite, 2, 0, 2, 1.0);
        assert_eq!(&frame[(2 * 4 + 1) * 4..(2 * 4 + 2) * 4], [178, 178, 178, 255], "white at a half over grey");
        let before = frame.clone();
        blend_premultiplied(&mut frame, 4, 4, &sprite, 2, 1, 1, 0.0);
        blend_premultiplied(&mut frame, 4, 4, &sprite, 2, 40, 40, 1.0);
        assert_eq!(frame, before, "nothing at no opacity, and nothing off the frame");
    }
}
