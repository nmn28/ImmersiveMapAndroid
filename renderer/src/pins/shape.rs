// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The distance field a pin's outline is drawn from (the web's
//! `pin-shape-distance-field.ts`, the Swift `PinShapeDistanceField`): the
//! engine's own bubble as it is shipped, or a field made of the coverage
//! of a shape the host drew, so the outline stays sharp at every size.

use super::style::BAKED_MARGIN;

/// The side of a baked field.
pub const TEXTURE_SIZE: u32 = 256;
/// The host draws the shape this many times finer a side.
pub const SUPERSAMPLING: u32 = 2;
/// The texels a baked field's encoded distance spans each way.
pub const DISTANCE_RANGE_TEXELS: f32 = 128.0;
/// The side of the coverage the host draws.
pub const COVERAGE_SIZE: u32 = TEXTURE_SIZE * SUPERSAMPLING;
/// The margin of the coverage the shape is drawn inside, in sides.
pub const COVERAGE_MARGIN: f64 = BAKED_MARGIN;

/// The built-in bubble: its field in the alpha of a 256-texel picture.
const BUBBLE: &[u8] = include_bytes!("pin_sdf.webp");
pub const BUBBLE_DISTANCE_RANGE_TEXELS: f32 = 32.0;
/// The bubble's tail, in sides of its quad.
pub const BUBBLE_TAIL_HEIGHT: f64 = 0.046875;

/// The bubble's picture: its side and its RGBA texels, the top row first.
pub fn bubble() -> (u32, Vec<u8>) {
    let image = crate::labels::atlases::decode_webp(BUBBLE).expect("the bubble is shipped whole");
    assert_eq!(image.width, image.height);
    (image.width, image.pixels)
}

/// A distance in texels as the field keeps it: a half on the outline, more inside.
pub fn encode(distance_texels: f32) -> f32 {
    (0.5 - distance_texels / (2.0 * DISTANCE_RANGE_TEXELS)).clamp(0.0, 1.0)
}

/// The field of a shape that fills its quad: a bare picture has no outline.
pub fn filled() -> f32 {
    encode(-DISTANCE_RANGE_TEXELS)
}

/// The field of a shape from its coverage, `COVERAGE_SIZE` bytes a side,
/// the top row first, inside where a byte is 128 or more: `TEXTURE_SIZE`
/// values a side.
pub fn field(coverage: &[u8]) -> Vec<f32> {
    let fine = COVERAGE_SIZE as usize;
    assert_eq!(coverage.len(), fine * fine);
    let inside: Vec<bool> = coverage.iter().map(|&value| value >= 128).collect();
    let to_inside = squared_distances(&inside, fine, true);
    let to_outside = squared_distances(&inside, fine, false);
    // The distance to the outline between two texels, negative inside.
    let signed = |index: usize| if inside[index] { -(to_outside[index].sqrt() - 0.5) } else { to_inside[index].sqrt() - 0.5 };
    let (side, step) = (TEXTURE_SIZE as usize, SUPERSAMPLING as usize);
    let mut encoded = Vec::with_capacity(side * side);
    for y in 0..side {
        for x in 0..side {
            let mut sum = 0.0;
            for dy in 0..step {
                for dx in 0..step {
                    sum += signed((y * step + dy) * fine + x * step + dx);
                }
            }
            encoded.push(encode(sum / (step * step) as f32 / step as f32));
        }
    }
    encoded
}

/// Each texel's squared distance to the nearest texel that is `set`, by
/// rows and then by columns (Felzenszwalb and Huttenlocher's transform).
fn squared_distances(inside: &[bool], side: usize, set: bool) -> Vec<f32> {
    const FAR: f32 = 1.0e12;
    let mut grid: Vec<f32> = inside.iter().map(|&value| if value == set { 0.0 } else { FAR }).collect();
    let mut line = vec![0.0f32; side];
    let mut result = vec![0.0f32; side];
    let mut parabolas = vec![0usize; side];
    let mut bounds = vec![0.0f32; side + 1];
    for y in 0..side {
        line.copy_from_slice(&grid[y * side..(y + 1) * side]);
        transform_line(&line, &mut result, &mut parabolas, &mut bounds);
        grid[y * side..(y + 1) * side].copy_from_slice(&result);
    }
    for x in 0..side {
        for y in 0..side {
            line[y] = grid[y * side + x];
        }
        transform_line(&line, &mut result, &mut parabolas, &mut bounds);
        for y in 0..side {
            grid[y * side + x] = result[y];
        }
    }
    grid
}

/// The lower envelope of the parabolas standing on a line's samples.
fn transform_line(line: &[f32], result: &mut [f32], parabolas: &mut [usize], bounds: &mut [f32]) {
    let count = line.len();
    let mut last = 0;
    parabolas[0] = 0;
    bounds[0] = f32::MIN;
    bounds[1] = f32::MAX;
    for sample in 1..count {
        let crossing = loop {
            let other = parabolas[last];
            let crossing = ((line[sample] + (sample * sample) as f32) - (line[other] + (other * other) as f32)) / (2.0 * (sample as f32 - other as f32));
            if crossing <= bounds[last] && last > 0 {
                last -= 1;
            } else {
                break crossing;
            }
        };
        last += 1;
        parabolas[last] = sample;
        bounds[last] = crossing;
        bounds[last + 1] = f32::MAX;
    }
    let mut current = 0;
    for (sample, value) in result.iter_mut().enumerate().take(count) {
        while bounds[current + 1] < sample as f32 {
            current += 1;
        }
        let other = parabolas[current];
        let offset = sample as f32 - other as f32;
        *value = offset * offset + line[other];
    }
}

/// Single precision to half, to the nearest, ties to even: what a field's texture keeps.
pub fn half_float(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    if exponent <= 0 {
        if exponent < -10 {
            return sign;
        }
        let full = mantissa | 0x80_0000;
        let shift = (14 - exponent) as u32;
        let mut half = full >> shift;
        let (remainder, halfway) = (full & ((1 << shift) - 1), 1 << (shift - 1));
        if remainder > halfway || (remainder == halfway && half & 1 == 1) {
            half += 1;
        }
        return sign | half as u16;
    }
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    let mut half = ((exponent as u32) << 10) | (mantissa >> 13);
    let remainder = mantissa & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bubble_is_shipped_with_its_field_in_alpha() {
        let (side, texels) = bubble();
        assert_eq!((side, texels.len()), (256, 256 * 256 * 4));
        let alpha = |x: usize, y: usize| texels[(y * 256 + x) * 4 + 3];
        // Inside in the middle of the body, outside in a corner.
        assert!(alpha(128, 120) > 200, "{}", alpha(128, 120));
        assert!(alpha(2, 2) < 120, "{}", alpha(2, 2));
    }

    #[test]
    fn a_disc_has_the_distance_to_its_edge() {
        let fine = COVERAGE_SIZE as i32;
        let radius = 150.0f32;
        let coverage: Vec<u8> = (0..fine * fine)
            .map(|index| {
                let (x, y) = ((index % fine) as f32 + 0.5 - fine as f32 * 0.5, (index / fine) as f32 + 0.5 - fine as f32 * 0.5);
                if (x * x + y * y).sqrt() < radius { 255 } else { 0 }
            })
            .collect();
        let field = field(&coverage);
        let side = TEXTURE_SIZE as usize;
        let texels_at = |x: usize, y: usize| (0.5 - field[y * side + x]) * 2.0 * DISTANCE_RANGE_TEXELS;
        // The disc is 75 texels of the field in radius, about its middle.
        assert!((texels_at(128, 128) + 75.0).abs() < 1.5, "{}", texels_at(128, 128));
        assert!(texels_at(128 + 75, 128).abs() < 1.5, "{}", texels_at(203, 128));
        assert!((texels_at(128 + 100, 128) - 25.0).abs() < 1.5, "{}", texels_at(228, 128));
        assert!((texels_at(0, 128) - 53.0).abs() < 1.5, "{}", texels_at(0, 128));
    }

    #[test]
    fn halves_round_to_the_nearest() {
        assert_eq!(half_float(0.0), 0);
        assert_eq!(half_float(1.0), 0x3c00);
        assert_eq!(half_float(0.5), 0x3800);
        assert_eq!(half_float(-2.0), 0xc000);
        assert_eq!(half_float(65536.0), 0x7c00);
        assert_eq!(half_float(1.0e-10), 0);
        assert_eq!(filled(), 1.0);
    }
}
