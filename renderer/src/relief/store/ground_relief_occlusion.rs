// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The occlusion of the sky by the terrain (the web's
//! `ground-relief-occlusion.ts` for its key, the Swift
//! `GroundReliefOcclusion` for its computation).
//!
//! The web computes it in a compute shader. The Android Vulkan wrapper has
//! no compute pipelines, so this is the Swift engine's CPU computation,
//! which gives the same bytes, run on the tile workers with the decode
//! (`terrain_fetch`) and again on them when the key changes.

use map_frame::planner::T;
use map_style::style::TerrainOcclusion;

/// What a terrain tile's occlusion of the sky is computed with (the Swift
/// `GroundReliefOcclusion.Key`): the same key, the same bytes. A style that
/// darkens nothing has a resolution of 0, and nothing is computed for it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundReliefOcclusionKey {
    pub radius_metres: f32,
    pub directions: usize,
    pub resolution: usize,
}

impl GroundReliefOcclusionKey {
    /// A key with the Swift clamps: the radius at least 0, 4 to 32 directions, a resolution of 0 or 16 to 1024.
    pub fn new(radius_metres: f32, directions: i32, resolution: i32) -> GroundReliefOcclusionKey {
        GroundReliefOcclusionKey {
            radius_metres: if radius_metres.is_finite() { radius_metres.max(0.0) } else { 0.0 },
            directions: directions.clamp(4, 32) as usize,
            resolution: if resolution <= 0 { 0 } else { resolution.clamp(16, 1024) as usize },
        }
    }

    /// A style's key: its resolution, 0 when the style darkens nothing.
    pub fn of_style(style: &TerrainOcclusion) -> GroundReliefOcclusionKey {
        GroundReliefOcclusionKey::new(style.radius_meters, style.directions, if style.is_enabled { style.resolution } else { 0 })
    }

    /// Whether anything is computed under this key.
    pub fn computes(&self) -> bool {
        self.resolution > 0 && self.radius_metres > 0.0
    }

    /// The bytes an occlusion takes: one a point.
    pub fn byte_length(&self) -> usize {
        self.resolution * self.resolution
    }
}

/// The ground metres a texel of a terrain tile of `size` texels a side
/// spans, at the tile's middle latitude.
pub fn metres_per_texel(tile: T, size: usize) -> f32 {
    let count = (1u64 << tile.z.clamp(0, 62)) as f64;
    let middle_y = ((tile.y as f64 + 0.5) / count).clamp(0.0, 1.0);
    let latitude = 2.0 * ((1.0 - 2.0 * middle_y) * std::f64::consts::PI).exp().atan() - std::f64::consts::FRAC_PI_2;
    let side_metres = 2.0 * std::f64::consts::PI * 6_378_137.0 * latitude.cos() / count;
    (side_metres / size.max(1) as f64) as f32
}

/// The distances the lines of sight step out at, in texels, into `steps`:
/// every texel near, then growing by a quarter each step, out to the radius.
pub fn steps(radius_texels: f32, steps: &mut Vec<f32>) {
    steps.clear();
    let mut distance: f32 = 1.0;
    while distance <= radius_texels {
        steps.push(distance);
        distance = (distance + 1.0).max((distance * 1.25).floor());
    }
}

/// The occlusion of the sky over a terrain tile (`TerrainOcclusion`): for a
/// grid of `key.resolution` points a side over the tile, the mean over
/// `key.directions` directions of the sine of the horizon's elevation, the
/// steepest line of sight to the terrain out to the radius. Level ground
/// and a summit see the whole sky and get 0, the floor of a gorge sees
/// little of it and gets close to 1. Kept as bytes, 255 for 1, `resolution`
/// squared, row 0 at the north edge as the heights are, for an `R8_UNORM`
/// texture the fills sample.
///
/// `halves` are the tile's heights as half floats, `size` a side. The
/// terrain is read within the tile alone: a ridge just across the tile's
/// edge is not seen from a point near the edge, which lightens a band of the
/// radius' width along the edges a little. The welded edges change the
/// heights by at most half a texel's step, which is not computed again.
///
/// The arithmetic is the Swift engine's, in `f32` and in its order, the
/// cosines and sines of the directions taken in `f64` as the web builds
/// its rays, so the offsets round alike and the bytes are the same.
pub fn compute(halves: &[u16], size: usize, metres_per_texel: f32, key: &GroundReliefOcclusionKey) -> Vec<u8> {
    let resolution = key.resolution;
    let mut result = vec![0u8; resolution * resolution];
    if !key.computes() || size <= 1 || metres_per_texel.is_nan() || metres_per_texel <= 0.0 || halves.len() != size * size {
        return result;
    }
    let mut distances = Vec::new();
    steps(key.radius_metres / metres_per_texel, &mut distances);
    if distances.is_empty() {
        return result;
    }
    let heights: Vec<f32> = halves.iter().map(|&bits| ground_relief::f32_from_f16_bits(bits)).collect();
    // The lines of sight as texel offsets, direction by direction, step by
    // step, with one over the ground metres of each step: the inner loop
    // adds and multiplies, nothing else.
    let directions = key.directions;
    let step_count = distances.len();
    let mut offset_x = Vec::with_capacity(directions * step_count);
    let mut offset_y = Vec::with_capacity(directions * step_count);
    let mut inverse_metres = Vec::with_capacity(directions * step_count);
    for index in 0..directions {
        let angle = 2.0 * std::f32::consts::PI * index as f32 / directions as f32;
        let (x, y) = (f64::from(angle).cos() as f32, f64::from(angle).sin() as f32);
        for &distance in &distances {
            offset_x.push((x * distance).round() as isize);
            offset_y.push((y * distance).round() as isize);
            inverse_metres.push(1.0 / (distance * metres_per_texel));
        }
    }
    let share = 255.0 / directions as f32;
    let side = size as isize;
    for row in 0..resolution {
        let y = ((row as f32 + 0.5) * size as f32 / resolution as f32) as isize;
        for column in 0..resolution {
            let x = ((column as f32 + 0.5) * size as f32 / resolution as f32) as isize;
            let base = heights[(y * side + x) as usize];
            let mut sum: f32 = 0.0;
            let mut index = 0;
            for _ in 0..directions {
                let mut steepest: f32 = 0.0;
                for step in 0..step_count {
                    let sample_x = x + offset_x[index + step];
                    let sample_y = y + offset_y[index + step];
                    if sample_x < 0 || sample_y < 0 || sample_x >= side || sample_y >= side {
                        break;
                    }
                    let slope = (heights[(sample_y * side + sample_x) as usize] - base) * inverse_metres[index + step];
                    if slope > steepest {
                        steepest = slope;
                    }
                }
                sum += steepest / (1.0 + steepest * steepest).sqrt();
                index += step_count;
            }
            result[row * resolution + column] = (sum * share).round().clamp(0.0, 255.0) as u8;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tile of `size` texels a side at `metres` everywhere, with the
    /// square from `block.0` to `block.1` (exclusive) at `block_metres`.
    fn halves(size: usize, metres: f32, block: Option<(usize, usize)>, block_metres: f32) -> Vec<u16> {
        let mut result = vec![ground_relief::f16_bits(metres); size * size];
        if let Some((from, to)) = block {
            for y in from..to {
                for x in from..to {
                    result[y * size + x] = ground_relief::f16_bits(block_metres);
                }
            }
        }
        result
    }

    #[test]
    fn the_key_clamps_and_a_style_off_computes_nothing() {
        let key = GroundReliefOcclusionKey::new(-5.0, 1, 4);
        assert_eq!((key.radius_metres, key.directions, key.resolution), (0.0, 4, 16));
        assert!(!key.computes(), "no radius, nothing to look at");
        assert!(!GroundReliefOcclusionKey::of_style(&TerrainOcclusion::none()).computes());
        assert_eq!(GroundReliefOcclusionKey::new(10.0, 64, 0).resolution, 0);
        assert_eq!(GroundReliefOcclusionKey::new(f32::NAN, 64, 5000), GroundReliefOcclusionKey { radius_metres: 0.0, directions: 32, resolution: 1024 });
        let on = GroundReliefOcclusionKey::of_style(&crate::settings::day().style.theme.terrain_occlusion);
        assert_eq!((on.resolution, on.directions, on.radius_metres), (128, 8, 3000.0));
        assert!(on.computes());
    }

    #[test]
    fn a_texel_spans_the_tiles_side_over_its_texels() {
        let equator = metres_per_texel(T { z: 0, x: 0, y: 0 }, 512);
        assert!((equator - 40_075_017.0 / 512.0).abs() < 100.0, "the world's circumference over the texels at the equator: {equator}");
        let zoom10 = metres_per_texel(T { z: 10, x: 301, y: 385 }, 512);
        let expected = 40_075_017.0 / 1024.0 / 512.0 * (41.2f64).to_radians().cos();
        assert!((f64::from(zoom10) - expected).abs() < 1.0, "at the tile's own latitude: {zoom10} {expected}");
    }

    #[test]
    fn the_steps_grow_out_to_the_radius() {
        let mut found = Vec::new();
        steps(20.0, &mut found);
        assert_eq!(found[..5], [1.0, 2.0, 3.0, 4.0, 5.0], "every texel near");
        assert!(*found.last().unwrap() <= 20.0 && *found.last().unwrap() > 15.0);
        assert!(found.windows(2).all(|pair| pair[1] > pair[0]));
        steps(0.5, &mut found);
        assert!(found.is_empty());
        steps(100.0, &mut found);
        assert_eq!(found, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0, 27.0, 33.0, 41.0, 51.0, 63.0, 78.0, 97.0], "the Swift sequence");
    }

    #[test]
    fn a_plain_and_a_summit_see_the_whole_sky() {
        let key = GroundReliefOcclusionKey::new(1000.0, 8, 16);
        let plain = compute(&halves(64, 500.0, None, 0.0), 64, 30.0, &key);
        assert_eq!(plain.len(), 16 * 16);
        assert!(plain.iter().all(|&byte| byte == 0), "level ground is open to the sky");
        // A plateau in the middle: its top is a summit, open to the sky.
        let plateau = compute(&halves(64, 0.0, Some((24, 40)), 2000.0), 64, 30.0, &key);
        assert_eq!(plateau[8 * 16 + 8], 0, "the top of the plateau sees the whole sky");
        assert!(plateau[8 * 16 + 4] > 50, "the foot of its wall loses the sky on the wall's side: {}", plateau[8 * 16 + 4]);
    }

    #[test]
    fn the_floor_of_a_hole_is_occluded_and_the_radius_bounds_the_look() {
        let size = 64;
        // A plain at 2000 m with a hole of 0 m in the middle, 16 texels across.
        let hole = halves(size, 2000.0, Some((24, 40)), 0.0);
        let occluded = compute(&hole, size, 30.0, &GroundReliefOcclusionKey::new(3000.0, 8, 16));
        let centre = occluded[8 * 16 + 8];
        assert!(centre > 200, "walls of 2000 m a few hundred metres away hide most of the sky: {centre}");
        assert_eq!(occluded[16 + 1], 0, "the plain far from the hole sees the whole sky");
        assert!(occluded[8 * 16 + 7].abs_diff(centre) <= 40, "about the same across the floor");
        // A radius shorter than the distance to the walls sees no wall.
        let unseen = compute(&hole, size, 30.0, &GroundReliefOcclusionKey::new(100.0, 8, 16));
        assert_eq!(unseen[8 * 16 + 8], 0, "the walls are 240 m away, past the radius");
        // More directions, the same answer within the sampling.
        let smooth = compute(&hole, size, 30.0, &GroundReliefOcclusionKey::new(3000.0, 32, 16));
        assert!(smooth[8 * 16 + 8].abs_diff(centre) <= 30);
    }

    #[test]
    fn a_key_that_computes_nothing_gives_zeroes_of_its_resolution() {
        let hole = halves(8, 2000.0, Some((2, 6)), 0.0);
        assert_eq!(compute(&hole, 8, 30.0, &GroundReliefOcclusionKey::new(0.0, 8, 16)), vec![0; 256]);
        assert_eq!(compute(&hole, 8, 30.0, &GroundReliefOcclusionKey::new(3000.0, 8, 0)), Vec::<u8>::new());
        assert_eq!(compute(&hole[1..], 8, 30.0, &GroundReliefOcclusionKey::new(3000.0, 8, 16)), vec![0; 256], "heights of another size");
    }
}
