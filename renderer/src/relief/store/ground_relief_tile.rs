// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! One terrain tile's heights (the web's `ground-relief-tile.ts`, the Swift
//! `GroundReliefTile`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ground_relief::f32_from_f16_bits;

use super::GroundReliefOcclusionKey;

/// The lowest and the highest of a span of heights, in metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosedRange {
    pub lower_bound: f32,
    pub upper_bound: f32,
}

impl ClosedRange {
    /// The span of two bounds, whichever order they come in.
    pub fn new(first: f32, second: f32) -> ClosedRange {
        ClosedRange { lower_bound: first.min(second), upper_bound: first.max(second) }
    }

    /// The span over this one and another.
    pub fn union(self, other: ClosedRange) -> ClosedRange {
        ClosedRange { lower_bound: self.lower_bound.min(other.lower_bound), upper_bound: self.upper_bound.max(other.upper_bound) }
    }
}

static NEXT_TILE_ID: AtomicU64 = AtomicU64::new(1);

/// One terrain tile's heights: as half floats in an `R16_SFLOAT` texture
/// for the GPU (`texture`, of the store's `GroundReliefTextures`), and the
/// same halves on the CPU for what is placed by it there (the camera, the
/// labels, the buildings' lifts). Half floats filter on every GPU, so the
/// vertex stage takes one bilinear sample, and they step by half a metre at
/// 1000 m and 2 m at 4000 m, well under the ground's grid.
///
/// The edges are welded to the neighbours' of the same zoom once they are in
/// (`GroundReliefEdgeWeld`): the texels along an edge take the mean of the
/// tile's and its neighbour's, the height that lies on the edge itself, so
/// two tiles meet there with one height and the ground drawn over them
/// closes. The texels change in place, written at a frame's start
/// (`GroundReliefStore::apply_pending_welds`). The render thread's.
pub struct GroundReliefTile<X> {
    id: u64,
    texture: X,
    size: usize,
    /// Shared with a worker that computes the tile's occlusion again: a weld
    /// written meanwhile copies them first.
    halves: Arc<Vec<u16>>,
    /// The edges as decoded, which every weld averages from, so the weld is
    /// the same whatever order the neighbours came in: the north and the
    /// south rows west to east, the west and the east columns north to
    /// south, `size` texels each, one after the other.
    original_edges: Vec<u16>,
    range: ClosedRange,
    revision: u64,
    /// The tile's occlusion of the sky and the key it was computed with,
    /// `None` until computed and under a key that computes nothing.
    occlusion: Option<X>,
    occlusion_key: Option<GroundReliefOcclusionKey>,
}

/// Which of a tile's decoded edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    North = 0,
    South = 1,
    West = 2,
    East = 3,
}

impl<X> GroundReliefTile<X> {
    /// `texture` is the heights on the GPU (row 0 at the north edge),
    /// `halves` the same texels row by row, `height_range` the lowest and
    /// the highest height in metres.
    pub fn new(texture: X, size: usize, halves: Arc<Vec<u16>>, height_range: ClosedRange) -> GroundReliefTile<X> {
        assert!(size > 0 && halves.len() == size * size, "a terrain tile is square");
        let mut original_edges = Vec::with_capacity(size * 4);
        original_edges.extend_from_slice(&halves[..size]);
        original_edges.extend_from_slice(&halves[(size - 1) * size..]);
        original_edges.extend((0..size).map(|row| halves[row * size]));
        original_edges.extend((0..size).map(|row| halves[row * size + size - 1]));
        GroundReliefTile { id: NEXT_TILE_ID.fetch_add(1, Ordering::Relaxed), texture, size, halves, original_edges, range: height_range, revision: 0, occlusion: None, occlusion_key: None }
    }

    /// Names the tile for the bind groups and the lifts made from it, and the welds queued for it.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn texture(&self) -> &X {
        &self.texture
    }

    /// The texels a side.
    pub fn size(&self) -> usize {
        self.size
    }

    /// The heights as half floats' bits, row by row from the north edge.
    pub fn halves(&self) -> &[u16] {
        &self.halves
    }

    /// The same, shared, for a worker that computes from them.
    pub fn shared_halves(&self) -> Arc<Vec<u16>> {
        self.halves.clone()
    }

    /// An edge as decoded.
    pub fn original_edge(&self, edge: Edge) -> &[u16] {
        let start = edge as usize * self.size;
        &self.original_edges[start..start + self.size]
    }

    /// The decoded texel at a corner, `x` and `y` each 0 or `size - 1`.
    pub fn original_corner(&self, x: usize, y: usize) -> u16 {
        self.original_edge(if y == 0 { Edge::North } else { Edge::South })[x]
    }

    /// The lowest and the highest height in the tile, in metres, the welded edges included.
    pub fn height_range(&self) -> ClosedRange {
        self.range
    }

    /// Grows with every weld written into the texels: what was placed by
    /// them on the CPU (the buildings' lifts) is placed again.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn occlusion(&self) -> Option<&X> {
        self.occlusion.as_ref()
    }

    pub fn occlusion_key(&self) -> Option<GroundReliefOcclusionKey> {
        self.occlusion_key
    }

    /// The occlusion computed under `key`, `None` for a key that computes
    /// nothing: the one it replaces, to be let go.
    pub fn set_occlusion(&mut self, texture: Option<X>, key: Option<GroundReliefOcclusionKey>) -> Option<X> {
        self.occlusion_key = key;
        std::mem::replace(&mut self.occlusion, texture)
    }

    /// The textures, to be let go: the heights, and the occlusion when there is one.
    pub fn into_textures(self) -> (X, Option<X>) {
        (self.texture, self.occlusion)
    }

    /// What it costs in memory: the texture, the halves and the edges on the CPU, and the occlusion.
    pub fn cost_in_bytes(&self) -> usize {
        let texture = self.size * self.size * 2;
        let occlusion = if self.occlusion.is_some() { self.occlusion_key.map_or(0, |key| key.byte_length()) } else { 0 };
        texture + (self.halves.len() + self.size * 4) * 2 + occlusion
    }

    /// Writes texels of a welded edge on the CPU, a rectangle of `width` by
    /// `height` from the column `x` and the row `y`, row by row: the texture
    /// takes the same at the frame's start.
    pub fn write_texels(&mut self, values: &[u16], x: usize, y: usize, width: usize, height: usize) {
        let (mut lowest, mut highest) = (self.range.lower_bound, self.range.upper_bound);
        let size = self.size;
        let halves = Arc::make_mut(&mut self.halves);
        for row in 0..height {
            for column in 0..width {
                let value = values[row * width + column];
                halves[(y + row) * size + x + column] = value;
                let metres = f32_from_f16_bits(value);
                lowest = lowest.min(metres);
                highest = highest.max(metres);
            }
        }
        self.range = ClosedRange { lower_bound: lowest, upper_bound: highest };
        self.revision += 1;
    }

    /// The height in metres at a point of the texture, in 0 to 1, bilinear
    /// between the four texels around it, the texels at the edge repeating
    /// outward as the sampler clamps.
    pub fn metres_at_texture_uv(&self, u: f64, v: f64) -> f64 {
        metres_at_texture_uv(&self.halves, self.size, u, v)
    }
}

/// The height in metres at a point of a texture of `size` texels a side
/// whose texels are `halves`, row by row from the north edge, at `u` and `v`
/// in 0 to 1: bilinear between the four texels around it, as the vertex
/// stage samples it, the texels at the edge repeating outward.
pub fn metres_at_texture_uv(halves: &[u16], size: usize, u: f64, v: f64) -> f64 {
    let last = (size - 1) as f64;
    let tx = (u * size as f64 - 0.5).clamp(0.0, last);
    let ty = (v * size as f64 - 0.5).clamp(0.0, last);
    let (lower_x, lower_y) = (tx as usize, ty as usize);
    let upper_x = (lower_x + 1).min(size - 1);
    let upper_y = (lower_y + 1).min(size - 1);
    let (blend_x, blend_y) = (tx - lower_x as f64, ty - lower_y as f64);
    let at = |x: usize, y: usize| f64::from(f32_from_f16_bits(halves[y * size + x]));
    let north = at(lower_x, lower_y) + (at(upper_x, lower_y) - at(lower_x, lower_y)) * blend_x;
    let south = at(lower_x, upper_y) + (at(upper_x, upper_y) - at(lower_x, upper_y)) * blend_x;
    north + (south - north) * blend_y
}

#[cfg(test)]
mod tests {
    use super::*;
    use ground_relief::{f16_bits, halves};

    #[test]
    fn a_tile_keeps_its_decoded_edges_and_reads_between_its_texels() {
        // 0 1 2 / 3 4 5 / 6 7 8 metres.
        let metres: Vec<f32> = (0..9).map(|value| value as f32).collect();
        let mut tile = GroundReliefTile::new((), 3, Arc::new(halves(&metres)), ClosedRange::new(8.0, 0.0));
        assert_eq!(tile.height_range(), ClosedRange { lower_bound: 0.0, upper_bound: 8.0 });
        let read = |edge| tile_edge(&tile, edge);
        assert_eq!((read(Edge::North), read(Edge::South), read(Edge::West), read(Edge::East)), (vec![0.0, 1.0, 2.0], vec![6.0, 7.0, 8.0], vec![0.0, 3.0, 6.0], vec![2.0, 5.0, 8.0]));
        assert_eq!(f32_from_f16_bits(tile.original_corner(2, 2)), 8.0);
        assert_eq!(tile.metres_at_texture_uv(0.5, 0.5), 4.0, "the middle texel's middle");
        assert_eq!(tile.metres_at_texture_uv(0.0, 0.0), 0.0, "clamped at the edge");
        assert_eq!(tile.metres_at_texture_uv(2.0 / 3.0, 0.5), 4.5, "half way to the next texel");
        assert_eq!(tile.cost_in_bytes(), 9 * 2 + (9 + 12) * 2);

        tile.write_texels(&[f16_bits(20.0), f16_bits(-4.0)], 1, 0, 2, 1);
        assert_eq!((tile.revision(), tile.height_range()), (1, ClosedRange { lower_bound: -4.0, upper_bound: 20.0 }));
        assert_eq!(f32_from_f16_bits(tile.halves()[2]), -4.0);
        assert_eq!(tile_edge(&tile, Edge::North), [0.0, 1.0, 2.0], "the decoded edge kept");

        let shared = tile.shared_halves();
        tile.write_texels(&[f16_bits(1.0)], 0, 0, 1, 1);
        assert_eq!((f32_from_f16_bits(shared[0]), f32_from_f16_bits(tile.halves()[0])), (0.0, 1.0), "a worker's halves are left as they were");
    }

    #[test]
    fn a_tile_costs_its_occlusion_and_hands_its_textures_back() {
        let mut tile = GroundReliefTile::new(1, 2, Arc::new(vec![0; 4]), ClosedRange::new(0.0, 0.0));
        let key = GroundReliefOcclusionKey::new(3000.0, 8, 16);
        assert_eq!(tile.set_occlusion(Some(2), Some(key)), None);
        assert_eq!(tile.cost_in_bytes(), 8 + (4 + 8) * 2 + 256);
        assert_eq!(tile.set_occlusion(Some(3), Some(key)), Some(2));
        assert_ne!(GroundReliefTile::new(0, 2, Arc::new(vec![0; 4]), ClosedRange::new(0.0, 0.0)).id(), tile.id());
        assert_eq!(tile.into_textures(), (1, Some(3)));
    }

    fn tile_edge<X>(tile: &GroundReliefTile<X>, edge: Edge) -> Vec<f32> {
        tile.original_edge(edge).iter().map(|&bits| f32_from_f16_bits(bits)).collect()
    }
}
