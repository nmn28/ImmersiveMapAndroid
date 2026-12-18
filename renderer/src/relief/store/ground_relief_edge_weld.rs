// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Welds a terrain tile's edges to its neighbours' of the same zoom (the
//! web's `ground-relief-edge-weld.ts`, the Swift `GroundReliefEdgeWeld`).

use std::ops::Range;

use ground_relief::{f16_bits, f32_from_f16_bits};
use map_frame::planner::T;

use super::ground_relief_tile::{Edge, GroundReliefTile};
use crate::relief::tile_key;

/// One write into a tile's texels: a rectangle of `width` by `height` from
/// the column `x` and the row `y`, row by row, its values in the writes'
/// own buffer (`GroundReliefEdgeWeldWrites::values`). The tile is named by
/// its address and its id, so a write for a tile that left meanwhile finds nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundReliefEdgeWeldWrite {
    pub tile: u64,
    pub id: u64,
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub values: Range<usize>,
}

/// Writes waiting for a frame's start, their values in one buffer: kept
/// from frame to frame, so a weld allocates nothing once the buffers have grown.
#[derive(Debug, Default)]
pub struct GroundReliefEdgeWeldWrites {
    pub writes: Vec<GroundReliefEdgeWeldWrite>,
    pub values: Vec<u16>,
}

impl GroundReliefEdgeWeldWrites {
    pub fn is_empty(&self) -> bool {
        self.writes.is_empty()
    }

    pub fn clear(&mut self) {
        self.writes.clear();
        self.values.clear();
    }

    /// A write's values.
    pub fn values_of(&self, write: &GroundReliefEdgeWeldWrite) -> &[u16] {
        &self.values[write.values.clone()]
    }

    /// A write into the tile `id` at `tile`, of the rectangle `[x, y, width, height]`.
    fn push(&mut self, tile: T, id: u64, [x, y, width, height]: [usize; 4], values: Range<usize>) {
        self.writes.push(GroundReliefEdgeWeldWrite { tile: tile_key(tile), id, x, y, width, height, values });
    }

    /// The means of two edges texel by texel, without their end texels, as half floats: where they are in the buffer.
    fn means(&mut self, first: &[u16], second: &[u16]) -> Range<usize> {
        let start = self.values.len();
        for index in 1..first.len() - 1 {
            self.values.push(f16_bits((f32_from_f16_bits(first[index]) + f32_from_f16_bits(second[index])) / 2.0));
        }
        start..self.values.len()
    }
}

/// A tile around a point of the grid, with its corner there.
type Corner<'a, X> = (T, &'a GroundReliefTile<X>, usize, usize);

/// Welds a terrain tile's edges to its neighbours' of the same zoom.
///
/// A terrain tile's pixel is a cell, its height the cell's middle's
/// (Terrarium, Mapbox Terrain-RGB): no pixel lies on the tile's edge, whose
/// height is between the tile's last pixel and its neighbour's first. The
/// ground over a tile reads its edge as the last pixel (the sampler clamps
/// at it), the ground over the neighbour as the first one, and the two meet
/// with a step as tall as the slope over one pixel: a crack tens of metres
/// high on a mountain at the coarse zooms. Welded, both edges hold the mean
/// of the two pixels, the height on the edge itself, and the ground closes.
///
/// Each edge but its two end texels is welded with the neighbour across it.
/// Each corner texel, where four tiles meet, takes the mean of the corners
/// of the tiles that are in, so every one of them holds the same. A tile
/// with no neighbour in keeps its edge as decoded, and is welded when the
/// neighbour arrives. The means are of the decoded edges
/// (`GroundReliefTile::original_edge`), so the weld is the same in any
/// order of arrival. Tiles of another size are left apart.
pub struct GroundReliefEdgeWeld;

impl GroundReliefEdgeWeld {
    /// The writes that weld `terrain`, just arrived at `tile`, to the
    /// neighbours `neighbour` finds in, pushed onto `writes`: its four edges
    /// and its four corners, and the neighbours' sides of them.
    pub fn writes<'a, X>(tile: T, terrain: &'a GroundReliefTile<X>, neighbour: impl Fn(T) -> Option<&'a GroundReliefTile<X>>, writes: &mut GroundReliefEdgeWeldWrites) {
        let size = terrain.size();
        if size < 2 || !(0..31).contains(&tile.z) {
            return;
        }
        let count = 1i32 << tile.z;
        let find = |x: i32, y: i32| -> Option<(T, &'a GroundReliefTile<X>)> {
            if y < 0 || y >= count {
                return None;
            }
            let at = T { z: tile.z, x: x.rem_euclid(count), y };
            let found = if at == tile { Some(terrain) } else { neighbour(at) };
            found.filter(|found| found.size() == size).map(|found| (at, found))
        };
        let inner = size - 2;
        let id = terrain.id();

        // The edges: the tile's side and the neighbour's, without the end
        // texels, which are the corners'.
        if inner > 0 {
            if let Some((at, east)) = find(tile.x + 1, tile.y).filter(|(_, east)| east.id() != id) {
                let mean = writes.means(terrain.original_edge(Edge::East), east.original_edge(Edge::West));
                writes.push(tile, id, [size - 1, 1, 1, inner], mean.clone());
                writes.push(at, east.id(), [0, 1, 1, inner], mean);
            }
            if let Some((at, west)) = find(tile.x - 1, tile.y).filter(|(_, west)| west.id() != id) {
                let mean = writes.means(terrain.original_edge(Edge::West), west.original_edge(Edge::East));
                writes.push(tile, id, [0, 1, 1, inner], mean.clone());
                writes.push(at, west.id(), [size - 1, 1, 1, inner], mean);
            }
            if let Some((at, north)) = find(tile.x, tile.y - 1) {
                let mean = writes.means(terrain.original_edge(Edge::North), north.original_edge(Edge::South));
                writes.push(tile, id, [1, 0, inner, 1], mean.clone());
                writes.push(at, north.id(), [1, size - 1, inner, 1], mean);
            }
            if let Some((at, south)) = find(tile.x, tile.y + 1) {
                let mean = writes.means(terrain.original_edge(Edge::South), south.original_edge(Edge::North));
                writes.push(tile, id, [1, size - 1, inner, 1], mean.clone());
                writes.push(at, south.id(), [1, 0, inner, 1], mean);
            }
        }

        // The corners, by the point of the tile grid each lies on: the four
        // tiles around the point, each by its corner there.
        let last = size - 1;
        let points = [(tile.x, tile.y), (tile.x + 1, tile.y), (tile.x, tile.y + 1), (tile.x + 1, tile.y + 1)];
        // Each tile around the point by its corner there: the north-west
        // tile by its south-east corner, the north-east by its south-west,
        // the south-west by its north-east, the south-east by its north-west.
        let around = [(-1, -1, last, last), (0, -1, 0, last), (-1, 0, last, 0), (0, 0, 0, 0)];
        for (point_x, point_y) in points {
            let mut corners: [Option<Corner<'_, X>>; 4] = [None; 4];
            let mut found_count = 0;
            for (dx, dy, corner_x, corner_y) in around {
                // At the lowest zooms a tile is its own neighbour across the
                // antimeridian: its corner counts once.
                let Some((at, found)) = find(point_x + dx, point_y + dy) else { continue };
                if corners[..found_count].iter().flatten().any(|corner| corner.1.id() == found.id()) {
                    continue;
                }
                corners[found_count] = Some((at, found, corner_x, corner_y));
                found_count += 1;
            }
            if found_count <= 1 {
                continue;
            }
            let total: f32 = corners.iter().flatten().map(|&(_, found, x, y)| f32_from_f16_bits(found.original_corner(x, y))).sum();
            let start = writes.values.len();
            writes.values.push(f16_bits(total / found_count as f32));
            for &(at, found, x, y) in corners.iter().flatten() {
                writes.push(at, found.id(), [x, y, 1, 1], start..start + 1);
            }
        }
    }
}
