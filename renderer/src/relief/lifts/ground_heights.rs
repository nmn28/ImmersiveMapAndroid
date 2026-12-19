// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground relief as what is placed on it reads it on the CPU: the
//! labels, and whether the app's layers lie in the raised ground's depth
//! band. The flat tiles own the terrain. Once a frame, before anything is
//! drawn, they hand this table the frame's datum and rise and the heights
//! of the terrain tiles in, shared with the store rather than copied
//! (`SharedGroundHeights`), and as they plan the terrain each source's
//! ground rises by. A weld written into a tile the table shares copies the
//! tile's heights once, as a worker's share does.
//!
//! A point of a tile is lifted as the ground of its tile is drawn
//! (`tile_lift`, the Swift `GroundReliefTileLift`): by the terrain its
//! placements rise by. The pins, the annotations, the scene models and the
//! taps stay on the ground's base plane, as the Swift engine has them.
//!
//! Off the terrain the table says so (`is_active`) and nothing is read.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use map_frame::planner::{Placement, T};

use crate::relief::store::ground_relief_tile::metres_at_texture_uv;
use crate::relief::{KeyMap, tile_key};

/// The table the flat tiles fill and the rest of the frame reads.
pub type SharedGroundHeights = Arc<Mutex<GroundHeights>>;

/// One terrain tile's heights, shared with the store's tile.
struct TerrainHeights {
    id: u64,
    revision: u64,
    size: usize,
    halves: Arc<Vec<u16>>,
    texture: Option<crate::vulkan::Image>,
}

/// The ground relief of the last frame the flat tiles planned, as the CPU reads it.
#[derive(Default)]
pub struct GroundHeights {
    is_active: bool,
    datum_metres: f64,
    /// The world units a metre of terrain rises by this frame: the world's scale times the relief's strength.
    rise_per_metre: f64,
    /// The store's version the terrain tiles were taken at.
    store_version: Option<u64>,
    terrains: KeyMap<TerrainHeights>,
    /// The terrain each source's ground rises by, by its tile's key and world copy.
    displacements: HashMap<(u64, i32), T>,
    displacements_hash: u64,
    /// The cells a side of the grid each tile zoom's ground rises on, 0 where it stays flat.
    path_cells: [u16; 32],
}

/// What a frame's relief is, for `GroundHeights::settle`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundHeightsFrame {
    pub is_active: bool,
    pub datum_metres: f64,
    pub world_units_per_metre: f64,
    pub strength: f64,
}

/// How far the drawn ground of one tile rises under its points: the
/// terrain its placements rise by, where the tile lies in it, the datum and
/// the rise.
#[derive(Clone, Copy)]
pub struct TileLift<'a> {
    terrain: &'a TerrainHeights,
    origin: [f64; 2],
    scale: f64,
    datum_metres: f64,
    rise_per_metre: f64,
}

impl TileLift<'_> {
    /// The terrain's metres under the point at `(u, v)` of the tile, v from its north edge.
    pub fn metres(&self, u: f64, v: f64) -> f64 {
        let (u, v) = (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
        metres_at_texture_uv(&self.terrain.halves, self.terrain.size, self.origin[0] + u * self.scale, self.origin[1] + v * self.scale)
    }

    /// The lift under the point at `(u, v)` of the tile, in world units.
    pub fn world_units(&self, u: f64, v: f64) -> f64 {
        (self.metres(u, v) - self.datum_metres) * self.rise_per_metre
    }

    pub fn datum_metres(&self) -> f64 {
        self.datum_metres
    }

    pub fn rise_per_metre(&self) -> f64 {
        self.rise_per_metre
    }

    /// The GPU `R16_SFLOAT` height texture of the backing terrain tile, when settled with GPU textures.
    pub fn texture(&self) -> Option<&crate::vulkan::Image> {
        self.terrain.texture.as_ref()
    }

    /// Unique identifier of the backing terrain tile.
    pub fn terrain_id(&self) -> u64 {
        self.terrain.id
    }

    /// Sub-rectangle `(origin_x, origin_y, scale)` locating this tile inside the backing terrain tile texture.
    pub fn subrect(&self) -> [f32; 3] {
        [self.origin[0] as f32, self.origin[1] as f32, self.scale as f32]
    }

    /// What the metres read under the tile's points depend on: the terrain
    /// tile, its welds and where the tile lies in it.
    pub fn key(&self) -> [u64; 4] {
        [self.terrain.id, self.terrain.revision, self.origin[0].to_bits() ^ self.origin[1].to_bits().rotate_left(32), self.scale.to_bits()]
    }
}

fn mix(hash: u64, value: u64) -> u64 {
    let mixed = (hash ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    mixed ^ (mixed >> 29)
}

impl GroundHeights {
    /// The frame's datum, rise and terrain, the store's tiles taken anew
    /// when its version moved (`tiles` is asked only then). Off the
    /// terrain the tiles are let go.
    pub fn settle<'a>(&mut self, frame: GroundHeightsFrame, store_version: u64, tiles: impl FnOnce() -> Box<dyn Iterator<Item = (T, u64, u64, usize, Arc<Vec<u16>>)> + 'a>) {
        self.settle_with_textures(frame, store_version, || Box::new(tiles().map(|(at, id, rev, size, halves)| (at, id, rev, size, halves, None))))
    }

    /// Like [`Self::settle`], also sharing each terrain tile's GPU `R16_SFLOAT` height texture
    /// so Endure kit & water shaders can bind it directly without duplicating uploads.
    #[allow(clippy::type_complexity)]
    pub fn settle_with_textures<'a>(
        &mut self,
        frame: GroundHeightsFrame,
        store_version: u64,
        tiles: impl FnOnce() -> Box<dyn Iterator<Item = (T, u64, u64, usize, Arc<Vec<u16>>, Option<crate::vulkan::Image>)> + 'a>,
    ) {
        self.is_active = frame.is_active;
        if !frame.is_active {
            self.release();
            return;
        }
        self.datum_metres = frame.datum_metres;
        self.rise_per_metre = frame.world_units_per_metre * frame.strength;
        if self.store_version != Some(store_version) {
            self.terrains.clear();
            for (at, id, revision, size, halves, texture) in tiles() {
                self.terrains.insert(tile_key(at), TerrainHeights { id, revision, size, halves, texture });
            }
            self.store_version = Some(store_version);
        }
    }

    /// Returns `(is_active, datum_metres, rise_per_metre)` for the current frame.
    pub fn frame_params(&self) -> (bool, f64, f64) {
        (self.is_active, self.datum_metres, self.rise_per_metre)
    }

    /// Bilinearly samples terrain elevation in metres at `(lng_deg, lat_deg)` from the finest
    /// resident terrain tile covering that coordinate, or `None` if no terrain tile covers it.
    pub fn elevation(&self, lng_deg: f64, lat_deg: f64) -> Option<f64> {
        if self.terrains.is_empty() {
            return None;
        }
        let limit = map_geo::projection::max_mercator_latitude();
        let lat_rad = lat_deg.to_radians().clamp(-limit, limit);
        let lon_rad = lng_deg.to_radians();
        let [nx, ny] = map_geo::projection::world_mercator(lat_rad, lon_rad);
        for z in (0..=16).rev() {
            let n = f64::from(1u32 << z);
            let fx = (nx * n).clamp(0.0, n - 1e-9);
            let fy = (ny * n).clamp(0.0, n - 1e-9);
            let tx = fx.floor() as i32;
            let ty = fy.floor() as i32;
            if let Some(terrain) = self.terrains.get(&tile_key(T { z, x: tx, y: ty })) {
                let u = (fx - f64::from(tx)).clamp(0.0, 1.0);
                let v = (fy - f64::from(ty)).clamp(0.0, 1.0);
                return Some(metres_at_texture_uv(&terrain.halves, terrain.size, u, v));
            }
        }
        None
    }

    /// The terrain each source's ground rises by this frame: the finest of its placements'.
    pub fn set_displacements(&mut self, placements: &[Placement]) {
        self.displacements.clear();
        if !self.is_active {
            self.displacements_hash = 0;
            return;
        }
        crate::tiles::relief::displacements_into(placements, &mut self.displacements);
        let mut hash = 0;
        for placement in placements {
            if let Some(terrain) = placement.displacement {
                hash = mix(mix(mix(hash, tile_key(placement.source)), placement.place_in.wrap as u64), tile_key(terrain));
            }
        }
        self.displacements_hash = hash;
    }

    /// The grid each tile zoom's ground rises on (`grid_cells`), from `from_tile_zoom` on.
    pub fn set_path_cells(&mut self, from_tile_zoom: i32, grid_cells: impl Fn(i32) -> u32) {
        for (zoom, cells) in self.path_cells.iter_mut().enumerate() {
            let zoom = zoom as i32;
            *cells = if zoom >= from_tile_zoom { grid_cells(zoom).min(u32::from(u16::MAX)) as u16 } else { 0 };
        }
    }

    /// Lets go of the terrain: the next frame on it takes the store's tiles anew.
    pub fn release(&mut self) {
        self.is_active = false;
        self.terrains.clear();
        self.store_version = None;
        self.displacements.clear();
        self.displacements_hash = 0;
    }

    /// Whether the frame is on the terrain: off it everything lies on the plane.
    pub fn is_active(&self) -> bool {
        self.is_active
    }

    /// What the lifts depend on: a change places what stands on the ground again.
    pub fn signature(&self) -> u64 {
        if !self.is_active {
            return 0;
        }
        let mut hash = mix(self.store_version.unwrap_or(0), self.datum_metres.to_bits());
        hash = mix(hash, self.rise_per_metre.to_bits());
        mix(hash, self.displacements_hash)
    }

    /// The step a road name's path of a tile of `tile_zoom` is cut at, in
    /// tile uv: the grid its ground rises on, as the road's ribbon is cut
    /// (`TileParseOptions::relief_subdivision_step`). `None` where the ground stays flat.
    pub fn path_step(&self, tile_zoom: i32) -> Option<f64> {
        let cells = *self.path_cells.get(usize::try_from(tile_zoom).ok()?)?;
        (cells > 0).then(|| 1.0 / f64::from(cells))
    }

    /// The lift of a tile's ground, by the terrain its placements rise by:
    /// `None` off the terrain and where the tile lies on the plane.
    pub fn tile_lift(&self, tile: T, wrap: i32) -> Option<TileLift<'_>> {
        if !self.is_active {
            return None;
        }
        let source = *self.displacements.get(&(tile_key(tile), wrap))?;
        if source.z > tile.z {
            return None;
        }
        let terrain = self.terrains.get(&tile_key(source))?;
        let placement = crate::relief::lifts::GroundReliefPlacement::of(tile, source);
        Some(TileLift { terrain, origin: [f64::from(placement.origin_x), f64::from(placement.origin_y)], scale: f64::from(placement.scale), datum_metres: self.datum_metres, rise_per_metre: self.rise_per_metre })
    }

    /// Samples terrain elevation for any tile `(z, x, y)` (even if its zoom differs from the
    /// basemap placement zoom) by checking the tile's placement displacement first and falling
    /// back to the finest resident ancestor terrain tile.
    pub fn tile_lift_or_ancestor(&self, tile: T, wrap: i32) -> Option<TileLift<'_>> {
        if let Some(lift) = self.tile_lift(tile, wrap) {
            return Some(lift);
        }
        if !self.is_active || tile.z < 0 {
            return None;
        }
        for z in (0..=tile.z).rev() {
            let shift = (tile.z - z) as u32;
            if shift >= 32 {
                continue;
            }
            let cand = T { z, x: tile.x >> shift, y: tile.y >> shift };
            if let Some(terrain) = self.terrains.get(&tile_key(cand)) {
                let placement = crate::relief::lifts::GroundReliefPlacement::of(tile, cand);
                return Some(TileLift {
                    terrain,
                    origin: [f64::from(placement.origin_x), f64::from(placement.origin_y)],
                    scale: f64::from(placement.scale),
                    datum_metres: self.datum_metres,
                    rise_per_metre: self.rise_per_metre,
                });
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame on a terrain of one zoom-1 tile, the north-east quarter of the world, 4 texels a side, rising 100 m a column toward the east.
    fn heights() -> GroundHeights {
        let metres: Vec<f32> = (0..16).map(|index| (index % 4) as f32 * 100.0).collect();
        let halves = Arc::new(ground_relief::halves(&metres));
        let mut heights = GroundHeights::default();
        let frame = GroundHeightsFrame { is_active: true, datum_metres: 0.0, world_units_per_metre: 0.01, strength: 1.0 };
        heights.settle(frame, 1, || Box::new(std::iter::once((T { z: 1, x: 1, y: 0 }, 7, 0, 4, halves))));
        heights
    }

    #[test]
    fn a_tile_rises_by_the_terrain_of_its_placements() {
        let mut heights = heights();
        let tile = T { z: 2, x: 3, y: 0 };
        let slot = map_frame::planner::Slot { tile, wrap: 0 };
        let placement = Placement { source: tile, place_in: slot, slot, rules: map_frame::planner::Rules { lines: true, labels: true, raster: -1 }, terrain: Some(T { z: 1, x: 1, y: 0 }), displacement: Some(T { z: 1, x: 1, y: 0 }) };
        let before = heights.signature();
        heights.set_displacements(&[placement]);
        assert_ne!(heights.signature(), before);
        let lift = heights.tile_lift(tile, 0).expect("on the terrain");
        // The tile's east edge is the terrain's east edge.
        assert!((lift.world_units(1.0, 0.5) - 3.0).abs() < 1e-3);
        assert!(heights.tile_lift(tile, 1).is_none(), "another world copy has no placement");
        heights.set_path_cells(2, |zoom| 16 << (zoom - 2));
        assert_eq!((heights.path_step(1), heights.path_step(3)), (None, Some(1.0 / 32.0)));
        heights.release();
        assert!(heights.tile_lift(tile, 0).is_none() && heights.signature() == 0, "off the terrain nothing is read");
    }
}
