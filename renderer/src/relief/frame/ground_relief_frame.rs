// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground relief of one frame, as everything of the frame reads it (the
//! web's `ground-relief-frame.ts`, the Swift `GroundReliefFrame`).

use map_frame::planner::T;

use super::ground_relief_hillshade::GroundReliefHillshade;
use crate::relief::lifts::ground_relief::{GroundRelief, GroundReliefPlacement};
use crate::relief::store::{ClosedRange, GroundReliefStore, GroundReliefTerrainIn, GroundReliefTerrainSource, GroundReliefTextures, GroundReliefTile};

/// The store's terrain as a frame reads it, the store seen without its
/// terrain source: what lets a frame be handed to the tiles as one type
/// whatever the source.
pub trait GroundReliefTerrains<X> {
    fn version(&self) -> u64;
    fn height_range_metres(&self) -> Option<ClosedRange>;
    fn camera_terrain_zoom(&self) -> i32;
    fn terrain_zoom(&self, target_zoom: i32) -> i32;
    fn terrain(&self, at: T) -> Option<GroundReliefTerrainIn<'_, X>>;
    fn finest_terrain(&self, over: T, terrain_zoom: i32, or_coarser: bool) -> Option<(T, &GroundReliefTile<X>)>;
    fn terrain_source(&self, tile: T, target_zoom: i32) -> T;
    fn displacement_source(&self, tile: T, target_zoom: i32) -> T;
    fn is_resident(&self, tile: T) -> bool;
}

impl<X: GroundReliefTextures, S: GroundReliefTerrainSource> GroundReliefTerrains<X::Texture> for GroundReliefStore<X, S> {
    fn version(&self) -> u64 {
        GroundReliefStore::version(self)
    }
    fn height_range_metres(&self) -> Option<ClosedRange> {
        GroundReliefStore::height_range_metres(self)
    }
    fn camera_terrain_zoom(&self) -> i32 {
        GroundReliefStore::camera_terrain_zoom(self)
    }
    fn terrain_zoom(&self, target_zoom: i32) -> i32 {
        GroundReliefStore::terrain_zoom(self, target_zoom)
    }
    fn terrain(&self, at: T) -> Option<GroundReliefTerrainIn<'_, X::Texture>> {
        GroundReliefStore::terrain(self, at)
    }
    fn finest_terrain(&self, over: T, terrain_zoom: i32, or_coarser: bool) -> Option<(T, &GroundReliefTile<X::Texture>)> {
        GroundReliefStore::finest_terrain(self, over, terrain_zoom, or_coarser)
    }
    fn terrain_source(&self, tile: T, target_zoom: i32) -> T {
        GroundReliefStore::terrain_source(self, tile, target_zoom)
    }
    fn displacement_source(&self, tile: T, target_zoom: i32) -> T {
        GroundReliefStore::displacement_source(self, tile, target_zoom)
    }
    fn is_resident(&self, tile: T) -> bool {
        GroundReliefStore::is_resident(self, tile)
    }
}

/// The values a frame draws the relief by, settled once a frame (`GroundReliefFrameState::values`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundReliefFrameValues {
    /// Whether the frame is on the terrain: off it every tile lies on the plane.
    pub is_active: bool,
    /// How much taller than the terrain the ground is drawn: the exaggeration times the eased rise.
    pub strength: f64,
    /// How much of the relief stands, 0 to 1, before the easing.
    pub standing_share: f64,
    /// The terrain under the point the camera looks at, which lies at the world's origin.
    pub datum_metres: f64,
    /// The world units a metre of terrain rises by, one for every tile of the frame.
    pub world_units_per_metre: f64,
    pub hillshade: GroundReliefHillshade,
    /// The strength the fills darken by where the terrain hides the sky (x), and whether they draw the occlusion alone (y).
    pub occlusion_uniform: [f32; 4],
    pub casts_shadows: bool,
    pub from_tile_zoom: i32,
    pub collapse_tile_zoom: i32,
}

/// The ground relief of one frame, as everything of the frame reads it: the
/// values the frame draws the relief by, settled once, and the terrain
/// tiles in, read through them. Whatever reads it reads one frame's relief
/// throughout.
///
/// Off the terrain (`is_active` false) every tile and whatever stands on it
/// lies on the plane: no relief is handed out, and every height reads 0.
pub struct GroundReliefFrame<'a, X> {
    terrains: &'a dyn GroundReliefTerrains<X>,
    pub values: GroundReliefFrameValues,
}

impl<X> Clone for GroundReliefFrame<'_, X> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<X> Copy for GroundReliefFrame<'_, X> {}

impl<X> std::ops::Deref for GroundReliefFrame<'_, X> {
    type Target = GroundReliefFrameValues;
    fn deref(&self) -> &GroundReliefFrameValues {
        &self.values
    }
}

/// A point's uv in the tile of `zoom` that holds it.
struct PointInTile {
    tile: T,
    u: f64,
    v: f64,
}

fn point_in_tile(point: [f64; 2], zoom: i32) -> PointInTile {
    let z = zoom.max(0);
    let count = f64::from(1u32 << z.min(31));
    let x = map_geo::projection::wrap_normalized_world_x(point[0]);
    let y = map_geo::projection::clamp_normalized_world_y(point[1]);
    let column = (x * count).floor().min(count - 1.0);
    let row = (y * count).floor().min(count - 1.0);
    PointInTile { tile: T { z, x: column as i32, y: row as i32 }, u: x * count - column, v: y * count - row }
}

impl<'a, X> GroundReliefFrame<'a, X> {
    pub fn new(terrains: &'a dyn GroundReliefTerrains<X>, values: GroundReliefFrameValues) -> GroundReliefFrame<'a, X> {
        GroundReliefFrame { terrains, values }
    }

    /// The store's terrain, for what plans by it (the planner's `Relief`).
    pub fn terrains(&self) -> &'a dyn GroundReliefTerrains<X> {
        self.terrains
    }

    // The terrain in.

    /// The terrain tiles in and their welds: a change draws the frame again.
    pub fn version(&self) -> u64 {
        self.terrains.version()
    }

    pub fn height_range_metres(&self) -> Option<ClosedRange> {
        self.terrains.height_range_metres()
    }

    pub fn camera_terrain_zoom(&self) -> i32 {
        self.terrains.camera_terrain_zoom()
    }

    pub fn terrain_zoom(&self, target_zoom: i32) -> i32 {
        self.terrains.terrain_zoom(target_zoom)
    }

    // Reading the relief.

    /// The relief of a ground tile out of one terrain tile, `source`, the
    /// one its placement is bound to (`Placement::displacement` or
    /// `Placement::terrain`). `None` off the terrain, and for a source not
    /// in: the placement bound to it lies flat.
    pub fn relief(&self, tile: T, source: T) -> Option<GroundRelief<'a, X>> {
        if !self.is_active || source.z > tile.z {
            return None;
        }
        let (terrain, occlusion) = self.terrains.terrain(source)?;
        Some(GroundRelief::new(terrain, GroundReliefPlacement::of(tile, source), self.strength, occlusion))
    }

    /// The relief under a tile out of the terrain of `terrain_zoom` over it,
    /// or the finest coarser one in while that is on its way: what the
    /// camera and the frame's datum read. It carries no occlusion of the sky.
    pub fn relief_of_zoom(&self, tile: T, terrain_zoom: i32, or_coarser: bool) -> Option<GroundRelief<'a, X>> {
        if !self.is_active {
            return None;
        }
        let (source, terrain) = self.terrains.finest_terrain(tile, terrain_zoom, or_coarser)?;
        Some(GroundRelief::new(terrain, GroundReliefPlacement::of(tile, source), self.strength, None))
    }

    /// The relief under a point of the world, from the terrain tile of `zoom` that holds it or the finest coarser one in, with the point's uv in the tile.
    fn relief_at(&self, point: [f64; 2], zoom: i32) -> Option<(GroundRelief<'a, X>, f64, f64)> {
        let at = point_in_tile(point, zoom);
        let relief = self.relief_of_zoom(at.tile, at.tile.z, true)?;
        Some((relief, at.u, at.v))
    }

    /// The terrain's height in metres under a point of the world, bilinear
    /// as the vertex stage samples it. `None` while no terrain over the
    /// point is in, zero off the terrain.
    pub fn elevation(&self, point: [f64; 2], terrain_zoom: i32) -> Option<f64> {
        if !self.is_active {
            return Some(0.0);
        }
        let (relief, u, v) = self.relief_at(point, terrain_zoom)?;
        Some(relief.metres_at_tile_uv(u, v))
    }

    /// How much taller than the terrain the ground under a point of the world is drawn this frame: zero off the terrain, `None` while no terrain over the point is in.
    pub fn strength_at(&self, point: [f64; 2], terrain_zoom: i32) -> Option<f64> {
        if !self.is_active {
            return Some(0.0);
        }
        self.relief_at(point, terrain_zoom).map(|_| self.strength)
    }

    /// The terrain under a point of the world as drawn: the datum plus the height over it at the frame's strength, in metres.
    pub fn drawn_metres(&self, point: [f64; 2], terrain_zoom: i32) -> Option<f64> {
        if !self.is_active {
            return Some(0.0);
        }
        let (relief, u, v) = self.relief_at(point, terrain_zoom)?;
        Some(self.datum_metres + relief.drawn_metres_at_tile_uv(u, v, self.datum_metres))
    }

    /// How far the ground under a point of the world is drawn above the
    /// plane, in world units: what stands on the ground at that point is
    /// lifted by it. Zero off the terrain, `None` while no terrain over the
    /// point is in.
    pub fn lift_world_units(&self, point: [f64; 2], terrain_zoom: i32) -> Option<f64> {
        if !self.is_active {
            return Some(0.0);
        }
        let (relief, u, v) = self.relief_at(point, terrain_zoom)?;
        Some(relief.drawn_metres_at_tile_uv(u, v, self.datum_metres) * self.world_units_per_metre)
    }
}
