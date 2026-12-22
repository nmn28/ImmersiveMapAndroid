// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's buildings a model stands in for, left out of the frame: the
//! Swift engine's `HiddenBuildingIndexBuffers` over the core's
//! `map_frame::buildings::hidden`.
//!
//! A building names the model that stands in for it (the `model` tag of its
//! feature), and while a model of that id is drawn its buildings are not, at
//! every zoom alike. A tile's buildings are one run of indices in its arena,
//! and where each model's lie in it the tile says (`BuildingTile::model_ranges`).
//! The arena cannot change: the building comes back when its model goes, and
//! the frames in flight still read it. So a tile with hidden buildings gets a
//! working buffer of its own, a copy of its indices without their ranges,
//! and draws that. The vertices are shared, only indices are copied, and only
//! for the tiles that hold a hidden building. The copy is made on the CPU
//! from the arena's memory, which it shares with the GPU, as Swift does.
//!
//! A working buffer is built in the frame the hidden buildings change and
//! kept for as long as its tile lives. With nothing hidden (the models are
//! gone, or not shown yet) the tile draws its own indices, and the working
//! buffer waits: the same buildings hidden again cost nothing. The world
//! pass and the shadow casters draw the same tiles and share the buffers.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use map_frame::buildings::hidden::{copy_indices, index_runs_combined, working_layout};
use map_frame::planner::T;
use tile_parse::buildings::packing::IndexRun;

use super::building_tiles::BuildingTile;
use crate::vulkan::{Buffer, Device};

/// Mask for extracting the 44-bit OSM element ID from a Protomaps basemap feature ID.
pub const PROTOMAPS_OSM_ID_MASK: u64 = (1u64 << 44) - 1;

/// Geographic 3D AABB of one currently drawn archive model:
/// `min_x..=max_x`, `min_y..=max_y` in normalized Web Mercator `[0, 1]`,
/// and `min_z_m..=max_z_m` in metres above the model's ground datum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArchiveModelFootprint {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub min_z_m: f32,
    pub max_z_m: f32,
}

impl ArchiveModelFootprint {
    /// Converts a model's tile-space AABB (`bounds_min`, `bounds_max`, `0..4096` units,
    /// X east, Y north, Z up) in slippy tile `(z, x, y)` into normalized Web Mercator `[0, 1]`
    /// XY bounds and vertical height range in metres.
    pub fn from_model_tile_bounds(z: u32, x: u32, y: u32, bounds_min: [f32; 3], bounds_max: [f32; 3]) -> Option<Self> {
        if z > 24 {
            return None;
        }
        let tiles_per_axis = f64::from(1u32 << z);
        let extent = f64::from(model_tile::ModelTileContents::TILE_EXTENT);
        let x0 = (f64::from(x) + f64::from(bounds_min[0]) / extent) / tiles_per_axis;
        let x1 = (f64::from(x) + f64::from(bounds_max[0]) / extent) / tiles_per_axis;
        // Tile space Y is north-up (0 = south edge, 4096 = north edge);
        // Web Mercator Y is south-down (y / 2^z = north edge, (y + 1) / 2^z = south edge).
        let y0 = (f64::from(y) + 1.0 - f64::from(bounds_max[1]) / extent) / tiles_per_axis;
        let y1 = (f64::from(y) + 1.0 - f64::from(bounds_min[1]) / extent) / tiles_per_axis;
        let (min_x, max_x) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        let (min_y, max_y) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        if !(min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite() && max_x > min_x && max_y > min_y) {
            return None;
        }
        let tile_lat_rad = map_geo::projection::latitude_from_normalized_world_y((f64::from(y) + 0.5) / tiles_per_axis);
        let tile_size_m = 1.0 / map_geo::projection::world_units_per_meter(tile_lat_rad, tiles_per_axis).max(1e-12);
        let unit_m = tile_size_m / extent;
        let z0 = (f64::from(bounds_min[2]) * unit_m) as f32;
        let z1 = (f64::from(bounds_max[2]) * unit_m) as f32;
        if !(z0.is_finite() && z1.is_finite()) {
            return None;
        }
        Some(Self { min_x, min_y, max_x, max_y, min_z_m: z0.min(z1), max_z_m: z0.max(z1) })
    }

    /// Returns `true` if normalized Web Mercator `(nx, ny)` lies inside this footprint's XY bounds.
    #[inline]
    pub fn contains_mercator_xy(&self, nx: f64, ny: f64) -> bool {
        nx >= self.min_x && nx <= self.max_x && ny >= self.min_y && ny <= self.max_y
    }

    /// Returns `true` if normalized Web Mercator `(nx, ny)` at relative elevation `elev_m`
    /// lies inside this footprint's XY bounds and at or below its 3D AABB top (`max_z_m`).
    #[inline]
    pub fn contains_mercator_xyz(&self, nx: f64, ny: f64, elev_m: f32) -> bool {
        self.contains_mercator_xy(nx, ny) && elev_m <= self.max_z_m
    }

    /// Returns `true` if normalized Web Mercator `(nx, ny)` expanded horizontally by `pad_norm`
    /// lies inside this footprint's XY bounds and at or below its 3D AABB top (`max_z_m`).
    #[inline]
    pub fn contains_mercator_xyz_expanded(&self, nx: f64, ny: f64, elev_m: f32, pad_norm: f64) -> bool {
        let pad = pad_norm.max(0.0);
        nx >= self.min_x - pad && nx <= self.max_x + pad && ny >= self.min_y - pad && ny <= self.max_y + pad && elev_m <= self.max_z_m
    }

    /// Returns `true` if this footprint's XY bounds intersect the given normalized Mercator rect.
    #[inline]
    pub fn overlaps_mercator_rect(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> bool {
        self.max_x >= min_x && self.min_x <= max_x && self.max_y >= min_y && self.min_y <= max_y
    }
}

/// Shared Endure suppression state written by the model tiles and procedural buildings
/// subsystems and read by the basemap buildings, trees, and prop suppression helpers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReplacedBuildings {
    by_map_tile_zoom: BTreeMap<i32, BTreeSet<u64>>,
    /// Building OSM IDs (raw 44-bit or Protomaps feature IDs) explicitly hidden by the app.
    pub app_hidden_osm_ids: BTreeSet<u64>,
    /// Tiles `(z, x, y)` covered by procedural buildings whose plain extruded buildings are suppressed.
    pub procedural_covered_tiles: BTreeSet<(i32, i32, i32)>,
    /// Geographic AABBs of currently drawn archive models (used to suppress overlapping trees/props).
    pub model_footprints: Vec<ArchiveModelFootprint>,
    /// Monotonic revision bumped whenever `model_footprints` changes.
    pub footprints_version: u64,
    /// `z15` tiles `(15, x, y)` covered by dense Endure CHM/OSM trees (`>= 30` trees in tile),
    /// suppressing upstream basemap trees on `z >= 15` tiles while leaving `z14` intact.
    pub endure_tree_covered_z15_tiles: BTreeSet<(i32, i32, i32)>,
    /// `8.0 m` normalized Mercator clearance boxes for sparse Endure trees (`1..29` per z15 tile),
    /// applied only on upstream tiles with `z >= 15`.
    pub endure_tree_sparse_footprints: Vec<ArchiveModelFootprint>,
    /// Monotonic revision bumped ONLY when Endure tree suppression state changes (never per-frame).
    pub endure_tree_suppression_version: u64,
}

impl ReplacedBuildings {
    pub fn is_empty(&self) -> bool {
        self.by_map_tile_zoom.values().all(BTreeSet::is_empty) && self.app_hidden_osm_ids.is_empty() && self.procedural_covered_tiles.is_empty()
    }

    /// Replaces only the model-archive replaced building IDs and footprints, preserving
    /// app-hidden IDs and procedural tile coverage.
    pub fn set_model_archive(&mut self, by_map_tile_zoom: BTreeMap<i32, BTreeSet<u64>>, footprints: Vec<ArchiveModelFootprint>) {
        self.by_map_tile_zoom = by_map_tile_zoom;
        if self.model_footprints != footprints {
            self.model_footprints = footprints;
            self.footprints_version = self.footprints_version.wrapping_add(1);
        }
    }

    /// Clears only the model-archive replaced building IDs and footprints, preserving
    /// app-hidden IDs and procedural tile coverage.
    pub fn clear_model_archive(&mut self) {
        self.by_map_tile_zoom.clear();
        if !self.model_footprints.is_empty() {
            self.model_footprints.clear();
            self.footprints_version = self.footprints_version.wrapping_add(1);
        }
    }

    /// Sets the app-suppressed building OSM IDs (raw 44-bit or Protomaps feature IDs).
    pub fn set_app_hidden_osm_ids(&mut self, ids: impl IntoIterator<Item = u64>) {
        self.app_hidden_osm_ids = ids.into_iter().collect();
    }

    /// Sets the tiles `(z, x, y)` covered by procedural buildings.
    pub fn set_procedural_covered_tiles(&mut self, tiles: BTreeSet<(i32, i32, i32)>) {
        self.procedural_covered_tiles = tiles;
    }

    /// Replaces the Endure tree suppression state (dense CHM-covered z15 tiles + sparse 8 m
    /// tree footprints), bumping `endure_tree_suppression_version` only when changed.
    pub fn set_endure_tree_suppression(
        &mut self,
        covered_z15_tiles: BTreeSet<(i32, i32, i32)>,
        sparse_footprints: Vec<ArchiveModelFootprint>,
    ) {
        if self.endure_tree_covered_z15_tiles != covered_z15_tiles
            || self.endure_tree_sparse_footprints != sparse_footprints
        {
            self.endure_tree_covered_z15_tiles = covered_z15_tiles;
            self.endure_tree_sparse_footprints = sparse_footprints;
            self.endure_tree_suppression_version = self.endure_tree_suppression_version.wrapping_add(1);
        }
    }

    /// Returns `true` if upstream basemap trees for tile `(z, x, y)` are wholly suppressed
    /// by a dense Endure CHM-covered z15 tile. Always returns `false` for `z < 15` (`z14` intact).
    #[inline]
    pub fn is_endure_tree_tile_covered(&self, z: i32, x: i32, y: i32) -> bool {
        if z < 15 || x < 0 || y < 0 || self.endure_tree_covered_z15_tiles.is_empty() {
            return false;
        }
        let shift = (z - 15) as u32;
        if shift >= 31 {
            return false;
        }
        self.endure_tree_covered_z15_tiles.contains(&(15, x >> shift, y >> shift))
    }

    /// Returns `true` if a basemap tile `(z, x, y)` is covered by a procedural building tile
    /// (exact match or ancestor cover).
    pub fn is_tile_procedurally_covered(&self, z: i32, x: i32, y: i32) -> bool {
        is_tile_in_covered_set(&self.procedural_covered_tiles, z, x, y)
    }

    /// Filters `quarters` (`0..4`: 0=NW, 1=NE, 2=SW, 3=SE) removing any quarter whose child tile
    /// `(z+1, x*2+dx, y*2+dy)` or finer descendant is covered, or returning `0` if `tile` or any
    /// ancestor (`pz <= tile.z`) is covered.
    pub fn procedural_uncovered_quarters(&self, tile: T, quarters: u8) -> u8 {
        procedural_uncovered_quarters(tile, quarters, &self.procedural_covered_tiles)
    }

    /// The ids left out of a map tile of `zoom`, combined with app-hidden OSM IDs.
    pub fn ids(&self, zoom: i32) -> BTreeSet<u64> {
        let mut out = if let Some(exact) = self.by_map_tile_zoom.get(&zoom) {
            exact.clone()
        } else {
            match self.by_map_tile_zoom.last_key_value() {
                Some((&deepest, ids)) if zoom > deepest => ids.clone(),
                _ => BTreeSet::new(),
            }
        };
        out.extend(&self.app_hidden_osm_ids);
        out
    }

    pub fn form_union(&mut self, other: &BTreeMap<i32, BTreeSet<u64>>) {
        for (zoom, ids) in other {
            self.by_map_tile_zoom.entry(*zoom).or_default().extend(ids);
        }
    }

    /// Returns all unique raw 44-bit OSM IDs currently replaced by loaded model-archive tiles across all zooms.
    pub fn all_model_archive_osm_ids(&self) -> Vec<u64> {
        let mut all = BTreeSet::new();
        for ids in self.by_map_tile_zoom.values() {
            all.extend(ids.iter().map(|&id| id & PROTOMAPS_OSM_ID_MASK));
        }
        all.into_iter().collect()
    }
}

fn is_tile_in_covered_set(covered: &BTreeSet<(i32, i32, i32)>, z: i32, x: i32, y: i32) -> bool {
    if covered.is_empty() || z < 0 || x < 0 || y < 0 {
        return false;
    }
    if covered.contains(&(z, x, y)) {
        return true;
    }
    for &(pz, px, py) in covered {
        if pz < z {
            let shift = (z - pz) as u32;
            if shift < 32 && (x >> shift) == px && (y >> shift) == py {
                return true;
            }
        }
    }
    false
}

/// Filters a tile's quarter mask (`0..4`: 0=NW, 1=NE, 2=SW, 3=SE) removing any
/// quarter whose child tile `(z+1, x*2+(q&1), y*2+(q>>1))` or any finer descendant
/// `(cz > z+1)` of that child is in `covered_tiles`, or returning `0` if `tile` or
/// any ancestor `(pz <= tile.z)` is covered.
pub fn procedural_uncovered_quarters(tile: T, quarters: u8, covered_tiles: &BTreeSet<(i32, i32, i32)>) -> u8 {
    if covered_tiles.is_empty() || quarters == 0 {
        return quarters;
    }
    if is_tile_in_covered_set(covered_tiles, tile.z, tile.x, tile.y) {
        return 0;
    }
    if tile.z < 0 || tile.z >= 30 || tile.x < 0 || tile.y < 0 {
        return quarters;
    }
    let child_z = tile.z + 1;
    let mut kept = quarters;
    for q in 0..4usize {
        if kept & (1 << q) == 0 {
            continue;
        }
        let cx = tile.x * 2 + (q & 1) as i32;
        let cy = tile.y * 2 + (q >> 1) as i32;
        let quarter_covered = covered_tiles.contains(&(child_z, cx, cy))
            || covered_tiles.iter().any(|&(cz, tx, ty)| {
                cz > child_z && tx >= 0 && ty >= 0 && {
                    let shift = (cz - child_z) as u32;
                    shift < 32 && (tx >> shift) == cx && (ty >> shift) == cy
                }
            });
        if quarter_covered {
            kept &= !(1 << q);
        }
    }
    kept
}

/// Written by the model tiles & Endure procedural buildings, read by the map's tiles and trees.
pub type SharedReplacedBuildings = Arc<Mutex<ReplacedBuildings>>;
/// What a tile's buildings draw from this frame.
#[derive(Clone)]
pub enum HiddenIndices {
    /// The tile's own indices, whole: it holds no hidden building.
    Whole,
    /// The working buffer, from its start, and where each quarter starts in
    /// it, the count last (empty for a tile kept whole). `id` is one for
    /// each buffer made.
    Working { id: u64, buffer: Buffer, index_count: u32, quarter_starts: Vec<u32> },
    /// Nothing: every building of the tile is hidden, or the working buffer could not be made.
    Nothing,
}

impl HiddenIndices {
    /// What tells the indices apart for the shadows' maps: the same tile and the same name, the same buildings.
    pub fn name(&self) -> u64 {
        match self {
            HiddenIndices::Whole => 0,
            HiddenIndices::Nothing => 1,
            HiddenIndices::Working { id, .. } => 2 + id,
        }
    }
}

struct Entry {
    tile: Weak<BuildingTile>,
    /// The hidden set the entry was last checked against.
    generation: u64,
    /// The runs the working buffer holds, `None` for a tile that draws whole.
    runs: Option<Vec<IndexRun>>,
    indices: HiddenIndices,
}

/// The working buffers of the tiles, by the tile's id: the same tile loaded again is another entry.
#[derive(Default)]
pub struct HiddenBuildingIndexBuffers {
    /// The models drawn when one last was.
    models: Arc<BTreeSet<String>>,
    /// Replaced building IDs (from model archives & app suppression) plus procedural covered tiles.
    replaced: ReplacedBuildings,
    is_hiding: bool,
    /// Moves on when the hidden buildings change: an entry of an older generation is checked again before it answers.
    generation: u64,
    made: u64,
    entries: HashMap<u64, Entry>,
}

impl HiddenBuildingIndexBuffers {
    /// Takes the models the frame draws, whose buildings it leaves out, plus
    /// archive-replaced/app-suppressed OSM IDs and procedural-building covered tiles,
    /// and lets go of the buffers of the tiles that are gone.
    pub fn update(&mut self, models: &Arc<BTreeSet<String>>, replaced: &ReplacedBuildings) {
        self.entries.retain(|_, entry| entry.tile.strong_count() > 0);
        let has_replaced_ids = !replaced.by_map_tile_zoom.values().all(BTreeSet::is_empty) || !replaced.app_hidden_osm_ids.is_empty();
        self.is_hiding = !models.is_empty() || has_replaced_ids;
        let models_changed = !Arc::ptr_eq(models, &self.models) && **models != *self.models;
        let ids_changed = self.replaced.by_map_tile_zoom != replaced.by_map_tile_zoom || self.replaced.app_hidden_osm_ids != replaced.app_hidden_osm_ids;
        if models_changed {
            self.models = models.clone();
        }
        if ids_changed {
            self.replaced.by_map_tile_zoom.clone_from(&replaced.by_map_tile_zoom);
            self.replaced.app_hidden_osm_ids.clone_from(&replaced.app_hidden_osm_ids);
        }
        self.replaced.procedural_covered_tiles.clone_from(&replaced.procedural_covered_tiles);
        if models_changed || ids_changed {
            self.generation += 1;
        }
    }

    /// Filters `quarters` for `tile` against the procedural covered tiles from the last `update`.
    pub fn procedural_uncovered_quarters(&self, tile: T, quarters: u8) -> u8 {
        self.replaced.procedural_uncovered_quarters(tile, quarters)
    }

    /// What a tile's buildings draw from, the ones of the last `update`'s models & replaced OSM IDs left out.
    pub fn indices(&mut self, device: &Arc<Device>, tile: &Arc<BuildingTile>) -> HiddenIndices {
        if is_tile_in_covered_set(&self.replaced.procedural_covered_tiles, tile.tile.z, tile.tile.x, tile.tile.y) {
            return HiddenIndices::Nothing;
        }
        if !self.is_hiding || (tile.model_ranges.is_empty() && tile.feature_id_ranges.is_empty()) {
            return HiddenIndices::Whole;
        }
        if let Some(entry) = self.entries.get(&tile.id).filter(|entry| entry.generation == self.generation) {
            return entry.indices.clone();
        }
        let hidden_ids = self.replaced.ids(tile.tile.z);
        let runs = index_runs_combined(&tile.model_ranges, &tile.feature_id_ranges, tile.index_count, &self.models, &hidden_ids);
        if let Some(entry) = self.entries.get_mut(&tile.id).filter(|entry| entry.runs == runs) {
            // Another set of models/IDs that takes the same buildings out of this tile: its working buffer stands.
            entry.generation = self.generation;
            return entry.indices.clone();
        }
        let indices = self.make_indices(device, tile, runs.as_deref());
        self.entries.insert(tile.id, Entry { tile: Arc::downgrade(tile), generation: self.generation, runs, indices: indices.clone() });
        indices
    }

    fn make_indices(&mut self, device: &Arc<Device>, tile: &BuildingTile, runs: Option<&[IndexRun]>) -> HiddenIndices {
        let Some(runs) = runs else { return HiddenIndices::Whole };
        let layout = working_layout(runs, &tile.quarter_index_starts);
        if layout.index_count == 0 {
            return HiddenIndices::Nothing;
        }
        let width = if tile.index_type == vk::IndexType::UINT16 { 2 } else { 4 };
        let source = tile.buffer.bytes(u64::from(tile.first_index) * width, u64::from(tile.index_count) * width);
        let bytes = copy_indices(&layout, width as usize, &source);
        let name = format!("buildings {}/{}/{} without the models'", tile.tile.z, tile.tile.x, tile.tile.y);
        // Without the buffer the tile's buildings are not drawn: there is no second way to draw them.
        match Buffer::with_contents(device, &name, vk::BufferUsageFlags::INDEX_BUFFER, &bytes) {
            Ok(buffer) => {
                self.made += 1;
                HiddenIndices::Working { id: self.made, buffer, index_count: layout.index_count, quarter_starts: layout.quarter_starts }
            }
            Err(error) => {
                log::error!("{name}: {error}");
                HiddenIndices::Nothing
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_uncovered_quarters_suppresses_multi_zoom_descendants() {
        let mut covered = BTreeSet::new();
        covered.insert((15, 5269, 12708));

        // Exact tile (15/5269/12708) and finer child (16/10538/25416) are fully suppressed.
        assert_eq!(procedural_uncovered_quarters(T { z: 15, x: 5269, y: 12708 }, 0b1111, &covered), 0);
        assert_eq!(procedural_uncovered_quarters(T { z: 16, x: 10538, y: 25416 }, 0b1111, &covered), 0);

        // Parent z=14 tile (14/2634/6354): 5269 = 2634*2 + 1, 12708 = 6354*2 + 0 -> NE quarter (bit 1) cleared.
        assert_eq!(procedural_uncovered_quarters(T { z: 14, x: 2634, y: 6354 }, 0b1111, &covered), 0b1101);
        // Preserves pre-existing quarter mask bits on other quarters.
        assert_eq!(procedural_uncovered_quarters(T { z: 14, x: 2634, y: 6354 }, 0b0011, &covered), 0b0001);

        // Grandparent z=13 tile (13/1317/3177): 2634 = 1317*2 + 0, 6354 = 3177*2 + 0 -> NW quarter (bit 0) cleared.
        // Unrelated quarters (NE=1, SW=2, SE=3) remain intact.
        assert_eq!(procedural_uncovered_quarters(T { z: 13, x: 1317, y: 3177 }, 0b1111, &covered), 0b1110);

        // Sibling z=13 tile is completely untouched.
        assert_eq!(procedural_uncovered_quarters(T { z: 13, x: 1318, y: 3177 }, 0b1111, &covered), 0b1111);

        // Method delegates identically on ReplacedBuildings.
        let mut rb = ReplacedBuildings::default();
        rb.set_procedural_covered_tiles(covered);
        assert_eq!(rb.procedural_uncovered_quarters(T { z: 15, x: 5269, y: 12708 }, 0b1111), 0);
        assert_eq!(rb.procedural_uncovered_quarters(T { z: 14, x: 2634, y: 6354 }, 0b1111), 0b1101);
        assert_eq!(rb.procedural_uncovered_quarters(T { z: 13, x: 1317, y: 3177 }, 0b1111), 0b1110);
    }
}
