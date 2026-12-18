// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's buildings a model stands in for, left out of the frame: the
//! Swift engine's `ReplacedBuildings`, `TileBuildingRange` and
//! `HiddenBuildingIndexBuffers`.
//!
//! A drawn model tile names the map buildings its models stand in for, by
//! the zoom of the map tiles each list is for (`ReplacedBuildings`). A
//! tile's buildings are one run of indices in its arena, one building after
//! another, and each building's indices are known by its feature id (the
//! arena's `building_ranges`). The arena cannot change: the building comes
//! back when its model goes, and the frames in flight still read it. So a
//! tile with hidden buildings gets a working buffer of its own, a copy of
//! its indices without the hidden buildings' ranges, and draws that. The
//! vertices are shared, only indices are copied, and only for the tiles
//! that hold a hidden building. The copy is made on the CPU from the
//! arena's memory, which it shares with the GPU, as Swift does.
//!
//! A working buffer is built in the frame the hidden buildings change and
//! kept for as long as its tile lives. With nothing hidden (the models are
//! gone, or not shown yet) the tile draws its own indices, and the working
//! buffer waits: the same buildings hidden again cost nothing. The world
//! pass and the shadow casters draw the same tiles and share the buffers.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use ash::vk;

use super::buildings::QUARTER_COUNT;
use super::gpu::ExtrudedGeometry;
use super::loader::TileKey;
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

    /// Returns `true` if this footprint's XY bounds intersect the given normalized Mercator rect.
    #[inline]
    pub fn overlaps_mercator_rect(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> bool {
        self.max_x >= min_x && self.min_x <= max_x && self.max_y >= min_y && self.min_y <= max_y
    }
}

/// The map's buildings the frame leaves out, by the zoom of the map tiles
/// each list is for: a model drawn this frame stands in for each, plus
/// app-suppressed OSM IDs, tiles covered by procedural buildings, and
/// archive model footprints for instanced tree/prop suppression.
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

    /// Returns `true` if a basemap tile `(z, x, y)` is covered by a procedural building tile
    /// (exact match or ancestor/descendant cover).
    pub fn is_tile_procedurally_covered(&self, z: i32, x: i32, y: i32) -> bool {
        if self.procedural_covered_tiles.is_empty() || z < 0 || x < 0 || y < 0 {
            return false;
        }
        if self.procedural_covered_tiles.contains(&(z, x, y)) {
            return true;
        }
        for &(pz, px, py) in &self.procedural_covered_tiles {
            if pz < z {
                let shift = (z - pz) as u32;
                if shift < 32 && (x >> shift) == px && (y >> shift) == py {
                    return true;
                }
            }
        }
        false
    }

    /// The ids left out of a map tile of `zoom`: the list of that zoom, and
    /// for a tile deeper than every list the deepest one, since the tiles
    /// below the archive's deepest carry the same one feature per element.
    /// A shallower tile with no list of its own takes none: its ids are
    /// groups the deeper lists know nothing of.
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
}

/// Written by the model tiles, which update before the map's tiles, and read by these.
pub type SharedReplacedBuildings = Arc<Mutex<ReplacedBuildings>>;

/// The runs of a tile's `index_count` extruded indices to draw when the
/// buildings in `hidden` are left out, ascending, as `[start, end)`.
/// `None` when `ranges` (feature id, index start, index count, sorted by
/// id) holds none of them, and the tile draws whole.
pub fn index_runs(ranges: &[(u64, u32, u32)], index_count: u32, hidden: &BTreeSet<u64>) -> Option<Vec<(u32, u32)>> {
    if hidden.is_empty() || ranges.is_empty() {
        return None;
    }
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &id in hidden {
        let first = ranges.partition_point(|range| range.0 < id);
        out.extend(ranges[first..].iter().take_while(|range| range.0 == id).map(|&(_, start, count)| (start, start + count)));
        // Also match raw 44-bit OSM IDs against Protomaps feature IDs (`kind << 44 | osm_id`).
        if id <= PROTOMAPS_OSM_ID_MASK {
            for kind in 1u64..=3 {
                let encoded = (kind << 44) | id;
                let first_enc = ranges.partition_point(|range| range.0 < encoded);
                out.extend(ranges[first_enc..].iter().take_while(|range| range.0 == encoded).map(|&(_, start, count)| (start, start + count)));
            }
        }
    }
    if out.is_empty() {
        return None;
    }
    out.sort_unstable();
    let mut runs = Vec::new();
    let mut cursor = 0;
    for (start, end) in out {
        if start > cursor {
            runs.push((cursor, start));
        }
        cursor = cursor.max(end);
    }
    if cursor < index_count {
        runs.push((cursor, index_count));
    }
    Some(runs)
}

/// How a working buffer lays out the runs it keeps: each quarter's after
/// another (the tile's `quarter_starts`), or one segment for a tile kept
/// whole. Vulkan draws from any first index, so the quarters follow one
/// another without the padding Swift puts between them for Metal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingLayout {
    /// The runs of each quarter, as `[start, end)` in the tile's own indices.
    pub segments: Vec<Vec<(u32, u32)>>,
    /// Where each quarter starts in the working buffer, the count last: empty for a tile kept whole.
    pub quarter_starts: Vec<u32>,
    pub index_count: u32,
}

pub fn working_layout(runs: &[(u32, u32)], quarter_starts: &[u32]) -> WorkingLayout {
    if quarter_starts.len() != QUARTER_COUNT + 1 {
        let index_count = runs.iter().map(|(start, end)| end - start).sum();
        return WorkingLayout { segments: vec![runs.to_vec()], quarter_starts: Vec::new(), index_count };
    }
    let mut layout = WorkingLayout { segments: Vec::new(), quarter_starts: Vec::new(), index_count: 0 };
    for quarter in 0..QUARTER_COUNT {
        let (low, high) = (quarter_starts[quarter], quarter_starts[quarter + 1]);
        let segment: Vec<(u32, u32)> = runs.iter().map(|&(start, end)| (start.max(low), end.min(high))).filter(|(start, end)| end > start).collect();
        layout.quarter_starts.push(layout.index_count);
        layout.index_count += segment.iter().map(|(start, end)| end - start).sum::<u32>();
        layout.segments.push(segment);
    }
    layout.quarter_starts.push(layout.index_count);
    layout
}

/// The indices of `layout`, one run after another, out of a tile's own,
/// `width` bytes each.
pub fn copy(layout: &WorkingLayout, width: usize, source: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(layout.index_count as usize * width);
    for &(start, end) in layout.segments.iter().flatten() {
        out.extend_from_slice(&source[start as usize * width..end as usize * width]);
    }
    out
}

/// What a tile's buildings draw from this frame.
#[derive(Clone)]
pub enum HiddenIndices {
    /// The tile's own indices, whole: it holds no hidden building.
    Whole,
    /// The working buffer, from its start, and where each quarter starts in it, the count last (empty for a tile kept whole).
    Working { buffer: Buffer, index_count: u32, quarter_starts: Vec<u32> },
    /// Nothing: every building of the tile is hidden, or the working buffer could not be made.
    Nothing,
}

impl HiddenIndices {
    /// What tells the indices apart for the shadows' maps: the same name, the same buildings.
    pub fn name(&self) -> (u8, u32, &[u32]) {
        match self {
            HiddenIndices::Whole => (0, 0, &[]),
            HiddenIndices::Working { index_count, quarter_starts, .. } => (1, *index_count, quarter_starts),
            HiddenIndices::Nothing => (2, 0, &[]),
        }
    }
}

struct Entry {
    /// The hidden set the entry was last checked against.
    generation: u64,
    /// The runs the working buffer holds, `None` for a tile that draws whole.
    runs: Option<Vec<(u32, u32)>>,
    indices: HiddenIndices,
}

/// The working buffers of the tiles, by the tile and its place among the
/// tiles that landed: another tile of the same key is another entry.
#[derive(Default)]
pub struct HiddenBuildingIndexBuffers {
    replaced: ReplacedBuildings,
    is_hiding_nothing: bool,
    /// The ids left out of the map tiles of each zoom asked for, worked out once per change.
    ids_by_zoom: HashMap<i32, BTreeSet<u64>>,
    /// Moves on when the hidden buildings change: an entry of an older generation is checked again before it answers.
    generation: u64,
    entries: HashMap<(TileKey, u64), Entry>,
}

impl HiddenBuildingIndexBuffers {
    pub fn new() -> HiddenBuildingIndexBuffers {
        HiddenBuildingIndexBuffers { is_hiding_nothing: true, ..Default::default() }
    }

    /// Takes the buildings the frame leaves out. With nothing hidden the
    /// last buildings are kept, and the working buffers with them, for the
    /// models' return.
    pub fn update(&mut self, replaced: &ReplacedBuildings) {
        self.is_hiding_nothing = replaced.is_empty();
        if self.is_hiding_nothing || (replaced.by_map_tile_zoom == self.replaced.by_map_tile_zoom && replaced.app_hidden_osm_ids == self.replaced.app_hidden_osm_ids && replaced.procedural_covered_tiles == self.replaced.procedural_covered_tiles) {
            return;
        }
        self.replaced = replaced.clone();
        self.ids_by_zoom.clear();
        self.generation += 1;
    }

    /// What a tile's buildings draw from, the buildings of the last
    /// `update` left out. A tile takes the hidden ids of its own zoom.
    /// `landed` tells the tile from another of its key, and `arena` is the
    /// buffer its indices lie in.
    pub fn indices(&mut self, device: &Arc<Device>, tile: TileKey, landed: u64, arena: &Buffer, extruded: &ExtrudedGeometry) -> HiddenIndices {
        if self.is_hiding_nothing {
            return HiddenIndices::Whole;
        }
        if self.replaced.is_tile_procedurally_covered(tile.0, tile.1, tile.2) {
            return HiddenIndices::Nothing;
        }
        let key = (tile, landed);
        if let Some(entry) = self.entries.get(&key).filter(|entry| entry.generation == self.generation) {
            return entry.indices.clone();
        }
        let zoom = tile.0;
        let hidden = self.ids_by_zoom.entry(zoom).or_insert_with(|| self.replaced.ids(zoom));
        let runs = index_runs(&extruded.building_ranges, extruded.index_count, hidden);
        if let Some(entry) = self.entries.get_mut(&key).filter(|entry| entry.runs == runs) {
            // Another set of hidden buildings that takes the same ones out of this tile: its working buffer stands.
            entry.generation = self.generation;
            return entry.indices.clone();
        }
        let indices = Self::make_indices(device, tile, arena, extruded, runs.as_deref());
        self.entries.insert(key, Entry { generation: self.generation, runs, indices: indices.clone() });
        indices
    }

    /// Lets go of the entries of the tiles that are gone, and their working buffers with them.
    pub fn retain(&mut self, is_live: impl Fn(TileKey, u64) -> bool) {
        self.entries.retain(|&(tile, landed), _| is_live(tile, landed));
    }

    fn make_indices(device: &Arc<Device>, tile: TileKey, arena: &Buffer, extruded: &ExtrudedGeometry, runs: Option<&[(u32, u32)]>) -> HiddenIndices {
        let Some(runs) = runs else { return HiddenIndices::Whole };
        let layout = working_layout(runs, &extruded.quarter_index_starts);
        if layout.index_count == 0 {
            return HiddenIndices::Nothing;
        }
        let width = if extruded.index_type == vk::IndexType::UINT16 { 2 } else { 4 };
        let source = arena.bytes(u64::from(extruded.first_index) * width, u64::from(extruded.index_count) * width);
        let bytes = copy(&layout, width as usize, &source);
        let name = format!("buildings {}/{}/{} without the replaced", tile.0, tile.1, tile.2);
        // Without the buffer the tile's buildings are not drawn: there is no second way to draw them.
        match Buffer::with_contents(device, &name, vk::BufferUsageFlags::INDEX_BUFFER, &bytes) {
            Ok(buffer) => HiddenIndices::Working { buffer, index_count: layout.index_count, quarter_starts: layout.quarter_starts },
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

    fn ids(values: &[u64]) -> BTreeSet<u64> {
        values.iter().copied().collect()
    }

    #[test]
    fn a_tile_deeper_than_every_list_takes_the_deepest() {
        let mut replaced = ReplacedBuildings::default();
        assert!(replaced.is_empty());
        replaced.form_union(&BTreeMap::from([(14, ids(&[1])), (15, ids(&[2]))]));
        replaced.form_union(&BTreeMap::from([(15, ids(&[3]))]));
        assert_eq!(replaced.ids(14), ids(&[1]));
        assert_eq!(replaced.ids(15), ids(&[2, 3]));
        assert_eq!(replaced.ids(17), ids(&[2, 3]));
        // A shallower tile's ids are groups the lists know nothing of.
        assert!(replaced.ids(13).is_empty());
    }

    #[test]
    fn the_runs_leave_out_every_range_of_a_hidden_id() {
        // Ids sorted, then starts: building 5 in two parts.
        let ranges = [(2, 0, 6), (5, 6, 3), (5, 12, 6), (9, 9, 3)];
        assert_eq!(index_runs(&ranges, 18, &ids(&[5])), Some(vec![(0, 6), (9, 12)]));
        assert_eq!(index_runs(&ranges, 18, &ids(&[2, 9])), Some(vec![(6, 9), (12, 18)]));
        assert_eq!(index_runs(&ranges, 18, &ids(&[2, 5, 9])), Some(Vec::new()));
        // An id the tile does not hold leaves it whole.
        assert_eq!(index_runs(&ranges, 18, &ids(&[7])), None);
        assert_eq!(index_runs(&ranges, 18, &BTreeSet::new()), None);
    }

    #[test]
    fn a_tile_by_quarters_keeps_its_quarters_in_the_working_buffer() {
        let layout = working_layout(&[(0, 6), (9, 30)], &[0, 9, 15, 24, 30]);
        assert_eq!(layout.segments, vec![vec![(0, 6)], vec![(9, 15)], vec![(15, 24)], vec![(24, 30)]]);
        assert_eq!(layout.quarter_starts, vec![0, 6, 12, 21, 27]);
        assert_eq!(layout.index_count, 27);
        let whole = working_layout(&[(0, 6), (9, 12)], &[]);
        assert_eq!((whole.segments.len(), whole.quarter_starts.len(), whole.index_count), (1, 0, 9));
    }

    #[test]
    fn the_copy_takes_the_runs_one_after_another() {
        let source: Vec<u8> = (0u16..8).flat_map(u16::to_le_bytes).collect();
        let layout = working_layout(&[(1, 3), (5, 7)], &[]);
        let copied: Vec<u16> = copy(&layout, 2, &source).as_chunks::<2>().0.iter().map(|pair| u16::from_le_bytes(*pair)).collect();
        assert_eq!(copied, vec![1, 2, 5, 6]);
    }
}
