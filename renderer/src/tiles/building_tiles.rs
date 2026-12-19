// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's buildings from zoom 13 on, which come in tiles of their own
//! (the Swift `BuildingTile`, `BuildingTileStore` and the planning half of
//! `BuildingExtrusionRenderSubsystem`): loaded at zooms 13, 14 and 15 from
//! the source the settings name (`BuildingTilesSettings`), the deepest one
//! stretched under a closer camera. With no source the map draws no
//! buildings there: nothing of the map's own tiles takes their place.
//!
//! The core reads a tile's bytes into an arena, metadata and roofs
//! (`tile_parse::buildings::tile_parser`) on the store's threads, and this
//! uploads them. Each frame it names the tiles under the map's, takes the
//! ones that are in and what stands in for the rest
//! (`map_frame::buildings::coverage`), so tiles of two zooms change places
//! with no frame between them.
//!
//! The disk keeps a tile's bytes as its source sent them
//! (`versioned_tiles::source`), and a tile is parsed as it loads: another
//! style or another version of the parser reads the same bytes.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use map_frame::buildings::coverage::{self, BuildingPlacement, TileState};
use map_frame::planner::Slot;
use map_style::style::default::ProtomapsBasemapMapStyle;
use map_style::style::{AnyMapStyle, MapStyleRuntime, TilePolygonStyle};
use tile_parse::buildings::packing::{IndexRun, ModelRanges};
use tile_parse::buildings::roofs::BuildingRoofs;
use tile_parse::buildings::tile_parser::{BuildingTileParser, PreparedBuildingTile};

use super::archive::Archive;
use super::buildings::{EXTRUDED_VERTEX_STRIDE, QUARTER_COUNT};
use crate::settings::BuildingTilesSettings;
use crate::versioned_tiles::source::{TileBytes, VersionedTileSource};
use crate::versioned_tiles::store::{Fetched, Loaded, VersionedTileStore};
use crate::versioned_tiles::{Kind, Tile};
use crate::vulkan::{Buffer, Device, Group, GroupLayout, Resource};

/// The building tiles as they are loaded.
pub const KIND: Kind = Kind { name: "building tiles", folder: "immersivemap-building-tiles", layout: "v1", extension: "mvt", zooms: &[13, 14, 15], archive: Archive::new, loads: 8 };

/// What to check when the source does not answer.
const SOURCE_HINT: &str = "Check that buildingTiles names the addresses or a PMTiles archive of building tiles.";

/// A building tile on the GPU.
pub struct BuildingTile {
    pub tile: Tile,
    /// One for each tile made: the same tile loaded again has another.
    pub id: u64,
    /// The arena: the vertices, the indices and the styles.
    pub buffer: Buffer,
    /// Bytes into the arena: the vertices are bound from here, the first vertex 0.
    pub vertex_offset: u64,
    /// The first index, in elements of `index_type`, and the count.
    pub first_index: u32,
    pub index_count: u32,
    pub index_type: vk::IndexType,
    /// The styles, bound as storage.
    pub styles: Group,
    /// Where each quarter's indices start, the last the count: empty for a tile kept whole.
    pub quarter_index_starts: Vec<u32>,
    /// Each building's anchor by its ordinal, the middle of its footprint in
    /// the tile's render units (y up, 0 to 4096): where the relief lifts it from.
    pub anchors: Vec<[f32; 2]>,
    /// Where the buildings each model stands in for lie in the indices (`hidden_buildings`).
    pub model_ranges: ModelRanges,
    /// Where each basemap building's indices lie, keyed by 44-bit OSM feature ID (for archive/app hiding).
    pub feature_id_ranges: BTreeMap<u64, Vec<IndexRun>>,
    /// The style lays the buildings flat: they never stand.
    pub is_flat: bool,
    pub roofs: Arc<BuildingRoofs>,
}

impl BuildingTile {
    /// Whether the tile keeps its buildings by quarters, as a tile coarser than the deepest does.
    pub fn by_quarters(&self) -> bool {
        self.quarter_index_starts.len() == QUARTER_COUNT + 1
    }
}

/// What puts a parsed tile on the GPU, from any thread.
#[derive(Clone)]
pub struct BuildingTileMaker {
    pub device: Arc<Device>,
    /// The buildings' styles (`BuildingLayouts::styles`).
    pub styles: GroupLayout,
}

impl BuildingTileMaker {
    fn make(&self, tile: Tile, prepared: PreparedBuildingTile) -> Result<BuildingTile, String> {
        static MADE: AtomicU64 = AtomicU64::new(1);
        let PreparedBuildingTile { arena, meta, roofs } = prepared;
        let [vertices, indices, styles] = meta.spans;
        if meta.spans.iter().any(|span| span.byte_offset + span.byte_count > arena.len()) || vertices.byte_count as u64 != vertices.element_count as u64 * EXTRUDED_VERTEX_STRIDE || styles.byte_count < TilePolygonStyle::BYTES {
            return Err("its spans do not fit its arena".to_owned());
        }
        let (width, index_type) = if indices.index_width == Some(2) { (2, vk::IndexType::UINT16) } else { (4, vk::IndexType::UINT32) };
        let name = format!("building tile {}/{}/{}", tile.z, tile.x, tile.y);
        let usage = vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER;
        let buffer = Buffer::with_contents(&self.device, &name, usage, &arena).map_err(|error| error.to_string())?;
        let group = Group::new(&self.styles, &name, &[Resource::Span { buffer: &buffer, offset: styles.byte_offset as u64, size: styles.byte_count as u64 }]).map_err(|error| error.to_string())?;
        Ok(BuildingTile {
            tile,
            id: MADE.fetch_add(1, Ordering::Relaxed),
            vertex_offset: vertices.byte_offset as u64,
            first_index: (indices.byte_offset / width) as u32,
            index_count: indices.element_count as u32,
            index_type,
            styles: group,
            quarter_index_starts: meta.quarter_index_starts,
            anchors: meta.building_anchors,
            model_ranges: meta.model_ranges,
            feature_id_ranges: meta.feature_id_ranges,
            is_flat: meta.is_flat,
            roofs: Arc::new(roofs),
            buffer,
        })
    }

    /// The tile of its bytes, as a thread of the store makes it.
    fn load(&self, parser: &BuildingTileParser, bytes: &dyn TileBytes, tile: Tile, data: &[u8]) -> Loaded<BuildingTile> {
        let prepared = match parser.parse(tile_parse::tile::Tile { x: tile.x, y: tile.y, z: tile.z }, data) {
            Ok(Some(prepared)) => prepared,
            Ok(None) => return Loaded::Empty,
            Err(error) => {
                // The bytes may be a kept file cut short: without it the source is read again.
                bytes.discard(tile);
                log::warn!("building tile {}/{}/{} cannot be read ({error}). Its buildings are not drawn.", tile.z, tile.x, tile.y);
                return Loaded::Empty;
            }
        };
        match self.make(tile, prepared) {
            Ok(made) => {
                let cost = made.buffer.size();
                Loaded::Mesh { mesh: made, cost }
            }
            Err(why) => {
                log::warn!("building tile {}/{}/{} was not put on the GPU: {why}", tile.z, tile.x, tile.y);
                Loaded::Failed { retry_after: None }
            }
        }
    }
}

/// What the building tiles did in the last frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildingTileStats {
    /// The tiles that draw, a world copy each.
    pub drawn: usize,
    /// The wanted tiles on their way.
    pub pending: usize,
}

/// The map's building tiles: their source, their store and which of them draw.
pub struct BuildingTiles {
    maker: BuildingTileMaker,
    parser: BuildingTileParser,
    cache_dir: Option<PathBuf>,
    /// The disk is cleared as the app starts (`TileLoadingSettings::clears_disk_on_launch`).
    clears_disk: bool,
    settings: BuildingTilesSettings,
    /// Kept while the settings name it, whatever the style: a tile asked once in a session is not asked again.
    source: Option<Arc<VersionedTileSource>>,
    /// `None` without a source.
    store: Option<VersionedTileStore<BuildingTile>>,
    /// The squares the last frame drew, for what stands in for a tile on its way.
    shown: HashSet<Slot>,
    stats: BuildingTileStats,
}

fn parser(style: &ProtomapsBasemapMapStyle) -> BuildingTileParser {
    BuildingTileParser::new(MapStyleRuntime::new(&AnyMapStyle::new(style)))
}

impl BuildingTiles {
    pub fn new(maker: BuildingTileMaker, style: &ProtomapsBasemapMapStyle, settings: &BuildingTilesSettings, cache_dir: Option<PathBuf>, clears_disk: bool) -> BuildingTiles {
        let mut tiles = BuildingTiles { maker, parser: parser(style), cache_dir, clears_disk, settings: settings.clone(), source: None, store: None, shown: HashSet::new(), stats: BuildingTileStats::default() };
        tiles.remake_source();
        tiles
    }

    /// Takes new settings. Another source, other headers or another disk
    /// quota is another store, whose tiles come in over the ones drawn. No
    /// source takes the buildings off the map.
    pub fn set_settings(&mut self, settings: &BuildingTilesSettings) {
        let held = std::mem::replace(&mut self.settings, settings.clone());
        if (&held.source, &held.request_headers, held.disk_cache_size_in_bytes) != (&settings.source, &settings.request_headers, settings.disk_cache_size_in_bytes) {
            self.remake_source();
        } else if let Some(store) = &mut self.store {
            store.set_cost_limit(settings.memory_budget_in_bytes);
        }
    }

    /// Makes the tiles in `style` from now on, each drawn in the last one until it is in.
    pub fn set_style(&mut self, style: &ProtomapsBasemapMapStyle) {
        self.parser = parser(style);
        self.remake_store();
    }

    fn remake_source(&mut self) {
        let settings = &self.settings;
        self.source = settings.source.as_ref().map(|location| Arc::new(VersionedTileSource::new(KIND, location, &settings.request_headers, self.cache_dir.as_deref(), settings.disk_cache_size_in_bytes, self.clears_disk)));
        self.remake_store();
    }

    fn remake_store(&mut self) {
        let previous = self.store.take();
        let Some(source) = &self.source else {
            self.shown.clear();
            return;
        };
        let (maker, parser, fetched, read) = (self.maker.clone(), self.parser.clone(), source.clone(), source.clone());
        let fetcher = Arc::new(move |tile| Fetched::from(fetched.as_ref(), tile, KIND, SOURCE_HINT));
        let store = VersionedTileStore::new(KIND, fetcher, Box::new(move |tile, data| maker.load(&parser, read.as_ref(), tile, data)), self.settings.memory_budget_in_bytes);
        self.store = Some(match previous {
            Some(previous) => store.following(previous),
            None => store,
        });
    }

    /// The frame's building tiles over the map's `targets`, nearest first:
    /// asks for the ones in view and places what is in. None off the flat map.
    pub fn place(&mut self, targets: &[Slot], on_flat_map: bool) -> Vec<(BuildingPlacement, Arc<BuildingTile>)> {
        self.stats = BuildingTileStats::default();
        let Some(store) = &mut self.store else { return Vec::new() };
        let now = Instant::now();
        store.take_landed(now);
        let (placed, pending) = place(store, &mut self.shown, &coverage::wanted(targets, on_flat_map), now);
        store.evict();
        self.stats = BuildingTileStats { drawn: placed.len(), pending };
        placed
    }

    pub fn stats(&self) -> BuildingTileStats {
        self.stats
    }

    /// Whether tiles are on their way.
    pub fn is_loading(&self) -> bool {
        self.store.as_ref().is_some_and(|store| store.loading() > 0)
    }

    /// How long until a wanted tile that could not be fetched may be asked for again.
    pub fn retry_after(&self) -> Option<Duration> {
        self.store.as_ref().and_then(|store| store.retry_after(Instant::now()))
    }

    /// The network is back: the tiles waiting out a pause are asked for by the next frame.
    pub fn network_returned(&mut self) -> bool {
        self.store.as_mut().is_some_and(VersionedTileStore::network_returned)
    }

    /// Lets go of the tiles the last frame did not want: the system is short of memory.
    pub fn trim(&mut self) {
        if let Some(store) = &mut self.store {
            store.trim();
        }
    }
}

/// A frame's draws out of `store`: the `wanted` squares that are in, and
/// what stands in for the ones that are not. Also how many are on their way.
fn place<M: Send + Sync + 'static>(store: &mut VersionedTileStore<M>, shown: &mut HashSet<Slot>, wanted: &[Slot], now: Instant) -> (Vec<(BuildingPlacement, Arc<M>)>, usize) {
    let mut seen = HashSet::new();
    let tiles: Vec<Tile> = wanted.iter().map(|square| square.tile).filter(|tile| seen.insert(*tile)).collect();
    let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
    store.meshes(&tiles, now, &mut ready, &mut pending);
    let state = |tile: Tile| {
        if ready.contains_key(&tile) {
            TileState::Ready
        } else if store.is_known_empty(tile) {
            TileState::Empty
        } else {
            TileState::Absent
        }
    };
    let placements = coverage::placements(wanted, shown, &state, &|tile| store.is_resident(tile));
    shown.clear();
    shown.extend(placements.iter().map(|placement| placement.place_in));
    let placed = placements
        .into_iter()
        .filter_map(|placement| {
            let tile = placement.place_in.tile;
            // A tile standing in is held as a wanted one is.
            let mesh = ready.get(&tile).cloned().or_else(|| store.held_mesh(tile))?;
            Some((placement, mesh))
        })
        .collect();
    (placed, pending.len())
}

#[cfg(test)]
mod tests {
    use tile_parse::tile::quarters;

    use super::*;

    fn slot(z: i32, x: i32, y: i32) -> Slot {
        Slot { tile: Tile { z, x, y }, wrap: 0 }
    }

    /// A store whose tile is its zoom, with nothing in the tiles `is_empty` names and no answer for the ones `is_offline` does.
    fn store(is_empty: fn(Tile) -> bool, is_offline: fn(Tile) -> bool) -> VersionedTileStore<i32> {
        let fetcher = Arc::new(move |tile| if is_offline(tile) { Fetched::Failed { retry_after: None } } else if is_empty(tile) { Fetched::Empty } else { Fetched::Tile(Vec::new()) });
        VersionedTileStore::new(KIND, fetcher, Box::new(|tile, _| Loaded::Mesh { mesh: tile.z, cost: 1 }), 1 << 20)
    }

    fn settle(store: &mut VersionedTileStore<i32>, shown: &mut HashSet<Slot>, wanted: &[Slot], now: Instant) -> Vec<(BuildingPlacement, Arc<i32>)> {
        let mut placed = place(store, shown, wanted, now).0;
        let started = Instant::now();
        while store.loading() > 0 {
            assert!(started.elapsed() < Duration::from_secs(10), "the tiles never landed");
            std::thread::sleep(Duration::from_millis(1));
            store.take_landed(now);
            placed = place(store, shown, wanted, now).0;
        }
        placed
    }

    fn drawn(placed: &[(BuildingPlacement, Arc<i32>)]) -> Vec<(Slot, u8)> {
        placed.iter().map(|(placement, _)| (placement.place_in, placement.quarters)).collect()
    }

    #[test]
    fn the_layer_is_loaded_at_the_zooms_the_parser_reads() {
        assert_eq!(KIND.zooms, (tile_parse::buildings::COARSEST_ZOOM..=tile_parse::buildings::DEEPEST_ZOOM).collect::<Vec<_>>());
    }

    #[test]
    fn the_buildings_stay_while_the_camera_comes_in_and_pulls_back() {
        let now = Instant::now();
        let (mut store, mut shown) = (store(|_| false, |_| false), HashSet::new());
        let coarse = coverage::wanted(&[slot(13, 10, 20)], true);
        assert_eq!(drawn(&settle(&mut store, &mut shown, &coarse, now)), [(slot(13, 10, 20), quarters::ALL)]);
        for (zoom, coarser) in [(14, slot(13, 10, 20)), (15, slot(14, 20, 40))] {
            let fine = coverage::wanted(&[slot(zoom, coarser.tile.x * 2, coarser.tile.y * 2), slot(zoom, coarser.tile.x * 2 + 1, coarser.tile.y * 2)], true);
            let (placed, pending) = place(&mut store, &mut shown, &fine, now);
            assert_eq!((drawn(&placed), pending), (vec![(coarser, 0b0011)], 2), "the coarser tile in the quarters on their way");
            let placed = settle(&mut store, &mut shown, &fine, now);
            assert_eq!(drawn(&placed), fine.iter().map(|square| (*square, quarters::ALL)).collect::<Vec<_>>());
        }
        // Deeper than the tiles go the deepest ones stretch.
        assert_eq!(coverage::wanted(&[slot(17, 160, 320), slot(17, 161, 320)], true), [slot(15, 40, 80)]);
        // Out to a 14 that is not in: the 15s on screen stay.
        shown = [slot(15, 60, 60)].into();
        settle(&mut store, &mut shown, &[slot(15, 60, 60)], now);
        let (placed, _) = place(&mut store, &mut shown, &[slot(14, 30, 30)], now);
        assert_eq!(drawn(&placed), [(slot(15, 60, 60), quarters::ALL)]);
    }

    #[test]
    fn an_empty_tile_draws_nothing_and_has_no_stand_in() {
        let now = Instant::now();
        let (mut store, mut shown) = (store(|tile| tile.z == 14, |_| false), HashSet::new());
        settle(&mut store, &mut shown, &[slot(13, 10, 20)], now);
        assert!(settle(&mut store, &mut shown, &[slot(14, 20, 40)], now).is_empty());
        assert!(store.is_known_empty(slot(14, 20, 40).tile));
    }

    #[test]
    fn with_no_answer_the_coarser_buildings_stay_and_the_tile_waits_its_pause() {
        let now = Instant::now();
        let (mut store, mut shown) = (store(|_| false, |tile| tile.z == 14), HashSet::new());
        settle(&mut store, &mut shown, &[slot(13, 10, 20)], now);
        let placed = settle(&mut store, &mut shown, &[slot(14, 20, 40)], now);
        assert_eq!(drawn(&placed), [(slot(13, 10, 20), 0b0001)]);
        assert!(store.retry_after(now).is_some() && store.network_returned());
    }

    /// Two world copies of a tile are one load and two draws.
    #[test]
    fn a_tile_in_two_world_copies_is_asked_for_once() {
        let (mut store, mut shown) = (store(|_| false, |_| false), HashSet::new());
        let wanted = [slot(14, 1, 1), Slot { wrap: 1, ..slot(14, 1, 1) }];
        assert_eq!(place(&mut store, &mut shown, &wanted, Instant::now()).1, 1);
        assert_eq!(settle(&mut store, &mut shown, &wanted, Instant::now()).len(), 2);
    }
}
