// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The terrain tiles the flattened ground rises by (the web's
//! `ground-relief-store.ts`, the Swift `GroundReliefStore`).

use std::cell::Cell;
use std::sync::Arc;

use map_frame::planner::{Placement, Rules, Slot, T};
use map_visibility::rules::FlatRingBand;

use super::ground_relief_edge_weld::{GroundReliefEdgeWeld, GroundReliefEdgeWeldWrites};
use super::ground_relief_load_states::GroundReliefLoadStates;
use super::ground_relief_occlusion::GroundReliefOcclusionKey;
use super::ground_relief_released_cache::GroundReliefReleasedCache;
use super::ground_relief_terrain_source::{GroundReliefOcclusionJob, GroundReliefTerrainLanded, GroundReliefTerrainResponse, GroundReliefTerrainSource};
use super::ground_relief_tile::{ClosedRange, GroundReliefTile};
use crate::relief::demand::ground_relief_demand::wrapped;
use crate::relief::demand::{GroundReliefDemand, GroundReliefDemandInput, GroundReliefTerrainZooms};
use crate::relief::settings::GroundReliefSettings;
use crate::relief::{KeySet, TileMap, tile_key, tile_parent_at};

/// The GPU side of the terrain tiles, the store's seam: the map hands in
/// Vulkan textures, a test plain values. Every call comes from the render
/// thread, at a frame's start or between frames.
pub trait GroundReliefTextures {
    /// A texture as the store holds it, let go with `release`.
    type Texture;
    /// A tile's heights as an `R16_SFLOAT` texture, `size` texels a side,
    /// row 0 at the north edge. `None` when it cannot be made: the load
    /// counts as failed, and is tried again after its pause.
    fn heights(&mut self, size: usize, halves: &[u16]) -> Option<Self::Texture>;
    /// A rectangle of a heights texture written again (a weld), before the
    /// next frame's draws: `width` by `height` texels from the column `x`
    /// and the row `y`, row by row.
    fn write_heights(&mut self, texture: &Self::Texture, x: usize, y: usize, width: usize, height: usize, values: &[u16]);
    /// A tile's occlusion of the sky as an `R8_UNORM` texture, `resolution`
    /// texels a side (`ground_relief_occlusion::compute`), `None` when it
    /// cannot be made: the tile then darkens nothing.
    fn occlusion(&mut self, resolution: usize, bytes: &[u8]) -> Option<Self::Texture>;
    /// Lets go of a texture once the frames that read it are done.
    fn release(&mut self, texture: Self::Texture);
}

/// A terrain tile in, and its occlusion of the sky when it is computed under the current key (`GroundReliefStore::terrain`).
pub type GroundReliefTerrainIn<'a, X> = (&'a GroundReliefTile<X>, Option<&'a X>);

/// The relief's frame values the demand reads, set by the frame state
/// before the frame asks (`GroundReliefStore::request`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundReliefDemandFrame {
    /// Whether the relief stands, or is on its way up or down.
    pub is_active: bool,
    /// The tile zoom the relief stands from (`ground_relief_tile_zoom`).
    pub from_tile_zoom: i32,
    /// The tile zoom of the collapse, the finest the demand asks for while the relief is down.
    pub collapse_tile_zoom: i32,
}

impl Default for GroundReliefDemandFrame {
    fn default() -> GroundReliefDemandFrame {
        GroundReliefDemandFrame { is_active: false, from_tile_zoom: 0, collapse_tile_zoom: i32::MAX }
    }
}

/// What a frame asks the terrain for (the web's `TerrainDemandRequest`): its
/// coverage and placements, as the planner has them.
pub struct TerrainDemandRequest<'a> {
    /// Whether the frame is of the flat map: the globe asks for no terrain.
    pub on_flat_map: bool,
    /// The zoom of the frame's own tiles.
    pub tile_zoom: i32,
    pub targets: &'a [(Slot, Rules)],
    /// The placements the frame shows, in already.
    pub shown: &'a [Placement],
    /// The terrain the planner wanted and found out.
    pub missing: &'a [T],
    /// The point the camera looks at, in normalized world mercator.
    pub center_world_mercator: [f64; 2],
}

/// What the store holds and does now, for the debug panel and the tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GroundReliefStoreStatus {
    pub wanted_count: usize,
    pub wanted_resident_count: usize,
    pub resident_count: usize,
    pub resident_bytes: usize,
    pub released_count: usize,
    pub released_bytes: usize,
    pub loading_count: usize,
    pub failed_count: usize,
    pub missing_count: usize,
    /// The tiles in whose occlusion is computed under the current key.
    pub occlusion_computed_count: usize,
}

/// The terrain tiles the flattened ground rises by (`GroundReliefSettings`):
/// loads them from a terrain source and keeps them as textures, with their
/// heights on the CPU.
///
/// The frame states once which terrain tiles it needs, nearest first
/// (`request_tiles`, `GroundReliefDemand`), as it states its map tiles: the
/// store loads them in that order, a few at a time
/// (`GroundReliefSettings::maximum_concurrent_loads`), and keeps them while
/// they are wanted. Whatever reads the terrain (`terrain`, `finest_terrain`)
/// only reads, and never starts a load. The loads land once a frame
/// (`take_landed`), and a frame is drawn for them while the source is busy
/// (`is_busy`), as for a map tile. A tile's edges are welded to its
/// neighbours' of the same zoom (`GroundReliefEdgeWeld`), written at the
/// next frame's start (`apply_pending_welds`).
///
/// A terrain tile the source does not have is remembered as missing, and its
/// ancestor is wanted in its place, down to the source's floor
/// (`GroundReliefSettings::minimum_source_zoom`). One that could not be
/// fetched is asked again after a pause that grows with each failure
/// (`GroundReliefLoadStates`), when a frame is drawn at `next_retry_at`. A
/// load the camera has left behind finishes and lands into nothing. The
/// tiles the frame stopped reading wait in a small cache for the zoom back
/// (`GroundReliefReleasedCache`).
///
/// The store holds tiles and nothing of a frame: how far the relief has
/// risen, the datum, the light and every other value a frame draws by are
/// the frame state's. The render thread's: the loads run on the tile
/// workers, and the clock (`now`, in seconds) is the frame's.
///
/// A frame that asks for the tiles it asked for before allocates nothing:
/// the lists and sets of the demand are kept, and the tiles are keyed by a
/// packed integer (`tile_key`).
pub struct GroundReliefStore<X: GroundReliefTextures, S: GroundReliefTerrainSource> {
    minimum_source_zoom: i32,
    /// By `tile_key`, in the order they came in.
    terrains: TileMap<(T, GroundReliefTile<X::Texture>)>,
    released: GroundReliefReleasedCache<X::Texture>,
    loads: GroundReliefLoadStates,
    /// The frame's demand, nearest first, and the same by `tile_key`: loaded in that order, and what the store keeps.
    wanted_order: Vec<T>,
    wanted_keys: KeySet,
    /// The last frame's, filled with the next demand and swapped in.
    next_order: Vec<T>,
    next_keys: KeySet,
    demand: GroundReliefDemand,
    demand_tiles: Vec<T>,
    pending_welds: GroundReliefEdgeWeldWrites,
    version: u64,
    zooms: GroundReliefTerrainZooms,
    /// The height range, with the version it was taken at.
    height_range: Cell<Option<(u64, Option<ClosedRange>)>>,
    occlusion_key: GroundReliefOcclusionKey,
    /// Grows with every change of the occlusion's key: a computation for an older one lands into nothing.
    occlusion_generation: u64,
    landed: Vec<GroundReliefTerrainLanded>,
    source: S,
    textures: X,
    /// The relief's frame values the demand reads (`request`).
    pub demand_frame: GroundReliefDemandFrame,
}

impl<X: GroundReliefTextures, S: GroundReliefTerrainSource> GroundReliefStore<X, S> {
    /// The texels across a terrain tile: Mapterhorn's 512. The camera's
    /// march is stepped by it (`TerrainFollow::sample_step_world`).
    pub const NOMINAL_TERRAIN_TILE_SIZE: usize = 512;

    /// `source` gives the tiles' heights, `textures` makes them textures,
    /// and `occlusion_key` is what their occlusion of the sky is computed
    /// with until the frame says otherwise (`set_occlusion_key`).
    pub fn new(settings: &GroundReliefSettings, source: S, textures: X, occlusion_key: GroundReliefOcclusionKey) -> GroundReliefStore<X, S> {
        GroundReliefStore {
            minimum_source_zoom: settings.minimum_source_zoom.max(0),
            terrains: TileMap::default(),
            released: GroundReliefReleasedCache::new(settings.released_cache_bytes),
            loads: GroundReliefLoadStates::new(settings.maximum_concurrent_loads),
            wanted_order: Vec::new(),
            wanted_keys: KeySet::default(),
            next_order: Vec::new(),
            next_keys: KeySet::default(),
            demand: GroundReliefDemand::default(),
            demand_tiles: Vec::new(),
            pending_welds: GroundReliefEdgeWeldWrites::default(),
            version: 0,
            zooms: GroundReliefTerrainZooms::new(settings.camera_terrain_zoom, settings.displacement_maximum_zoom, &[]),
            height_range: Cell::new(None),
            occlusion_key,
            occlusion_generation: 0,
            landed: Vec::new(),
            source,
            textures,
            demand_frame: GroundReliefDemandFrame::default(),
        }
    }

    pub fn source(&self) -> &S {
        &self.source
    }

    pub fn source_mut(&mut self) -> &mut S {
        &mut self.source
    }

    pub fn textures(&self) -> &X {
        &self.textures
    }

    pub fn textures_mut(&mut self) -> &mut X {
        &mut self.textures
    }

    // What the terrain is.

    /// Grows with every terrain tile that arrives, leaves, is welded or
    /// turns out not to come, and with every occlusion computed: what is
    /// placed by the terrain (the planner's placements, the labels) is
    /// placed again when it changes.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Which terrain tiles the ground and the camera read this frame.
    pub fn zooms(&self) -> &GroundReliefTerrainZooms {
        &self.zooms
    }

    /// The zoom of the terrain tiles the camera reads (`GroundReliefSettings::camera_terrain_zoom`).
    pub fn camera_terrain_zoom(&self) -> i32 {
        self.zooms.camera_zoom
    }

    /// The key the tiles' occlusion of the sky is computed with now.
    pub fn occlusion_key(&self) -> GroundReliefOcclusionKey {
        self.occlusion_key
    }

    /// The frame's ring bands, once a frame, before anything of the frame reads the relief.
    pub fn set_bands(&mut self, bands: &[FlatRingBand]) {
        if !self.zooms.has_bands(bands) {
            self.zooms.set_bands(bands);
        }
    }

    /// The zoom a ring of `target_zoom` reads its terrain at, by the frame's ring rules.
    pub fn terrain_zoom(&self, target_zoom: i32) -> i32 {
        self.zooms.terrain_zoom(target_zoom)
    }

    /// The lowest and the highest height over every terrain tile in, in
    /// metres before the exaggeration, `None` with none in. The coverage
    /// walks the frustum's footprint over this range of ground, so a tile
    /// the relief lifts into view past the plane's footprint is drawn.
    pub fn height_range_metres(&self) -> Option<ClosedRange> {
        if let Some((version, range)) = self.height_range.get()
            && version == self.version
        {
            return range;
        }
        let range = self.terrains.values().map(|(_, terrain)| terrain.height_range()).reduce(ClosedRange::union);
        self.height_range.set(Some((self.version, range)));
        range
    }

    /// A terrain tile in, with its occlusion of the sky when that is
    /// computed under the current key: `None` for a tile not in, which
    /// includes one the source has not got or does not answer for.
    pub fn terrain(&self, at: T) -> Option<GroundReliefTerrainIn<'_, X::Texture>> {
        let (_, terrain) = self.terrains.get(tile_key(at))?;
        let occlusion = terrain.occlusion().filter(|_| terrain.occlusion_key() == Some(self.occlusion_key));
        Some((terrain, occlusion))
    }

    /// Every terrain tile in, with its address, in the order they came in.
    pub fn tiles(&self) -> impl Iterator<Item = (T, &GroundReliefTile<X::Texture>)> {
        self.terrains.values().map(|(at, terrain)| (*at, terrain))
    }

    /// The terrain tile of `terrain_zoom` over `over` (its own address when
    /// that is coarser) or, while that is on its way, the finest coarser one
    /// in, with its address. `or_coarser` false asks for the terrain of `terrain_zoom` only.
    pub fn finest_terrain(&self, over: T, terrain_zoom: i32, or_coarser: bool) -> Option<(T, &GroundReliefTile<X::Texture>)> {
        let mut source = tile_parent_at(over, terrain_zoom.min(over.z).max(0)).unwrap_or(over);
        loop {
            if let Some((_, terrain)) = self.terrains.get(tile_key(source)) {
                return Some((source, terrain));
            }
            if !or_coarser || source.z <= 0 {
                return None;
            }
            source = tile_parent_at(source, source.z - 1)?;
        }
    }

    // Demand.

    /// The terrain tile a source drawn in a ring of `target_zoom` rises by,
    /// the one the planner binds its placement to once it is in: the ring's
    /// terrain over the tile or, where the source has no such tile, the
    /// finest ancestor it has, down to the source's floor.
    pub fn terrain_source(&self, tile: T, target_zoom: i32) -> T {
        existing_source(&self.loads, self.minimum_source_zoom, self.zooms.terrain_tile(tile, target_zoom))
    }

    /// The terrain tile a source drawn in a ring of `target_zoom` displaces its grid by (`Placement::displacement`).
    pub fn displacement_source(&self, tile: T, target_zoom: i32) -> T {
        existing_source(&self.loads, self.minimum_source_zoom, self.zooms.displacement_tile(tile, target_zoom))
    }

    /// Whether the source has no terrain where a ring of `target_zoom` reads
    /// it under a point of the world (normalized world mercator): false
    /// until the source has answered.
    pub fn ring_terrain_is_missing(&self, under: [f64; 2], target_zoom: i32) -> bool {
        let z = target_zoom.clamp(0, 30);
        let count = (1i64 << z) as f64;
        let x = (wrapped(under[0]) * count).floor().clamp(0.0, count - 1.0) as i32;
        let y = (under[1].clamp(0.0, 1.0) * count).floor().clamp(0.0, count - 1.0) as i32;
        self.loads.is_missing(self.zooms.terrain_tile(T { z, x, y }, target_zoom))
    }

    /// Whether a terrain tile is in, or counts as in because it cannot come
    /// (`GroundReliefLoadStates::is_unavailable`): a placement bound to one
    /// that cannot come draws flat, so a map whose terrain source is out of
    /// reach shows its tiles on the plane, not holes.
    pub fn is_resident(&self, tile: T) -> bool {
        self.terrains.contains(tile_key(tile)) || self.loads.is_unavailable(tile)
    }

    /// Whether a wanted tile is still to come: on its way, or failed and waiting for its retry.
    pub fn has_loads_pending(&self) -> bool {
        self.wanted_order.iter().any(|&tile| !self.terrains.contains(tile_key(tile)))
    }

    /// The wanted terrain tiles still on their way: what a still capture settles on.
    pub fn pending_wanted_count(&self, now: f64) -> usize {
        self.loads.pending_count(&self.wanted_order, |tile| self.terrains.contains(tile_key(tile)), now)
    }

    /// Whether a load or an occlusion is on its way or landed and not taken
    /// in yet (`take_landed`): the render loop draws frames until it is not.
    pub fn is_busy(&self) -> bool {
        self.source.is_busy()
    }

    /// When the next wanted tile's retry is due, past `now`: the render
    /// loop draws a frame then, or it would wait for a gesture.
    pub fn next_retry_at(&self, now: f64) -> Option<f64> {
        self.loads.next_retry_at(&self.wanted_order, now)
    }

    /// The frame's terrain demand, once a frame: the terrain the frame
    /// reads, nearest first, out of what the planner planned. Asked for on
    /// the terrain and while the relief is collapsed past its zooms, then
    /// for the tiles of the collapse's zoom the relief reads when it rises
    /// back, no finer. Below the relief's tile zoom, and off the flat map,
    /// nothing.
    pub fn request(&mut self, request: &TerrainDemandRequest<'_>, now: f64) {
        let frame = self.demand_frame;
        if !request.on_flat_map || !(frame.is_active || request.tile_zoom >= frame.from_tile_zoom) {
            self.request_tiles(&[], now);
            return;
        }
        let mut tiles = std::mem::take(&mut self.demand_tiles);
        let input = GroundReliefDemandInput {
            targets: request.targets,
            shown: request.shown,
            also: request.missing,
            center_world_mercator: request.center_world_mercator,
            zooms: &self.zooms,
            maximum_target_zoom: if frame.is_active { i32::MAX } else { frame.collapse_tile_zoom },
        };
        let (loads, floor, zooms) = (&self.loads, self.minimum_source_zoom, &self.zooms);
        self.demand.tiles(&input, |tile, target_zoom| (existing_source(loads, floor, zooms.terrain_tile(tile, target_zoom)), existing_source(loads, floor, zooms.displacement_tile(tile, target_zoom))), &mut tiles);
        self.request_tiles(&tiles, now);
        self.demand_tiles = tiles;
    }

    /// The frame's terrain, nearest first: what the store loads, in that
    /// order, and all it keeps. A terrain the frame no longer asks for goes
    /// to the released cache, and a wanted tile found there comes back from
    /// it at once, welded to its neighbours in as a loaded one is. A tile
    /// the source does not have is replaced by its ancestor, down to the
    /// source's floor.
    pub fn request_tiles(&mut self, tiles: &[T], now: f64) {
        self.next_order.clear();
        self.next_keys.clear();
        for &tile in tiles {
            let source = existing_source(&self.loads, self.minimum_source_zoom, tile);
            if self.loads.is_missing(source) || !self.next_keys.insert(tile_key(source)) {
                continue;
            }
            self.next_order.push(source);
        }
        std::mem::swap(&mut self.wanted_order, &mut self.next_order);
        std::mem::swap(&mut self.wanted_keys, &mut self.next_keys);
        let (wanted, released, textures) = (&self.wanted_keys, &mut self.released, &mut self.textures);
        let mut changed = self.terrains.remove_unless(|key| wanted.contains(&key), |(tile, terrain)| released.keep(tile, terrain, &mut |terrain| release_textures(textures, terrain)));
        for index in 0..self.wanted_order.len() {
            let tile = self.wanted_order[index];
            let key = tile_key(tile);
            if self.terrains.contains(key) {
                continue;
            }
            let Some(terrain) = self.released.take(tile) else { continue };
            self.terrains.insert(key, (tile, terrain));
            self.queue_welds(tile);
            changed = true;
        }
        if changed {
            self.version += 1;
        }
        self.start_wanted_loads(now);
    }

    /// Releases every terrain tile, for a memory warning and an eviction.
    pub fn remove_all(&mut self) {
        let textures = &mut self.textures;
        for (_, terrain) in self.terrains.drain() {
            release_textures(textures, terrain);
        }
        self.released.remove_all(&mut |terrain| release_textures(textures, terrain));
        self.pending_welds.clear();
        self.version += 1;
    }

    // The occlusion of the sky.

    /// What the tiles' occlusion of the sky is computed with (the frame
    /// state's, from the style). A new key computes every tile in, and every
    /// tile kept, again on the tile workers, and each tile draws its new
    /// occlusion as it lands. Until then a tile draws none (`terrain`). A
    /// key that computes nothing lets every occlusion go at once.
    pub fn set_occlusion_key(&mut self, key: GroundReliefOcclusionKey) {
        if key == self.occlusion_key {
            return;
        }
        self.occlusion_key = key;
        self.occlusion_generation += 1;
        if !key.computes() {
            let textures = &mut self.textures;
            let mut none = |terrain: &mut GroundReliefTile<X::Texture>| {
                if let Some(old) = terrain.set_occlusion(None, Some(key)) {
                    textures.release(old);
                }
            };
            self.terrains.values_mut().for_each(|(_, terrain)| none(terrain));
            for entry in self.released.all_mut() {
                none(entry);
            }
            self.version += 1;
            return;
        }
        let generation = self.occlusion_generation;
        let source = &mut self.source;
        let job = |tile: T, terrain: &GroundReliefTile<X::Texture>| GroundReliefOcclusionJob { tile, terrain_id: terrain.id(), size: terrain.size(), halves: terrain.shared_halves(), key, generation };
        for (tile, terrain) in self.terrains.values() {
            source.occlude(job(*tile, terrain));
        }
        for entry in self.released.all() {
            source.occlude(job(entry.tile, &entry.terrain));
        }
    }

    // Welds.

    fn queue_welds(&mut self, tile: T) {
        let (terrains, welds) = (&self.terrains, &mut self.pending_welds);
        let Some((_, terrain)) = terrains.get(tile_key(tile)) else { return };
        GroundReliefEdgeWeld::writes(tile, terrain, |neighbour| terrains.get(tile_key(neighbour)).map(|(_, terrain)| terrain), welds);
    }

    /// Writes the welds queued since the last frame (`GroundReliefEdgeWeld`):
    /// the texels on the CPU, where they are read, and the textures
    /// (`GroundReliefTextures::write_heights`), before the frame's own
    /// commands, so no texture changes under a frame in flight. Called once
    /// a frame, at its start. Returns whether anything was written.
    pub fn apply_pending_welds(&mut self) -> bool {
        if self.pending_welds.is_empty() {
            return false;
        }
        let welds = std::mem::take(&mut self.pending_welds);
        for write in &welds.writes {
            let values = welds.values_of(write);
            // A tile released since is welded still: it may come back.
            let terrain = match self.terrains.get_mut(write.tile) {
                Some((_, terrain)) if terrain.id() == write.id => Some(terrain),
                _ => self.released.get_mut(write.tile).filter(|terrain| terrain.id() == write.id),
            };
            if let Some(terrain) = terrain {
                terrain.write_texels(values, write.x, write.y, write.width, write.height);
                self.textures.write_heights(terrain.texture(), write.x, write.y, write.width, write.height, values);
            }
        }
        // Kept for the next welds, emptied.
        self.pending_welds = welds;
        self.pending_welds.clear();
        // What is placed by the terrain on the CPU (the labels) is placed again on the welded edges.
        self.version += 1;
        true
    }

    // Loading.

    /// Takes in what the source finished since the last frame: the tiles
    /// that landed, those it does not have, the failed loads and the
    /// occlusions computed again. Then starts the loads the free slots
    /// allow. Once a frame, before it reads the relief. Returns whether
    /// anything landed, for which the frame is drawn.
    pub fn take_landed(&mut self, now: f64) -> bool {
        let mut landed = std::mem::take(&mut self.landed);
        self.source.landed(&mut landed);
        let any = !landed.is_empty();
        for item in landed.drain(..) {
            match item {
                GroundReliefTerrainLanded::Load { tile, response: Ok(GroundReliefTerrainResponse::Missing) } => self.finish_load(tile, None),
                GroundReliefTerrainLanded::Load { tile, response: Ok(GroundReliefTerrainResponse::Heights(heights)) } => {
                    let Some(texture) = self.textures.heights(heights.size, &heights.halves) else {
                        log::warn!("the heights of terrain tile {}/{}/{} could not be made a texture", tile.z, tile.x, tile.y);
                        self.loads.fail(tile, now);
                        continue;
                    };
                    let mut terrain = GroundReliefTile::new(texture, heights.size, Arc::new(heights.halves), ClosedRange::new(heights.min_metres, heights.max_metres));
                    // The occlusion computed with the decode, under the key of the moment the load started.
                    let key = heights.occlusion_key;
                    let occlusion = heights.occlusion.and_then(|bytes| self.textures.occlusion(key.resolution, &bytes));
                    terrain.set_occlusion(occlusion, Some(key));
                    self.finish_load(tile, Some(terrain));
                }
                GroundReliefTerrainLanded::Load { tile, response: Err(why) } => {
                    log::debug!("terrain tile {}/{}/{} failed to load: {why}", tile.z, tile.x, tile.y);
                    // The planner reads the tile as in and flat from now on (`is_resident`): a plan over it.
                    if self.loads.fail(tile, now).became_unavailable {
                        self.version += 1;
                    }
                }
                GroundReliefTerrainLanded::Occlusion { tile, terrain_id, key, generation, bytes } => self.take_occlusion(tile, terrain_id, key, generation, bytes),
            }
        }
        self.landed = landed;
        self.start_wanted_loads(now);
        any
    }

    /// A load that ended: the terrain, or `None` for a tile the source does
    /// not have, which is then remembered as missing.
    fn finish_load(&mut self, tile: T, terrain: Option<GroundReliefTile<X::Texture>>) {
        let key = tile_key(tile);
        self.loads.finish(tile, terrain.is_none());
        match terrain {
            // A load the frame no longer wants lands into nothing.
            Some(terrain) if !self.wanted_keys.contains(&key) => release_textures(&mut self.textures, terrain),
            Some(terrain) => {
                // Computed under a key the frame has left since the load started: computed again.
                if terrain.occlusion_key() != Some(self.occlusion_key) && self.occlusion_key.computes() {
                    let job = GroundReliefOcclusionJob { tile, terrain_id: terrain.id(), size: terrain.size(), halves: terrain.shared_halves(), key: self.occlusion_key, generation: self.occlusion_generation };
                    self.source.occlude(job);
                }
                if let Some((_, stale)) = self.terrains.insert(key, (tile, terrain)) {
                    release_textures(&mut self.textures, stale);
                }
                self.version += 1;
                // Its edges to the neighbours in, and theirs to it: written
                // with the frame, never into a texture a frame may be reading.
                self.queue_welds(tile);
            }
            // The planner reads the tile as in and flat (`is_resident`), or the next frame asks for its ancestor.
            None => self.version += 1,
        }
    }

    /// An occlusion computed again, for the tile it was computed for, while its key is the current one.
    fn take_occlusion(&mut self, tile: T, terrain_id: u64, key: GroundReliefOcclusionKey, generation: u64, bytes: Option<Vec<u8>>) {
        if generation != self.occlusion_generation || key != self.occlusion_key {
            return;
        }
        let at = tile_key(tile);
        let terrain = match self.terrains.get_mut(at) {
            Some((_, terrain)) if terrain.id() == terrain_id => Some(terrain),
            _ => self.released.get_mut(at).filter(|terrain| terrain.id() == terrain_id),
        };
        let Some(terrain) = terrain else { return };
        let texture = bytes.and_then(|bytes| self.textures.occlusion(key.resolution, &bytes));
        if let Some(old) = terrain.set_occlusion(texture, Some(key)) {
            self.textures.release(old);
        }
        self.version += 1;
    }

    /// The network is back after being away: the terrain tiles waiting out
    /// a pause after a failure are asked again now. Whether any was waiting.
    pub fn network_did_return(&mut self, now: f64) -> bool {
        if !self.loads.retry_failed_now(now) {
            return false;
        }
        self.start_wanted_loads(now);
        true
    }

    /// Starts the loads of the wanted tiles that are neither in nor on their way, nearest first, while slots are free.
    fn start_wanted_loads(&mut self, now: f64) {
        let (terrains, source, key) = (&self.terrains, &mut self.source, self.occlusion_key);
        self.loads.start(&self.wanted_order, |tile| terrains.contains(tile_key(tile)), now, |tile| source.load(tile, key));
    }

    // Status.

    /// What the store holds and does now.
    pub fn status(&self) -> GroundReliefStoreStatus {
        let mut status = GroundReliefStoreStatus {
            wanted_count: self.wanted_order.len(),
            wanted_resident_count: self.wanted_order.iter().filter(|&&tile| self.terrains.contains(tile_key(tile))).count(),
            resident_count: self.terrains.len(),
            released_count: self.released.count(),
            released_bytes: self.released.bytes(),
            loading_count: self.loads.active_loads(),
            failed_count: self.loads.failed_count(),
            missing_count: self.loads.missing_count(),
            ..GroundReliefStoreStatus::default()
        };
        for (_, terrain) in self.terrains.values() {
            status.resident_bytes += terrain.cost_in_bytes();
            if terrain.occlusion().is_some() && terrain.occlusion_key() == Some(self.occlusion_key) {
                status.occlusion_computed_count += 1;
            }
        }
        status
    }

    /// The tiles wanted now, nearest first.
    pub fn wanted(&self) -> &[T] {
        &self.wanted_order
    }
}

/// `tile` or, where the source has no such tile, the finest ancestor it has, down to the floor.
fn existing_source(loads: &GroundReliefLoadStates, floor: i32, tile: T) -> T {
    let mut source = tile;
    while loads.is_missing(source) && source.z > floor {
        match tile_parent_at(source, source.z - 1) {
            Some(parent) => source = parent,
            None => break,
        }
    }
    source
}

/// Lets go of a tile's textures: its heights, and its occlusion when it has one.
fn release_textures<X: GroundReliefTextures>(textures: &mut X, terrain: GroundReliefTile<X::Texture>) {
    let (heights, occlusion) = terrain.into_textures();
    textures.release(heights);
    if let Some(occlusion) = occlusion {
        textures.release(occlusion);
    }
}

#[cfg(test)]
mod tests {
    // Ported from the web's `ground-relief-store.test.ts`, the store's part of
    // the Swift `GroundReliefTests`: the frame's demand and the loads, the
    // fall back to an ancestor where the source has no terrain, the floor,
    // the source out of reach, the terrain's lifetime and the released
    // cache, the edges' weld and the occlusion. What the web reads through
    // the frame state (`reliefOfZoom`) is read here through the store's own
    // `terrain` and `finest_terrain`.

    use ground_relief::f32_from_f16_bits;

    use super::*;
    use crate::relief::store::ground_relief_tile::Edge;
    use crate::relief::testing::{FakeAnswer, flat_answer, load_until, relief_settings, test_store};

    const NOW: f64 = 1000.0;
    const ALL: Rules = Rules { lines: true, labels: true, raster: -1 };

    fn parent(tile: T, zoom: i32) -> T {
        tile_parent_at(tile, zoom).expect("an ancestor")
    }

    fn band(zoom: i32, terrain_zoom: i32) -> FlatRingBand {
        FlatRingBand { zoom, distance: 1.0, tile_count: 9, terrain_zoom }
    }

    fn close(actual: f64, expected: f64, what: &str) {
        assert!((actual - expected).abs() <= 0.01, "{what}: {actual} vs {expected}");
    }

    #[test]
    fn the_wanted_tiles_on_their_way_are_counted() {
        let present = T { z: 14, x: 4823, y: 6160 };
        let absent = T { z: 14, x: 4824, y: 6160 };
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 14), move |tile| if tile.x == absent.x { FakeAnswer::Missing } else { flat_answer(10.0, 2) });
        assert_eq!(store.pending_wanted_count(NOW), 0, "nothing wanted, nothing on its way");
        assert!(load_until(&mut store, &[present], NOW, |store| store.terrain(present).is_some(), 12));
        assert_eq!(store.pending_wanted_count(NOW), 0, "a resident terrain is in");
        store.request_tiles(&[present, absent], NOW);
        assert_eq!(store.pending_wanted_count(NOW), 1, "a tile on its way counts");
        assert!(load_until(&mut store, &[present, absent], NOW, |store| store.pending_wanted_count(NOW) == 0, 12), "a tile the source has no terrain for is not on its way");
    }

    #[test]
    fn a_tile_without_terrain_of_its_own_rises_by_its_parents() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |tile| if tile.z == 15 { FakeAnswer::Missing } else { flat_answer(10.0, 2) });
        let tile = T { z: 15, x: 9647, y: 12321 };
        assert!(store.finest_terrain(tile, 15, true).is_none(), "nothing is in before the first load");
        assert!(store.source().asked.is_empty(), "a lookup starts no load: only the frame's demand does");
        assert!(load_until(&mut store, &[tile], NOW, |store| store.finest_terrain(tile, 15, true).is_some(), 12));
        let (source, terrain) = store.finest_terrain(tile, 15, true).expect("in");
        assert_eq!((source, terrain.size()), (parent(tile, 14), 2));
        assert!(store.textures().made.contains(terrain.texture()), "a heights texture of the fakes");
        assert!(store.finest_terrain(tile, 15, false).is_none(), "its own zoom only");
    }

    #[test]
    fn a_tile_without_any_terrain_stays_flat() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 14), |_| FakeAnswer::Missing);
        let tile = T { z: 15, x: 9647, y: 12321 };
        load_until(&mut store, &[tile], NOW, |_| false, 20);
        assert!(store.finest_terrain(tile, 15, true).is_none());
        assert_eq!(store.status().wanted_count, 0, "and stops asking");
    }

    #[test]
    fn one_slot_the_loads_take_the_demands_order_and_a_lookup_never_starts_one() {
        let mut store = test_store(&relief_settings(|relief| (relief.minimum_source_zoom, relief.maximum_concurrent_loads) = (12, 1)), |_| flat_answer(0.0, 2));
        let tiles = [T { z: 13, x: 2412, y: 3080 }, T { z: 13, x: 2413, y: 3080 }, T { z: 13, x: 2412, y: 3081 }];
        let _ = store.finest_terrain(tiles[0], 13, true);
        assert_eq!(store.status().loading_count, 0, "a lookup starts no load");
        store.request_tiles(&tiles, NOW);
        assert_eq!(store.status().loading_count, 1, "one slot");
        assert!(load_until(&mut store, &tiles, NOW, |store| store.status().wanted_resident_count == 3, 12));
        assert_eq!(store.source().asked, tiles);
    }

    #[test]
    fn a_missing_tile_is_wanted_as_its_parent() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |tile| if tile.z == 15 { FakeAnswer::Missing } else { flat_answer(0.0, 2) });
        let tile = T { z: 15, x: 9647, y: 12321 };
        assert!(load_until(&mut store, &[tile], NOW, |store| store.wanted().first() == Some(&parent(tile, 14)) && store.is_resident(parent(tile, 14)), 12));
        let (terrain, _) = store.terrain(parent(tile, 14)).expect("in");
        assert_eq!(terrain.height_range(), ClosedRange { lower_bound: 0.0, upper_bound: 0.0 });
        assert_eq!(store.status().missing_count, 1);
    }

    #[test]
    fn the_floor_ends_the_search_for_a_missing_tile() {
        // The source has nothing at zooms 12 and 13.
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |tile| if tile.z == 13 || tile.z == 12 { FakeAnswer::Missing } else { flat_answer(100.0, 2) });
        let deep = T { z: 13, x: 4823, y: 6160 };
        let floor = parent(deep, 12);
        store.set_bands(&[band(13, 13)]);
        assert!(load_until(&mut store, &[deep], NOW, |store| store.status().missing_count == 2, 12), "zoom 13 is missing, then its parent at the floor");
        assert_eq!(store.terrain_source(deep, 13), floor, "the search ends at the floor");
        store.request_tiles(&[deep], NOW);
        assert_eq!(store.status().wanted_count, 0, "nothing to load: no load goes below the floor");
        assert!(store.is_resident(floor), "the source has nothing here: the tile is placed, flat");
        assert!(store.terrain(floor).is_none(), "bound to a tile that cannot come: drawn flat");
        assert!(!store.source().asked.iter().any(|tile| tile.z < 12));
    }

    #[test]
    fn a_tile_the_source_does_not_answer_for_counts_as_in_and_flat() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |_| FakeAnswer::Fail);
        let tile = T { z: 13, x: 4823, y: 6160 };
        let mut now = 1000.0;
        store.set_bands(&[band(13, 13)]);
        store.request_tiles(&[tile], now);
        store.source_mut().answer_all();
        store.take_landed(now);
        assert_eq!(store.status().loading_count, 0, "the first attempt fails");
        assert!(!store.is_resident(tile), "one failure may be a dropped connection");
        assert_eq!(store.pending_wanted_count(now), 0, "waiting out its pause");
        assert_eq!(store.next_retry_at(now), Some(now + GroundReliefLoadStates::RETRY_BASE_DELAY), "a frame then");
        store.request_tiles(&[tile], now);
        assert_eq!(store.source().pending_count(), 0, "no retry before the pause is out");
        let version = store.version();
        now += GroundReliefLoadStates::RETRY_BASE_DELAY + 1.0;
        assert!(load_until(&mut store, &[tile], now, |store| store.is_resident(tile), 12), "the second failure says the source is out of reach: in, and flat");
        assert!(store.terrain(tile).is_none(), "drawn flat");
        assert_ne!(store.version(), version, "the frame plans over it");
        store.source_mut().answer = Box::new(|_| flat_answer(100.0, 2));
        now += GroundReliefLoadStates::RETRY_MAXIMUM_DELAY + 1.0;
        assert!(load_until(&mut store, &[tile], now, |store| store.terrain(tile).is_some(), 12), "the retries go on: the tile rises when the source answers");
    }

    #[test]
    fn the_network_back_asks_the_failed_tiles_again_at_once() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |_| FakeAnswer::Fail);
        let tile = T { z: 13, x: 4823, y: 6160 };
        load_until(&mut store, &[tile], NOW, |_| false, 1);
        assert_eq!((store.status().failed_count, store.source().pending_count()), (1, 0));
        store.source_mut().answer = Box::new(|_| flat_answer(100.0, 2));
        assert!(store.network_did_return(NOW + 1.0));
        assert!(!store.network_did_return(NOW + 1.0), "nothing waits any more");
        assert_eq!(store.source().pending_count(), 1, "asked again now");
        assert!(load_until(&mut store, &[tile], NOW + 1.0, |store| store.terrain(tile).is_some(), 4));
    }

    #[test]
    fn a_placement_is_bound_to_its_rings_terrain() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |tile| if tile.z == 13 { FakeAnswer::Missing } else { flat_answer(100.0, 2) });
        let tile = T { z: 13, x: 4823, y: 6160 };
        let up = parent(tile, 12);
        store.set_bands(&[band(13, 13)]);
        assert_eq!(store.terrain_source(tile, 13), tile, "the ring's own, until the source says it has none");
        assert!(!store.is_resident(tile));
        assert!(!store.ring_terrain_is_missing([(tile.x as f64 + 0.5) / 8192.0, (tile.y as f64 + 0.5) / 8192.0], 13), "false until the source has answered");
        assert!(load_until(&mut store, &[tile], NOW, |store| store.is_resident(up), 12));
        assert_eq!(store.terrain_source(tile, 13), up, "the finest the source has");
        assert_eq!(store.displacement_source(tile, 13), parent(tile, 10), "the grid rises by zoom 10");
        assert!(store.ring_terrain_is_missing([(tile.x as f64 + 0.5) / 8192.0, (tile.y as f64 + 0.5) / 8192.0], 13));
        assert!(!store.ring_terrain_is_missing([(tile.x as f64 + 1.5) / 8192.0, (tile.y as f64 + 0.5) / 8192.0], 13), "the tile beside it was never asked for");
        assert_eq!(store.height_range_metres(), Some(ClosedRange { lower_bound: 100.0, upper_bound: 100.0 }));
    }

    const TILES: [T; 3] = [T { z: 13, x: 2412, y: 3080 }, T { z: 13, x: 2413, y: 3080 }, T { z: 13, x: 2412, y: 3081 }];
    const NEXT: T = T { z: 13, x: 2413, y: 3081 };

    #[test]
    fn the_terrain_lives_while_a_frame_wants_it() {
        let mut store = test_store(&relief_settings(|relief| (relief.minimum_source_zoom, relief.released_cache_bytes) = (12, 0)), |_| flat_answer(0.0, 2));
        assert!(load_until(&mut store, &TILES, NOW, |store| store.status().wanted_resident_count == 3, 12));
        store.request_tiles(&[NEXT], NOW);
        assert_eq!(store.status().resident_count, 0, "the three no frame wants any more went at once");
        assert_eq!(store.textures().released.len(), 6, "their heights and their occlusions with them");
        assert!(load_until(&mut store, &[NEXT], NOW, |store| store.is_resident(NEXT), 12));
        assert_eq!(store.status().resident_count, 1);
        assert!(load_until(&mut store, &[TILES[0], NEXT], NOW, |store| store.is_resident(TILES[0]), 12));
        assert_eq!(store.status().resident_count, 2, "asked for again, it is loaded again");
        assert_eq!(store.source().asked.iter().filter(|&&tile| tile == TILES[0]).count(), 2);
    }

    #[test]
    fn a_load_the_frame_stopped_wanting_lands_into_nothing() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |_| flat_answer(0.0, 2));
        store.request_tiles(&[NEXT], NOW);
        store.request_tiles(&[], NOW);
        store.source_mut().answer_all();
        assert!(store.is_busy());
        assert!(store.take_landed(NOW));
        assert!(!store.is_busy() && !store.take_landed(NOW));
        assert!(!store.is_resident(NEXT));
        assert_eq!(store.status().released_count, 0, "never the frame's, so not kept");
        assert_eq!(store.textures().released.len(), 2, "its heights and its occlusion let go");
        assert!(store.textures().released.contains(&store.textures().made[0]));
    }

    #[test]
    fn a_released_tile_comes_back_from_the_cache_without_a_load() {
        let mut store = test_store(&relief_settings(|relief| (relief.minimum_source_zoom, relief.released_cache_bytes) = (12, 50 << 20)), |_| flat_answer(0.0, 2));
        assert!(load_until(&mut store, &TILES, NOW, |store| store.status().wanted_resident_count == 3, 12));
        let cost_per_tile = store.status().resident_bytes / 3;
        assert!(cost_per_tile > 0);
        let (loads_before, version_before) = (store.source().asked.len(), store.version());
        store.request_tiles(&[NEXT], NOW);
        let status = store.status();
        assert_eq!(status.resident_count, 0, "the three no frame wants any more are not the frame's");
        assert_eq!((status.released_count, status.released_bytes), (3, cost_per_tile * 3), "they wait in the cache");
        assert_ne!(store.version(), version_before);
        assert!(store.textures().released.is_empty(), "nothing let go");
        assert!(load_until(&mut store, &[NEXT], NOW, |store| store.is_resident(NEXT), 12));
        store.request_tiles(&[TILES[0], NEXT], NOW);
        assert!(store.is_resident(TILES[0]), "back from the cache at once");
        assert_eq!(store.source().asked.len(), loads_before + 1, "one load for the new tile, none for the tile back");
        assert_eq!((store.status().resident_count, store.status().released_count), (2, 2));
        assert!(store.terrain(TILES[0]).is_some_and(|(_, occlusion)| occlusion.is_some()), "read as a loaded tile is");

        // Room for two tiles: the oldest released goes first.
        let mut small = test_store(&relief_settings(|relief| (relief.minimum_source_zoom, relief.released_cache_bytes) = (12, cost_per_tile * 2)), |_| flat_answer(0.0, 2));
        assert!(load_until(&mut small, &TILES, NOW, |store| store.status().wanted_resident_count == 3, 12));
        small.request_tiles(&[], NOW);
        let status = small.status();
        assert_eq!(status.released_count, 2, "two fit");
        assert!(status.released_bytes <= cost_per_tile * 2);
        assert!(!small.textures().released.is_empty(), "the first released was let go when the third came");
        small.request_tiles(&[TILES[0]], NOW);
        assert!(!small.is_resident(TILES[0]), "the first released was let go: it loads again");
        small.remove_all();
        assert_eq!(small.status().released_count, 0, "a memory warning empties the cache too");
    }

    /// A store serving terrain tiles of 4 by 4 texels, each of one height, none elsewhere.
    fn weld_store(metres_by_tile: &[(T, f32)]) -> crate::relief::testing::TestStore {
        let by_tile = metres_by_tile.to_vec();
        test_store(&relief_settings(|relief| relief.minimum_source_zoom = 0), move |tile| by_tile.iter().find(|(at, _)| *at == tile).map_or(FakeAnswer::Missing, |&(_, metres)| flat_answer(metres, 4)))
    }

    #[test]
    fn neighbours_of_one_zoom_meet_with_one_height_in_any_order() {
        let west = T { z: 8, x: 100, y: 100 };
        let east = T { z: 8, x: 101, y: 100 };
        for order in [[west, east], [east, west]] {
            let mut store = weld_store(&[(west, 100.0), (east, 200.0)]);
            let mut loaded = Vec::new();
            for tile in order {
                loaded.push(tile);
                assert!(load_until(&mut store, &loaded, NOW, |store| store.status().wanted_resident_count == loaded.len(), 12));
                store.apply_pending_welds();
            }
            let (west_terrain, _) = store.terrain(west).expect("in");
            let (east_terrain, _) = store.terrain(east).expect("in");
            close(west_terrain.metres_at_texture_uv(1.0, 0.5), 150.0, "the west side of the edge");
            close(east_terrain.metres_at_texture_uv(0.0, 0.5), 150.0, "the east side of the edge");
            close(west_terrain.metres_at_texture_uv(0.5, 0.5), 100.0, "the inside keeps its height");
            let textures = store.textures();
            close(f64::from(textures.metres(*west_terrain.texture(), 3, 1)), 150.0, "the texture took the weld");
            close(f64::from(textures.metres(*east_terrain.texture(), 0, 2)), 150.0, "the east texture too");
            close(f64::from(textures.metres(*west_terrain.texture(), 0, 1)), 100.0, "an edge with no neighbour in is left as decoded");
        }
    }

    #[test]
    fn four_tiles_meet_at_their_corner_with_one_height() {
        let tiles = [T { z: 8, x: 100, y: 100 }, T { z: 8, x: 101, y: 100 }, T { z: 8, x: 100, y: 101 }, T { z: 8, x: 101, y: 101 }];
        let mut store = weld_store(&[(tiles[0], 100.0), (tiles[1], 200.0), (tiles[2], 300.0), (tiles[3], 400.0)]);
        assert!(load_until(&mut store, &tiles, NOW, |store| store.status().wanted_resident_count == 4, 12));
        assert!(store.apply_pending_welds());
        let terrain = |at: usize| store.terrain(tiles[at]).expect("in").0;
        close(terrain(0).metres_at_texture_uv(1.0, 1.0), 250.0, "north-west");
        close(terrain(1).metres_at_texture_uv(0.0, 1.0), 250.0, "north-east");
        close(terrain(2).metres_at_texture_uv(1.0, 0.0), 250.0, "south-west");
        close(terrain(3).metres_at_texture_uv(0.0, 0.0), 250.0, "south-east");
        close(terrain(0).metres_at_texture_uv(0.5, 1.0), 200.0, "the north-west and south-west edge");
        close(f64::from(store.textures().metres(*terrain(3).texture(), 0, 0)), 250.0, "the texture took the corner");
        assert!(!store.apply_pending_welds(), "nothing left to write");
    }

    #[test]
    fn a_weld_moves_the_version_and_the_tiles_revision_and_height_range() {
        let west = T { z: 8, x: 100, y: 100 };
        let east = T { z: 8, x: 101, y: 100 };
        let mut store = weld_store(&[(west, 100.0), (east, 300.0)]);
        assert!(load_until(&mut store, &[west, east], NOW, |store| store.status().wanted_resident_count == 2, 12));
        let version = store.version();
        assert_eq!(store.terrain(west).expect("in").0.revision(), 0);
        assert!(store.apply_pending_welds());
        assert_eq!(store.version(), version + 1, "what is placed on the CPU is placed again");
        let (terrain, _) = store.terrain(west).expect("in");
        assert!(terrain.revision() > 0);
        assert_eq!(terrain.height_range(), ClosedRange { lower_bound: 100.0, upper_bound: 200.0 }, "the welded edge counts");
        assert_eq!(f32_from_f16_bits(terrain.original_edge(Edge::East)[1]), 100.0, "the decoded edge kept");
        assert_eq!(store.height_range_metres(), Some(ClosedRange { lower_bound: 100.0, upper_bound: 300.0 }));
    }

    #[test]
    fn a_tile_back_from_the_cache_is_welded_as_a_loaded_one_is() {
        let west = T { z: 8, x: 100, y: 100 };
        let east = T { z: 8, x: 101, y: 100 };
        let mut store = weld_store(&[(west, 100.0), (east, 200.0)]);
        assert!(load_until(&mut store, &[west], NOW, |store| store.is_resident(west), 12));
        store.request_tiles(&[east], NOW);
        assert!(load_until(&mut store, &[east], NOW, |store| store.terrain(east).is_some(), 12));
        store.request_tiles(&[west, east], NOW);
        assert!(store.apply_pending_welds());
        close(store.terrain(west).expect("back").0.metres_at_texture_uv(1.0, 0.5), 150.0, "welded on its way back");
    }

    #[test]
    fn a_new_key_computes_every_tile_in_and_kept_again_on_the_workers() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |_| flat_answer(0.0, 2));
        let tiles: Vec<T> = (0..6).map(|index| T { z: 13, x: 2400 + index, y: 3080 }).collect();
        assert!(load_until(&mut store, &tiles, NOW, |store| store.status().wanted_resident_count == 6, 12));
        assert_eq!(store.status().occlusion_computed_count, 6, "computed as each tile came");
        store.request_tiles(&tiles[..5], NOW);
        assert_eq!(store.status().released_count, 1);
        let (computed, released) = (store.textures().occlusions, store.textures().released.len());
        let day = store.occlusion_key();
        let half = GroundReliefOcclusionKey { radius_metres: day.radius_metres / 2.0, ..day };
        store.set_occlusion_key(half);
        assert_eq!(store.status().occlusion_computed_count, 0, "the old ones are not drawn under the new key");
        assert!(store.terrain(tiles[0]).is_some_and(|(_, occlusion)| occlusion.is_none()));
        assert_eq!(store.source().pending_occlusions(), 6, "the five in and the one kept, on the workers");
        store.source_mut().answer_all();
        let version = store.version();
        assert!(store.take_landed(NOW));
        assert!(store.version() > version);
        assert_eq!(store.status().occlusion_computed_count, 5);
        assert_eq!(store.textures().occlusions - computed, 6);
        assert_eq!(store.textures().released.len() - released, 6, "the old ones let go");
        store.request_tiles(&tiles, NOW);
        assert!(store.terrain(tiles[5]).is_some_and(|(_, occlusion)| occlusion.is_some()), "the one kept comes back with the new one");

        // A key changed twice: the first one's results land into nothing.
        let quarter = GroundReliefOcclusionKey { radius_metres: day.radius_metres / 4.0, ..day };
        store.set_occlusion_key(quarter);
        store.source_mut().answer_all();
        store.set_occlusion_key(day);
        store.source_mut().answer_all();
        store.take_landed(NOW);
        assert_eq!((store.status().occlusion_computed_count, store.occlusion_key()), (6, day));

        // Off: every occlusion goes at once, and nothing is computed.
        let released = store.textures().released.len();
        store.set_occlusion_key(GroundReliefOcclusionKey::new(3000.0, 8, 0));
        assert_eq!((store.source().pending_occlusions(), store.textures().released.len() - released), (0, 6));
        assert!(store.terrain(tiles[0]).is_some_and(|(_, occlusion)| occlusion.is_none()));
    }

    #[test]
    fn a_tile_loaded_under_a_key_left_since_is_computed_again() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |_| flat_answer(0.0, 2));
        let tile = T { z: 13, x: 2400, y: 3080 };
        store.request_tiles(&[tile], NOW);
        let day = store.occlusion_key();
        store.set_occlusion_key(GroundReliefOcclusionKey { radius_metres: 500.0, ..day });
        store.source_mut().answer_all();
        store.take_landed(NOW);
        assert!(store.terrain(tile).is_some_and(|(_, occlusion)| occlusion.is_none()), "computed under the day's key");
        assert_eq!(store.source().pending_occlusions(), 1, "and again under the new one");
        store.source_mut().answer_all();
        store.take_landed(NOW);
        assert!(store.terrain(tile).is_some_and(|(_, occlusion)| occlusion.is_some()));
    }

    #[test]
    fn the_planners_demand_is_asked_on_the_terrain_past_it_for_the_collapse_zooms_tiles_and_nothing_below_the_reliefs_zoom_or_off_the_flat_map() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |_| flat_answer(0.0, 2));
        let street = T { z: 17, x: 38500, y: 51240 };
        let targets = [(Slot { tile: street, wrap: 0 }, ALL)];
        let point = [(38500.0 + 0.5) / 131_072.0, (51240.0 + 0.5) / 131_072.0];
        let request = |tile_zoom, on_flat_map| TerrainDemandRequest { on_flat_map, tile_zoom, targets: &targets, shown: &[], missing: &[], center_world_mercator: point };
        store.demand_frame = GroundReliefDemandFrame { is_active: true, from_tile_zoom: 10, collapse_tile_zoom: 13 };
        store.request(&request(17, true), NOW);
        assert!(store.wanted().contains(&street), "on the terrain, the street tile's own");
        assert!(store.wanted().contains(&parent(street, 10)), "and the grid's, and the camera's map");
        store.demand_frame.is_active = false;
        store.request(&request(17, true), NOW);
        assert!(!store.wanted().iter().any(|tile| tile.z > 13), "collapsed past the relief's zooms, no finer than the collapse's tile zoom");
        assert!(store.wanted().contains(&parent(street, 13)));
        store.request(&request(9, true), NOW);
        assert_eq!(store.status().wanted_count, 0, "below the relief's zoom");
        store.demand_frame.is_active = true;
        store.request(&request(17, false), NOW);
        assert_eq!(store.status().wanted_count, 0, "off the flat map");
    }

    #[test]
    fn a_frame_that_asks_for_the_same_tiles_keeps_its_lists() {
        let mut store = test_store(&relief_settings(|relief| relief.minimum_source_zoom = 12), |_| flat_answer(0.0, 2));
        assert!(load_until(&mut store, &TILES, NOW, |store| store.status().wanted_resident_count == 3, 12));
        store.request_tiles(&TILES, NOW);
        let lists = [store.wanted_order.as_ptr(), store.next_order.as_ptr()];
        let version = store.version();
        for _ in 0..4 {
            store.request_tiles(&TILES, NOW);
            assert!(lists.contains(&store.wanted_order.as_ptr()) && lists.contains(&store.next_order.as_ptr()), "the two lists swap, none is made");
        }
        assert_eq!(store.version(), version, "nothing changed");
        assert_eq!(store.source().asked.len(), 3);
    }
}
