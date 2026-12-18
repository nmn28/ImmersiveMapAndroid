// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where the terrain tiles' heights come from (the web's
//! `ground-relief-terrain-source.ts`, the Swift `GroundReliefTerrainSource`).

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use map_frame::planner::T;

use super::ground_relief_occlusion::{self, GroundReliefOcclusionKey};
use super::terrain_fetch::TerrainFetch;
use crate::relief::settings::ImmersiveMapTerrainSource;
use crate::tiles::loader::TileJobs;

/// A terrain tile decoded: its heights as half floats, row by row from the
/// north edge, `size` a side, their range in metres, and its occlusion of
/// the sky computed with them under `occlusion_key` (`None` under a key that
/// computes nothing).
#[derive(Debug, Clone, PartialEq)]
pub struct GroundReliefHeights {
    pub size: usize,
    pub halves: Vec<u16>,
    pub min_metres: f32,
    pub max_metres: f32,
    pub occlusion_key: GroundReliefOcclusionKey,
    pub occlusion: Option<Vec<u8>>,
}

/// What a terrain source answered for a tile.
#[derive(Debug, Clone, PartialEq)]
pub enum GroundReliefTerrainResponse {
    Heights(GroundReliefHeights),
    /// The source has no terrain tile there.
    Missing,
}

/// A tile's heights to compute the occlusion of the sky from again, under a new key.
pub struct GroundReliefOcclusionJob {
    pub tile: T,
    /// The terrain the heights are of (`GroundReliefTile::id`): a result for one that left meanwhile is dropped.
    pub terrain_id: u64,
    pub size: usize,
    pub halves: Arc<Vec<u16>>,
    pub key: GroundReliefOcclusionKey,
    /// The store's count of key changes it was asked under: a result of an older one is dropped.
    pub generation: u64,
}

/// What a terrain source has finished since it was last asked.
pub enum GroundReliefTerrainLanded {
    /// A load ended: the answer, or why there is none for now (tried again later).
    Load { tile: T, response: Result<GroundReliefTerrainResponse, String> },
    /// An occlusion computed again (`GroundReliefOcclusionJob`), `None` under a key that computes nothing.
    Occlusion { tile: T, terrain_id: u64, key: GroundReliefOcclusionKey, generation: u64, bytes: Option<Vec<u8>> },
}

/// Where the terrain tiles' heights come from (`GroundReliefStore`): a
/// tile's heights, or word that the source has no such tile. The store
/// knows nothing of URLs, image formats or encodings: a source of another
/// kind is a new implementation, and the store does not change.
///
/// The loads run elsewhere (the tile workers) and land when the store asks
/// (`landed`), once a frame. A failed load is tried again after a pause that
/// grows with each failure. A tile the source has but cannot be read is no
/// failure of the moment: the source answers `Missing` for it, and the store
/// asks for its ancestor in its place.
pub trait GroundReliefTerrainSource {
    /// Starts the load of a tile's heights, its occlusion of the sky
    /// computed with them under `occlusion`.
    fn load(&mut self, tile: T, occlusion: GroundReliefOcclusionKey);
    /// Starts computing a tile's occlusion again, under a new key.
    fn occlude(&mut self, job: GroundReliefOcclusionJob);
    /// What finished since the last call, pushed onto `into`.
    fn landed(&mut self, into: &mut Vec<GroundReliefTerrainLanded>);
    /// Whether anything is on its way, or finished and not taken by `landed` yet.
    fn is_busy(&self) -> bool;
}

/// Terrain tiles as images at a URL template
/// (`ImmersiveMapTerrainSource::tile_url_template`), fetched and decoded by
/// their encoding on the map's tile workers (`TileJobs`), their occlusion of
/// the sky computed there with the decode, and again there when its key
/// changes: the web's `GroundReliefURLTerrainSource` and the Swift one.
pub struct GroundReliefURLTerrainSource {
    fetch: Arc<TerrainFetch>,
    jobs: TileJobs,
    sender: Sender<GroundReliefTerrainLanded>,
    receiver: Receiver<GroundReliefTerrainLanded>,
    /// Loads and occlusions given to the workers and not taken by `landed` yet.
    outstanding: usize,
}

impl GroundReliefURLTerrainSource {
    /// The tiles of `source`, over HTTP or on disk (`TerrainFetch::new`), on the workers `jobs` hands work to.
    pub fn new(source: &ImmersiveMapTerrainSource, jobs: TileJobs) -> GroundReliefURLTerrainSource {
        GroundReliefURLTerrainSource::with_fetch(TerrainFetch::new(source.tile_url_template.clone(), source.encoding), jobs)
    }

    /// The tiles `fetch` reads, on the workers `jobs` hands work to.
    pub fn with_fetch(fetch: TerrainFetch, jobs: TileJobs) -> GroundReliefURLTerrainSource {
        let (sender, receiver) = channel();
        GroundReliefURLTerrainSource { fetch: Arc::new(fetch), jobs, sender, receiver, outstanding: 0 }
    }

    pub fn fetch(&self) -> &TerrainFetch {
        &self.fetch
    }
}

impl GroundReliefTerrainSource for GroundReliefURLTerrainSource {
    fn load(&mut self, tile: T, occlusion: GroundReliefOcclusionKey) {
        let (fetch, sender) = (self.fetch.clone(), self.sender.clone());
        self.outstanding += 1;
        self.jobs.run(Box::new(move |cache| {
            let response = fetch.heights(tile, occlusion, cache).map_err(|error| error.to_string());
            // A source gone meanwhile takes nothing.
            let _ = sender.send(GroundReliefTerrainLanded::Load { tile, response });
        }));
    }

    fn occlude(&mut self, job: GroundReliefOcclusionJob) {
        let sender = self.sender.clone();
        self.outstanding += 1;
        self.jobs.run(Box::new(move |_| {
            let GroundReliefOcclusionJob { tile, terrain_id, size, halves, key, generation } = job;
            let bytes = key.computes().then(|| ground_relief_occlusion::compute(&halves, size, ground_relief_occlusion::metres_per_texel(tile, size), &key));
            let _ = sender.send(GroundReliefTerrainLanded::Occlusion { tile, terrain_id, key, generation, bytes });
        }));
    }

    fn landed(&mut self, into: &mut Vec<GroundReliefTerrainLanded>) {
        let before = into.len();
        into.extend(self.receiver.try_iter());
        self.outstanding -= into.len() - before;
    }

    fn is_busy(&self) -> bool {
        self.outstanding > 0
    }
}
