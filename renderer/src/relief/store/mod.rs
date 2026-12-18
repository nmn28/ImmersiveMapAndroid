// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The terrain tiles the ground rises by (the web's `tile/relief/store/`):
//! loaded from a terrain source (`ground_relief_terrain_source`,
//! `terrain_fetch`) on the map's tile workers, kept with their heights on
//! the CPU and as textures (`ground_relief_tile`) while a frame reads them,
//! welded to their neighbours (`ground_relief_edge_weld`), their occlusion
//! of the sky computed with them (`ground_relief_occlusion`), retried after
//! a failure (`ground_relief_load_states`) and kept a while after the frame
//! stops reading them (`ground_relief_released_cache`), all of it held by
//! `ground_relief_store`.

pub mod ground_relief_edge_weld;
pub mod ground_relief_load_states;
pub mod ground_relief_occlusion;
pub mod ground_relief_released_cache;
pub mod ground_relief_store;
pub mod ground_relief_terrain_source;
pub mod ground_relief_tile;
pub mod terrain_fetch;

pub use ground_relief_edge_weld::{GroundReliefEdgeWeld, GroundReliefEdgeWeldWrite, GroundReliefEdgeWeldWrites};
pub use ground_relief_load_states::{GroundReliefLoadFailure, GroundReliefLoadState, GroundReliefLoadStates};
pub use ground_relief_occlusion::GroundReliefOcclusionKey;
pub use ground_relief_released_cache::GroundReliefReleasedCache;
pub use ground_relief_store::{GroundReliefDemandFrame, GroundReliefStore, GroundReliefTerrainIn, GroundReliefStoreStatus, GroundReliefTextures, TerrainDemandRequest};
pub use ground_relief_terrain_source::{GroundReliefHeights, GroundReliefOcclusionJob, GroundReliefTerrainLanded, GroundReliefTerrainResponse, GroundReliefTerrainSource, GroundReliefURLTerrainSource};
pub use ground_relief_tile::{ClosedRange, Edge, GroundReliefTile};
pub use terrain_fetch::{TerrainFetch, decode_terrain_tile, terrain_tile_url};
