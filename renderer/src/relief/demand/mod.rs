// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What a frame asks the terrain store for (the web's `tile/relief/demand/`):
//! the terrain tiles it reads, nearest first (`ground_relief_demand`), and
//! which zoom of terrain each ring of the frame reads
//! (`ground_relief_terrain_zooms`).

pub mod ground_relief_demand;
pub mod ground_relief_terrain_zooms;

pub use ground_relief_demand::{GroundReliefDemand, GroundReliefDemandInput};
pub use ground_relief_terrain_zooms::GroundReliefTerrainZooms;
