// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What rises with the ground (the web's `tile/relief/lifts/`): the heights
//! a ground tile rises by (`ground_relief`), the datum the camera's point
//! sets (`ground_relief_camera_lift`), the heights the buildings stand at
//! (`building_relief_lifts`), and the ground as the labels read it on the
//! CPU, with each tile's lift under a point (`ground_heights`, the Swift
//! `GroundReliefTileLift`), and the country around the camera, mountains
//! or a plain (`ground_relief_surroundings`).

pub mod building_relief_lifts;
pub mod ground_heights;
pub mod ground_relief;
pub mod ground_relief_camera_lift;
pub mod ground_relief_surroundings;

pub use building_relief_lifts::{BuildingLifts, BuildingReliefLifts};
pub use ground_heights::{GroundHeights, GroundHeightsFrame, SharedGroundHeights, TileLift};
pub use ground_relief::{GroundRelief, GroundReliefPlacement};
pub use ground_relief_surroundings::{GroundReliefSurroundings, TerrainSurroundings, TerrainSurroundingsKind};
