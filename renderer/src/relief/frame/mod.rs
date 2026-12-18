// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The relief as one frame draws it (the web's `tile/relief/frame/`): the
//! frame's values and the terrain read through them
//! (`ground_relief_frame`), the state it is settled from across frames
//! (`ground_relief_frame_state`), the shading of the slopes
//! (`ground_relief_hillshade`) and the uniform a draw on the relief binds
//! (`ground_relief_uniform`), with its textures and groups on the GPU
//! (`ground_relief_gpu`).

pub mod ground_relief_frame;
pub mod ground_relief_frame_state;
pub mod ground_relief_gpu;
pub mod ground_relief_hillshade;
pub mod ground_relief_uniform;

pub use ground_relief_frame_state::{CameraTerrain, GroundReliefFrameState};
pub use ground_relief_frame::{GroundReliefFrame, GroundReliefFrameValues, GroundReliefTerrains};
pub use ground_relief_hillshade::{GroundReliefHillshade, GroundReliefHillshadeAmounts, GroundReliefHillshadeFade, GroundReliefHillshadeInput};
