// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The labels: place names, POIs, route signs, road names and the names
//! painted on the map (the web's `labels/`). So far their images on the
//! GPU ([`atlases`]); the tiles lay their labels out when a host ships the
//! images (`TileSettings::with_labels`).

pub mod atlases;
pub mod cache;
pub mod prepare;
pub mod projection;
pub mod rank;
pub mod road;
pub mod screen;
pub mod surface;
pub mod system_glyphs;
pub mod tile_labels;
pub mod visibility;
pub mod working_set;
