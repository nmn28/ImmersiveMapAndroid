// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The Android renderer. The camera, the presentation, the tile coverage,
//! the tile parse and the style are the core's crates, and this one loads
//! the tiles and draws what they resolve with Vulkan (`vulkan`), on the
//! shaders of `map-shaders`, the ones ImmersiveMap Web draws with.
//!
//! It draws into an Android window, or into a picture of its own with none,
//! so it runs and is tested on the machine it is written on too. A host
//! hands the engine its window and its gestures.

pub mod camera_follow;
pub mod camera_motion;
pub mod endure;
pub mod engine;
pub mod frame;
pub mod fxaa;
pub mod globe;
pub mod ground_fog;
pub mod ground_scale;
pub mod horizon;
pub mod labels;
pub mod layers;
pub mod output;
pub mod pins;
pub mod model_tiles;
pub mod relief;
pub mod render_layer;
pub mod scene;
pub mod scene_models;
pub mod screen;
pub mod settings;
pub mod shadow_pass;
pub mod shadows;
pub mod starfield;
mod coverage_grid;
pub mod tile_grid;
pub mod tiles;
pub mod versioned_tiles;
pub mod vulkan;
pub mod yuv;

pub use tiles::loader::LabelSettings;
pub use labels::system_glyphs::{GlyphChoice, GlyphHost, SystemFonts};
pub use engine::{CameraSnapshot, EngineError, FrameStats, MapEngine, OVERVIEW_CREDIT, OverviewSettings, OverviewSource, TileArchiveLocation, TileSettings};
pub use map_frame::cluster::{ClusterInputPoint, ClusterOutput};
pub use map_style_file::{EndureStylePreset, endure_style_bytes};
pub use map_style::support::{LabelFallbackPolicy, LabelLanguage};
pub use globe::GlobeLightSettings;
pub use relief::settings::{GroundReliefEncoding, GroundReliefSettings, ImmersiveMapTerrainSource, TerrainSurroundingsSettings};
pub use relief::lifts::{TerrainSurroundings, TerrainSurroundingsKind};
pub use map_camera::flight::{FlightAltitude, FlightRoute};
pub use labels::prepare::LabelBaseSettings;
pub use settings::{AttributionPosition, AttributionSettings, AttributionSize, BuildingTilesSettings, GestureSettings, LabelGlyphs, MapSettings, ModelArchiveSettings, RenderLoopSettings, SettingsError, TileLoadingSettings};
pub use scene_models::{DiskFiles, ModelFiles, PathAnimation, PathResult, SceneModel, SceneModelHit, SceneModelLocalBounds, SkinnedSceneModelsSubsystem};
pub use endure::{
    EndureBuildingStats, EndureCircle2D, EndureDrapedRoute, EndureEnvironmentConfig, EndureGpuStats,
    EndureInstanceInput, EndureKitBuildingPickSpan, EndureLightningBolt, EndureLightningSegment,
    EndureMvtRouteHit, EndureMvtRouteOverlayConfig, EndureOverlayVolume, EndureOverlayVolumeKind,
    EndurePickKind, EndurePickResult, EndurePin2D, EndurePolygon2D, EndurePolyline2D, EndurePost,
    EndurePrecipSpecies, EndureRasterOverlayConfig, EndureUserLocation2D, EndureVector2DHit,
    EndureVector2DKind, EndureWeatherConfig, EndureWorldSubsystem, ImmKitContents,
    ImmKitModuleInput, ImmKitPack, ImmKitV2Directory, ImmKitV2Header, KitTileRange,
    cluster_points_2d, decode_immkit_v2_chunk, parse_immkit_v2_directory_json,
    parse_immkit_v2_header_json, parse_kit_tile_ranges_json, write_immkit, write_immkit_v2,
};
pub use model_tiles::ModelTileStats;
pub use scene::{AtmosphereSettings, ExtrusionSettings, FogSettings, GroundFogSettings, SceneLightSettings, SceneSettings, SpaceSettings, StarfieldSettings, TreeSettings};
