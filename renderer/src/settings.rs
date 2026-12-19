// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's settings, read from a style file. The .imstyle file
//! (`map_style_file`) is the one source of how the map is drawn: the
//! renderer holds no value of its own, and `MapSettings::from_style_file`
//! is the one place the file's settings become the renderer's.

use map_camera::settings::{BoundsEdgeBehavior, CameraBounds, PullCurve};
use map_camera::{CameraSettings, PresentationSettings};
use map_style::style::default::{ProtomapsBasemapMapStyle, ProtomapsBasemapTheme};
use map_style::style::{Attribution, AttributionCredit};
use map_style::support::{LabelFallbackPolicy, LabelLanguage, ZoomCurve};
use serde::Deserialize;

/// The style files the engines ship.
pub use map_style_file::presets::{DAY_FILE, NIGHT_FILE};

use crate::camera_motion::{CameraMotionSettings, GlobeBearingLimit, GlobeUprightPullSettings};
use crate::engine::{OverviewSettings, OverviewSource, TileArchiveLocation};
use crate::labels::prepare::LabelBaseSettings;
use crate::relief::settings::{GroundReliefRepr, GroundReliefSettings};
use crate::scene::SceneSettings;
use crate::tiles::archive::ArchiveFile;
use crate::tiles::loader::{GroundFlatteningSettings, LabelSettings};
use crate::versioned_tiles::source::Location;

/// How a gesture of the host turns into a move of the camera, beyond what
/// the camera state itself reads (`CameraSettings`): the style file's
/// `camera.tiltGestureSensitivity` and `camera.rotationGestureSensitivity`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GestureSettings {
    /// How many times a drag across the view's full height sweeps the
    /// reachable pitch. Negative inverts the drag.
    pub tilt_gesture_sensitivity: f64,
    /// The share of the fingers' turn the map turns by: positive turns the
    /// map with the fingers.
    pub rotation_gesture_sensitivity: f64,
    /// Whether a double tap zooms in (`camera.isDoubleTapZoomEnabled`).
    pub is_double_tap_zoom_enabled: bool,
    /// The drag zones in the view's bottom corners that let one thumb
    /// drive the camera (`camera.controlZones`): the pitch in the leading
    /// corner, the zoom in the trailing one.
    pub is_pitch_zone_enabled: bool,
    pub is_zoom_zone_enabled: bool,
    /// Whether every control drawn over the map is hidden for a clean
    /// frame (`controls.isHidden`): the camera's on-screen controls and
    /// the drag zones, each keeping its own setting. The credits stay.
    pub are_controls_hidden: bool,
    /// The levels of zoom a drag up the whole zoom zone gives (`camera.dragZoomFactor`).
    pub drag_zoom_factor: f64,
    /// How much a fast drag adds to them, by its speed in zone heights a
    /// second, and the most of that speed counted
    /// (`camera.dragZoomVelocityFactor`, `camera.dragZoomVelocityLimit`).
    pub drag_zoom_velocity_factor: f64,
    pub drag_zoom_velocity_limit: f64,
}

/// Where the glyphs of the map's text come from: the style file's
/// `labels.glyphs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LabelGlyphs {
    /// The system's fonts, every script the system has a font for. A host
    /// that brings no fonts (`TileSettings::system_fonts`) draws the baked
    /// glyphs in their place.
    System,
    /// The two atlases the host ships, Latin and Cyrillic, the same on
    /// every system.
    Baked,
}

/// How often the map is drawn: the style file's `renderLoop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderLoopSettings {
    /// Whether a frame is drawn at every refresh of the screen, with nothing moving too.
    pub force_continuous_rendering: bool,
    /// The frames a second while the camera moves. A screen that refreshes faster may draw faster.
    pub interaction_frames_per_second: u32,
    /// The frames a second of the labels' fades with the camera at rest: fewer than the screen's cost less power.
    pub label_fade_frames_per_second: u32,
}

/// Whether a map that left the screen is kept for the next one to take
/// over warm, and for how long: the style file's `viewReuse`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewReuseSettings {
    pub is_enabled: bool,
    /// Seconds a map with no window keeps its engine before it lets go of it.
    pub parked_time_to_live: f64,
}

/// The debug panel over the map: the style file's `debug`. The host draws
/// it, with the camera's place and what the frames cost. The sizes are
/// pixels of a screen at three pixels a point.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DebugSettings {
    pub enable_debug_panel: bool,
    /// Whether the panel shows the camera's zoom large in the top trailing corner.
    pub shows_zoom_badge: bool,
    pub coordinate_scale: f32,
    pub diagnostics_scale: f32,
    pub left_padding: f32,
    pub top_padding: f32,
    pub section_spacing: f32,
    pub text_color: [f32; 3],
}

/// The badge's size: its text and the insets round it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AttributionSize {
    Small,
    Regular,
    Large,
}

/// Where the badge sits in the map's view. Leading and trailing follow the writing direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AttributionPosition {
    BottomTrailing,
    BottomLeading,
    TopTrailing,
    TopLeading,
    BottomCenter,
    TopCenter,
}

/// The badge of the data's credits: the style file's `attribution`
/// (`ImmersiveMapSettings.AttributionSettings`). The host draws the badge,
/// and the engine says which credits are on its line.
#[derive(Debug, Clone, PartialEq)]
pub struct AttributionSettings {
    pub is_visible: bool,
    pub size: AttributionSize,
    pub position: AttributionPosition,
    /// The distance between the badge and the view's edges, points, after the safe area.
    pub margin: f64,
    /// Whether a badge at the bottom stays above the bottom safe area.
    pub respects_bottom_safe_area: bool,
    /// The text's colour, and the badge's own white without one.
    pub text_color: Option<[f32; 4]>,
    /// Whether the first credit leads: bold, the rest a shade dimmer.
    pub emphasizes_leading_credit: bool,
    /// The app shows the credit itself: no warning about a hidden badge.
    pub is_provided_externally: bool,
    /// Whether the engine's own credit opens the line.
    pub shows_engine_credit: bool,
    /// The credit in place of the tile source's. An empty one takes the whole credit off the badge.
    pub attribution_override: Option<Attribution>,
    /// Whether a line too wide for the view scrolls from its start to its end and back.
    pub scrolls_when_overflowing: bool,
    /// The scroll's speed, points a second.
    pub scroll_speed: f64,
    /// The rest at each end of the scroll, seconds.
    pub scroll_pause_seconds: f64,
}

impl AttributionSettings {
    /// What the badge shows (`ImmersiveMapSettings.resolvedAttribution`):
    /// the app's override or else the tile `source`'s credit, after it
    /// the `overview`'s credit while it is laid into the tiles, then the
    /// terrain's credit at the zooms the relief stands at
    /// (`relief::settings::ground_relief_credit`), and the engine's own
    /// before them all while the settings keep it. An empty credit stays
    /// empty: the app took the whole of it, the overview's and the
    /// terrain's with it, off the badge.
    pub fn resolved(&self, source: &Attribution, overview: Option<AttributionCredit>, terrain: Option<AttributionCredit>) -> Attribution {
        let mut resolved = self.attribution_override.clone().unwrap_or_else(|| source.clone());
        if resolved.is_empty() {
            return resolved;
        }
        resolved.credits.extend(overview);
        resolved.credits.extend(terrain);
        if self.shows_engine_credit {
            resolved.credits.insert(0, Attribution::engine_credit());
        }
        resolved
    }

    /// Whether the app is to be told that the data's licences ask for a
    /// credit it does not show (`AttributionHiddenNotice`).
    pub fn warrants_hidden_notice(&self, resolved: &Attribution) -> bool {
        !self.is_provided_externally && (!self.is_visible || resolved.is_empty())
    }
}

/// How the tiles are fetched and kept on disk: the style file's
/// `tiles.network`, `tiles.parsing` and `tiles.cache`.
#[derive(Debug, Clone, PartialEq)]
pub struct TileLoadingSettings {
    /// What every request for a tile carries beside its address
    /// (`tiles.network.tileRequestHeaders`): credentials that travel as
    /// headers. Not part of what tells one source from another.
    pub request_headers: Vec<(String, String)>,
    /// The most tiles read and parsed at once
    /// (`tiles.parsing.maximumConcurrentParses`): the device's cores
    /// decide under it.
    pub maximum_concurrent_loads: usize,
    /// Whether the tiles fetched are kept on disk (`tiles.cache.preparedTileCacheEnabled`).
    pub keeps_on_disk: bool,
    /// Whether the disk is emptied once as the app starts (`tiles.cache.clearDiskCachesOnLaunch`).
    pub clears_disk_on_launch: bool,
    /// How long a tile is kept, seconds (`tiles.cache.preparedDiskTimeToLive`).
    pub disk_time_to_live: f64,
    /// The most the tiles take of the disk, bytes (`tiles.cache.preparedDiskCacheSizeInBytes`).
    pub disk_bytes: u64,
}

/// The archive of 3D models drawn over the map in place of some of its
/// buildings, and how they are loaded and drawn: the style file's
/// `modelArchive`. The models are streamed as tiles, a level of detail in
/// the tiles of each of the zooms 14, 15 and 16 (`model_tiles`).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelArchiveSettings {
    /// The PMTiles archive of model tiles (`archiveURL`): an address, or
    /// the path of a file. `None` is a map without models.
    pub archive_url: Option<String>,
    /// What every request for the archive carries (`requestHeaders`).
    pub request_headers: Vec<(String, String)>,
    /// The GPU memory the loaded tiles may hold (`memoryBudgetInBytes`).
    /// The tiles in view stay whatever they cost, and the ones left behind
    /// stay until the total passes this, the longest unused going first.
    pub memory_budget_in_bytes: u64,
    /// The bytes of model tiles kept on disk (`diskCacheSizeInBytes`), zero for none.
    pub disk_cache_size_in_bytes: u64,
    /// How much nearer in depth than it stands a model is drawn, a share
    /// of its distance from the eye, by the camera's zoom (`depthBias`):
    /// what settles a wall a model shares with a building beside it. The
    /// buildings a model stands in for are not drawn with it, so the shipped
    /// files keep it at zero.
    pub depth_bias: ZoomCurve,
    /// The zoom the models are drawn from (`minimumZoom`).
    pub minimum_zoom: f64,
    /// The zooms the middle and the finest levels of detail are shown from.
    pub medium_detail_zoom: f64,
    pub high_detail_zoom: f64,
    /// How far under its zoom a level stays once shown (`detailSwitchMargin`).
    pub detail_switch_margin: f64,
}

impl ModelArchiveSettings {
    /// The most a model is drawn nearer by: past it a model would show through what stands before it.
    pub const MAXIMUM_DEPTH_BIAS: f64 = 0.25;

    /// The depth bias at a zoom, within what the engine draws with.
    pub fn depth_bias_at(&self, zoom: f64) -> f64 {
        let bias = self.depth_bias.value_f64(zoom);
        if bias.is_finite() { bias.clamp(0.0, ModelArchiveSettings::MAXIMUM_DEPTH_BIAS) } else { 0.0 }
    }
}

#[derive(Deserialize)]
struct ModelArchiveRepr {
    #[serde(rename = "archiveURL")]
    archive_url: Option<String>,
    #[serde(rename = "requestHeaders")]
    request_headers: std::collections::BTreeMap<String, String>,
    #[serde(rename = "memoryBudgetInBytes")]
    memory_budget_in_bytes: f64,
    #[serde(rename = "diskCacheSizeInBytes")]
    disk_cache_size_in_bytes: f64,
    #[serde(rename = "depthBias")]
    depth_bias: ZoomCurve,
    #[serde(rename = "minimumZoom")]
    minimum_zoom: f64,
    #[serde(rename = "mediumDetailZoom")]
    medium_detail_zoom: f64,
    #[serde(rename = "highDetailZoom")]
    high_detail_zoom: f64,
    #[serde(rename = "detailSwitchMargin")]
    detail_switch_margin: f64,
}

impl From<ModelArchiveRepr> for ModelArchiveSettings {
    fn from(repr: ModelArchiveRepr) -> ModelArchiveSettings {
        ModelArchiveSettings {
            archive_url: repr.archive_url.filter(|url| !url.is_empty()),
            request_headers: repr.request_headers.into_iter().collect(),
            memory_budget_in_bytes: repr.memory_budget_in_bytes.max(0.0) as u64,
            disk_cache_size_in_bytes: repr.disk_cache_size_in_bytes.max(0.0) as u64,
            depth_bias: repr.depth_bias,
            minimum_zoom: repr.minimum_zoom,
            medium_detail_zoom: repr.medium_detail_zoom,
            high_detail_zoom: repr.high_detail_zoom,
            detail_switch_margin: repr.detail_switch_margin,
        }
    }
}

/// The map's buildings from zoom 13 on and how their tiles are kept: the
/// settings file's `buildingTiles`. The buildings come in tiles of their
/// own, at zooms 13, 14 and 15 (`tiles::building_tiles`).
#[derive(Debug, Clone, PartialEq)]
pub struct BuildingTilesSettings {
    /// Where the tiles are: a PMTiles archive (`archiveURL`), or a tile by
    /// its address (`tileURLTemplate`) where no archive is named. `None`
    /// draws no buildings from zoom 13 on.
    pub source: Option<Location>,
    /// The headers sent with each request.
    pub request_headers: Vec<(String, String)>,
    /// The memory the tiles left behind may keep.
    pub memory_budget_in_bytes: u64,
    /// The disk the tiles read may take.
    pub disk_cache_size_in_bytes: u64,
}

#[derive(Deserialize)]
struct BuildingTilesRepr {
    #[serde(rename = "tileURLTemplate")]
    tile_url_template: Option<String>,
    #[serde(rename = "archiveURL")]
    archive_url: Option<String>,
    #[serde(rename = "requestHeaders")]
    request_headers: std::collections::BTreeMap<String, String>,
    #[serde(rename = "memoryBudgetInBytes")]
    memory_budget_in_bytes: f64,
    #[serde(rename = "diskCacheSizeInBytes")]
    disk_cache_size_in_bytes: f64,
}

impl From<BuildingTilesRepr> for BuildingTilesSettings {
    fn from(repr: BuildingTilesRepr) -> BuildingTilesSettings {
        let named = |url: Option<String>| url.filter(|url| !url.is_empty());
        BuildingTilesSettings {
            source: named(repr.archive_url).map(Location::Archive).or_else(|| named(repr.tile_url_template).map(Location::Addresses)),
            request_headers: repr.request_headers.into_iter().collect(),
            memory_budget_in_bytes: repr.memory_budget_in_bytes.max(0.0) as u64,
            disk_cache_size_in_bytes: repr.disk_cache_size_in_bytes.max(0.0) as u64,
        }
    }
}

/// Everything the renderer draws by, as one style file states it.
#[derive(Debug, Clone, PartialEq)]
pub struct MapSettings {
    /// The built-in style in the file's theme (`mapStyle.theme`).
    pub style: ProtomapsBasemapMapStyle,
    /// What surrounds the map (`scene`).
    pub scene: SceneSettings,
    /// The flattened ground raised by terrain tiles (`tiles.groundRelief`).
    /// How its slopes are shaded and darkened is the style's
    /// (`style.theme.hillshade`, `style.theme.terrain_occlusion`), and the
    /// air over its mountains the scene's (`scene.mountain_ground_fog`).
    pub ground_relief: GroundReliefSettings,
    /// What the camera state reads (`camera`).
    pub camera: CameraSettings,
    pub gestures: GestureSettings,
    /// The part of the view the camera leaves out when it centres (`camera.padding`).
    pub camera_padding: CameraPadding,
    /// How often the map is drawn (`renderLoop`).
    pub render_loop: RenderLoopSettings,
    /// Whether and how long a map with no window is kept (`viewReuse`).
    pub view_reuse: ViewReuseSettings,
    /// The debug panel the host draws over the map (`debug`).
    pub debug: DebugSettings,
    /// The badge of the data's credits (`attribution`).
    pub attribution: AttributionSettings,
    /// What moves the camera between the gestures (`camera`, the rest of it).
    pub camera_motion: CameraMotionSettings,
    /// Where the globe unrolls into the plane (`presentation`).
    pub presentation: PresentationSettings,
    /// What the tiles' labels are parsed with (`labels`).
    pub labels: LabelSettings,
    /// How the labels place, fade and reach (`labels.base`, `labels.road`).
    pub label_base: LabelBaseSettings,
    /// Where the text's glyphs come from (`labels.glyphs`). Read when the
    /// engine is made: a file that asks for other glyphs needs a new one.
    pub label_glyphs: LabelGlyphs,
    /// Where the vector tiles come from (`tiles.network`).
    pub tile_source: TileArchiveLocation,
    /// The deepest zoom of the tileset (`tiles.coverage.maximumZoomLevel`,
    /// the tile source's own where the file names none).
    pub maximum_zoom_level: i32,
    /// The overview laid into the tiles (`tiles.overview`).
    pub overview: OverviewSettings,
    /// The ground flattened into one layer from a tile zoom on (`tiles.groundFlattening`).
    pub ground_flattening: GroundFlatteningSettings,
    /// The samples a pixel of the world is drawn with
    /// (`postProcessing.multisampleCount`): more than one smooths its edges
    /// (`FramePass::new`). Read when the engine is made: another count needs
    /// a new one.
    pub multisample_count: u32,
    /// Whether the finished frame is smoothed along its edges (`postProcessing.fxaaEnabled`, `fxaa`).
    pub fxaa_enabled: bool,
    /// How far past the ground the camera sees the far rings' pictures
    /// reach, as a share of it (`tiles.coverage.rasterBandMarginShare`).
    pub raster_band_margin_share: f64,
    /// How a far tile's picture is read (`tiles.rasterization`). Read when
    /// the engine is made: other values need a new one.
    pub rasterization: RasterizationSettings,
    /// How the tiles are fetched and kept. Read when the engine is made: other values need a new one.
    pub tile_loading: TileLoadingSettings,
    /// The pins the app puts on the map: their size, shape and how they make room for each other.
    pub pins: PinSettings,
    /// The grid of tiles an app's user picks tiles on (`tileGrid`), drawn when the app attaches one.
    pub tile_grid: TileGridSettings,
    /// The archive of 3D models and how they are drawn (`modelArchive`).
    pub model_archive: ModelArchiveSettings,
    /// The map's buildings from zoom 13 on (`buildingTiles`).
    pub building_tiles: BuildingTilesSettings,
}

/// How the far rings' ground, drawn from pictures of its tiles, reads them
/// (`tiles.rasterization`).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RasterizationSettings {
    /// The most texels read along a slanted pixel, 1 to 16.
    pub maximum_anisotropy: f64,
    /// Added to the level the GPU picks: below zero sharper, above softer.
    pub mip_level_bias: f64,
}

/// Why a style file's settings could not be taken.
#[derive(Debug, Clone, PartialEq)]
pub enum SettingsError {
    /// Not a style file, damaged, of another layout, or not whole
    /// (`map_style_file::ReadError`).
    File(map_style_file::ReadError),
    /// The file reads, but a value in it is not one the renderer takes.
    Value(String),
}

impl std::fmt::Display for SettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SettingsError::File(why) => write!(f, "{why}"),
            SettingsError::Value(why) => write!(f, "the .imstyle file holds a value the renderer cannot take: {why}"),
        }
    }
}

impl std::error::Error for SettingsError {}

/// A point of a pin's shape, in its unit square: the origin top left, y down.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct PinShapePoint {
    pub x: f64,
    pub y: f64,
}

/// A part of a pin's shape, in its unit square.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct PinShapeRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// What a pin's outline is drawn from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PinShapeKind {
    /// The engine's own bubble with its tail.
    Bubble,
    /// Outlines as SVG path data, filled.
    Paths,
    /// A picture, the shape where it is light.
    Mask,
    /// No frame: the pin is its picture.
    Picture,
}

/// The shape every pin of a map is drawn in (`PinShape`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PinShape {
    pub kind: PinShapeKind,
    /// The point that stands on the pin's coordinate.
    pub anchor: PinShapePoint,
    /// Where the pin's picture is shown.
    pub picture_area: PinShapeRect,
    #[serde(default)]
    pub paths: Vec<String>,
    #[serde(default, rename = "maskURL")]
    pub mask_url: Option<String>,
}

impl PinShape {
    /// Whether its distance field is made from an outline the host draws.
    pub fn is_baked(&self) -> bool {
        matches!(self.kind, PinShapeKind::Paths | PinShapeKind::Mask)
    }
}

/// The file's `pins` (`PinSettings`). Sizes on the screen are the pixels
/// of the reference display, two pixels a point (Swift's
/// `ScreenScale.reference`): the pins grow and shrink with the map's pixels
/// per point (`PinsSubsystem`), as the labels do. The atlas's sizes are
/// texels.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PinSettings {
    /// The side of a pin's picture as the atlas keeps it.
    pub size: u32,
    /// The pin's side on the screen, in sides of its picture.
    pub size_scale: f64,
    /// How small a crowded pin may get.
    pub compressed_scale: f64,
    /// The most the pictures' atlas may take: its side and its pages.
    pub atlas_size_px: u32,
    pub atlas_pages_max: u32,
    pub shape: PinShape,
    pub border_width_px: f64,
    pub border_color: [f32; 4],
    pub fill_color: [f32; 4],
    /// The picture's inset from the outline, in sides of the pin.
    pub content_inset: f64,
    /// The colour of the cone from a pushed pin to its place.
    pub beam_color: [f32; 4],
    pub collision_padding_px: f64,
    pub grouping_threshold: f64,
    pub max_offset_px: f64,
    pub collision_iterations: f64,
    pub spring_k: f64,
    pub smoothing: f64,
    /// Whether the pins push each other apart, or stand where they are put.
    pub spreads_apart: bool,
}

/// What a tile of the grid is labelled with (`tileGrid.labelFormat`), when the app gives no text of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TileGridLabelFormat {
    /// `z/x/y`.
    Zxy,
    /// `x/y/z`.
    Xyz,
    Hidden,
}

/// The gesture that picks a tile of the grid (`tileGrid.selectionGesture`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TileGridSelectionGesture {
    Tap,
    /// The double tap, which then does not zoom the map.
    DoubleTap,
    /// The long press of a touch screen.
    SecondaryTap,
}

/// How many tiles a tap leaves selected (`tileGrid.selectionMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TileGridSelectionMode {
    Multiple,
    /// A tap on another tile moves the selection to it.
    Single,
}

/// The file's `tileGrid` (`TileGridSettings`). Sizes are points.
#[derive(Debug, Clone, PartialEq)]
pub struct TileGridSettings {
    /// The zooms whose tiles the grid shows, the first and the last.
    pub zoom_range: (i32, i32),
    /// The grid hides while a tile is narrower on screen than this.
    pub minimum_tile_screen_points: f64,
    /// The texts hide while a tile is narrower on screen than this.
    pub label_minimum_tile_screen_points: f64,
    /// The most tiles drawn in a frame, the nearest to where the camera looks first.
    pub maximum_drawn_tiles: usize,
    pub line_color: [f32; 4],
    pub line_width_points: f32,
    pub label_color: [f32; 4],
    pub label_halo_color: [f32; 4],
    pub label_halo_width_points: f32,
    pub selected_fill_color: [f32; 4],
    pub label_format: TileGridLabelFormat,
    /// The widest and the tallest a text may be, as shares of its tile.
    pub label_maximum_width_share: f32,
    pub label_maximum_height_share: f32,
    pub is_tap_selection_enabled: bool,
    pub selection_gesture: TileGridSelectionGesture,
    pub selection_mode: TileGridSelectionMode,
    /// The most tiles a user's taps select, `None` for any number.
    pub selection_limit: Option<u32>,
    /// The bounds a tile has to overlap for a tap to select it: south, west, north, east, degrees.
    pub selectable_bounds: Option<[f64; 4]>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TileGridBoundsRepr {
    south_west: GeoCoordinateRepr,
    north_east: GeoCoordinateRepr,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TileGridRepr {
    zoom_range: [f64; 2],
    minimum_tile_screen_points: f64,
    label_minimum_tile_screen_points: f64,
    maximum_drawn_tiles: f64,
    line_color: [f32; 4],
    line_width_points: f32,
    label_color: [f32; 4],
    label_halo_color: [f32; 4],
    label_halo_width_points: f32,
    selected_fill_color: [f32; 4],
    label_format: TileGridLabelFormat,
    label_maximum_width_share: f32,
    label_maximum_height_share: f32,
    is_tap_selection_enabled: bool,
    selection_gesture: TileGridSelectionGesture,
    selection_mode: TileGridSelectionMode,
    selection_limit: Option<f64>,
    selectable_bounds: Option<TileGridBoundsRepr>,
}

impl From<TileGridRepr> for TileGridSettings {
    fn from(repr: TileGridRepr) -> TileGridSettings {
        TileGridSettings {
            zoom_range: (repr.zoom_range[0] as i32, repr.zoom_range[1] as i32),
            minimum_tile_screen_points: repr.minimum_tile_screen_points,
            label_minimum_tile_screen_points: repr.label_minimum_tile_screen_points,
            maximum_drawn_tiles: repr.maximum_drawn_tiles.max(0.0) as usize,
            line_color: repr.line_color,
            line_width_points: repr.line_width_points,
            label_color: repr.label_color,
            label_halo_color: repr.label_halo_color,
            label_halo_width_points: repr.label_halo_width_points,
            selected_fill_color: repr.selected_fill_color,
            label_format: repr.label_format,
            label_maximum_width_share: repr.label_maximum_width_share,
            label_maximum_height_share: repr.label_maximum_height_share,
            is_tap_selection_enabled: repr.is_tap_selection_enabled,
            selection_gesture: repr.selection_gesture,
            selection_mode: repr.selection_mode,
            selection_limit: repr.selection_limit.map(|limit| limit.max(0.0) as u32),
            selectable_bounds: repr.selectable_bounds.map(|bounds| [bounds.south_west.latitude, bounds.south_west.longitude, bounds.north_east.latitude, bounds.north_east.longitude]),
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SettingsRepr {
    post_processing: PostProcessingRepr,
    render_loop: RenderLoopSettings,
    view_reuse: ViewReuseSettings,
    debug: DebugSettings,
    camera: CameraRepr,
    presentation: PresentationRepr,
    map_style: MapStyleRepr,
    tiles: TilesRepr,
    labels: LabelsRepr,
    scene: SceneSettings,
    pins: PinSettings,
    tile_grid: TileGridRepr,
    model_archive: ModelArchiveRepr,
    #[serde(rename = "buildingTiles")]
    building_tiles: BuildingTilesRepr,
    attribution: AttributionRepr,
    controls: ControlsRepr,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ControlsRepr {
    is_hidden: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AttributionRepr {
    is_visible: bool,
    size: AttributionSize,
    position: AttributionPosition,
    margin: f64,
    respects_bottom_safe_area: bool,
    text_color: Option<[f32; 4]>,
    emphasizes_leading_credit: bool,
    is_provided_externally: bool,
    shows_engine_credit: bool,
    attribution_override: Option<AttributionOverrideRepr>,
    scrolls_when_overflowing: bool,
    scroll_speed: f64,
    scroll_pause_seconds: f64,
}

#[derive(Deserialize)]
struct AttributionOverrideRepr {
    credits: Vec<AttributionCreditRepr>,
    #[serde(rename = "linkURL")]
    link_url: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AttributionCreditRepr {
    text: String,
    zoom_range: Option<RangeRepr>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PostProcessingRepr {
    fxaa_enabled: bool,
    multisample_count: u32,
}

#[derive(Deserialize)]
struct MapStyleRepr {
    theme: ProtomapsBasemapTheme,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeoCoordinateRepr {
    latitude: f64,
    longitude: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RangeRepr {
    lower_bound: f64,
    upper_bound: f64,
}

#[derive(Deserialize)]
struct PullCurveRepr {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
enum EdgeBehaviorRepr {
    Hard,
    Elastic { maximum_stretch: f64, pull_half_life: f64, pull_progression: f64 },
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BoundsRepr {
    south_west: GeoCoordinateRepr,
    north_east: GeoCoordinateRepr,
    pull_zoom_range: RangeRepr,
    pull_curve: PullCurveRepr,
    edge_behavior: EdgeBehaviorRepr,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GlobeBearingLimitRepr {
    minimum_absolute_bearing: f64,
    unlock_zoom: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ControlZonesRepr {
    is_pitch_zone_enabled: bool,
    is_zoom_zone_enabled: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GlobeUprightPullRepr {
    zoom_range: RangeRepr,
    half_life: f64,
}

/// The part of the view the camera leaves out when it centres, points
/// from each edge (the Swift `ImmersiveMapCameraPadding`): the point the
/// camera looks at is drawn at the middle of what is left. The whole view
/// is still drawn. A padding larger than the view puts that point outside
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize)]
pub struct CameraPadding {
    pub top: f64,
    pub left: f64,
    pub bottom: f64,
    pub right: f64,
}

impl CameraPadding {
    /// A padding of four numbers, one that is not a number taken as none.
    pub fn new(top: f64, left: f64, bottom: f64, right: f64) -> CameraPadding {
        let finite = |value: f64| if value.is_finite() { value } else { 0.0 };
        CameraPadding { top: finite(top), left: finite(left), bottom: finite(bottom), right: finite(right) }
    }

    /// Where the point the camera looks at is drawn from the middle of the view, points, x right and y down.
    pub fn center_offset(&self) -> [f64; 2] {
        [(self.left - self.right) * 0.5, (self.top - self.bottom) * 0.5]
    }

    /// The padding a share of the way to another.
    pub fn interpolated(&self, to: &CameraPadding, progress: f64) -> CameraPadding {
        let mix = |from: f64, to: f64| from + (to - from) * progress;
        CameraPadding { top: mix(self.top, to.top), left: mix(self.left, to.left), bottom: mix(self.bottom, to.bottom), right: mix(self.right, to.right) }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CameraRepr {
    padding: CameraPadding,
    maximum_pitch: f64,
    minimum_pitch: f64,
    minimum_zoom: f64,
    maximum_zoom: f64,
    bounds: Option<BoundsRepr>,
    maximum_absolute_bearing: Option<f64>,
    globe_bearing_limit: Option<GlobeBearingLimitRepr>,
    globe_upright_pull: Option<GlobeUprightPullRepr>,
    zoom_anchor_factor: f64,
    drag_zoom_factor: f64,
    drag_zoom_velocity_factor: f64,
    drag_zoom_velocity_limit: f64,
    control_zones: ControlZonesRepr,
    is_double_tap_zoom_enabled: bool,
    pitch_follow_enabled: bool,
    pitch_follow_half_life: f64,
    bearing_follow_enabled: bool,
    bearing_follow_half_life: f64,
    animated_zoom_half_life: f64,
    high_zoom_pitch_extension: f64,
    high_zoom_pitch_extension_start_zoom: f64,
    high_zoom_pitch_extension_end_zoom: f64,
    extra_high_zoom_pitch_extension: f64,
    extra_high_zoom_pitch_extension_start_zoom: f64,
    extra_high_zoom_pitch_extension_end_zoom: f64,
    gesture_pan_translation_scale: f64,
    world_pan_sensitivity: f64,
    world_pan_speed: f64,
    pinch_zoom_factor: f64,
    pinch_zoom_velocity_factor: f64,
    pinch_zoom_velocity_limit: f64,
    rotation_gesture_sensitivity: f64,
    tilt_gesture_sensitivity: f64,
    globe_pan_inertia_enabled: bool,
    globe_pan_inertia_half_life: f64,
    globe_pan_inertia_activation_velocity: f64,
    globe_pan_inertia_stop_velocity: f64,
    globe_pan_inertia_max_initial_velocity: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PresentationRepr {
    automatic_transition_start_zoom: f64,
    automatic_transition_span: f64,
    globe_radius_scale: f64,
    is_globe_enabled: bool,
    air_handover_start: f64,
    air_handover_end: f64,
}

#[derive(Deserialize)]
struct TilesRepr {
    coverage: CoverageRepr,
    network: NetworkRepr,
    cache: CacheRepr,
    parsing: ParsingRepr,
    #[serde(rename = "groundFlattening")]
    ground_flattening: GroundFlatteningRepr,
    overview: OverviewRepr,
    rasterization: RasterizationSettings,
    #[serde(rename = "groundRelief")]
    ground_relief: GroundReliefRepr,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CoverageRepr {
    maximum_zoom_level: Option<i32>,
    raster_band_margin_share: f64,
}

#[derive(Deserialize)]
struct NetworkRepr {
    #[serde(rename = "tileURLTemplate")]
    tile_url_template: String,
    #[serde(rename = "tileURLMaximumZoom")]
    tile_url_maximum_zoom: u8,
    #[serde(rename = "tileArchiveURL")]
    tile_archive_url: Option<String>,
    #[serde(rename = "tileRequestHeaders")]
    tile_request_headers: std::collections::BTreeMap<String, String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CacheRepr {
    clear_disk_caches_on_launch: bool,
    prepared_tile_cache_enabled: bool,
    prepared_disk_time_to_live: f64,
    prepared_disk_cache_size_in_bytes: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ParsingRepr {
    maximum_concurrent_parses: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GroundFlatteningRepr {
    is_enabled: bool,
    from_tile_zoom: Option<i32>,
    grid: i32,
    /// By the tile zoom, written as the file's keys.
    grid_by_tile_zoom: std::collections::BTreeMap<String, i32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct OverviewRepr {
    is_enabled: bool,
    credit_maximum_zoom: f64,
    source: OverviewSourceRepr,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
enum OverviewSourceRepr {
    BuiltIn,
    Asset { name: String },
    Url { url: String },
}

#[derive(Deserialize)]
struct LanguageRepr {
    code: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LabelBaseRepr {
    grid_cell_size_points: f64,
    fade_in_seconds: f64,
    fade_out_seconds: f64,
    collision_spacing_points: f64,
    perspective_minimum_scale: f64,
    local_detail_maximum_distance_meters: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LabelRoadRepr {
    max_glyph_turn_radians: f64,
    #[serde(default)]
    hides_behind_buildings_from_zoom: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LabelsRepr {
    is_enabled: bool,
    /// Null for the language of the person using the map.
    language: Option<LanguageRepr>,
    fallback_policy: LabelFallbackPolicy,
    glyphs: LabelGlyphs,
    is_prepared: bool,
    base: LabelBaseRepr,
    road: LabelRoadRepr,
}

impl MapSettings {
    /// The settings of a style file: the four bytes `IMST`, then every
    /// setting of the map. `system_language` is the language of the person
    /// using the map as the host's system states it (`"ru-RU"`), which the
    /// names are shown in where the file names no language of its own.
    /// Whether the world's edges are smooth (`multisample_count`).
    pub fn smooths_edges(&self) -> bool {
        self.multisample_count > 1
    }

    pub fn from_style_file(bytes: &[u8], system_language: &str) -> Result<MapSettings, SettingsError> {
        let file = map_style_file::read(bytes).map_err(SettingsError::File)?;
        let settings = map_style_file::to_engine_json(&file.settings);
        let repr: SettingsRepr = serde_json::from_value(settings).map_err(|why| SettingsError::Value(why.to_string()))?;
        let camera = repr.camera;
        let bounds = camera.bounds.map(|bounds| CameraBounds {
            south_west: [bounds.south_west.latitude, bounds.south_west.longitude],
            north_east: [bounds.north_east.latitude, bounds.north_east.longitude],
            pull_zoom_range: (bounds.pull_zoom_range.lower_bound, bounds.pull_zoom_range.upper_bound),
            pull_curve: PullCurve::new(bounds.pull_curve.x1, bounds.pull_curve.y1, bounds.pull_curve.x2, bounds.pull_curve.y2),
            edge_behavior: match bounds.edge_behavior {
                EdgeBehaviorRepr::Hard => BoundsEdgeBehavior::Hard,
                EdgeBehaviorRepr::Elastic { maximum_stretch, pull_half_life, pull_progression } => BoundsEdgeBehavior::Elastic { maximum_stretch, pull_half_life, pull_progression },
            },
        });
        let network = repr.tiles.network;
        let tile_source = match network.tile_archive_url {
            // A file URL reads the archive from disk: an app ships a map and renders it with no network at all.
            Some(url) => ArchiveFile::of_location(&url).map_or(TileArchiveLocation::Url(url), TileArchiveLocation::File),
            None => TileArchiveLocation::Addresses { template: network.tile_url_template, max_zoom: network.tile_url_maximum_zoom },
        };
        let presentation = repr.presentation;
        let labels = repr.labels;
        Ok(MapSettings {
            style: ProtomapsBasemapMapStyle::new(repr.map_style.theme),
            scene: repr.scene,
            ground_relief: repr.tiles.ground_relief.into(),
            camera: CameraSettings {
                maximum_pitch: camera.maximum_pitch,
                minimum_pitch: camera.minimum_pitch,
                minimum_zoom: camera.minimum_zoom,
                maximum_zoom: camera.maximum_zoom,
                bounds,
                high_zoom_pitch_extension: camera.high_zoom_pitch_extension,
                high_zoom_pitch_extension_start_zoom: camera.high_zoom_pitch_extension_start_zoom,
                high_zoom_pitch_extension_end_zoom: camera.high_zoom_pitch_extension_end_zoom,
                extra_high_zoom_pitch_extension: camera.extra_high_zoom_pitch_extension,
                extra_high_zoom_pitch_extension_start_zoom: camera.extra_high_zoom_pitch_extension_start_zoom,
                extra_high_zoom_pitch_extension_end_zoom: camera.extra_high_zoom_pitch_extension_end_zoom,
                gesture_pan_translation_scale: camera.gesture_pan_translation_scale,
                world_pan_sensitivity: camera.world_pan_sensitivity,
                world_pan_speed: camera.world_pan_speed,
                pinch_zoom_factor: camera.pinch_zoom_factor,
                pinch_zoom_velocity_factor: camera.pinch_zoom_velocity_factor,
                pinch_zoom_velocity_limit: camera.pinch_zoom_velocity_limit,
                globe_pan_inertia_enabled: camera.globe_pan_inertia_enabled,
                globe_pan_inertia_half_life: camera.globe_pan_inertia_half_life,
                globe_pan_inertia_activation_velocity: camera.globe_pan_inertia_activation_velocity,
                globe_pan_inertia_stop_velocity: camera.globe_pan_inertia_stop_velocity,
                globe_pan_inertia_max_initial_velocity: camera.globe_pan_inertia_max_initial_velocity,
            },
            camera_padding: CameraPadding::new(camera.padding.top, camera.padding.left, camera.padding.bottom, camera.padding.right),
            gestures: GestureSettings {
                tilt_gesture_sensitivity: camera.tilt_gesture_sensitivity,
                rotation_gesture_sensitivity: camera.rotation_gesture_sensitivity,
                is_double_tap_zoom_enabled: camera.is_double_tap_zoom_enabled,
                is_pitch_zone_enabled: camera.control_zones.is_pitch_zone_enabled,
                is_zoom_zone_enabled: camera.control_zones.is_zoom_zone_enabled,
                are_controls_hidden: repr.controls.is_hidden,
                drag_zoom_factor: camera.drag_zoom_factor,
                drag_zoom_velocity_factor: camera.drag_zoom_velocity_factor,
                drag_zoom_velocity_limit: camera.drag_zoom_velocity_limit,
            },
            render_loop: repr.render_loop,
            debug: repr.debug,
            view_reuse: ViewReuseSettings { is_enabled: repr.view_reuse.is_enabled, parked_time_to_live: if repr.view_reuse.parked_time_to_live.is_finite() { repr.view_reuse.parked_time_to_live.max(0.0) } else { 0.0 } },
            attribution: {
                let badge = repr.attribution;
                AttributionSettings {
                    is_visible: badge.is_visible,
                    size: badge.size,
                    position: badge.position,
                    margin: badge.margin,
                    respects_bottom_safe_area: badge.respects_bottom_safe_area,
                    text_color: badge.text_color,
                    emphasizes_leading_credit: badge.emphasizes_leading_credit,
                    is_provided_externally: badge.is_provided_externally,
                    shows_engine_credit: badge.shows_engine_credit,
                    attribution_override: badge.attribution_override.map(|attribution| {
                        let credits = attribution.credits.into_iter().map(|credit| AttributionCredit { text: credit.text, zoom_range: credit.zoom_range.map(|range| range.lower_bound..range.upper_bound) });
                        Attribution::new(credits.collect(), attribution.link_url)
                    }),
                    scrolls_when_overflowing: badge.scrolls_when_overflowing,
                    scroll_speed: badge.scroll_speed,
                    scroll_pause_seconds: badge.scroll_pause_seconds,
                }
            },
            camera_motion: CameraMotionSettings {
                maximum_absolute_bearing: camera.maximum_absolute_bearing,
                globe_bearing_limit: camera.globe_bearing_limit.map(|limit| GlobeBearingLimit { minimum_absolute_bearing: limit.minimum_absolute_bearing, unlock_zoom: limit.unlock_zoom }),
                globe_upright_pull: camera.globe_upright_pull.map(|pull| GlobeUprightPullSettings { zoom_range: (pull.zoom_range.lower_bound, pull.zoom_range.upper_bound), half_life: pull.half_life }),
                zoom_anchor_factor: camera.zoom_anchor_factor,
                pitch_follow: camera.pitch_follow_enabled.then_some(camera.pitch_follow_half_life),
                bearing_follow: camera.bearing_follow_enabled.then_some(camera.bearing_follow_half_life),
                animated_zoom_half_life: camera.animated_zoom_half_life,
            },
            presentation: PresentationSettings {
                automatic_transition_start_zoom: presentation.automatic_transition_start_zoom,
                automatic_transition_span: presentation.automatic_transition_span,
                globe_radius_scale: presentation.globe_radius_scale,
                is_globe_enabled: presentation.is_globe_enabled,
                air_handover_start: presentation.air_handover_start,
                air_handover_end: presentation.air_handover_end,
            },
            labels: LabelSettings {
                is_enabled: labels.is_enabled,
                is_prepared: labels.is_prepared,
                language: LabelLanguage::new(labels.language.as_ref().map_or(system_language, |language| &language.code)),
                fallback_policy: labels.fallback_policy,
            },
            label_base: LabelBaseSettings {
                grid_cell_size_points: labels.base.grid_cell_size_points,
                fade_in_seconds: labels.base.fade_in_seconds,
                fade_out_seconds: labels.base.fade_out_seconds,
                collision_spacing_points: labels.base.collision_spacing_points,
                perspective_minimum_scale: labels.base.perspective_minimum_scale,
                local_detail_maximum_distance_meters: labels.base.local_detail_maximum_distance_meters,
                max_glyph_turn_radians: labels.road.max_glyph_turn_radians,
                road_names: true,
                road_names_hide_behind_buildings_from_zoom: labels.road.hides_behind_buildings_from_zoom,
            },
            label_glyphs: labels.glyphs,
            tile_source,
            maximum_zoom_level: repr.tiles.coverage.maximum_zoom_level.unwrap_or(i32::from(network.tile_url_maximum_zoom)),
            overview: OverviewSettings {
                source: match repr.tiles.overview.source {
                    OverviewSourceRepr::BuiltIn => OverviewSource::BuiltIn,
                    OverviewSourceRepr::Url { url } => OverviewSource::Url(url),
                    OverviewSourceRepr::Asset { name } => {
                        let asset = file.assets.iter().find(|asset| asset.name == name).ok_or_else(|| SettingsError::Value(format!("tiles.overview.source: the file carries no {name}")))?;
                        OverviewSource::Asset { name, bytes: asset.data.as_slice().into() }
                    }
                },
                is_enabled: repr.tiles.overview.is_enabled,
                credit_maximum_zoom: repr.tiles.overview.credit_maximum_zoom,
            },
            ground_flattening: {
                let flattening = repr.tiles.ground_flattening;
                GroundFlatteningSettings {
                    is_enabled: flattening.is_enabled,
                    from_tile_zoom: flattening.from_tile_zoom,
                    grid: flattening.grid,
                    // The schema keeps the keys to zooms.
                    grid_by_tile_zoom: flattening.grid_by_tile_zoom.iter().filter_map(|(zoom, &grid)| Some((zoom.parse().ok()?, grid))).collect(),
                }
            },
            multisample_count: repr.post_processing.multisample_count,
            fxaa_enabled: repr.post_processing.fxaa_enabled,
            raster_band_margin_share: repr.tiles.coverage.raster_band_margin_share,
            rasterization: repr.tiles.rasterization,
            tile_loading: TileLoadingSettings {
                request_headers: network.tile_request_headers.into_iter().collect(),
                maximum_concurrent_loads: repr.tiles.parsing.maximum_concurrent_parses,
                keeps_on_disk: repr.tiles.cache.prepared_tile_cache_enabled,
                clears_disk_on_launch: repr.tiles.cache.clear_disk_caches_on_launch,
                disk_time_to_live: repr.tiles.cache.prepared_disk_time_to_live,
                disk_bytes: repr.tiles.cache.prepared_disk_cache_size_in_bytes,
            },
            pins: repr.pins,
            tile_grid: repr.tile_grid.into(),
            model_archive: repr.model_archive.into(),
            building_tiles: repr.building_tiles.into(),
        })
    }

    /// The day the engines ship (`map_style_file::presets::DAY_FILE`), the
    /// names in `system_language`.
    pub fn day(system_language: &str) -> MapSettings {
        MapSettings::from_style_file(map_style_file::presets::DAY_FILE, system_language).expect("the day is a style file the renderer takes")
    }

    /// The night the engines ship (`map_style_file::presets::NIGHT_FILE`),
    /// the names in `system_language`.
    pub fn night(system_language: &str) -> MapSettings {
        MapSettings::from_style_file(map_style_file::presets::NIGHT_FILE, system_language).expect("the night is a style file the renderer takes")
    }
}

/// The day's settings, which the crate's tests draw by.
/// The style file `bytes` with `changes` made to its settings, each the
/// path of a setting in the engine's shape (`camera.maximumZoom`) and its
/// new value as JSON. This is how an app's code sets a value over a file:
/// the file stays the one source of how the map is drawn, and what it may
/// not hold is refused here as in any file.
pub fn style_file_with(bytes: &[u8], changes: &[(String, String)]) -> Result<Vec<u8>, SettingsError> {
    let mut file = map_style_file::read(bytes).map_err(SettingsError::File)?;
    let mut settings = map_style_file::to_engine_json(&file.settings);
    'changes: for (path, value) in changes {
        let value: serde_json::Value = serde_json::from_str(value).map_err(|why| SettingsError::Value(format!("{path}: {why}")))?;
        let (parents, name) = path.rsplit_once('.').map_or(("", path.as_str()), |(parents, name)| (parents, name));
        let mut at = &mut settings;
        for parent in parents.split('.').filter(|parent| !parent.is_empty()) {
            // A group the file may leave null is named with a question mark: a setting of it changes nothing where it is.
            let (parent, may_be_null) = parent.strip_suffix('?').map_or((parent, false), |parent| (parent, true));
            if may_be_null && at.get(parent).is_some_and(serde_json::Value::is_null) {
                continue 'changes;
            }
            at = at.get_mut(parent).filter(|group| group.is_object()).ok_or_else(|| SettingsError::Value(format!("{path}: the file has no {parent}")))?;
        }
        // A name the file does not have is no setting: the schema would say so less plainly.
        match at.get_mut(name) {
            Some(setting) => *setting = fitted_color(value, setting),
            None => return Err(SettingsError::Value(format!("{path}: the file has no such setting"))),
        }
    }
    file.settings = map_style_file::from_engine_json(&settings).map_err(|problem| SettingsError::Value(problem.to_string()))?;
    match map_style_file::check(&file).as_slice() {
        [] => Ok(map_style_file::write(&file)),
        problems => Err(SettingsError::Value(problems.iter().map(|problem| problem.to_string()).collect::<Vec<_>>().join("; "))),
    }
}

/// A colour given as `{"$color": [red, green, blue, alpha]}` in the shape
/// the setting it replaces has: some of the file's colours have an
/// opacity and some have none, and the code that names a colour need not
/// know which. A colour that ran by the zoom becomes the one colour at
/// every zoom. Any other value is itself.
fn fitted_color(value: serde_json::Value, replaced: &serde_json::Value) -> serde_json::Value {
    let Some(color) = value.as_object().filter(|object| object.len() == 1).and_then(|object| object.get("$color")).and_then(serde_json::Value::as_array) else {
        return value;
    };
    let channels = |value: &serde_json::Value| value.as_array().map(Vec::len);
    // A curve's stops are colours of one shape.
    let count = channels(replaced).or_else(|| replaced.as_object().and_then(|stops| stops.values().find_map(channels))).unwrap_or(color.len());
    serde_json::Value::Array(color.iter().take(count.clamp(3, 4)).cloned().collect())
}

#[cfg(test)]
pub(crate) fn day() -> MapSettings {
    MapSettings::day("en")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn change(path: &str, value: &str) -> (String, String) {
        (path.to_owned(), value.to_owned())
    }

    /// What an app's code sets over a file is in the file the map is drawn
    /// by, with every other setting as it was.
    #[test]
    fn a_change_is_a_setting_of_the_new_file() {
        let day = map_style_file::presets::DAY_FILE;
        let changes = [
            change("postProcessing.multisampleCount", "4"),
            change("camera.maximumZoom", "17.5"),
            change("labels.glyphs", "\"baked\""),
            change("tiles.network.tileArchiveURL", "\"https://example.com/planet.pmtiles\""),
            change("scene.trees.isEnabled", "false"),
            change("labels.language", r#"{"code":"ru"}"#),
            change("labels.fallbackPolicy", "\"localFirst\""),
            change("tiles.coverage.maximumZoomLevel", "12"),
            change("camera.bounds", r#"{"southWest":{"latitude":55.5,"longitude":37.3},"northEast":{"latitude":55.9,"longitude":37.9},"pullZoomRange":{"lowerBound":1,"upperBound":2},"pullCurve":{"x1":0.42,"y1":0,"x2":0.58,"y2":1},"edgeBehavior":{"kind":"hard"}}"#),
        ];
        let settings = MapSettings::from_style_file(&style_file_with(day, &changes).unwrap(), "en").unwrap();
        assert!(settings.smooths_edges());
        assert_eq!(settings.camera.maximum_zoom, 17.5);
        assert_eq!(settings.label_glyphs, LabelGlyphs::Baked);
        assert_eq!(settings.tile_source, TileArchiveLocation::Url("https://example.com/planet.pmtiles".to_owned()));
        assert!(!settings.scene.trees.is_enabled);
        assert_eq!(settings.labels.language, LabelLanguage::new("ru"));
        assert_eq!(settings.maximum_zoom_level, 12);
        assert_eq!(settings.camera.bounds.unwrap().south_west, [55.5, 37.3]);
        assert_eq!(settings.camera.minimum_zoom, MapSettings::day("en").camera.minimum_zoom);
        // No change leaves the file's settings as they were.
        assert!(!MapSettings::from_style_file(&style_file_with(day, &[]).unwrap(), "en").unwrap().smooths_edges());
    }

    /// A file URL or a path reads the map's archive from disk, and an
    /// address on a host over the network.
    #[test]
    fn a_file_archive_is_read_from_disk() {
        let day = map_style_file::presets::DAY_FILE;
        let source = |url: &str| MapSettings::from_style_file(&style_file_with(day, &[change("tiles.network.tileArchiveURL", &serde_json::to_string(url).unwrap())]).unwrap(), "en").unwrap().tile_source;
        let file = |path: &str, part| TileArchiveLocation::File(ArchiveFile { path: path.into(), part });
        assert_eq!(source("file:///data/user/0/app/files/city.pmtiles"), file("/data/user/0/app/files/city.pmtiles", None));
        assert_eq!(source("/data/user/0/app/files/city.pmtiles"), file("/data/user/0/app/files/city.pmtiles", None));
        assert_eq!(source("file:///data/app/base.apk#offset=4096&length=7000"), file("/data/app/base.apk", Some((4096, 7000))));
        assert_eq!(source("https://example.com/planet.pmtiles"), TileArchiveLocation::Url("https://example.com/planet.pmtiles".to_owned()));
    }

    /// A setting the file does not have and a value it may not hold are refused.
    /// A curve is written as the settings write it: its values by their zooms.
    #[test]
    fn a_curve_is_a_setting_of_the_new_file() {
        let changes = [
            change("scene.shadows.strength", r#"{"0.0":0.3}"#),
            change("scene.shadows.nearCoverageMeters", r#"{"14.0":4000.0,"18.0":300.0,"interpolation":"geometric"}"#),
            change("scene.shadows.tint", r#"{"14.0":[1.0,1.0,1.0],"16.5":[0.5,0.6,0.7]}"#),
            change("scene.shadows.mapResolution", "2048"),
            change("tiles.rasterization.maximumAnisotropy", "4"),
            change("tiles.coverage.rasterBandMarginShare", "0.5"),
        ];
        let file = style_file_with(map_style_file::presets::DAY_FILE, &changes).expect("the day's file with other shadows");
        let settings = MapSettings::from_style_file(&file, "en").expect("the new file");
        let shadows = settings.scene.shadows;
        assert_eq!(shadows.strength.value_f64(9.0) as f32, 0.3);
        assert_eq!(shadows.near_coverage_meters.value_f64(18.0), 300.0);
        assert!((shadows.near_coverage_meters.value_f64(16.0) - (4000.0f64 * 300.0).sqrt()).abs() < 1.0);
        assert_eq!(shadows.tint.value_f64(17.0).map(|value| (value * 10.0).round()), [5.0, 6.0, 7.0]);
        assert_eq!(shadows.map_resolution, 2048.0);
        assert_eq!((settings.rasterization.maximum_anisotropy, settings.raster_band_margin_share), (4.0, 0.5));
    }

    #[test]
    fn the_pins_take_what_a_modifier_sets() {
        let day = map_style_file::presets::DAY_FILE;
        let read = |changes: &[(String, String)]| MapSettings::from_style_file(&style_file_with(day, changes).expect("the day's file with other pins"), "en").expect("read back").pins;
        let pins = read(&[]);
        assert_eq!((pins.size, pins.shape.kind, pins.spreads_apart), (64, PinShapeKind::Bubble, true));

        // A shape of paths, as the Kotlin `pinSettings` writes it, and one of a mask.
        let paths = r#"{"kind":"paths","anchor":{"x":0.5,"y":0.5},"pictureArea":{"x":0,"y":0,"width":1,"height":1},"paths":["M0,0H1V1H0Z"]}"#;
        let pins = read(&[change("pins.shape", paths), change("pins.size", "128"), change("pins.borderColor", "[1,0,0,1]"), change("pins.spreadsApart", "false"), change("pins.groupingThreshold", "3")]);
        assert_eq!((pins.size, pins.shape.kind, pins.spreads_apart, pins.grouping_threshold), (128, PinShapeKind::Paths, false, 3.0));
        assert_eq!(pins.shape.paths, ["M0,0H1V1H0Z"]);
        assert_eq!(pins.border_color, [1.0, 0.0, 0.0, 1.0]);
        let mask = r#"{"kind":"mask","anchor":{"x":0.5,"y":1},"pictureArea":{"x":0,"y":0,"width":1,"height":1},"maskURL":"data:image/png;base64,AAAA"}"#;
        let pins = read(&[change("pins.shape", mask)]);
        assert_eq!((pins.shape.kind, pins.shape.mask_url.as_deref()), (PinShapeKind::Mask, Some("data:image/png;base64,AAAA")));
        let picture = r#"{"kind":"picture","anchor":{"x":0.5,"y":0.5},"pictureArea":{"x":0,"y":0,"width":1,"height":1}}"#;
        assert_eq!(read(&[change("pins.shape", picture)]).shape.kind, PinShapeKind::Picture);
    }

    #[test]
    fn the_tile_grid_takes_what_a_modifier_sets() {
        let day = map_style_file::presets::DAY_FILE;
        let read = |changes: &[(String, String)]| MapSettings::from_style_file(&style_file_with(day, changes).expect("the day's file with another grid"), "en").expect("read back").tile_grid;
        let grid = read(&[]);
        assert_eq!((grid.zoom_range, grid.maximum_drawn_tiles, grid.label_format), ((0, 24), 512, TileGridLabelFormat::Zxy));
        assert_eq!((grid.is_tap_selection_enabled, grid.selection_gesture, grid.selection_mode, grid.selection_limit, grid.selectable_bounds), (true, TileGridSelectionGesture::Tap, TileGridSelectionMode::Multiple, None, None));
        let bounds = r#"{"southWest":{"latitude":55.5,"longitude":37.3},"northEast":{"latitude":55.9,"longitude":37.9}}"#;
        let grid = read(&[
            change("tileGrid.zoomRange", "[14,15]"),
            change("tileGrid.lineColor", "[1,0,0,0.5]"),
            change("tileGrid.labelFormat", r#""xyz""#),
            change("tileGrid.selectionGesture", r#""secondaryTap""#),
            change("tileGrid.selectionMode", r#""single""#),
            change("tileGrid.selectionLimit", "3"),
            change("tileGrid.selectableBounds", bounds),
        ]);
        assert_eq!((grid.zoom_range, grid.line_color, grid.label_format), ((14, 15), [1.0, 0.0, 0.0, 0.5], TileGridLabelFormat::Xyz));
        assert_eq!((grid.selection_gesture, grid.selection_mode, grid.selection_limit), (TileGridSelectionGesture::SecondaryTap, TileGridSelectionMode::Single, Some(3)));
        assert_eq!(grid.selectable_bounds, Some([55.5, 37.3, 55.9, 37.9]));
    }

    /// The settings the Kotlin modifiers write, each with a value of its kind: the file holds every one of them.
    #[test]
    fn the_file_holds_every_setting_a_modifier_writes() {
        let curve = r#"{"3":0.5,"9":1}"#;
        let rgb = r#"{"3":[0.1,0.2,0.3]}"#;
        let rgba = r#"{"3":[0.1,0.2,0.3,1]}"#;
        let paths: &[(&str, &str)] = &[
            ("postProcessing.fxaaEnabled", "true"),
            ("tileGrid.zoomRange", "[3,18]"),
            ("tileGrid.minimumTileScreenPoints", "32"),
            ("tileGrid.labelMinimumTileScreenPoints", "64"),
            ("tileGrid.maximumDrawnTiles", "256"),
            ("tileGrid.lineColor", "[0.1,0.2,0.3,0.5]"),
            ("tileGrid.lineWidthPoints", "2"),
            ("tileGrid.labelColor", "[0.1,0.2,0.3,0.5]"),
            ("tileGrid.labelHaloColor", "[0.1,0.2,0.3,0.5]"),
            ("tileGrid.labelHaloWidthPoints", "2"),
            ("tileGrid.selectedFillColor", "[0.1,0.2,0.3,0.5]"),
            ("tileGrid.labelFormat", r#""hidden""#),
            ("tileGrid.labelMaximumWidthShare", "0.5"),
            ("tileGrid.labelMaximumHeightShare", "0.2"),
            ("tileGrid.isTapSelectionEnabled", "false"),
            ("tileGrid.selectionGesture", r#""doubleTap""#),
            ("tileGrid.selectionMode", r#""single""#),
            ("tileGrid.selectionLimit", "8"),
            ("tileGrid.selectionLimit", "null"),
            ("tileGrid.selectableBounds", r#"{"southWest":{"latitude":55.5,"longitude":37.3},"northEast":{"latitude":55.9,"longitude":37.9}}"#),
            ("tileGrid.selectableBounds", "null"),
            ("controls.isHidden", "true"),
            ("tiles.overview.source", r#"{"kind":"url","url":"https://example.org/overview.pmtiles"}"#),
            ("tiles.groundFlattening.isEnabled", "true"),
            ("tiles.groundFlattening.fromTileZoom", "14"),
            ("tiles.groundFlattening.grid", "32"),
            ("tiles.groundFlattening.gridByTileZoom", r#"{"12":128,"13":64}"#),
            ("attribution.isVisible", "false"),
            ("attribution.size", r#""large""#),
            ("attribution.position", r#""topCenter""#),
            ("attribution.margin", "12"),
            ("attribution.respectsBottomSafeArea", "true"),
            ("attribution.textColor", "[0.1,0.2,0.3,0.5]"),
            ("attribution.emphasizesLeadingCredit", "true"),
            ("attribution.isProvidedExternally", "true"),
            ("attribution.showsEngineCredit", "false"),
            ("attribution.scrollsWhenOverflowing", "false"),
            ("attribution.scrollSpeed", "45"),
            ("attribution.scrollPauseSeconds", "1"),
            ("attribution.attributionOverride", r#"{"credits":[{"text":"© A survey","zoomRange":{"lowerBound":2,"upperBound":9}}],"linkURL":null}"#),
            ("camera.highZoomPitchExtension", "0.2"),
            ("camera.padding", r#"{"top":10,"left":0,"bottom":120,"right":0}"#),
            ("camera.highZoomPitchExtensionStartZoom", "14"),
            ("camera.highZoomPitchExtensionEndZoom", "16"),
            ("camera.extraHighZoomPitchExtension", "0.1"),
            ("camera.extraHighZoomPitchExtensionStartZoom", "17"),
            ("camera.extraHighZoomPitchExtensionEndZoom", "18"),
            ("camera.gesturePanTranslationScale", "1.5"),
            ("camera.worldPanSensitivity", "1.5"),
            ("camera.worldPanSpeed", "1.5"),
            ("camera.pinchZoomFactor", "1.5"),
            ("camera.pinchZoomVelocityFactor", "0.5"),
            ("camera.pinchZoomVelocityLimit", "3"),
            ("camera.globePanInertiaEnabled", "false"),
            ("camera.globePanInertiaHalfLife", "0.4"),
            ("camera.globePanInertiaActivationVelocity", "90"),
            ("camera.globePanInertiaStopVelocity", "9"),
            ("camera.globePanInertiaMaxInitialVelocity", "900"),
            ("camera.animatedZoomHalfLife", "0.3"),
            ("camera.maximumAbsoluteBearing", "1.5"),
            ("camera.globeBearingLimit", r#"{"minimumAbsoluteBearing":0.2,"unlockZoom":6}"#),
            ("camera.globeUprightPull", r#"{"zoomRange":{"lowerBound":2,"upperBound":5},"halfLife":0.3}"#),
            ("camera.isDoubleTapZoomEnabled", "false"),
            ("camera.zoomAnchorFactor", "0.5"),
            ("camera.dragZoomFactor", "3"),
            ("camera.dragZoomVelocityFactor", "0.5"),
            ("camera.dragZoomVelocityLimit", "4"),
            ("camera.controlZones.isPitchZoneEnabled", "false"),
            ("camera.controlZones.isZoomZoneEnabled", "false"),
            ("camera.pitchFollowEnabled", "false"),
            ("camera.pitchFollowHalfLife", "0.1"),
            ("camera.bearingFollowEnabled", "false"),
            ("camera.bearingFollowHalfLife", "0.1"),
            ("tiles.network.tileRequestHeaders", r#"{"Authorization":"Bearer of-a-test"}"#),
            ("modelArchive.archiveURL", r#""https://example.org/models.pmtiles""#),
            ("modelArchive.archiveURL", "null"),
            ("modelArchive.requestHeaders", r#"{"Authorization":"Bearer of-a-test"}"#),
            ("modelArchive.memoryBudgetInBytes", "1048576"),
            ("modelArchive.diskCacheSizeInBytes", "0"),
            ("modelArchive.depthBias", curve),
            ("modelArchive.minimumZoom", "13"),
            ("modelArchive.mediumDetailZoom", "15.5"),
            ("modelArchive.highDetailZoom", "16.5"),
            ("modelArchive.detailSwitchMargin", "0.2"),
            ("buildingTiles.tileURLTemplate", r#""https://example.org/buildings/{z}/{x}/{y}.mvt""#),
            ("buildingTiles.tileURLTemplate", "null"),
            ("buildingTiles.archiveURL", r#""https://example.org/buildings.pmtiles""#),
            ("buildingTiles.archiveURL", "null"),
            ("buildingTiles.requestHeaders", r#"{"Authorization":"Bearer of-a-test"}"#),
            ("buildingTiles.memoryBudgetInBytes", "1048576"),
            ("buildingTiles.diskCacheSizeInBytes", "0"),
            ("tiles.parsing.maximumConcurrentParses", "2"),
            ("tiles.cache.clearDiskCachesOnLaunch", "true"),
            ("tiles.cache.preparedTileCacheEnabled", "false"),
            ("tiles.cache.preparedDiskTimeToLive", "3600"),
            ("tiles.cache.preparedDiskCacheSizeInBytes", "1048576"),
            ("renderLoop.forceContinuousRendering", "true"),
            ("viewReuse.isEnabled", "false"),
            ("debug.enableDebugPanel", "true"),
            ("debug.showsZoomBadge", "false"),
            ("debug.coordinateScale", "70"),
            ("debug.diagnosticsScale", "50"),
            ("debug.leftPadding", "40"),
            ("debug.topPadding", "120"),
            ("debug.sectionSpacing", "20"),
            ("debug.textColor", "[1,1,1]"),
            ("viewReuse.parkedTimeToLive", "12.5"),
            ("renderLoop.interactionFramesPerSecond", "90"),
            ("renderLoop.labelFadeFramesPerSecond", "20"),
            ("labels.isPrepared", "false"),
            ("presentation.automaticTransitionStartZoom", "5"),
            ("presentation.automaticTransitionSpan", "1.5"),
            ("presentation.globeRadiusScale", "1.2"),
            ("labels.base.gridCellSizePoints", "48"),
            ("labels.base.fadeInSeconds", "0.3"),
            ("labels.base.fadeOutSeconds", "0.2"),
            ("labels.base.collisionSpacingPoints", "3"),
            ("labels.base.perspectiveMinimumScale", "0.6"),
            ("labels.base.localDetailMaximumDistanceMeters", "900"),
            ("labels.road.maxGlyphTurnRadians", "0.5"),
            ("labels.road.hidesBehindBuildingsFromZoom", "16"),
            ("scene.space.clearColor", rgba),
            ("scene.starfield.starCount", "500"),
            ("scene.starfield.sizeMin", "1"),
            ("scene.starfield.sizeMax", "3"),
            ("scene.starfield.brightnessMin", "0.2"),
            ("scene.starfield.brightnessMax", "0.9"),
            ("scene.starfield.near", "2"),
            ("scene.starfield.far", "9"),
            ("scene.starfield.radiusScale", "3"),
            ("scene.light.direction", "[0.3,0.4,0.8]"),
            ("scene.atmosphere.color", rgb),
            ("scene.atmosphere.intensity", curve),
            ("scene.atmosphere.thickness", curve),
            ("scene.atmosphere.sunInfluence", curve),
            ("scene.fog.skyColor", rgb),
            ("scene.fog.horizonColor", rgb),
            ("scene.groundFog.densityPerKilometer", curve),
            ("scene.groundFog.heightMeters", curve),
            ("scene.groundFog.startDistanceMeters", curve),
            ("scene.groundFog.startSoftnessMeters", curve),
            ("scene.groundFog.color", rgb),
            ("scene.groundFog.maximumOpacity", curve),
            ("scene.groundFog.heightsFromSeaLevel", "true"),
            ("scene.groundFog.baseAltitudeMeters", "120"),
            ("scene.globeLight.strength", curve),
            ("scene.globeLight.terminatorSoftness", curve),
            ("scene.globeLight.nightColor", rgb),
            ("tiles.groundRelief.isEnabled", "true"),
            ("tiles.groundRelief.exaggeration", "1.5"),
            ("tiles.groundRelief.appearZoom", "11"),
            ("tiles.groundRelief.collapseZoom", "14.5"),
            ("tiles.groundRelief.collapsesWhereTerrainIsMissing", "false"),
            ("tiles.groundRelief.transitionSeconds", "0.5"),
            ("tiles.groundRelief.cameraTerrainZoom", "11"),
            ("tiles.groundRelief.displacementMaximumZoom", "12"),
            ("tiles.groundRelief.maximumConcurrentLoads", "6"),
            ("tiles.groundRelief.releasedCacheBytes", "1048576"),
            ("tiles.groundRelief.cameraClearanceMetres", "30"),
            ("tiles.groundRelief.castsShadows", "false"),
            ("tiles.groundRelief.source", r#"{"tileURLTemplate":"https://terrain.example.com/{z}/{x}/{y}.png","encoding":"mapbox","credit":"© Example Terrain"}"#),
            ("tiles.groundRelief.source", r#"{"tileURLTemplate":"https://terrain.example.com/{z}/{x}/{y}.png","encoding":"mapbox","credit":null}"#),
            ("tiles.groundRelief.surroundings.sampleRadiusMetres", "6000"),
            ("tiles.groundRelief.surroundings.plainBelowMetres", "100"),
            ("tiles.groundRelief.surroundings.mountainsAboveMetres", "800"),
            ("tiles.groundRelief.surroundings.smoothingHalfLife", "0.25"),
            ("scene.mountainGroundFog", "null"),
            ("scene.mountainGroundFog", r#"{"isEnabled":true,"densityPerKilometer":{"3":0.5},"heightMeters":{"3":0.5},"startDistanceMeters":{"3":0.5},"startSoftnessMeters":{"3":0.5},"color":null,"maximumOpacity":{"3":0.5},"veilsBuildings":true,"takesSkyColor":false,"heightsFromSeaLevel":true,"baseAltitudeMeters":1200}"#),
            ("scene.mountainGroundFog?.isEnabled", "false"),
            ("scene.mountainGroundFog?.densityPerKilometer", curve),
            ("scene.mountainGroundFog?.heightMeters", curve),
            ("scene.mountainGroundFog?.startDistanceMeters", curve),
            ("scene.mountainGroundFog?.startSoftnessMeters", curve),
            ("scene.mountainGroundFog?.color", rgb),
            ("scene.mountainGroundFog?.maximumOpacity", curve),
            ("scene.mountainGroundFog?.veilsBuildings", "false"),
            ("scene.mountainGroundFog?.takesSkyColor", "true"),
            ("scene.mountainGroundFog?.heightsFromSeaLevel", "false"),
            ("scene.mountainGroundFog?.baseAltitudeMeters", "900"),
        ];
        let day = map_style_file::presets::DAY_FILE;
        for (path, value) in paths {
            let file = style_file_with(day, &[change(path, value)]).unwrap_or_else(|error| panic!("{path}: {error}"));
            MapSettings::from_style_file(&file, "en").unwrap_or_else(|error| panic!("{path} read back: {error}"));
        }
        let all: Vec<_> = paths.iter().map(|(path, value)| change(path, value)).collect();
        let settings = MapSettings::from_style_file(&style_file_with(day, &all).expect("all at once"), "en").expect("read back");
        assert_eq!(settings.scene.starfield.star_count, 500);
        assert_eq!(settings.scene.light.direction, [0.3, 0.4, 0.8]);
        assert_eq!(settings.label_base.fade_in_seconds, 0.3);
        assert!(settings.scene.ground_fog.heights_from_sea_level);
        assert_eq!(settings.camera_motion.globe_upright_pull, Some(GlobeUprightPullSettings { zoom_range: (2.0, 5.0), half_life: 0.3 }));
        assert_eq!((settings.camera_motion.pitch_follow, settings.camera_motion.maximum_absolute_bearing), (None, Some(1.5)));
        assert_eq!(settings.render_loop, RenderLoopSettings { force_continuous_rendering: true, interaction_frames_per_second: 90, label_fade_frames_per_second: 20 });
        assert!(!settings.labels.is_prepared);
        assert!(settings.fxaa_enabled);
        assert_eq!(settings.overview.source, OverviewSource::Url("https://example.org/overview.pmtiles".to_owned()));
        assert_eq!(settings.ground_flattening, GroundFlatteningSettings { is_enabled: true, from_tile_zoom: Some(14), grid: 32, grid_by_tile_zoom: [(12, 128), (13, 64)].into() });
        let badge = &settings.attribution;
        assert_eq!((badge.is_visible, badge.size, badge.position, badge.margin), (false, AttributionSize::Large, AttributionPosition::TopCenter, 12.0));
        assert_eq!((badge.text_color, badge.shows_engine_credit, badge.scroll_speed), (Some([0.1, 0.2, 0.3, 0.5]), false, 45.0));
        assert_eq!(badge.attribution_override, Some(Attribution::new(vec![AttributionCredit::in_zooms("© A survey", 2.0..9.0)], None)));
        let models = &settings.model_archive;
        assert_eq!((models.archive_url.as_deref(), models.memory_budget_in_bytes, models.disk_cache_size_in_bytes), (None, 1_048_576, 0));
        assert_eq!(models.request_headers, [("Authorization".to_owned(), "Bearer of-a-test".to_owned())]);
        assert_eq!((models.minimum_zoom, models.medium_detail_zoom, models.high_detail_zoom, models.detail_switch_margin), (13.0, 15.5, 16.5, 0.2));
        // The curve of the test runs to one, and a model is drawn nearer by a quarter of its distance at most.
        assert_eq!((models.depth_bias_at(3.0), models.depth_bias_at(9.0)), (0.25, 0.25));
        let buildings = &settings.building_tiles;
        assert_eq!((&buildings.source, buildings.memory_budget_in_bytes, buildings.disk_cache_size_in_bytes), (&None, 1_048_576, 0));
        assert_eq!(buildings.request_headers, [("Authorization".to_owned(), "Bearer of-a-test".to_owned())]);
        let relief = &settings.ground_relief;
        assert_eq!((relief.is_enabled, relief.exaggeration, relief.appear_zoom, relief.collapse_zoom, relief.collapses_where_terrain_is_missing, relief.transition_seconds), (true, 1.5, 11.0, 14.5, false, 0.5));
        assert_eq!((relief.camera_terrain_zoom, relief.displacement_maximum_zoom, relief.maximum_concurrent_loads, relief.released_cache_bytes, relief.camera_clearance_metres, relief.casts_shadows), (11, 12, 6, 1_048_576, 30.0, false));
        assert_eq!(relief.source, crate::relief::settings::ImmersiveMapTerrainSource { tile_url_template: "https://terrain.example.com/{z}/{x}/{y}.png".to_owned(), encoding: crate::relief::settings::GroundReliefEncoding::Mapbox, credit: None });
        assert_eq!(relief.surroundings, crate::relief::settings::TerrainSurroundingsSettings { sample_radius_metres: 6000.0, plain_below_metres: 100.0, mountains_above_metres: 800.0, smoothing_half_life: 0.25 });
        let mountains = settings.scene.mountain_ground_fog.as_ref().expect("the mountains' air");
        assert_eq!((mountains.is_enabled, mountains.veils_buildings, mountains.takes_sky_color, mountains.heights_from_sea_level, mountains.base_altitude_meters), (false, false, true, false, 900.0));
        let loading = &settings.tile_loading;
        assert_eq!(loading.request_headers, [("Authorization".to_owned(), "Bearer of-a-test".to_owned())]);
        assert_eq!((loading.maximum_concurrent_loads, loading.keeps_on_disk, loading.clears_disk_on_launch, loading.disk_time_to_live, loading.disk_bytes), (2, false, true, 3600.0, 1_048_576));
        // A colour takes the shape of the one it replaces: with an opacity, without one, or in place of a curve.
        let color = r#"{"$color":[0.25,0.5,0.75,0.5]}"#;
        let themed = style_file_with(day, &[change("mapStyle.theme.layers.water", color), change("mapStyle.theme.labels.city.fillColor", color), change("mapStyle.theme.layers.roads.motorway", color)]).expect("a theme's colours");
        let theme = map_style_file::to_engine_json(&map_style_file::read(&themed).expect("the file").settings)["mapStyle"]["theme"].clone();
        assert_eq!(theme["layers"]["water"], serde_json::json!([0.25, 0.5, 0.75, 0.5]));
        assert_eq!(theme["labels"]["city"]["fillColor"], serde_json::json!([0.25, 0.5, 0.75]));
        assert_eq!(theme["layers"]["roads"]["motorway"], serde_json::json!([0.25, 0.5, 0.75, 0.5]));
        // A setting of a group the file leaves null changes nothing.
        let none = style_file_with(day, &[change("camera.globeUprightPull", "null"), change("camera.globeUprightPull?.halfLife", "0.3")]).expect("no pull");
        assert_eq!(MapSettings::from_style_file(&none, "en").expect("read back").camera_motion.globe_upright_pull, None);
        let one_air = style_file_with(day, &[change("scene.mountainGroundFog", "null"), change("scene.mountainGroundFog?.isEnabled", "true")]).expect("one air");
        assert_eq!(MapSettings::from_style_file(&one_air, "en").expect("read back").scene.mountain_ground_fog, None);
    }

    #[test]
    fn a_change_the_file_cannot_hold_is_refused() {
        let day = map_style_file::presets::DAY_FILE;
        assert!(style_file_with(day, &[change("camera.noSuchSetting", "1")]).is_err());
        assert!(style_file_with(day, &[change("noSuchGroup.value", "1")]).is_err());
        assert!(style_file_with(day, &[change("camera.maximumZoom", "\"deep\"")]).is_err());
        assert!(style_file_with(day, &[change("camera.maximumZoom", "not json")]).is_err());
        assert!(style_file_with(day, &[change("labels.glyphs", "\"handwritten\"")]).is_err());
    }

    /// The two files the engines ship are files the renderer takes whole,
    /// and the names are in the system's language where the file names none.
    #[test]
    fn the_shipped_files_are_the_renderers_settings() {
        let day = MapSettings::day("ru-RU");
        assert_eq!(day.labels.language, LabelLanguage::new("ru-RU"));
        assert!(day.camera.bounds.is_none());
        assert_eq!(day.label_glyphs, LabelGlyphs::System);
        assert!(matches!(day.tile_source, TileArchiveLocation::Addresses { .. }));
        let night = MapSettings::night("en");
        assert_ne!(night.style, MapSettings::day("en").style);
        assert_eq!(night.camera, MapSettings::day("en").camera);
    }

    /// The example of the standard holds what the shipped files leave null:
    /// the camera's bounds and an archive in place of tiles by address.
    #[test]
    fn the_example_file_holds_bounds_and_an_archive() {
        let example = MapSettings::from_style_file(map_style_file::example::FILE, "en").expect("the example");
        let bounds = example.camera.bounds.expect("bounds");
        assert_eq!(bounds.south_west, [55.57, 37.36]);
        assert_eq!(bounds.edge_behavior, BoundsEdgeBehavior::Elastic { maximum_stretch: 120.0, pull_half_life: 0.25, pull_progression: 2.0 });
        assert_eq!(example.tile_source, TileArchiveLocation::Url("https://example.com/planet.pmtiles".to_owned()));
    }

    /// The shipped files name the hosted archive of models, drawn from camera zoom 13 in three levels and no nearer than they stand.
    #[test]
    fn the_shipped_files_draw_the_hosted_models() {
        let models = MapSettings::day("en").model_archive;
        assert_eq!(models.archive_url.as_deref(), Some(crate::model_tiles::HOSTED_ARCHIVE_URL));
        assert_eq!((models.memory_budget_in_bytes, models.disk_cache_size_in_bytes), (134_217_728, 536_870_912));
        assert_eq!((models.minimum_zoom, models.medium_detail_zoom, models.high_detail_zoom, models.detail_switch_margin), (13.0, 15.0, 16.0, 0.15));
        assert_eq!([13.0, 14.0, 17.0].map(|zoom| models.depth_bias_at(zoom)), [0.0; 3]);
        assert_eq!(MapSettings::night("en").model_archive, models);
    }

    /// The shipped files stand the hosted buildings from zoom 13 on.
    #[test]
    fn the_shipped_files_draw_the_hosted_buildings() {
        for settings in [MapSettings::day("en"), MapSettings::night("en")] {
            let buildings = settings.building_tiles;
            assert_eq!(buildings.source, Some(Location::Addresses("https://tiles.immersivemap.dev/buildings/1/{z}/{x}/{y}.mvt".to_owned())));
            assert_eq!((buildings.memory_budget_in_bytes, buildings.disk_cache_size_in_bytes), (64 << 20, 128 << 20));
            assert!(buildings.request_headers.is_empty());
            assert_eq!(settings.scene.extrusion.buildings_minimum_zoom, 13.0);
        }
    }

    /// An archive goes before an address, an address is read where no archive is named, and neither is no source.
    #[test]
    fn the_buildings_source_is_an_archive_or_addresses_or_none() {
        let day = map_style_file::presets::DAY_FILE;
        let source = |archive: &str, template: &str| {
            let changes = [change("buildingTiles.archiveURL", archive), change("buildingTiles.tileURLTemplate", template)];
            MapSettings::from_style_file(&style_file_with(day, &changes).unwrap(), "en").unwrap().building_tiles.source
        };
        let (archive, template) = (r#""/data/buildings.pmtiles""#, r#""https://example.org/{z}/{x}/{y}.mvt""#);
        assert_eq!(source(archive, template), Some(Location::Archive("/data/buildings.pmtiles".to_owned())));
        assert_eq!(source("null", template), Some(Location::Addresses("https://example.org/{z}/{x}/{y}.mvt".to_owned())));
        assert_eq!(source("null", "null"), None);
    }

    /// No setting has a default here: a file that leaves the group or a value of it out is refused.
    #[test]
    fn a_file_without_the_building_tiles_is_refused() {
        let file = map_style_file::read(map_style_file::presets::DAY_FILE).expect("the day's file");
        let whole = map_style_file::to_engine_json(&file.settings);
        assert!(serde_json::from_value::<SettingsRepr>(whole.clone()).is_ok());
        let without = |group: &str, name: &str| {
            let mut settings = whole.clone();
            let held = if group.is_empty() { &mut settings } else { &mut settings[group] };
            assert!(held.as_object_mut().expect("a group").remove(name).is_some(), "{group}.{name} is in the file");
            serde_json::from_value::<SettingsRepr>(settings).is_err()
        };
        assert!(without("", "buildingTiles"));
        assert!(["requestHeaders", "memoryBudgetInBytes", "diskCacheSizeInBytes"].iter().all(|name| without("buildingTiles", name)));
    }

    #[test]
    fn what_is_not_a_style_file_is_refused() {
        assert_eq!(MapSettings::from_style_file(b"{}", "en"), Err(SettingsError::File(map_style_file::ReadError::NotAStyleFile)));
    }
}
