// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The engine a host drives: gestures in, frames out. It holds the camera
//! (`map_camera::controller`), resolves each frame's view in one call
//! (`map_frame::view`: presentation, render camera, tile coverage) and draws
//! the tiles the view names.
//!
//! The frame is drawn by `output::Output`, which runs the subsystems'
//! layers in their pass. What it draws so far is the vector tiles on the
//! plane (`tiles`), loaded from a PMTiles archive in the background, and,
//! when asked for, the coverage itself as squares coloured by their zoom
//! (`coverage_grid`). The map is the plane at every zoom until the globe's draw
//! is ported.
//!
//! The map is drawn in the built-in style, with a theme of its own when the
//! host sets one (`set_map_style`), a look of a style file such as the
//! night. A change keeps the map on screen while its tiles are parsed again
//! in the new style (`FlatTilesSubsystem::set_style`).
//!
//! Around the globe is space, with its stars (`starfield`); the frame's
//! clear colour turns from space into the map's colour as the globe
//! unrolls (`scene::frame_clear_color`). The air is drawn round the
//! surface's edge (`horizon`): the globe's atmosphere, handing over to the
//! flat map's sky as it unrolls, and the plane's far ground fades into it
//! under the ground fog (`ground_fog`). Their settings are the scene's
//! (`set_scene_settings`).
//!
//! The overview of the globe, when the host hands it over
//! (`TileSettings::with_overview`), is laid into the tiles of zooms 0 to 7,
//! and its credit joins the tile source's (`visible_credits`).
//!
//! On the plane, from zoom 13 on, the buildings come in tiles of their own
//! (`tiles::building_tiles`), from the source the style file names. From
//! the zoom it names they stand out of the ground, rising when they first
//! show. Their zoom and their rise are the scene's (`SceneSettings::extrusion`), and the host
//! keeps drawing while they rise (`is_fading`).

use std::sync::Arc;

use map_camera::controller::{CameraPositionError, CameraStateController};
use map_camera::flight::{CameraFlightAnimator, FlightAltitude, FlightRoute};
use map_camera::follow::{ZoomAnchorInput, zoom_anchor_center};
use map_camera::pan_inertia::{PanInertia, PanInertiaConfiguration};

use crate::camera_follow::{FollowOptions, PathCurve, PathFollow, PathMetrics};
use crate::camera_motion::{Angle, AngleFollow, AnimatedZoom, CameraMotionSettings};
use map_camera::{CameraSettings, CameraState, RenderCamera};
use map_frame::view::{FrameView, ViewInput, ViewSettings};
use map_geo::matrix;
use map_visibility::rule_sets::RingRuleSets;

use crate::frame::{FrameBaseColors, FrameContext, RenderSubsystem};
use crate::output::Output;
use crate::vulkan::{Device, Turn, VulkanError};
use crate::render_layer::{RenderPassAvailability, RenderSurfaceMode};
use crate::ground_fog::{self, GroundFogInput};
use crate::relief::lifts::TerrainSurroundings;
use crate::horizon::HorizonSubsystem;
use crate::labels::atlases::{LabelAtlases, LabelImages};
use crate::labels::system_glyphs::{GlyphChoice, SystemFonts, SystemGlyphAtlas};
use crate::labels::screen::{ScreenLabelSubsystem, SharedLabelSources};
use crate::labels::surface::SurfaceLabelSubsystem;
use crate::scene::{SceneSettings, frame_clear_color};
use crate::shadow_pass::{GroundShadowMaskSubsystem, ShadowTargets};
use crate::shadows::{ShadowInput, ShadowWindows};
use crate::settings::{CameraPadding, AttributionSettings, GestureSettings, LabelGlyphs, MapSettings, RenderLoopSettings};
use crate::starfield::StarfieldSubsystem;
use crate::pins::{Pin, PinImages, PinsSubsystem};
use crate::endure::{
    EndureBuildingStats, EndureCircle2D, EndureDrapedRoute, EndureEnvironmentConfig, EndureGpuStats,
    EndureInstanceInput, EndureKitBuildingPickSpan, EndureMvtRouteHit, EndureOverlayVolume,
    EndurePickResult, EndurePin2D, EndurePolygon2D, EndurePolyline2D, EndureReliefFrame,
    EndureVector2DHit, EndureWeatherConfig, EndureWorldSubsystem, KitTileRange, SurfaceProjection,
};
use crate::model_tiles::{LANDMARK_MINIMUM_ZOOM, ModelTileStats, ModelTilesSubsystem, SharedModelTileReflection};
use crate::scene_models::{
    DiskFiles, ModelFiles, PathAnimation, PathResult, SceneModel, SceneModelHit,
    SceneModelLocalBounds, SceneModelsSubsystem, SkinnedSceneModelsSubsystem,
};
use map_frame::cluster::{ClusterInputPoint, ClusterOutput};
use map_style_file::{EndureStylePreset, endure_style_bytes};
use crate::screen::{ProjectionBasis, ScreenProjection};
use crate::coverage_grid::CoverageGridSubsystem;
use crate::layers::{Layer, LayerHit, LayersSubsystem};
use crate::layers::source::{LayerSourceData, LayerSourceError};
use crate::tile_grid::TileGridSubsystem;
use map_style::style::{Attribution, AttributionCredit, BaseColors};

use crate::tiles::archive::{Archive, ArchiveFile, FileRanges, HttpRanges, MemoryRanges};
use crate::tiles::cache::DiskCache;
use crate::tiles::loader::{LabelSettings, ParseSettings, TileLoader};
use map_style::style::default::ProtomapsBasemapMapStyle;
use crate::tiles::source::{TileAddresses, TileSource};
use crate::tiles::gpu::TileMaker;
use crate::tiles::trees::TreeAssets;
use crate::tiles::subsystem::{FlatTilesLayouts, FlatTilesSubsystem, TileStats};

/// The credit the hosted archive's tiles require: OpenStreetMap data, under
/// the ODbL (`ImmersiveMapTilesService.attribution`).
pub fn hosted_attribution() -> Attribution {
    Attribution::single("© OpenStreetMap", Some("https://www.openstreetmap.org/copyright".to_owned()))
}

/// The words of the overview's credit (`map_assets::OVERVIEW_CREDIT`),
/// here so the renderer need not depend on the assets it is handed.
pub const OVERVIEW_CREDIT: &str = "Biomes © RESOLVE, CC BY 4.0";

/// Where the vector tiles come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileArchiveLocation {
    /// Tiles by address over HTTP: a URL with `{z}`, `{x}` and `{y}` in it,
    /// and the deepest zoom there are tiles at.
    Addresses { template: String, max_zoom: u8 },
    /// A PMTiles archive over HTTP range requests.
    Url(String),
    /// A PMTiles archive on disk, which is how an app ships a map and
    /// renders it with no network at all: a file, or an asset of its package.
    File(ArchiveFile),
}

/// Where the overview's tiles come from (the Swift
/// `ImmersiveMapOverviewSource`, the style file's `tiles.overview.source`).
#[derive(Clone, PartialEq)]
pub enum OverviewSource {
    /// The engine's own archive, which the host ships (`TileSettings::with_overview`).
    BuiltIn,
    /// An archive the style file carries, by its name there.
    Asset { name: String, bytes: Arc<[u8]> },
    /// A PMTiles archive of the app's: a file by its path or a `file:` URL, or one fetched by ranges.
    Url(String),
}

impl std::fmt::Debug for OverviewSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OverviewSource::BuiltIn => f.write_str("BuiltIn"),
            OverviewSource::Asset { name, bytes } => write!(f, "Asset({name}, {} bytes)", bytes.len()),
            OverviewSource::Url(url) => write!(f, "Url({url})"),
        }
    }
}

/// The overview of the globe the host ships (`map_assets::OVERVIEW`): the
/// biomes, lakes and roads laid into the tiles of zooms 0 to 7. The web's
/// and iOS's `TileSettings.OverviewSettings`, the style file's
/// `tiles.overview`.
#[derive(Debug, Clone, PartialEq)]
pub struct OverviewSettings {
    /// Where the overview's tiles come from.
    pub source: OverviewSource,
    /// Whether the overview's layers are laid into the tiles. Off, the
    /// overview zooms draw the tile source's own land cover alone.
    pub is_enabled: bool,
    /// The camera zoom the overview's credit (the biomes' licence asks for
    /// one) is shown up to, not including: about where the overview's
    /// biomes give way to the tiles' own land cover.
    pub credit_maximum_zoom: f64,
}

/// What the host brings to the map's tiles, beside the settings of the
/// style file (`MapSettings`): a folder for the cache of fetched tiles and
/// the assets it ships. Where the tiles come from is the file's.
#[derive(Clone)]
pub struct TileSettings {
    pub cache_dir: Option<std::path::PathBuf>,
    /// The loader's threads, `None` for the device's default.
    pub loader_threads: Option<usize>,
    /// The overview archive's bytes, `map_assets::OVERVIEW` as the host
    /// ships it, or `None` for a host that ships none: the overview zooms
    /// then draw the tiles' own land cover, with no credit for it.
    pub overview_archive: Option<Arc<[u8]>>,
    /// The tree models the host ships and the table of where each grows,
    /// none for a map without trees.
    pub trees: TreeAssets,
    /// The label images the host ships (`map_assets::TEXT_ATLAS`,
    /// `THIN_TEXT_ATLAS`, `POI_SPRITES`), or `None` for a map without
    /// labels: with them the tiles lay their labels out and the map draws
    /// the names and the POIs over itself.
    pub label_images: Option<LabelImages>,
    /// The host's fonts, which draw the labels' text in every script the
    /// system has a font for when the style file asks for the system's
    /// glyphs (`MapSettings::label_glyphs`). `None` for a host with none:
    /// the text is then drawn from the baked atlases of `label_images`.
    pub system_fonts: Option<Arc<dyn SystemFonts>>,
    /// The tile source's credit, which the badge shows with the overview's
    /// (`MapEngine::attribution`).
    pub attribution: Attribution,
}

/// The overview archive by its size: its bytes are not for a log.
impl std::fmt::Debug for TileSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileSettings")
            .field("cache_dir", &self.cache_dir)
            .field("loader_threads", &self.loader_threads)
            .field("overview_archive", &self.overview_archive.as_ref().map(|bytes| format!("{} bytes", bytes.len())))
            .field("trees", &self.trees)
            .field("label_images", &self.label_images)
            .field("system_fonts", &self.system_fonts.as_ref().map(|fonts| fonts.identity()))
            .field("attribution", &self.attribution)
            .finish()
    }
}

impl TileSettings {
    /// The tiles kept under `cache_dir`, with none of the host's assets
    /// yet: no overview, no trees, no labels. The credit is the hosted
    /// tiles'.
    pub fn new(cache_dir: Option<std::path::PathBuf>) -> TileSettings {
        TileSettings { cache_dir, loader_threads: None, overview_archive: None, trees: TreeAssets::default(), label_images: None, system_fonts: None, attribution: hosted_attribution() }
    }

    /// The same tiles with the overview the host ships laid in.
    pub fn with_overview(mut self, archive: Arc<[u8]>) -> TileSettings {
        self.overview_archive = Some(archive);
        self
    }

    /// The same tiles with the trees of the woods and the parks, drawn with the models the host ships.
    pub fn with_trees(mut self, trees: TreeAssets) -> TileSettings {
        self.trees = trees;
        self
    }

    /// The same tiles with their labels, drawn from the images the host ships.
    pub fn with_labels(mut self, images: LabelImages) -> TileSettings {
        self.label_images = Some(images);
        self
    }

    /// The same tiles with the host's fonts, which set and draw the
    /// labels' text in every script the system has a font for when the
    /// style file asks for the system's glyphs. The labels still need
    /// their images (`with_labels`), for the POI sprites.
    pub fn with_system_fonts(mut self, fonts: Arc<dyn SystemFonts>) -> TileSettings {
        self.system_fonts = Some(fonts);
        self
    }

    /// Where the text's glyphs come from: the system's when the style file
    /// asks for them and the host brings its fonts, else the baked ones.
    pub fn glyph_choice(&self, settings: &MapSettings) -> GlyphChoice {
        match (settings.label_glyphs, &self.system_fonts) {
            (LabelGlyphs::System, Some(fonts)) => GlyphChoice::System(fonts.clone()),
            _ => GlyphChoice::Baked,
        }
    }

    /// Whether the overview is laid into the tiles: enabled, and the engine's own shipped where it is that one.
    pub fn lays_overview(&self, overview: &OverviewSettings) -> bool {
        overview.is_enabled && (overview.source != OverviewSource::BuiltIn || self.overview_archive.is_some())
    }

    /// The overview's archive as the settings name it, none with the overview off or not shipped.
    fn overview(&self, overview: &OverviewSettings) -> Option<Archive> {
        if !overview.is_enabled {
            return None;
        }
        let ranges: Box<dyn crate::tiles::archive::ByteRanges> = match &overview.source {
            OverviewSource::BuiltIn => Box::new(MemoryRanges::new("overview", self.overview_archive.clone()?)),
            OverviewSource::Asset { name, bytes } => Box::new(MemoryRanges::new(name.clone(), bytes.clone())),
            OverviewSource::Url(url) => match ArchiveFile::of_location(url) {
                Some(file) => Box::new(FileRanges::of(file)),
                // The tiles' own headers are their host's, and are not sent to another.
                None => Box::new(HttpRanges::new(url.clone(), Vec::new())),
            },
        };
        Some(Archive::new(ranges))
    }

    /// The credits the badge shows by the settings: the app's own or the
    /// tile source's, the overview's up to its zoom while it is laid in,
    /// the terrain's at the zooms the relief stands at while it is on
    /// (`ground_relief_credit`), and the engine's before them
    /// (`AttributionSettings::resolved`).
    pub fn resolved_attribution(&self, settings: &MapSettings) -> Attribution {
        let overview = &settings.overview;
        // The engine's credit is for the engine's own archive: another one credits itself.
        let credited = self.lays_overview(overview) && overview.source == OverviewSource::BuiltIn;
        let credit = credited.then(|| AttributionCredit::in_zooms(OVERVIEW_CREDIT, 0.0..overview.credit_maximum_zoom));
        settings.attribution.resolved(&self.attribution, credit, crate::relief::settings::ground_relief_credit(&settings.ground_relief))
    }

    /// The tiles' loader, reading and parsing as `settings` say, the labels
    /// set with `labels` when there is a layout, and made for the GPU by `maker`.
    fn loader(&self, settings: &MapSettings, labels: Option<Arc<text_layout::TextLayout>>, maker: TileMaker) -> TileLoader {
        let loading = &settings.tile_loading;
        let source = match &settings.tile_source {
            TileArchiveLocation::Addresses { template, max_zoom } => TileSource::Addresses(TileAddresses::new(template.clone(), *max_zoom, loading.request_headers.clone())),
            TileArchiveLocation::Url(url) => TileSource::Archive(Box::new(Archive::new(Box::new(HttpRanges::new(url.clone(), loading.request_headers.clone()))))),
            TileArchiveLocation::File(file) => TileSource::Archive(Box::new(Archive::new(Box::new(FileRanges::of(file.clone()))))),
        };
        // Named by the source's identity alone: made without the network, read offline.
        let time_to_live = std::time::Duration::try_from_secs_f64(loading.disk_time_to_live).unwrap_or(std::time::Duration::MAX);
        let cache = self.cache_dir.as_ref().filter(|_| loading.keeps_on_disk).and_then(|dir| DiskCache::open(dir, &source.identity(), loading.disk_bytes, time_to_live, loading.clears_disk_on_launch).map_err(|why| log::warn!("no tile cache in {}: {why}", dir.display())).ok());
        let overview = self.overview(&settings.overview);
        TileLoader::new(source, overview, cache, self.loader_threads.unwrap_or_else(|| TileLoader::default_threads(loading.maximum_concurrent_loads)), ParseSettings { style: settings.style.clone(), labels: LabelSettings { is_enabled: true, ..settings.labels.clone() }, trees_maximum_per_tile: 0, ground_flattening: settings.ground_flattening.clone(), ground_relief_tile_zoom: crate::relief::settings::ground_relief_parse_tile_zoom(&settings.ground_relief) }, labels, maker)
    }
}

/// What of the map no tile paints: its `map` shows under a tile not in yet,
/// in sRGB as the target takes it, is what space brightens into as the globe
/// unrolls, and the air's colour with the air off.
fn base_colors(style: &ProtomapsBasemapMapStyle) -> BaseColors {
    use map_style::style::AnyMapStyle;
    AnyMapStyle::new(style).vector_tile_style().base_colors()
}

#[derive(Debug)]
pub enum EngineError {
    /// The device has no Vulkan the map draws with.
    NoDevice(VulkanError),
    /// What the map draws with could not be made, or a frame not drawn.
    Drawing(VulkanError),
    Camera(CameraPositionError),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::NoDevice(why) => write!(f, "no GPU device: {why}"),
            EngineError::Drawing(why) => write!(f, "{why}"),
            EngineError::Camera(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<VulkanError> for EngineError {
    fn from(error: VulkanError) -> EngineError {
        EngineError::Drawing(error)
    }
}

/// What a frame drew.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FrameStats {
    /// The tiles of the frame's coverage, each drawn as one instance.
    pub tiles: usize,
    /// The zoom the coverage targets.
    pub target_zoom: i32,
    /// Moves when the coverage changes.
    pub coverage_version: u32,
    /// The tiles: resident, placed, landed in this frame, and whether more are on their way.
    pub tile_stats: TileStats,
    /// Drawn on the globe, resting or unrolling, rather than the plane.
    pub spherical: bool,
    /// The screen labels the frame shows, at least partly: the base labels and the road names.
    pub labels_shown: usize,
    /// Of `labels_shown`, the road names: one per road and anchor.
    pub road_names_shown: usize,
    /// The names painted on the map, apart from `labels_shown`: one per name and world copy.
    pub surface_names_shown: usize,
    /// Of `labels_shown`, the base labels standing on a roof: lifted by the buildings risen under them.
    pub labels_on_roofs: usize,
    /// The app's pins the frame draws.
    pub pins_shown: usize,
    /// The tiles of the tile grid the frame draws, and the glyphs of their texts.
    pub grid_tiles: usize,
    pub grid_glyphs: usize,
    /// The app's layers the frame draws, their draw calls, and the drawn layers whose mesh is on its way.
    pub layers_drawn: usize,
    pub layer_draws: usize,
    pub layers_pending: usize,
    /// The app's models the frame draws.
    pub scene_models_shown: usize,
    /// The model archive's tiles: wanted, on their way, drawn, and the bytes they hold.
    pub model_tiles: ModelTileStats,
}

pub struct MapEngine {
    device: Arc<Device>,
    /// Goes before the subsystems: it waits for the GPU to be done with theirs.
    output: Output,
    /// The shadows' passes with what they draw into, and the ground's mask among them.
    shadow_targets: ShadowTargets,
    /// The light's windows, kept while the camera stays inside them.
    shadow_windows: ShadowWindows,
    ground_shadow_mask: GroundShadowMaskSubsystem,
    flat_tiles: FlatTilesSubsystem,
    /// The screen labels, when the host shipped their images and they decoded.
    screen_labels: Option<ScreenLabelSubsystem>,
    /// The names painted on the map, beside them.
    surface_labels: Option<SurfaceLabelSubsystem>,
    style: ProtomapsBasemapMapStyle,
    /// The style's palette, resolved for each frame.
    palette: map_style::style::Palette,
    coverage_grid: CoverageGridSubsystem,
    show_coverage_grid: bool,
    /// The grid of tiles the app's user picks on, while the app has one attached, and the settings it is drawn by.
    tile_grid: Option<TileGridSubsystem>,
    tile_grid_settings: crate::settings::TileGridSettings,
    /// The labels' bold atlas, where the map draws its names from the baked atlases: the grid's texts are drawn from it too.
    tile_grid_atlas: Option<crate::vulkan::Image>,
    /// The layers of the app's data, made when the app first registers a source or sets a layer.
    app_layers: Option<LayersSubsystem>,
    /// Where the layers keep their meshes: the host's cache folder.
    layer_cache_dir: Option<std::path::PathBuf>,
    /// The app's pins, made when the map first has one.
    pins: Option<PinsSubsystem>,
    /// What draws the pins' pictures, and the settings they are drawn by:
    /// the file's `pins`, and the labels' fade times, in and out.
    pin_images: Option<Arc<dyn PinImages>>,
    pin_settings: (crate::settings::PinSettings, [f64; 2]),
    /// The app's 3D models, made when the map first has one, and what reads their files.
    scene_models: Option<SceneModelsSubsystem>,
    /// Numeric-ID skinned/rigid GLB scene models (avatars, markers).
    skinned_models: Option<SkinnedSceneModelsSubsystem>,
    model_files: Arc<dyn ModelFiles>,
    /// The model archive's tiles, made by the first frame that draws from
    /// the archive's zoom, the settings they are drawn by, and where they
    /// are kept on disk and whether that is emptied first.
    model_tiles: Option<ModelTilesSubsystem>,
    model_archive: crate::settings::ModelArchiveSettings,
    landmark_archive_url: Option<String>,
    model_cache: (Option<std::path::PathBuf>, bool),
    /// Shared half-res planar water reflection render pass & archive model-tile reflection drawer.
    reflection_pass: crate::vulkan::passes::FramePass,
    shared_model_tile_reflection: SharedModelTileReflection,
    /// Endure world subsystem (procedural buildings, kits, props, water, weather, overlays, picking).
    endure: Option<EndureWorldSubsystem>,
    endure_env: EndureEnvironmentConfig,
    /// Retained tile maker, text layout, host tile settings, and base MapSettings for runtime source switching.
    tile_maker: TileMaker,
    tile_text_layout: Option<Arc<text_layout::TextLayout>>,
    tile_host_settings: TileSettings,
    map_settings: MapSettings,
    /// The debug colour of ground no tile covers, `set_uncovered_color`.
    uncovered_color: Option<[f64; 4]>,
    starfield: StarfieldSubsystem,
    horizon: HorizonSubsystem,
    scene: SceneSettings,
    /// The style's base colours, `base_colors(style)`, read at each frame's zoom.
    base_colors: BaseColors,
    /// The frames' clock: since the engine was made, or the time a host fixed.
    started: std::time::Instant,
    fixed_time: Option<f64>,
    /// The camera was set outright since the last frame: the relief's rise snaps.
    camera_jumped: bool,
    /// The country around the camera the host was last told of, `None`
    /// before it was told anything (`take_terrain_surroundings_change`).
    reported_terrain_surroundings: Option<Option<TerrainSurroundings>>,
    frame_number: u64,
    camera: CameraStateController,
    view: FrameView,
    settings: ViewSettings,
    /// The labels' settings: whether they show is the engine's, the rest is what the tiles are parsed with.
    label_settings: LabelSettings,
    /// The camera's settings, as the style file states them.
    camera_settings: CameraSettings,
    gestures: GestureSettings,
    render_loop: RenderLoopSettings,
    view_reuse: crate::settings::ViewReuseSettings,
    debug: crate::settings::DebugSettings,
    /// Whether the text is drawn with the host's fonts, as the engine was made.
    draws_system_glyphs: bool,
    /// What the engine was made with (`MapSettings::smooths_edges`).
    smooth_edges: bool,
    /// Where the tiles come from and whether the overview is laid into
    /// them, as the loader was made.
    tile_source: (TileArchiveLocation, Option<OverviewSource>),
    /// How the far tiles' pictures are read, which the pipelines were made with.
    rasterization: crate::settings::RasterizationSettings,
    /// How the tiles are fetched and kept, as the loader was made.
    tile_loading: crate::settings::TileLoadingSettings,
    /// The drawable's size in device pixels.
    width: u32,
    height: u32,
    /// Device pixels per point: gestures arrive in points.
    pixels_per_point: f64,
    /// The camera's animation, the double tap's flight.
    flight: CameraFlightAnimator,
    /// The camera's travel along a path the app gave it.
    path_follow: PathFollow,
    /// Where a flight the app asked for lands, to the last bit: the flight's own last step is near it.
    flight_landing: Option<CameraState>,
    /// The camera's padding as the settings last gave it, as the frames
    /// draw it, and its own flight from one to another.
    declared_padding: CameraPadding,
    camera_padding: CameraPadding,
    padding_flight: Option<PaddingFlight>,
    /// How the last frame laid the Earth on the screen: what a tap is answered by.
    projection: Option<ScreenProjection>,
    /// The places the host keeps views of its own over, worked out once for the projection.
    annotations: Vec<ProjectionBasis>,
    /// The globe's turn on after a fling (`end_pan_with_velocity`).
    pan_inertia: PanInertia,
    /// What moves the camera between the gestures, as the style file states it.
    motion: CameraMotionSettings,
    /// The tilt easing to where a drag put it, and the turn to where the app did.
    pitch_follow: AngleFollow,
    bearing_follow: AngleFollow,
    /// When the elastic bounds and the globe's upright pull last moved the camera, while they do.
    bounds_pull_tick: Option<f64>,
    upright_pull_tick: Option<f64>,
    /// The zoom the air is dressed by.
    animated_zoom: AnimatedZoom,
    /// The credits of the map's data (`TileSettings::resolved_attribution`).
    attribution: Attribution,
    /// The badge the host draws them in.
    attribution_settings: AttributionSettings,
    /// What the host gave the engine to resolve the credits with, kept for the settings to come.
    credit_sources: TileSettings,
}

/// The zoom change of a vertical drag in the zoom zone, `translation_y`
/// points at `velocity_y` points a second in a zone `zone_height` points
/// high: up zooms in, the whole height giving `factor` levels, and a fast
/// drag more, by its speed in heights a second up to `velocity_limit`,
/// times `velocity_factor`. A drag that has turned back against its
/// velocity gets no more.
pub fn drag_zoom_delta(translation_y: f64, velocity_y: f64, zone_height: f64, factor: f64, velocity_factor: f64, velocity_limit: f64) -> f64 {
    if zone_height.is_nan() || zone_height <= 0.0 || !factor.is_finite() || !velocity_factor.is_finite() || !velocity_limit.is_finite() {
        return 0.0;
    }
    let base = -translation_y / zone_height * factor;
    if !base.is_finite() || base == 0.0 {
        return 0.0;
    }
    let velocity = -velocity_y / zone_height;
    let aligned = if velocity.is_finite() && base * velocity > 0.0 { velocity.abs().min(velocity_limit.max(0.0)) } else { 0.0 };
    base * (1.0 + aligned * velocity_factor.max(0.0))
}

/// The camera as a frame draws it (`Engine::camera_snapshot`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraSnapshot {
    /// The latitude and longitude the camera looks at, degrees, its zoom, and its bearing and pitch, radians.
    pub position: [f64; 5],
    /// How far from north the camera may turn where it stands, radians: pi when it turns freely.
    pub maximum_absolute_bearing: f64,
    /// The pitches the camera may take at its zoom, radians.
    pub minimum_pitch: f64,
    pub maximum_pitch: f64,
    /// Whether the map under the camera is the globe.
    pub is_spherical: bool,
    /// Metres of ground a point of the view spans at the point the camera looks at. None while the view has no size.
    pub meters_per_point: Option<f64>,
    /// The globe's size on the screen, which the scale of the ground goes by (the style file's `presentation.globeRadiusScale`).
    pub globe_radius_scale: f64,
    /// The camera's padding as the frame draws it: through a flight, the padding of the moment.
    pub padding: CameraPadding,
}

/// The camera's padding on its way from one to another.
#[derive(Debug, Clone, Copy)]
struct PaddingFlight {
    start: CameraPadding,
    target: CameraPadding,
    start_time: f64,
    duration: f64,
}

/// The pitch change of a vertical tilt drag of `translation_y` points in a
/// view `view_height` points high: down tilts further, up levels off.
pub fn tilt_drag_pitch_delta(translation_y: f64, view_height: f64, maximum_pitch: f64, sensitivity: f64) -> f64 {
    if view_height.is_nan() || view_height <= 0.0 {
        return 0.0;
    }
    translation_y / view_height * maximum_pitch.max(0.0) * sensitivity
}

/// The double tap's anchored zoom: one level in, over this many seconds, as on the web.
pub const DOUBLE_TAP_ZOOM_DELTA: f64 = 1.0;
pub const DOUBLE_TAP_FLIGHT_DURATION: f64 = 0.35;

/// The device the map draws with. The pipelines it compiles are kept beside
/// the tiles' cache for the next launch. A debug build draws under the
/// validation layers, where they are installed.
fn open_device(tiles: &TileSettings) -> Result<Arc<Device>, EngineError> {
    let pipelines = tiles.cache_dir.as_ref().map(|dir| dir.join("pipelines.bin"));
    Device::new(cfg!(debug_assertions), pipelines).map_err(EngineError::NoDevice)
}

/// What the pins are drawn by: the file's `pins`, and the labels' fade times, which the pins appear and go by too.
fn pin_settings(settings: &MapSettings) -> (crate::settings::PinSettings, [f64; 2]) {
    (settings.pins.clone(), [settings.label_base.fade_in_seconds, settings.label_base.fade_out_seconds])
}

/// What a thread of its own made, or the panic it made it with.
fn made<T>(thread: std::thread::ScopedJoinHandle<'_, T>) -> T {
    thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// What a frame draws before the subsystems add theirs: the plane, with
/// nothing of the layers whose content is not ported yet.
fn availability(surface: map_camera::SurfaceMode) -> RenderPassAvailability {
    let render_surface_mode = match surface {
        map_camera::SurfaceMode::Flat => RenderSurfaceMode::Flat,
        map_camera::SurfaceMode::Spherical => RenderSurfaceMode::Spherical,
    };
    RenderPassAvailability { render_surface_mode, labels_enabled: false, pins_enabled: false, debug_overlay_enabled: false, starfield_enabled: false, scene_models_enabled: false, app_layers_enabled: false, tile_grid_enabled: false, shadow_casters: false, shadow_windows: [false; 2] }
}

/// What a frame's view is resolved by: the file's presentation and the
/// tileset's depth, with the margin the far rings' pictures reach past the
/// visible ground by.
fn view_settings(settings: &MapSettings) -> ViewSettings {
    ViewSettings { presentation: settings.presentation, maximum_zoom_level: settings.maximum_zoom_level, raster_band_margin_share: settings.raster_band_margin_share, rule_sets: RingRuleSets::default() }
}

impl MapEngine {
    /// An engine that draws to an Android window, an `ANativeWindow` of
    /// `width` by `height` device pixels.
    ///
    /// # Safety
    /// `window` is a live native window, and the caller keeps it longer than the engine.
    #[cfg(target_os = "android")]
    pub unsafe fn with_window(window: *mut std::ffi::c_void, width: u32, height: u32, pixels_per_point: f64, tiles: &TileSettings, settings: &MapSettings) -> Result<MapEngine, EngineError> {
        let device = open_device(tiles)?;
        // Safety: the caller's word.
        let output = unsafe { Output::window(&device, window.cast(), width.max(1), height.max(1), settings.smooths_edges(), settings.fxaa_enabled)? };
        MapEngine::new(device, output, pixels_per_point, tiles, settings)
    }

    /// An engine that draws to a picture of its own: for a host with no window, the tests among them.
    pub fn offscreen(width: u32, height: u32, tiles: &TileSettings, settings: &MapSettings) -> Result<MapEngine, EngineError> {
        MapEngine::offscreen_turned(width, height, Turn::None, tiles, settings)
    }

    /// An engine that draws to a picture of `pixels_per_point` pixels a
    /// point: a still of the map, its labels and pins at a screen's sizes.
    pub fn offscreen_scaled(width: u32, height: u32, pixels_per_point: f64, tiles: &TileSettings, settings: &MapSettings) -> Result<MapEngine, EngineError> {
        let device = open_device(tiles)?;
        let output = Output::picture(&device, width.max(1), height.max(1), Turn::None, settings.smooths_edges(), settings.fxaa_enabled)?;
        MapEngine::new(device, output, pixels_per_point, tiles, settings)
    }

    /// The same, with the map turned by `turn` in the picture, as a window's is for a phone held sideways.
    pub fn offscreen_turned(width: u32, height: u32, turn: Turn, tiles: &TileSettings, settings: &MapSettings) -> Result<MapEngine, EngineError> {
        let device = open_device(tiles)?;
        let output = Output::picture(&device, width.max(1), height.max(1), turn, settings.smooths_edges(), settings.fxaa_enabled)?;
        MapEngine::new(device, output, 1.0, tiles, settings)
    }

    fn new(device: Arc<Device>, output: Output, pixels_per_point: f64, tiles: &TileSettings, settings: &MapSettings) -> Result<MapEngine, EngineError> {
        let pass = output.pass();
        // The atlas of the system's glyphs, when the file asks for them, the host brings its fonts and there are labels.
        let glyphs = tiles.glyph_choice(settings);
        let draws_system_glyphs = matches!(glyphs, GlyphChoice::System(_));
        let system_glyphs = match (&glyphs, &tiles.label_images) {
            (GlyphChoice::System(fonts), Some(_)) => Some(SystemGlyphAtlas::new(&device, fonts.clone())?),
            _ => None,
        };
        // Images that do not decode leave the map without labels, rather than without a map.
        let label_atlases = tiles.label_images.as_ref().and_then(|images| LabelAtlases::new(&device, images, system_glyphs.as_ref()).map_err(|why| log::warn!("no labels: {why}")).ok());
        let text = label_atlases.as_ref().map(|_| system_glyphs.as_ref().map_or_else(text_layout::bundled, SystemGlyphAtlas::layout));
        let layouts = FlatTilesLayouts::new(&device)?;
        let tile_maker = layouts.maker(&device);
        let loader = tiles.loader(settings, text.clone(), tile_maker.clone());
        let scene = settings.scene.clone();
        let sources = SharedLabelSources::default();
        let roofs = crate::tiles::buildings::SharedRoofs::default();
        let shadow_targets = ShadowTargets::new(&device)?;
        // Beside one another: with no file of pipelines yet, making them is the long part of the first launch.
        let (coverage_grid, starfield, horizon, screen_labels, flat_tiles) = std::thread::scope(|scope| {
            let coverage_grid = scope.spawn(|| CoverageGridSubsystem::new(&device, pass));
            let starfield = scope.spawn(|| StarfieldSubsystem::new(&device, pass, &scene));
            let horizon = scope.spawn(|| HorizonSubsystem::new(&device, pass, &scene, settings.presentation));
            let labels = label_atlases.clone().map(|atlases| scope.spawn(|| ScreenLabelSubsystem::new(&device, pass, atlases, sources.clone(), roofs.clone(), settings.label_base)));
            let flat_tiles = FlatTilesSubsystem::new(&device, pass, &shadow_targets, layouts, loader, tiles, settings);
            (made(coverage_grid), made(starfield), made(horizon), labels.map(made), flat_tiles)
        });
        let (coverage_grid, starfield, horizon, mut screen_labels, mut flat_tiles) = (coverage_grid?, starfield?, horizon?, screen_labels.transpose()?, flat_tiles?);
        // The grid's shader reads all four channels of the field: the system's glyphs have one.
        let tile_grid_atlas = label_atlases.as_ref().filter(|atlases| atlases.field.channels == 4).map(|atlases| atlases.text.clone());
        let mut surface_labels = None;
        if let Some(atlases) = label_atlases {
            flat_tiles.share_label_sources(sources.clone());
            flat_tiles.share_roofs(roofs);
            if let Some(atlas) = system_glyphs {
                flat_tiles.use_system_glyphs(atlas);
            }
            let opacity = crate::tiles::loader::label_opacity(&settings.style);
            surface_labels.insert(SurfaceLabelSubsystem::new(&device, pass, flat_tiles.frame_bindings(), &atlases, sources)?).set_label_opacity(opacity.clone());
            if let Some(labels) = &mut screen_labels {
                labels.set_label_opacity(opacity);
            }
        }
        let ground_shadow_mask = GroundShadowMaskSubsystem::new(&device, &shadow_targets, flat_tiles.shadow_uniform())?;
        let reflection_pass = crate::vulkan::passes::FramePass::reflection(&device, output.format())?;
        let shared_model_tile_reflection: SharedModelTileReflection = Arc::new(std::sync::Mutex::new(None));
        // Every pipeline is made by now: the next launch takes them from the file.
        device.save_pipelines();
        let mut camera = CameraStateController::new(settings.camera);
        // Moscow's centre, as the engine's other ports start.
        camera.set_camera_position(55.751244, 37.618423, 12.0, 0.0, 0.0).expect("a position within the map");
        let (width, height) = output.size();
        Ok(MapEngine {
            device,
            output,
            shadow_targets,
            shadow_windows: ShadowWindows::default(),
            ground_shadow_mask,
            flat_tiles,
            screen_labels,
            surface_labels,
            style: settings.style.clone(),
            palette: crate::tiles::subsystem::style_palette(&settings.style),
            coverage_grid,
            show_coverage_grid: false,
            tile_grid: None,
            tile_grid_settings: settings.tile_grid.clone(),
            tile_grid_atlas,
            app_layers: None,
            layer_cache_dir: tiles.cache_dir.clone(),
            pins: None,
            pin_images: None,
            pin_settings: pin_settings(settings),
            scene_models: None,
            skinned_models: None,
            model_files: Arc::new(DiskFiles),
            model_tiles: None,
            model_archive: settings.model_archive.clone(),
            landmark_archive_url: None,
            model_cache: (tiles.cache_dir.clone(), settings.tile_loading.clears_disk_on_launch),
            reflection_pass,
            shared_model_tile_reflection,
            endure: None,
            endure_env: EndureEnvironmentConfig::default(),
            tile_maker,
            tile_text_layout: text,
            tile_host_settings: tiles.clone(),
            map_settings: settings.clone(),
            uncovered_color: None,
            starfield,
            horizon,
            scene,
            base_colors: base_colors(&settings.style),
            started: std::time::Instant::now(),
            fixed_time: None,
            camera_jumped: true,
            reported_terrain_surroundings: None,
            frame_number: 0,
            camera,
            view: FrameView::new(),
            settings: view_settings(settings),
            label_settings: settings.labels.clone(),
            camera_settings: settings.camera,
            gestures: settings.gestures,
            render_loop: settings.render_loop,
            view_reuse: settings.view_reuse,
            debug: settings.debug,
            draws_system_glyphs,
            smooth_edges: settings.smooths_edges(),
            tile_source: (settings.tile_source.clone(), tiles.lays_overview(&settings.overview).then(|| settings.overview.source.clone())),
            rasterization: settings.rasterization,
            tile_loading: settings.tile_loading.clone(),
            width,
            height,
            pixels_per_point: pixels_per_point.max(0.1),
            flight: CameraFlightAnimator::default(),
            path_follow: PathFollow::default(),
            flight_landing: None,
            declared_padding: settings.camera_padding,
            camera_padding: settings.camera_padding,
            padding_flight: None,
            projection: None,
            annotations: Vec::new(),
            pan_inertia: PanInertia::new(PanInertiaConfiguration::from_settings(&settings.camera)),
            motion: settings.camera_motion,
            pitch_follow: AngleFollow::new(Angle::Pitch, settings.camera_motion.pitch_follow),
            bearing_follow: AngleFollow::new(Angle::Bearing, settings.camera_motion.bearing_follow),
            bounds_pull_tick: None,
            upright_pull_tick: None,
            animated_zoom: AnimatedZoom::default(),
            attribution: tiles.resolved_attribution(settings),
            attribution_settings: settings.attribution.clone(),
            // Only what the credits read: the caches and the fonts are the engine's own by now.
            credit_sources: TileSettings { overview_archive: tiles.overview_archive.clone(), attribution: tiles.attribution.clone(), ..TileSettings::new(None) },
        })
    }

    /// Whether the map has its labels: the host shipped their images and
    /// they decoded, so the map draws its names and POIs.
    pub fn has_labels(&self) -> bool {
        self.screen_labels.is_some()
    }

    /// The credits of the map's data, each with the zooms it is shown at.
    pub fn attribution(&self) -> &Attribution {
        &self.attribution
    }

    /// The badge's credits at the camera's zoom now, in order: what a host
    /// shows along the map's edge (the web's `attribution-badge-line`).
    /// Ask again when `visible_credits_mask` changes: a credit comes and goes with the zoom.
    pub fn visible_credits(&self) -> Vec<String> {
        let zoom = self.camera.camera_state().zoom;
        self.attribution.credits_at_zoom(Some(zoom)).into_iter().map(|credit| credit.text.clone()).collect()
    }

    /// Which of the credits show at the camera's zoom now, a bit for each
    /// in order. A host asks after every frame and reads the words only
    /// when the bits change, so a frame that changes no credit makes no list.
    pub fn visible_credits_mask(&self) -> u64 {
        let zoom = Some(self.camera.camera_state().zoom);
        let shown = |credit: &&AttributionCredit| !credit.text.is_empty() && credit.is_shown(zoom);
        self.attribution.credits.iter().take(64).enumerate().filter(|(_, credit)| shown(credit)).fold(0, |mask, (index, _)| mask | 1 << index)
    }

    /// The badge the host draws the credits in, as the style file states it.
    pub fn attribution_settings(&self) -> &AttributionSettings {
        &self.attribution_settings
    }

    /// What surrounds the map: space and its stars, the air, the ground fog, the buildings.
    pub fn scene_settings(&self) -> SceneSettings {
        self.scene.clone()
    }

    /// New settings for what surrounds the map, drawn from the next frame.
    pub fn set_scene_settings(&mut self, scene: SceneSettings) {
        self.starfield.set_settings(&self.device, &scene);
        self.horizon.set_settings(&scene);
        self.flat_tiles.set_extrusion(scene.extrusion);
        self.flat_tiles.set_light(scene.light);
        self.flat_tiles.set_globe_light(scene.globe_light.clone());
        if scene.trees != self.scene.trees {
            self.flat_tiles.set_trees(scene.trees);
        }
        self.scene = scene;
    }

    /// Fixes the frames' clock at `seconds`, or lets it run again with
    /// `None`: what animates on its own, the stars' twinkle, then draws
    /// the same in every frame, as a test that compares frames needs.
    pub fn set_frame_time(&mut self, seconds: Option<f64>) {
        self.fixed_time = seconds;
    }

    /// How many tiles in memory have a flattened ground, and how many a ground in layers (`tiles.groundFlattening`).
    pub fn grounds(&self) -> (usize, usize) {
        self.flat_tiles.grounds()
    }

    /// The star draws encoded so far: whether the stars were drawn, for the tests.
    pub fn star_draws(&self) -> u64 {
        self.starfield.draws_encoded()
    }

    /// Whether a running engine takes `settings` (`set_settings`): not when
    /// the file asks for what an engine reads as it is made, which needs a
    /// new engine, made with `tiles` again. That is other glyphs, other
    /// samples a pixel, tiles from another place and the overview laid in
    /// or left out.
    pub fn takes(&self, tiles: &TileSettings, settings: &MapSettings) -> bool {
        matches!(tiles.glyph_choice(settings), GlyphChoice::System(_)) == self.draws_system_glyphs
            && settings.smooths_edges() == self.smooth_edges
            && settings.tile_source == self.tile_source.0
            && settings.rasterization == self.rasterization
            && settings.tile_loading == self.tile_loading
            && tiles.lays_overview(&settings.overview).then_some(&settings.overview.source) == self.tile_source.1.as_ref()
    }

    /// The camera's place: the latitude and longitude it looks at, degrees,
    /// its zoom, and its bearing and pitch, radians. What a host hands to
    /// `set_camera_position` of the engine it makes in this one's place.
    pub fn camera_position(&self) -> [f64; 5] {
        let state = self.camera.camera_state();
        let (latitude, longitude) = self.camera.lat_lon_degrees();
        [latitude, longitude, state.zoom, state.bearing, state.pitch]
    }

    /// The camera as a frame draws it: its place, how far the settings let
    /// it turn and tilt where it stands, the surface under it and the scale
    /// of the ground at the point it looks at (the Swift
    /// `ImmersiveMapCameraSnapshot`).
    pub fn camera_snapshot(&self) -> CameraSnapshot {
        let state = self.camera.camera_state();
        let is_spherical = self.is_spherical();
        let maximum_pitch = self.camera_settings.maximum_reachable_pitch(state.zoom).max(0.0);
        let view_height = self.height as f64 / self.pixels_per_point;
        let latitude = self.camera.lat_lon_degrees().0.to_radians();
        let metres = crate::ground_scale::metres_per_point(state.zoom, latitude, view_height, self.settings.presentation.globe_radius_scale, self.transition());
        CameraSnapshot {
            position: self.camera_position(),
            maximum_absolute_bearing: self.motion.maximum_absolute_bearing_at(&state, is_spherical).map_or(std::f64::consts::PI, |limit| limit.clamp(0.0, std::f64::consts::PI)),
            minimum_pitch: self.camera_settings.minimum_pitch.max(0.0).min(maximum_pitch),
            maximum_pitch,
            is_spherical,
            meters_per_point: (metres > 0.0 && metres.is_finite()).then_some(metres),
            globe_radius_scale: self.settings.presentation.globe_radius_scale,
            padding: self.camera_padding,
        }
    }

    /// Draws the map by another style file from now on: the night in place
    /// of the day, or a file of the host's own. Everything the file states
    /// is taken, but what the engine reads when it is made: where the tiles
    /// come from, whether the overview is laid in, and where the text's
    /// glyphs come from (`takes` says whether those are the engine's). The
    /// tiles on screen stay until the ones in the new style land, so the
    /// map never stands blank, and the host draws frames while `is_loading`
    /// says so.
    pub fn set_settings(&mut self, settings: &MapSettings) {
        self.set_map_style(settings.style.clone());
        self.set_scene_settings(settings.scene.clone());
        self.set_label_settings(settings.labels.clone());
        if let Some(labels) = &mut self.screen_labels {
            labels.set_base_settings(settings.label_base);
        }
        self.camera.apply(settings.camera);
        self.pan_inertia.update_configuration(PanInertiaConfiguration::from_settings(&settings.camera));
        self.camera_settings = settings.camera;
        self.gestures = settings.gestures;
        // The settings' padding is taken when it changes, and not with every other setting:
        // one the host's code has flown to since would be undone.
        if settings.camera_padding != self.declared_padding {
            self.declared_padding = settings.camera_padding;
            self.set_camera_padding(settings.camera_padding);
        }
        self.render_loop = settings.render_loop;
        self.view_reuse = settings.view_reuse;
        self.debug = settings.debug;
        self.flat_tiles.set_ground_flattening(settings.ground_flattening.clone());
        if let Err(error) = self.flat_tiles.set_ground_relief(self.output.pass(), settings) {
            log::error!("the ground relief was not changed: {error}");
        }
        if let Err(error) = self.output.set_fxaa(settings.fxaa_enabled) {
            log::error!("the frame's smoothing was not changed: {error}");
        }
        self.attribution = self.credit_sources.resolved_attribution(settings);
        self.attribution_settings = settings.attribution.clone();
        self.motion = settings.camera_motion;
        self.pitch_follow.set_half_life(settings.camera_motion.pitch_follow);
        self.bearing_follow.set_half_life(settings.camera_motion.bearing_follow);
        self.settings = view_settings(settings);
        self.constrain();
        self.horizon.set_presentation(settings.presentation);
        self.pin_settings = pin_settings(settings);
        if let Some(pins) = &mut self.pins
            && let Err(error) = pins.set_settings(&self.pin_settings.0, self.pin_settings.1)
        {
            log::error!("the pins did not take the new settings: {error}");
        }
        self.tile_grid_settings = settings.tile_grid.clone();
        if let Some(grid) = &mut self.tile_grid {
            grid.set_settings(&self.tile_grid_settings);
        }
        self.flat_tiles.set_building_tiles(&settings.building_tiles);
        self.model_archive = settings.model_archive.clone();
        if let Some(tiles) = &mut self.model_tiles {
            tiles.set_settings(&self.model_archive, self.scene.extrusion.rise_seconds);
        }
        self.map_settings = settings.clone();
    }

    /// Attaches the grid of tiles the app's user picks on, or takes it
    /// away with everything it holds. A new grid has no tile selected and
    /// writes the texts of the settings' format.
    pub fn set_tile_grid_enabled(&mut self, enabled: bool) {
        if !enabled {
            self.tile_grid = None;
        } else if self.tile_grid.is_none() {
            self.tile_grid = Some(TileGridSubsystem::new(&self.device, self.output.pass(), self.flat_tiles.frame_uniforms(), self.tile_grid_atlas.clone(), &self.tile_grid_settings));
        }
    }

    pub fn has_tile_grid(&self) -> bool {
        self.tile_grid.is_some()
    }

    /// The layers of the app's data, made when they are first spoken to.
    fn layers_mut(&mut self) -> &mut LayersSubsystem {
        if self.app_layers.is_none() {
            self.app_layers = Some(LayersSubsystem::new(&self.device, self.output.pass(), self.flat_tiles.frame_bindings(), self.layer_cache_dir.as_deref()));
        }
        self.app_layers.as_mut().expect("made above")
    }

    /// The most memory the layers' shapes may take while they are read
    /// (`layers::DEFAULT_INPUT_LIMIT_BYTES` until said), and the most disk
    /// their prepared meshes may take (`layers::DEFAULT_CACHE_LIMIT_BYTES`),
    /// in bytes. A cache limit of zero keeps nothing on disk.
    pub fn set_layer_limits(&mut self, input_limit_bytes: u64, cache_limit_bytes: u64) {
        self.layers_mut().set_limits(input_limit_bytes, cache_limit_bytes);
    }

    /// Registers the data a layer draws under `name`, in the place of what
    /// was there. Nothing is read until a frame draws a layer of it, and
    /// the same data again changes nothing.
    pub fn register_layer_source(&mut self, name: &str, data: LayerSourceData) {
        self.layers_mut().register(name, data);
    }

    /// Removes a source. A layer that names it draws nothing until a source is registered under the name again.
    pub fn unregister_layer_source(&mut self, name: &str) {
        if let Some(layers) = &mut self.app_layers {
            layers.unregister(name);
        }
    }

    /// Replaces the layers of the app's data, in the order they draw. A
    /// layer is prepared off the render thread when a frame first draws
    /// it, and `is_loading` says so until it is in.
    pub fn set_layers(&mut self, layers: Vec<Layer>) {
        if !layers.is_empty() || self.app_layers.is_some() {
            self.layers_mut().set_layers(layers);
        }
    }

    /// Whether the shapes of the drawn layers are kept at hand for
    /// `layer_shape_at`. Off, as it starts, a layer whose mesh is on disk
    /// never reads its source.
    pub fn set_layer_picks_wanted(&mut self, wanted: bool) {
        if wanted || self.app_layers.is_some() {
            self.layers_mut().set_picks_wanted(wanted);
        }
    }

    /// The shape of a layer under a point of the view, in points from its
    /// top left corner, by the frame last drawn: of the layer drawn last
    /// first, and within a layer its points, then its lines, then its
    /// zones. `None` where there is none, off the map, and until the
    /// layers' shapes are read (`set_layer_picks_wanted`).
    pub fn layer_shape_at(&self, x: f64, y: f64) -> Option<LayerHit> {
        let place = self.projection.as_ref()?.place_at(x * self.pixels_per_point, y * self.pixels_per_point)?;
        self.app_layers.as_ref()?.shape_at(&place, self.pixels_per_point)
    }

    /// The sources that cannot be drawn, by name, and the ones among them
    /// the host has not been told of yet, when either changed since this
    /// was last asked.
    #[allow(clippy::type_complexity)]
    pub fn take_layer_source_failures(&mut self) -> Option<(Vec<(String, LayerSourceError)>, Vec<(String, LayerSourceError)>)> {
        self.app_layers.as_mut()?.take_failures()
    }

    /// The layers the last frame drew whose mesh is on its way.
    pub fn pending_layer_meshes(&self) -> usize {
        self.app_layers.as_ref().map_or(0, LayersSubsystem::pending)
    }

    /// Lets go of the meshes of the layers the last frame did not draw and
    /// of the shapes nothing needs, for a host short of memory. They come
    /// back when a frame draws the layer again.
    pub fn release_undrawn_layers(&mut self) {
        if let Some(layers) = &mut self.app_layers {
            layers.release_undrawn();
        }
    }

    /// The grid's settings, the file's `tileGrid`: what a tap on a tile is answered by is among them.
    pub fn tile_grid_settings(&self) -> &crate::settings::TileGridSettings {
        &self.tile_grid_settings
    }

    /// Replaces the grid's selected tiles: three ints each, zoom, x and y.
    pub fn set_tile_grid_selection(&mut self, tiles: &[i32]) {
        if let Some(grid) = &mut self.tile_grid {
            grid.set_selection(tiles);
        }
    }

    /// Whether the app gives the tiles' texts (`set_tile_grid_labels`), in place of the settings' format.
    pub fn set_tile_grid_host_labels(&mut self, host_labels: bool) {
        if let Some(grid) = &mut self.tile_grid {
            grid.set_host_labels(host_labels);
        }
    }

    /// The tiles in view whose text the app has not been asked for:
    /// zoom, x and y. Empty unless the app gives the texts
    /// (`set_tile_grid_host_labels`). A tile is named once, and has no
    /// text until `set_tile_grid_labels` says one.
    pub fn tile_grid_label_misses(&mut self) -> Vec<[i32; 3]> {
        self.tile_grid.as_mut().map_or_else(Vec::new, |grid| grid.take_label_misses().as_chunks::<3>().0.to_vec())
    }

    /// The app's texts of `tiles`, three ints each, a text a tile: an empty one for a tile without.
    pub fn set_tile_grid_labels(&mut self, tiles: &[i32], texts: &[String]) {
        if let Some(grid) = &mut self.tile_grid {
            grid.set_labels(tiles, texts);
        }
    }

    /// Forgets the tiles' texts: those in view are asked for again, or written again by the format.
    pub fn clear_tile_grid_labels(&mut self) {
        if let Some(grid) = &mut self.tile_grid {
            grid.clear_labels();
        }
    }

    /// The tile of the grid under a point of the view, in points from its
    /// top left, with the coordinate there, latitude and longitude: what a
    /// tap picks, by the frame last drawn. `None` where the point is not on
    /// the map, while the grid shows no zoom, and when the settings turn
    /// the taps off.
    pub fn tile_grid_tile_at(&self, x: f64, y: f64) -> Option<([i32; 3], [f64; 2])> {
        let zoom = self.tile_grid.as_ref().filter(|_| self.tile_grid_settings.is_tap_selection_enabled)?.shown_zoom()?;
        let place = self.projection.as_ref()?.place_at(x * self.pixels_per_point, y * self.pixels_per_point)?;
        Some((crate::tile_grid::tile_containing(place.world, zoom), crate::screen::coordinate_of(place.world)))
    }

    /// Whether the grid has texts in view and no picture of its font: a
    /// map that draws its names with the system's glyphs has not loaded
    /// the bold atlas, and the host hands its file over (`set_tile_grid_font`).
    pub fn tile_grid_wants_font(&self) -> bool {
        self.tile_grid.as_ref().is_some_and(TileGridSubsystem::wants_font)
    }

    /// The bold text atlas's file (`map_assets::TEXT_ATLAS`), or `None`
    /// from a host that ships none: the grid then draws no texts.
    pub fn set_tile_grid_font(&mut self, file: Option<Arc<[u8]>>) {
        if let Some(grid) = &mut self.tile_grid {
            grid.set_font(file);
        }
    }

    /// What draws the pictures of the app's pins. Without it the map draws no pin.
    pub fn set_pin_images(&mut self, images: Arc<dyn PinImages>) {
        self.pin_images = Some(images);
        self.pins = None;
    }

    /// The app's pins as they are now, all of them: a pin the map had
    /// glides to a new coordinate, and one that is not among them is gone.
    pub fn set_pins(&mut self, pins: Vec<Pin>) {
        let time = self.time_seconds();
        if self.pins.is_none() && !pins.is_empty() {
            let Some(images) = self.pin_images.clone() else {
                log::warn!("the map has pins and nothing to draw their pictures with (set_pin_images)");
                return;
            };
            match PinsSubsystem::new(&self.device, self.output.pass(), &self.pin_settings.0, self.pin_settings.1, self.pixels_per_point, images) {
                Ok(made) => self.pins = Some(made),
                Err(error) => {
                    log::error!("the pins were not made: {error}");
                    return;
                }
            }
        }
        if let Some(subsystem) = &mut self.pins {
            subsystem.set_pins(pins, time);
        }
    }

    /// What reads the files of the app's models: the model itself and
    /// what it names beside it. Without it they are read from the disk by
    /// their paths. The models read so far stay.
    pub fn set_model_files(&mut self, files: Arc<dyn ModelFiles>) {
        self.model_files = files.clone();
        if let Some(models) = &mut self.scene_models {
            models.set_files(files);
        }
    }

    /// The app's 3D models as they are now, all of them. A model the map
    /// had moves to its new place over the seconds `turn_durations` names
    /// for it (its coordinate over the default glide where it names
    /// none), flies along the path `flights` gives it, and stops the
    /// flight it is on when it is among `cancelled`. One that is not among
    /// `models` is gone.
    pub fn set_scene_models(&mut self, models: Vec<SceneModel>, turn_durations: &std::collections::HashMap<u64, f64>, flights: std::collections::HashMap<u64, PathAnimation>, cancelled: &[u64]) {
        let time = self.time_seconds();
        if self.scene_models.is_none() && !models.is_empty() {
            let casters = self.flat_tiles.share_casters();
            match SceneModelsSubsystem::new(&self.device, self.output.pass(), self.shadow_targets.caster_pass(), self.flat_tiles.standing_bindings(), casters, self.model_files.clone()) {
                Ok(made) => self.scene_models = Some(made),
                Err(error) => {
                    log::error!("the models were not made: {error}");
                    return;
                }
            }
        }
        if let Some(subsystem) = &mut self.scene_models {
            subsystem.set_models(models, turn_durations, flights, cancelled, time);
        }
    }

    /// The flights of models along paths that ended since the last call:
    /// where each model came to rest, and whether it flew its path to the end.
    pub fn scene_model_path_results(&mut self) -> Vec<PathResult> {
        self.scene_models.as_mut().map_or_else(Vec::new, SceneModelsSubsystem::take_path_results)
    }

    /// The model the last frame drew at a point, in points from the top
    /// left as the gestures are: the nearest one the point's ray enters,
    /// and for a model drawn small the one whose 44 point square holds the point.
    pub fn scene_model_at(&self, x: f64, y: f64) -> Option<SceneModelHit> {
        let scale = self.pixels_per_point;
        self.scene_models.as_ref()?.model_at(x * scale, y * scale, crate::scene_models::MINIMUM_TOUCH_POINTS * scale)
    }

    /// The files of the app's models the last frame showed whose mesh is not in yet.
    pub fn pending_scene_models(&self) -> usize {
        self.scene_models.as_ref().map_or(0, SceneModelsSubsystem::pending)
    }

    /// The model archive's tiles the last frame wanted.
    pub fn wanted_model_tiles(&self) -> usize {
        self.model_tiles.as_ref().map_or(0, |tiles| tiles.stats().wanted)
    }

    /// The model archive's tiles the last frame wanted that are not in yet.
    pub fn pending_model_tiles(&self) -> usize {
        self.model_tiles.as_ref().map_or(0, ModelTilesSubsystem::pending)
    }

    /// Lets go of the models, the model tiles and the building tiles the last frame did not draw: the system is short of memory.
    pub fn trim_models(&mut self) {
        self.flat_tiles.trim_buildings();
        if let Some(models) = &mut self.scene_models {
            models.trim();
        }
        if let Some(tiles) = &mut self.model_tiles {
            tiles.trim();
        }
    }

    /// The model archive's tiles, for a test that draws them its own way.
    pub fn model_tiles_mut(&mut self) -> Option<&mut ModelTilesSubsystem> {
        self.ensure_model_tiles();
        self.model_tiles.as_mut()
    }

    /// Makes what draws the model archive's tiles, for a map that has an archive.
    fn ensure_model_tiles(&mut self) {
        if self.model_tiles.is_some() || (self.model_archive.archive_url.is_none() && self.landmark_archive_url.is_none()) {
            return;
        }
        let casters = self.flat_tiles.share_casters();
        let (cache_dir, clears) = self.model_cache.clone();
        match ModelTilesSubsystem::new(
            &self.device,
            self.output.pass(),
            self.shadow_targets.caster_pass(),
            &self.reflection_pass,
            self.flat_tiles.standing_bindings(),
            self.flat_tiles.standing_resources(),
            self.shadow_targets.map(),
            self.shared_model_tile_reflection.clone(),
            casters,
            self.flat_tiles.drawn_models(),
            self.flat_tiles.standing_buildings(),
            self.flat_tiles.replaced_buildings(),
            &self.model_archive,
            self.scene.extrusion.rise_seconds,
            cache_dir,
            clears,
        ) {
            Ok(mut made) => {
                made.set_landmark_archive(self.landmark_archive_url.clone());
                made.set_night_factor(self.endure_env.night);
                self.model_tiles = Some(made);
            }
            Err(error) => {
                log::error!("the model archive's tiles were not made: {error}");
                // Not tried again with every frame.
                self.model_archive.archive_url = None;
                self.landmark_archive_url = None;
            }
        }
    }

    /// Lazily creates the Endure world Vulkan subsystem.
    fn ensure_endure(&mut self) -> Result<&mut EndureWorldSubsystem, EngineError> {
        if self.endure.is_none() {
            let casters = self.flat_tiles.share_casters();
            let replaced = self.flat_tiles.replaced_buildings();
            let shadow_uniform = self.flat_tiles.shadow_uniform();
            let initial_shadow_map = self.shadow_targets.map();
            let mut made = EndureWorldSubsystem::new(
                &self.device,
                self.output.pass(),
                self.shadow_targets.caster_pass(),
                self.reflection_pass.clone(),
                self.output.format(),
                shadow_uniform,
                initial_shadow_map,
                casters,
                replaced,
                self.shared_model_tile_reflection.clone(),
            )?;
            made.set_environment(self.endure_env);
            self.endure = Some(made);
            self.sync_endure_post();
        }
        Ok(self.endure.as_mut().expect("initialized above"))
    }

    fn sync_endure_post(&mut self) {
        let active = self.endure.is_some() && (self.endure_env.bloom_strength > 0.001 || self.endure_env.ssao_strength > 0.001);
        if let Err(err) = self.output.set_endure_post(active) {
            log::error!("endure post-processing toggle failed: {err}");
        }
    }

    fn ensure_skinned_models(&mut self) -> Result<&mut SkinnedSceneModelsSubsystem, EngineError> {
        if self.skinned_models.is_none() {
            let casters = self.flat_tiles.share_casters();
            let made = SkinnedSceneModelsSubsystem::new(&self.device, self.output.pass(), self.shadow_targets.caster_pass(), self.flat_tiles.standing_bindings(), casters)?;
            self.skinned_models = Some(made);
        }
        Ok(self.skinned_models.as_mut().expect("initialized above"))
    }

    /// Sets or clears the primary model-tile archive URL (PMTiles path/URL or addressed `{z}/{x}/{y}.tile` template).
    pub fn set_model_archive_url(&mut self, url: Option<String>) {
        let normalized = url.and_then(|raw| {
            let trimmed = raw.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        });
        if self.model_archive.archive_url == normalized {
            return;
        }
        self.model_archive.archive_url = normalized;
        if let Some(tiles) = &mut self.model_tiles {
            tiles.set_settings(&self.model_archive, self.scene.extrusion.rise_seconds);
        } else if self.model_archive.archive_url.is_some() {
            self.ensure_model_tiles();
        }
    }

    /// Sets or clears the dedicated distant-horizon landmark archive URL (PMTiles or addressed `{z}/{x}/{y}.tile`).
    pub fn set_landmark_archive_url(&mut self, url: Option<String>) {
        let normalized = url.and_then(|raw| {
            let trimmed = raw.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        });
        if self.landmark_archive_url == normalized {
            return;
        }
        self.landmark_archive_url = normalized.clone();
        if let Some(tiles) = &mut self.model_tiles {
            tiles.set_landmark_archive(normalized);
        } else if self.landmark_archive_url.is_some() {
            self.ensure_model_tiles();
        }
    }

    /// Suppresses plain extruded basemap buildings matching any of `ids` (raw 44-bit OSM IDs or Protomaps feature IDs).
    pub fn set_suppressed_building_ids(&mut self, ids: &[u64]) {
        self.flat_tiles.replaced_buildings().lock().expect("the replaced buildings").set_app_hidden_osm_ids(ids.iter().copied());
    }

    /// Sets lighting, atmosphere, night/dusk, snow/wetness, fog, and highlight state for Endure buildings & archive models.
    /// Matches Core `MapEngine::set_endure_environment` by also syncing `scene.light.direction`, sky/horizon, and ground fog.
    pub fn set_endure_environment(&mut self, config: EndureEnvironmentConfig) {
        self.endure_env = config;
        if let Some(tiles) = &mut self.model_tiles {
            tiles.set_night_factor(config.night.clamp(0.0, 1.0));
        }
        if let Some(endure) = &mut self.endure {
            endure.set_environment(config);
        }
        let mut scene = self.scene.clone();
        scene.light.direction = config.sun_dir;
        scene.fog.is_enabled = true;
        scene.fog.sky_color = map_style::support::RgbCurve::constant(config.sky_color);
        scene.fog.horizon_color = map_style::support::RgbCurve::constant(config.horizon_color);
        scene.ground_fog.color = Some(map_style::support::RgbCurve::constant(config.fog_color));
        scene.ground_fog.is_enabled = config.fog_far_m > config.fog_near_m;
        self.set_scene_settings(scene);
        self.sync_endure_post();
    }

    /// Uploads procedural building palette v4 (sRGB Nearest) and facade atlas v2 (sRGB linear-mipmapped).
    pub fn set_procedural_building_textures(&mut self, palette_rgba: &[u8], pal_w: u32, pal_h: u32, facade_rgba: &[u8], fac_w: u32, fac_h: u32) -> Result<(), EngineError> {
        let endure = self.ensure_endure()?;
        endure.set_procedural_building_textures(palette_rgba, pal_w, pal_h, facade_rgba, fac_w, fac_h)?;
        Ok(())
    }

    /// Fallible upload of a strict v2 14-float procedural building tile with relief anchors and pick spans.
    #[allow(clippy::too_many_arguments)]
    pub fn try_upsert_procedural_building_tile_with_spans(
        &mut self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: &[f32],
        opaque_indices: &[u32],
        contact_indices: &[u32],
        building_anchors: &[f32],
        building_spans: Vec<EndureKitBuildingPickSpan>,
        byte_budget_bytes: usize,
    ) -> Result<(), String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.try_upsert_procedural_building_tile_with_spans(key, tile_lat, tile_lng, vertices, opaque_indices, contact_indices, building_anchors, building_spans, byte_budget_bytes)
    }

    /// Uploads a strict v2 14-float procedural building tile with relief anchors and pick spans, logging loudly on error.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_procedural_building_tile_with_spans(
        &mut self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: &[f32],
        opaque_indices: &[u32],
        contact_indices: &[u32],
        building_anchors: &[f32],
        building_spans: Vec<EndureKitBuildingPickSpan>,
        byte_budget_bytes: usize,
    ) {
        if let Err(err) = self.try_upsert_procedural_building_tile_with_spans(key.clone(), tile_lat, tile_lng, vertices, opaque_indices, contact_indices, building_anchors, building_spans, byte_budget_bytes) {
            log::error!("[Endure] rejecting invalid procedural building tile '{key}': {err}");
        }
    }

    /// Uploads a strict v2 14-float procedural building tile with relief anchors.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_procedural_building_tile_with_anchors(&mut self, key: String, tile_lat: f64, tile_lng: f64, vertices: &[f32], opaque_indices: &[u32], contact_indices: &[u32], building_anchors: &[f32], byte_budget_bytes: usize) {
        self.upsert_procedural_building_tile_with_spans(key, tile_lat, tile_lng, vertices, opaque_indices, contact_indices, building_anchors, Vec::new(), byte_budget_bytes);
    }

    /// Uploads a strict v2 14-float procedural building tile.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_procedural_building_tile(&mut self, key: String, tile_lat: f64, tile_lng: f64, vertices: &[f32], opaque_indices: &[u32], contact_indices: &[u32], byte_budget_bytes: usize) {
        self.upsert_procedural_building_tile_with_spans(key, tile_lat, tile_lng, vertices, opaque_indices, contact_indices, &[], Vec::new(), byte_budget_bytes);
    }

    pub fn remove_procedural_building_tile(&mut self, key: &str) -> bool {
        self.endure.as_mut().is_some_and(|e| e.remove_procedural_building_tile(key))
    }

    /// Registers per-building kit pick spans for Run 1 nearest-hit picking.
    pub fn upsert_kit_pick_spans(&mut self, key: String, tile_lat: f64, tile_lng: f64, spans: Vec<EndureKitBuildingPickSpan>) {
        if let Ok(endure) = self.ensure_endure() {
            endure.upsert_kit_pick_spans(key, tile_lat, tile_lng, spans);
        }
    }

    pub fn remove_kit_pick_spans(&mut self, key: &str) {
        if let Some(endure) = &mut self.endure {
            endure.remove_kit_pick_spans(key);
        }
    }

    /// Nearest-hit ray picking across kit spans, archive/landmark models, procedural buildings, and terrain.
    /// `screen_x` / `screen_y` are in device pixels from the top-left of the drawable.
    pub fn pick_endure(&self, screen_x: f32, screen_y: f32) -> Option<EndurePickResult> {
        if let Some(endure) = &self.endure {
            return endure.pick_with_models(screen_x, screen_y, self.width, self.height, self.model_tiles.as_ref());
        }
        None
    }

    /// Initializes the Endure subsystem if needed so picking against archive/landmark models works even
    /// before any procedural building tile is uploaded.
    pub fn enable_endure(&mut self) -> Result<(), EngineError> {
        let _ = self.ensure_endure()?;
        Ok(())
    }

    pub fn endure_stats(&self) -> EndureBuildingStats {
        self.endure.as_ref().map_or_else(EndureBuildingStats::default, EndureWorldSubsystem::stats)
    }

    /// Checks whether a non-landmark instanced prop at `(lng, lat, elev_m)` is suppressed by an active archive model footprint.
    pub fn endure_is_prop_suppressed(&self, lng: f64, lat: f64, elev_m: f32, is_landmark: bool) -> bool {
        let rb = self.flat_tiles.replaced_buildings();
        let guard = rb.lock().expect("the replaced buildings");
        crate::endure::is_prop_suppressed_by_model_footprints(lng, lat, elev_m, is_landmark, &guard.model_footprints)
    }

    /// Snapshot of currently active archive model footprints (for tree & prop suppression proofs).
    pub fn active_model_footprints(&self) -> Vec<crate::tiles::hidden_buildings::ArchiveModelFootprint> {
        self.flat_tiles.replaced_buildings().lock().expect("the replaced buildings").model_footprints.clone()
    }

    // ---- Run 2 Endure Kit Tiles & IMKT v1/v2 ----

    pub fn set_kit_palette_rgba(&mut self, palette_id: String, rgba: &[u8], w: u32, h: u32) -> Result<(), EngineError> {
        let endure = self.ensure_endure()?;
        endure.set_kit_palette_rgba(palette_id, rgba, w, h)?;
        Ok(())
    }

    pub fn register_kit_module(&mut self, module_key: String, palette_id: String, vertices: &[f32], std_indices: &[u32], night_indices: &[u32]) -> Result<(), String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.register_kit_module(module_key, palette_id, vertices, std_indices, night_indices)
    }

    pub fn has_kit_module(&self, module_key: &str) -> bool {
        self.endure.as_ref().is_some_and(|e| e.has_kit_module(module_key))
    }

    pub fn load_kit_pack_immkit(&mut self, pack_id: String, bytes: Vec<u8>) -> Result<usize, String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.load_kit_pack_immkit(pack_id, bytes)
    }

    pub fn has_kit_pack_immkit(&self, pack_id: &str) -> bool {
        self.endure.as_ref().is_some_and(|e| e.has_kit_pack_immkit(pack_id))
    }

    pub fn register_kit_module_from_immkit(&mut self, pack_id: &str, module_id: &str, module_key: String, palette_id: String) -> Result<(), String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.register_kit_module_from_immkit(pack_id, module_id, module_key, palette_id)
    }

    pub fn unload_kit_pack_immkit(&mut self, pack_id: &str) -> bool {
        self.endure.as_mut().is_some_and(|e| e.unload_kit_pack_immkit(pack_id))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_kit_module_immkit_v2_chunk(
        &mut self,
        module_key: String,
        palette_id: String,
        vertex_count: u32,
        std_index_count: u32,
        night_index_count: u32,
        codec: u32,
        chunk_bytes: &[u8],
    ) -> Result<(), String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.register_kit_module_immkit_v2_chunk(module_key, palette_id, vertex_count, std_index_count, night_index_count, codec, chunk_bytes)
    }

    pub fn set_kit_mesh_budget_bytes(&mut self, budget_bytes: u64) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_kit_mesh_budget_bytes(budget_bytes);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_kit_tile_instances(
        &mut self,
        tile_key: String,
        tile_lat: f64,
        tile_lng: f64,
        instances: &[f32],
        ranges: Vec<KitTileRange>,
        building_spans: Vec<EndureKitBuildingPickSpan>,
    ) -> Result<(), String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.upsert_kit_tile_instances(tile_key, tile_lat, tile_lng, instances, ranges, building_spans)
    }

    pub fn remove_kit_tile_instances(&mut self, tile_key: &str) -> bool {
        self.endure.as_mut().is_some_and(|e| e.remove_kit_tile_instances(tile_key))
    }

    pub fn clear_kit_tile_instances(&mut self) {
        if let Some(endure) = &mut self.endure {
            endure.clear_kit_tile_instances();
        }
    }

    pub fn kit_drawn_instances_last_frame(&self) -> u32 {
        self.endure.as_ref().map_or(0, EndureWorldSubsystem::kit_drawn_instances_last_frame)
    }

    // ---- Run 2 Instanced Environmental Props ----

    pub fn register_instanced_mesh(&mut self, asset_id: String, vertices: &[f32], indices: &[u32], texture_rgba: Option<(&[u8], u32, u32)>) -> Result<(), String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.register_instanced_mesh(asset_id, vertices, indices, texture_rgba)
    }

    pub fn set_instanced_batch(&mut self, batch_key: String, asset_id: String, instances: Vec<EndureInstanceInput>) -> Result<(), String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.set_instanced_batch(batch_key, asset_id, instances)
    }

    pub fn remove_instanced_batch(&mut self, batch_key: &str) -> bool {
        self.endure.as_mut().is_some_and(|e| e.remove_instanced_batch(batch_key))
    }

    // ---- Run 2 Ground Water & Pool Coping ----

    pub fn upsert_ground_water_tile(&mut self, key: String, tile_lat: f64, tile_lng: f64, vertices: &[f32], indices: &[u32]) -> Result<(), String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.upsert_ground_water_tile(key, tile_lat, tile_lng, vertices, indices)
    }

    pub fn remove_ground_water_tile(&mut self, key: &str) -> bool {
        self.endure.as_mut().is_some_and(|e| e.remove_ground_water_tile(key))
    }

    // ---- Run 2 Weather ----

    pub fn set_weather_state(&mut self, config: EndureWeatherConfig) {
        self.endure_env.cloud_cover = config.cloud_cover;
        self.endure_env.rain_intensity = config.precip_intensity;
        self.endure_env.lightning_flash = config.lightning_flash;
        if let Ok(endure) = self.ensure_endure() {
            endure.set_weather_state(config);
        }
    }

    // ---- Run 2 3D & 2D Overlays (Routes, Volumes, Pins, Location, Vectors, Raster, MVT) ----

    pub fn set_draped_routes(&mut self, routes: Vec<EndureDrapedRoute>) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_draped_routes(routes);
        }
    }

    pub fn set_overlay_volumes(&mut self, volumes: Vec<EndureOverlayVolume>) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_overlay_volumes(volumes);
        }
    }

    pub fn set_pins_2d(&mut self, pins: Vec<EndurePin2D>) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_pins_2d(pins);
        }
    }

    pub fn cluster_points_2d(&self, points: &[ClusterInputPoint], zoom: f64, radius_px: f64, max_zoom: f64) -> Vec<ClusterOutput> {
        crate::endure::cluster_points_2d(points, zoom, radius_px, max_zoom)
    }

    pub fn pick_pin_2d(&self, screen_x: f32, screen_y: f32) -> Option<EndurePin2D> {
        self.endure.as_ref()?.pick_pin_2d(screen_x, screen_y)
    }

    pub fn set_user_location(&mut self, lng: f64, lat: f64, accuracy_m: f32, heading_deg: Option<f32>, visible: bool) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_user_location(lng, lat, accuracy_m, heading_deg, visible);
        }
    }

    pub fn set_geojson_polygons_2d(&mut self, layer_id: String, polygons: Vec<EndurePolygon2D>) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_geojson_polygons_2d(layer_id, polygons);
        }
    }

    pub fn set_polylines_2d(&mut self, layer_id: String, polylines: Vec<EndurePolyline2D>) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_polylines_2d(layer_id, polylines);
        }
    }

    pub fn set_circles_2d(&mut self, layer_id: String, circles: Vec<EndureCircle2D>) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_circles_2d(layer_id, circles);
        }
    }

    pub fn remove_vector_layer_2d(&mut self, layer_id: &str) -> bool {
        self.endure.as_mut().is_some_and(|e| e.remove_vector_layer_2d(layer_id))
    }

    pub fn pick_vector_layer_2d(&self, screen_x: f32, screen_y: f32, radius_px: f32) -> Option<EndureVector2DHit> {
        self.endure.as_ref()?.pick_vector_layer_2d(screen_x, screen_y, radius_px)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_raster_overlay(&mut self, id: String, url_template: String, min_zoom: u8, max_zoom: u8, opacity: f32, fade_start_zoom: f32, fade_end_zoom: f32, visible: bool) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_raster_overlay(id, url_template, min_zoom, max_zoom, opacity, fade_start_zoom, fade_end_zoom, visible);
        }
    }

    pub fn remove_raster_overlay(&mut self, id: &str) -> bool {
        self.endure.as_mut().is_some_and(|e| e.remove_raster_overlay(id))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_raster_overlay_tile_rgba(&mut self, overlay_id: &str, z: u8, x: u32, y: u32, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.upsert_raster_overlay_tile_rgba(overlay_id, z, x, y, width, height, rgba)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_mvt_route_overlay(
        &mut self,
        id: String,
        url_template: String,
        source_layer: String,
        min_zoom: u8,
        max_zoom: u8,
        visible: bool,
        filter_activity_types: Vec<String>,
        selected_route_ids: Vec<String>,
    ) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_mvt_route_overlay(id, url_template, source_layer, min_zoom, max_zoom, visible, filter_activity_types, selected_route_ids);
        }
    }

    pub fn refresh_mvt_route_overlay(&mut self, id: &str) -> bool {
        self.endure.as_mut().is_some_and(|e| e.refresh_mvt_route_overlay(id))
    }

    pub fn remove_mvt_route_overlay(&mut self, id: &str) -> bool {
        self.endure.as_mut().is_some_and(|e| e.remove_mvt_route_overlay(id))
    }

    pub fn upsert_mvt_route_tile_bytes(&mut self, overlay_id: &str, z: u8, x: u32, y: u32, pbf_bytes: &[u8]) -> Result<usize, String> {
        let endure = self.ensure_endure().map_err(|e| e.to_string())?;
        endure.upsert_mvt_route_tile_bytes(overlay_id, z, x, y, pbf_bytes)
    }

    pub fn pick_mvt_routes(&self, screen_x: f32, screen_y: f32, radius_px: f32) -> Vec<EndureMvtRouteHit> {
        self.endure.as_ref().map_or_else(Vec::new, |e| e.pick_mvt_routes(screen_x, screen_y, radius_px))
    }

    // ---- Run 2 Skinned GLB Scene Models (Avatar) ----

    #[allow(clippy::too_many_arguments)]
    pub fn set_scene_model_from_glb(
        &mut self,
        id: i32,
        glb_bytes: &[u8],
        lng: f64,
        lat: f64,
        elev_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
    ) -> Result<(), String> {
        let models = self.ensure_skinned_models().map_err(|e| e.to_string())?;
        models.set_scene_model_from_glb(id, glb_bytes, lng, lat, elev_m, bearing_deg, pitch_deg, roll_deg, scale, visible)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_scene_model(
        &mut self,
        id: i32,
        lng: f64,
        lat: f64,
        elev_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
        joint_matrices: Option<&[f32]>,
    ) -> bool {
        self.skinned_models
            .as_mut()
            .is_some_and(|m| m.update_scene_model(id, lng, lat, elev_m, bearing_deg, pitch_deg, roll_deg, scale, visible, joint_matrices))
    }

    pub fn set_scene_model_visible(&mut self, id: i32, visible: bool) -> bool {
        self.skinned_models.as_mut().is_some_and(|m| m.set_scene_model_visible(id, visible))
    }

    pub fn remove_scene_model(&mut self, id: i32) -> bool {
        self.skinned_models.as_mut().is_some_and(|m| m.remove_scene_model(id))
    }

    pub fn scene_model_local_bounds(&self, id: i32) -> Option<SceneModelLocalBounds> {
        self.skinned_models.as_ref()?.scene_model_local_bounds(id)
    }

    // ---- Run 2 Camera, Projection, Source & Telemetry Helpers ----

    fn current_surface_projection(&self) -> Option<SurfaceProjection> {
        let state = self.camera.camera_state();
        let pres = map_camera::Presentation::resolve(&state, &self.settings.presentation, None);
        let camera = map_camera::CameraFrame::resolve_off_center(
            &state,
            pres.transition,
            f64::from(self.width.max(1)),
            f64::from(self.height.max(1)),
            self.center_offset_ndc(),
        )?;
        let (is_active, datum_metres, rise_per_metre) = self
            .flat_tiles
            .ground_heights()
            .and_then(|g| g.lock().ok().map(|guard| guard.frame_params()))
            .unwrap_or((false, 0.0, 0.0));
        let relief = EndureReliefFrame { is_active, datum_metres, rise_per_metre };
        Some(SurfaceProjection::from_frame(pres, &camera, self.width, self.height, self.pixels_per_point, relief))
    }

    /// Projects geographic `(lng, lat)` at ground level to screen device pixels `[screen_x, screen_y]`.
    pub fn project_coordinate(&self, lng: f64, lat: f64) -> Option<[f32; 2]> {
        self.project_coordinate_at_altitude(lng, lat, 0.0)
    }

    /// Projects geographic `(lng, lat)` at `altitude_m` metres above local ground to device pixels `[screen_x, screen_y]`.
    pub fn project_coordinate_at_altitude(&self, lng: f64, lat: f64, altitude_m: f64) -> Option<[f32; 2]> {
        let proj = self.current_surface_projection()?;
        let ground_m = if proj.relief.is_active { self.flat_tiles.elevation(lng, lat) } else { None };
        proj.project_coordinate_above_ground(lng, lat, ground_m, altitude_m)
    }

    /// Unprojects device screen pixels `(screen_x, screen_y)` back to geographic `[lng, lat]` degrees.
    pub fn unproject_point(&self, screen_x: f32, screen_y: f32) -> Option<[f64; 2]> {
        self.current_surface_projection()?.unproject_point(screen_x, screen_y)
    }

    /// Snapshot of the current camera state (alias matching Core/Swift host API).
    pub fn camera_state_snapshot(&self) -> CameraSnapshot {
        self.camera_snapshot()
    }

    /// Smoothly flies (or snaps when `duration_sec <= 0`) to frame the geographic bounding box
    /// within the padded viewport, capped at `max_zoom`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_bounds(
        &mut self,
        south_lat: f64,
        west_lng: f64,
        north_lat: f64,
        east_lng: f64,
        pad_top: f32,
        pad_left: f32,
        pad_bottom: f32,
        pad_right: f32,
        max_zoom: f64,
        duration_sec: f64,
    ) {
        let limit_deg = map_geo::projection::max_mercator_latitude().to_degrees();
        let s_lat = south_lat.min(north_lat).clamp(-limit_deg, limit_deg);
        let n_lat = north_lat.max(south_lat).clamp(-limit_deg, limit_deg);
        let sw = map_geo::projection::world_mercator(s_lat.to_radians(), west_lng.to_radians());
        let ne = map_geo::projection::world_mercator(n_lat.to_radians(), east_lng.to_radians());
        let dx = if west_lng <= east_lng {
            (ne[0] - sw[0]).abs()
        } else {
            ((east_lng + 360.0 - west_lng) / 360.0).clamp(0.0, 1.0)
        };
        let dy = (sw[1] - ne[1]).abs();
        let center_x = map_geo::projection::wrap_normalized_world_x(sw[0] + dx * 0.5);
        let center_y = ((sw[1] + ne[1]) * 0.5).clamp(0.0, 1.0);

        let draw_w = f64::from(self.width.max(1));
        let draw_h = f64::from(self.height.max(1));
        let ppp = self.pixels_per_point.max(0.1);
        let pad_l = f64::from(pad_left.max(0.0)) * ppp;
        let pad_r = f64::from(pad_right.max(0.0)) * ppp;
        let pad_t = f64::from(pad_top.max(0.0)) * ppp;
        let pad_b = f64::from(pad_bottom.max(0.0)) * ppp;
        let usable_w_frac = ((draw_w - pad_l - pad_r) / draw_w).clamp(0.05, 1.0);
        let usable_h_frac = ((draw_h - pad_t - pad_b) / draw_h).clamp(0.05, 1.0);
        let aspect = draw_w / draw_h;

        let min_z = self.camera_settings.minimum_zoom;
        let max_z = max_zoom.clamp(min_z, self.camera_settings.maximum_zoom);
        let target_zoom = if dx < 1e-12 && dy < 1e-12 {
            max_z
        } else {
            let half_tan = (RenderCamera::VERTICAL_FOV_RADIANS * 0.5).tan();
            let mut lo = min_z;
            let mut hi = max_z;
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                let probe = CameraState::new([center_x, center_y], mid, 0.0, 0.0);
                let pres = map_camera::Presentation::resolve(&probe, &self.settings.presentation, None);
                let (eye, _) = RenderCamera::pose(&probe, pres.transition);
                let dist = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt().max(1e-6);
                let vis_h = 2.0 * dist * half_tan;
                let vis_w = vis_h * aspect;
                let map_size = pres.flat.render_map_size;
                if dx * map_size <= vis_w * usable_w_frac && dy * map_size <= vis_h * usable_h_frac {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };

        let probe = CameraState::new([center_x, center_y], target_zoom, 0.0, 0.0);
        let pres = map_camera::Presentation::resolve(&probe, &self.settings.presentation, None);
        let (eye, _) = RenderCamera::pose(&probe, pres.transition);
        let dist = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt().max(1e-6);
        let vis_h = 2.0 * dist * (RenderCamera::VERTICAL_FOV_RADIANS * 0.5).tan();
        let vis_w = vis_h * aspect;
        let map_size = pres.flat.render_map_size.max(1e-12);
        let offset_x_norm = ((pad_r - pad_l) * 0.5 / draw_w) * (vis_w / map_size);
        let offset_y_norm = ((pad_b - pad_t) * 0.5 / draw_h) * (vis_h / map_size);
        let final_x = map_geo::projection::wrap_normalized_world_x(center_x + offset_x_norm);
        let final_y = (center_y + offset_y_norm).clamp(0.0, 1.0);
        let final_lat = map_geo::projection::latitude_from_normalized_world_y(final_y).to_degrees();
        let final_lon = map_geo::projection::longitude_from_normalized_world_x(final_x).to_degrees();

        if duration_sec <= 0.0 {
            let _ = self.set_camera_position(final_lat, final_lon, target_zoom, 0.0, 0.0);
        } else {
            let now = self.time_seconds();
            let _ = self.fly_to(final_lat, final_lon, target_zoom, 0.0, 0.0, duration_sec, None, FlightAltitude::Direct, now);
        }
    }

    /// Overrides the vector tile URL template (`{z}`, `{x}`, `{y}`) and maximum zoom at runtime.
    pub fn set_tile_addresses(&mut self, template: impl Into<String>, max_zoom: u8) {
        let loc = TileArchiveLocation::Addresses { template: template.into(), max_zoom };
        self.map_settings.tile_source = loc.clone();
        self.tile_source.0 = loc;
        self.map_settings.style = self.style.clone();
        self.map_settings.labels = self.label_settings.clone();
        let loader = self.tile_host_settings.loader(&self.map_settings, self.tile_text_layout.clone(), self.tile_maker.clone());
        self.flat_tiles.set_loader(loader);
        self.settings.maximum_zoom_level = i32::from(max_zoom);
    }

    /// Configures and enables a Terrarium terrain tile source (`{z}`, `{x}`, `{y}`) for 3D ground relief.
    pub fn set_terrain_source(&mut self, template: impl Into<String>, max_zoom: u8) {
        self.map_settings.ground_relief.is_enabled = true;
        self.map_settings.ground_relief.source.tile_url_template = template.into();
        self.map_settings.ground_relief.source.encoding = crate::relief::settings::GroundReliefEncoding::Terrarium;
        self.map_settings.ground_relief.displacement_maximum_zoom = i32::from(max_zoom);
        self.map_settings.ground_relief.camera_terrain_zoom = self.map_settings.ground_relief.camera_terrain_zoom.min(i32::from(max_zoom));
        self.map_settings.ground_relief.collapse_zoom = f64::INFINITY;
        if let Err(error) = self.flat_tiles.set_ground_relief(self.output.pass(), &self.map_settings) {
            log::error!("set_terrain_source failed: {error}");
        }
    }

    /// Enables or disables 3D ground relief rendering.
    pub fn set_ground_relief_enabled(&mut self, enabled: bool) {
        self.map_settings.ground_relief.is_enabled = enabled;
        if let Err(error) = self.flat_tiles.set_ground_relief(self.output.pass(), &self.map_settings) {
            log::error!("set_ground_relief_enabled failed: {error}");
        }
    }

    /// Enables or disables Data Saver mode (skips speculative around-tile prefetching; visible tiles unaffected).
    pub fn set_save_data(&mut self, enabled: bool) {
        self.flat_tiles.set_save_data(enabled);
    }

    /// Bilinearly samples terrain elevation in metres at `(lng, lat)` from resident ground relief tiles.
    pub fn elevation(&self, lng: f64, lat: f64) -> Option<f64> {
        self.flat_tiles.elevation(lng, lat)
    }

    /// Monotonically incremented whenever any new ground relief tile finishes loading or welds.
    pub fn relief_revision(&self) -> u64 {
        self.flat_tiles.relief_revision()
    }

    /// Enables or disables directional shadow mapping.
    pub fn set_shadows_enabled(&mut self, enabled: bool) {
        self.scene.shadows.is_enabled = enabled;
    }

    /// Whether directional shadow mapping is enabled.
    pub fn shadows_enabled(&self) -> bool {
        self.scene.shadows.is_enabled
    }

    /// Enables or disables automatic low-zoom 3D globe presentation.
    pub fn set_globe_enabled(&mut self, enabled: bool) {
        self.settings.presentation.is_globe_enabled = enabled;
        self.horizon.set_presentation(self.settings.presentation);
    }

    /// Hot-swaps the active map style, scene colors, and labels to a built-in Endure `.imstyle` preset.
    pub fn set_endure_style_preset(&mut self, preset: EndureStylePreset) {
        let bytes = endure_style_bytes(preset);
        let settings = MapSettings::from_style_file(&bytes, "en").expect("built-in EndureStylePreset is always valid");
        self.set_map_style(settings.style);
        self.set_scene_settings(settings.scene);
        self.set_label_settings(settings.labels);
        if let Some(labels) = &mut self.screen_labels {
            labels.set_base_settings(settings.label_base);
        }
    }

    /// Total resident GPU memory bytes across all Endure subsystems.
    pub fn endure_gpu_bytes(&self) -> u64 {
        self.endure.as_ref().map_or(0, EndureWorldSubsystem::gpu_bytes)
    }

    /// Resident GPU memory bytes for procedural buildings + textures + ground water.
    pub fn building_and_water_gpu_bytes(&self) -> u64 {
        self.endure.as_ref().map_or(0, EndureWorldSubsystem::building_and_water_gpu_bytes)
    }

    /// Structured per-category GPU telemetry serialized as camelCase JSON.
    pub fn endure_gpu_stats_json(&self) -> String {
        let basemap_tiles = self.flat_tiles.stats().resident as u32;
        let stats = self
            .endure
            .as_ref()
            .map_or_else(
                || EndureGpuStats { tile_count: basemap_tiles, frame_count: self.frame_number, ..EndureGpuStats::default() },
                |e| e.gpu_stats(basemap_tiles, self.frame_number),
            );
        serde_json::to_string(&stats).unwrap_or_else(|_| "{}".to_owned())
    }

    /// Number of archive/landmark model tiles drawn in the last frame.
    pub fn model_tile_drawn_count(&self) -> u32 {
        self.model_tiles.as_ref().map_or(0, |t| t.stats().drawn as u32)
    }

    /// Number of instanced environmental props drawn in the last frame.
    pub fn endure_drawn_instanced_prop_count(&self) -> u32 {
        self.endure.as_ref().map_or(0, EndureWorldSubsystem::drawn_prop_count)
    }

    /// Number of instanced prop/tree triangles drawn in the last frame (LOD0 vs LOD1 `_lod1`).
    pub fn endure_drawn_instanced_triangle_count(&self) -> u64 {
        self.endure.as_ref().map_or(0, EndureWorldSubsystem::drawn_instanced_triangle_count)
    }

    /// Cumulative static tile-prop quarter buffer builds/rebuilds (0 per-frame rebuilds in steady state).
    pub fn endure_instanced_batch_rebuilds_total(&self) -> u64 {
        self.endure.as_ref().map_or(0, EndureWorldSubsystem::instanced_batch_rebuilds_total)
    }

    /// Number of unique content-hash deduplicated GPU textures shared by registered instanced prop meshes.
    pub fn endure_shared_instanced_texture_count(&self) -> u32 {
        self.endure.as_ref().map_or(0, EndureWorldSubsystem::shared_instanced_texture_count)
    }

    /// Total instanced prop/tree instances currently suppressed by procedural, kit, or archive
    /// building clearance across all resident batches (static tile-prop + non-tile).
    pub fn endure_rejected_by_building_clearance_count(&self) -> u32 {
        self.endure.as_ref().map_or(0, EndureWorldSubsystem::rejected_by_building_clearance_count)
    }

    /// Returns `true` when ambient animated effects (water, weather, wind sway, routes, location pulse) are active.
    pub fn has_ambient_animation(&self) -> bool {
        self.endure.as_ref().is_some_and(EndureWorldSubsystem::has_ambient_animation)
    }

    /// Returns `true` when ambient animation or camera/label/building fades require continuous redraws.
    pub fn needs_continuous_redraw(&self) -> bool {
        self.has_ambient_animation() || self.is_fading() || self.is_flying() || self.is_following_path()
    }

    /// All unique OSM building IDs currently replaced by loaded model-archive tiles.
    pub fn model_archive_replaced_osm_ids(&self) -> Vec<u64> {
        self.flat_tiles.replaced_buildings().lock().expect("the replaced buildings").all_model_archive_osm_ids()
    }

    /// Explicitly marks tiles `(z, x, y)` as procedurally covered to hide plain extruded basemap buildings.
    pub fn set_procedural_covered_tiles(&mut self, tiles: Vec<(i32, i32, i32)>) {
        if let Ok(endure) = self.ensure_endure() {
            endure.set_procedural_covered_tiles(tiles);
        }
    }

    /// Sets the highlighted procedural building seed (`0.0` clears highlight).
    pub fn set_highlighted_building_seed(&mut self, seed: f32) {
        self.endure_env.highlight_seed = seed;
        if let Some(endure) = &mut self.endure {
            endure.set_highlighted_building_seed(seed);
        }
    }

    /// Currently highlighted procedural building seed (`0.0` = none).
    pub fn highlighted_building_seed(&self) -> f32 {
        self.endure_env.highlight_seed
    }

    /// Total GPU frames rendered on this engine instance.
    pub fn frame_count(&self) -> u64 {
        self.frame_number
    }

    /// Returns the active GPU backend identifier (`"vulkan"`).
    pub fn backend_name(&self) -> &'static str {
        "vulkan"
    }

    /// Returns `true` when a live surface or offscreen target is attached (not parked via `leave_window`).
    pub fn is_surface_attached(&self) -> bool {
        !self.output.is_parked()
    }

    /// Releases all dynamic Endure GPU resources (buildings, kits, props, water, weather, overlays).
    pub fn clear_endure_resources(&mut self) {
        if let Some(endure) = &mut self.endure {
            endure.clear();
        }
    }

    /// The pin the last frame drew at a point, in points from the top left as the gestures are: what a tap there finds.
    pub fn pin_at(&self, x: f64, y: f64) -> Option<u64> {
        self.pins.as_ref()?.pin_at(x * self.pixels_per_point, y * self.pixels_per_point, self.height)
    }

    /// The coordinate under a point of the view, in points from its top
    /// left: latitude and longitude, degrees, by the frame last drawn, on
    /// the plane, the globe and the unroll alike. With the ground relief on,
    /// the place is the one on the ground's base plane and not on the risen
    /// ground, so under a tilted camera it is off by the parallax of the
    /// height there, as the Swift engine has it. `None` where the point is
    /// not on the map (off the globe's disc, above a tilted map's
    /// horizon), and before the first frame.
    pub fn coordinate_at(&self, x: f64, y: f64) -> Option<[f64; 2]> {
        self.projection.as_ref()?.coordinate_at(x * self.pixels_per_point, y * self.pixels_per_point)
    }

    /// The point of the view a coordinate is drawn at, in points from its
    /// top left, by the frame last drawn: `None` on the far side of the
    /// globe and behind the camera. A point outside the view is still a
    /// point: the place is on the map and off the screen.
    pub fn point_for(&self, latitude: f64, longitude: f64) -> Option<[f64; 2]> {
        let [x, y] = self.projection.as_ref()?.point_for(latitude, longitude)?;
        Some([x / self.pixels_per_point, y / self.pixels_per_point])
    }

    /// The places the host keeps views of its own over, annotations:
    /// latitudes and longitudes in degrees, one after the other. The
    /// engine draws nothing for them: `annotation_points` says where each
    /// stands in the frame last drawn.
    pub fn set_annotations(&mut self, coordinates: &[[f64; 2]]) {
        self.annotations = coordinates.iter().map(|&coordinate| ProjectionBasis::new(coordinate)).collect();
    }

    /// Where each annotation stands in the frame last drawn, written into
    /// `points` three numbers a place: its point of the view, in points
    /// from the top left, and how much of it the globe's horizon leaves,
    /// zero on the far side of the planet and behind the camera. The
    /// projection is the frame's own, the one its pins were drawn by.
    pub fn annotation_points(&self, points: &mut Vec<f32>) {
        points.clear();
        let Some(projection) = &self.projection else { return };
        let (height, scale) = (self.height as f32, self.pixels_per_point as f32);
        points.extend(self.annotations.iter().flat_map(|basis| match projection.project(basis) {
            Some(([x, y], alpha)) => [x / scale, (height - y) / scale, alpha],
            None => [0.0; 3],
        }));
    }

    /// The frames' clock now, seconds.
    fn time_seconds(&self) -> f64 {
        self.fixed_time.unwrap_or_else(|| self.started.elapsed().as_secs_f64())
    }

    /// Draws the map in `style` from now on: the built-in style with a
    /// theme, over the one of the style file (a modifier of the host's
    /// code). The tiles on screen stay until the ones in the new style
    /// land, so the map never stands blank, and the host draws frames while
    /// `is_loading` says so. The air is the scene's (`set_scene_settings`).
    pub fn set_map_style(&mut self, style: ProtomapsBasemapMapStyle) {
        if style == self.style {
            return;
        }
        self.flat_tiles.set_style(style.clone());
        self.palette = crate::tiles::subsystem::style_palette(&style);
        let opacity = crate::tiles::loader::label_opacity(&style);
        if let Some(labels) = &mut self.screen_labels {
            labels.set_label_opacity(opacity.clone());
        }
        if let Some(labels) = &mut self.surface_labels {
            labels.set_label_opacity(opacity);
        }
        self.base_colors = base_colors(&style);
        self.style = style;
    }

    /// The style the map is drawn in.
    pub fn map_style(&self) -> &ProtomapsBasemapMapStyle {
        &self.style
    }

    /// The labels from now on (the style file's `labels`): whether they
    /// show, whether the tiles carry them, their language and their
    /// fallback. Showing them or not applies at once and parses nothing:
    /// off, the label subsystems are skipped. The rest is baked into the
    /// prepared tiles, so the tiles are parsed again; the ones on screen
    /// stay until the new ones land, and the host draws frames while
    /// `is_loading` says so. Nothing happens when the settings are the
    /// ones the tiles have.
    pub fn set_label_settings(&mut self, settings: LabelSettings) {
        self.flat_tiles.set_label_settings(LabelSettings { is_enabled: true, ..settings.clone() });
        self.label_settings = settings;
    }

    /// Whether the labels are drawn: shown, and in the tiles.
    fn draws_labels(&self) -> bool {
        self.label_settings.is_enabled && self.label_settings.is_prepared
    }

    /// The labels' settings.
    pub fn label_settings(&self) -> LabelSettings {
        self.label_settings.clone()
    }

    /// Draws the coverage over the map, each tile a square coloured by its zoom: the debug view of the tiles.
    pub fn set_coverage_grid_visible(&mut self, visible: bool) {
        self.show_coverage_grid = visible;
    }

    /// Paints the ground no tile covers in a colour of its own, the clear's,
    /// with no horizon backdrop under the tiles: the debug view of coverage
    /// gaps, which the map's colour otherwise hides as land. `None` restores
    /// the map's colour and the backdrop.
    pub fn set_uncovered_color(&mut self, color: Option<[f64; 4]>) {
        self.uncovered_color = color;
        self.flat_tiles.set_lays_backdrop(color.is_none());
    }

    /// Draws the far rings' tiles, or leaves them out: the debug measure of
    /// what their geometry costs, which the web draws as textures.
    pub fn set_far_rings_drawn(&mut self, drawn: bool) {
        self.flat_tiles.set_draws_far_rings(drawn);
    }

    /// Draws the far rings' ground from pictures of its tiles, as it does
    /// unless told otherwise, or from their geometry: the debug measure of
    /// what the pictures save.
    pub fn set_far_rings_pictured(&mut self, pictured: bool) {
        self.flat_tiles.set_pictures_far_rings(pictured);
    }

    /// Whether tiles are on their way: the host draws again until they land.
    pub fn is_loading(&self) -> bool {
        self.flat_tiles.is_loading()
            || self.tile_grid.as_ref().is_some_and(TileGridSubsystem::is_loading)
            || self.scene_models.as_ref().is_some_and(SceneModelsSubsystem::is_loading)
            || self.model_tiles.as_ref().is_some_and(ModelTilesSubsystem::is_loading)
            || self.app_layers.as_ref().is_some_and(LayersSubsystem::is_loading)
            || self.endure.as_ref().is_some_and(EndureWorldSubsystem::is_loading)
    }

    /// How many tiles the map asked for that are not in yet.
    pub fn pending_tiles(&self) -> usize {
        self.flat_tiles.pending()
    }

    /// The relief's terrain tiles the frames want that are still on their
    /// way: what a still or a video waits for beside the map's tiles (the
    /// Swift `pendingTerrainTiles` counter), 0 without the relief.
    pub fn pending_terrain_tiles(&self) -> usize {
        self.flat_tiles.pending_terrain_tiles()
    }

    /// Mountains or a plain around the point the camera looks at, as the
    /// last frame read it off the relief's heights. `None` while the map is
    /// off the terrain (the relief off, collapsed by the zoom, or the globe
    /// on screen) and while the terrain under the point is on its way the
    /// first time.
    pub fn terrain_surroundings(&self) -> Option<TerrainSurroundings> {
        self.flat_tiles.terrain_surroundings()
    }

    /// The reading of `terrain_surroundings` when it differs from the last
    /// one this handed out, and the first time it is asked (`Some(None)`
    /// for a map off the terrain), `None` with nothing new: the host asks
    /// after every frame and tells the app only of a change, as the Swift
    /// `onTerrainSurroundingsChange` does. The reading is rounded, so a
    /// change the app could not see is no change.
    pub fn take_terrain_surroundings_change(&mut self) -> Option<Option<TerrainSurroundings>> {
        let current = self.terrain_surroundings();
        if self.reported_terrain_surroundings == Some(current) {
            return None;
        }
        self.reported_terrain_surroundings = Some(current);
        Some(current)
    }

    /// Forgets what the host was told of the surroundings: the next
    /// `take_terrain_surroundings_change` hands out the reading whatever it
    /// is. For an app that starts listening.
    pub fn forget_reported_terrain_surroundings(&mut self) {
        self.reported_terrain_surroundings = None;
    }

    /// How long until a tile that could not be fetched may be asked for
    /// again, `None` with no tile waiting. The engine holds no timer: a
    /// host that draws on demand reads this after a frame that left
    /// nothing loading, and draws one frame when the time is up. Without
    /// it the tile is not asked for until the next gesture, and the map
    /// stands with its hole.
    pub fn retry_after(&mut self) -> Option<std::time::Duration> {
        // The models' files and the model archive's tiles wait out their pauses too.
        let models = self.scene_models.as_ref().and_then(SceneModelsSubsystem::retry_after);
        let model_tiles = self.model_tiles.as_ref().and_then(ModelTilesSubsystem::retry_after);
        [self.flat_tiles.retry_after(), models, model_tiles].into_iter().flatten().min()
    }

    /// The network is back after being away, which the host hears from the
    /// system: the tiles whose request never reached a server are asked
    /// for by the next frame, without waiting out a pause that has grown
    /// to half a minute offline. Returns whether there were any, and the
    /// host draws a frame then.
    pub fn network_returned(&mut self) -> bool {
        let model_tiles = self.model_tiles.as_mut().is_some_and(ModelTilesSubsystem::network_returned);
        self.flat_tiles.network_returned() || model_tiles
    }

    /// Whether labels are fading in or out, buildings rising out of the
    /// ground, or pins moving: an animation, which the host draws at every vsync until it
    /// ends (not a little later, as it waits on loading tiles).
    pub fn is_fading(&self) -> bool {
        self.animated_zoom.is_settling() || self.pins.as_ref().is_some_and(PinsSubsystem::is_animating) || self.models_move() || self.flat_tiles.is_rising() || (self.draws_labels() && self.screen_labels.as_ref().is_some_and(ScreenLabelSubsystem::is_fading))
    }

    /// The drawable changed its size, in device pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        if (width.max(1), height.max(1)) != self.output.size()
            && let Err(error) = self.remake_output(width, height)
        {
            log::error!("the map was not resized: {error}");
        }
    }

    /// Makes the pictures again, and takes the size they came out with.
    fn remake_output(&mut self, width: u32, height: u32) -> Result<(), EngineError> {
        self.output.resize(width.max(1), height.max(1))?;
        (self.width, self.height) = self.output.size();
        Ok(())
    }

    pub fn camera_state(&self) -> CameraState {
        self.camera.camera_state()
    }

    /// The camera at a latitude and longitude in degrees, the bearing and the pitch in radians.
    pub fn set_camera_position(&mut self, latitude: f64, longitude: f64, zoom: f64, bearing: f64, pitch: f64) -> Result<(), EngineError> {
        self.cancel_animations();
        self.camera.set_camera_position(latitude, longitude, zoom, bearing, pitch).map_err(EngineError::Camera)?;
        self.constrain();
        self.animated_zoom.snap();
        self.camera_jumped = true;
        Ok(())
    }

    /// Holds the camera's angles within their limits at its zoom and on
    /// its surface: the bearing within the settings' reach from north,
    /// which on the globe opens with the zoom, and the pitch within its range.
    fn constrain(&mut self) {
        let state = self.camera.camera_state();
        let limit = self.motion.maximum_absolute_bearing_at(&state, self.is_spherical());
        let settings = self.camera_settings;
        self.camera.clamp_bearing(|bearing| map_camera::follow::constrained_bearing(bearing, limit));
        self.camera.clamp_pitch(|pitch| map_camera::follow::constrained_pitch(pitch, &settings, state.zoom));
    }

    /// A drag by a distance in points. It takes the camera from the pan inertia.
    pub fn pan(&mut self, delta_x: f64, delta_y: f64) {
        self.pan_inertia.cancel();
        self.pan_camera(delta_x, delta_y);
    }

    /// Over the relief the eye keeps its altitude and the zoom takes up
    /// the ground's rise and fall, never under the clearance
    /// (`CameraStateController::pan`, `relief::frame::CameraTerrain`).
    fn pan_camera(&mut self, delta_x: f64, delta_y: f64) {
        let scale = self.camera_settings.gesture_pan_translation_scale;
        let transition = self.transition();
        let terrain = self.flat_tiles.camera_terrain(self.camera.camera_state().zoom);
        let follow = terrain.as_ref().map(|terrain| terrain.follow(self.settings.presentation.globe_radius_scale));
        self.camera.pan(delta_x * scale, delta_y * scale, transition, follow.as_ref());
    }

    /// The drag ended with no fling: a cancelled touch, or a second finger.
    pub fn end_pan(&mut self) {
        self.camera.end_pan();
        self.pan_inertia.cancel();
    }

    /// The drag ended with the finger moving at a velocity, points per
    /// second, at `now`, seconds on the clock `advance_animations` is given.
    /// On the globe a fast enough release keeps it turning, slowing to a
    /// stop (the camera settings' `globe_pan_inertia_*`); the flat map stops
    /// where the finger left it, as on the web. True when the inertia
    /// started: the host draws frames while `advance_animations` says so.
    pub fn end_pan_with_velocity(&mut self, velocity_x: f64, velocity_y: f64, now: f64) -> bool {
        self.camera.end_pan();
        if !self.is_spherical() {
            self.pan_inertia.cancel();
            return false;
        }
        self.pan_inertia.start([velocity_x, velocity_y], now)
    }

    /// Whether the surface drawn is the sphere, the unroll included.
    fn is_spherical(&self) -> bool {
        map_camera::Presentation::resolve(&self.camera.camera_state(), &self.settings.presentation, None).surface_mode == map_camera::SurfaceMode::Spherical
    }

    /// A pinch by `scale` about a point of the view, in points from its top
    /// left: the map under the point stays under it.
    pub fn zoom_about(&mut self, scale: f64, focus_x: f64, focus_y: f64) {
        self.zoom_about_over(scale, focus_x, focus_y, true);
    }

    /// A zoom by `scale` about a point of the view. Over the relief, when
    /// `over_terrain`, the eye moves along its view ray and the zoom stops
    /// at the clearance (`CameraStateController::zoom_by_delta`), and the
    /// anchor's shift on the flat map is a move over the terrain
    /// (`set_center_world_mercator_over_terrain`), as the Swift engine's
    /// pinch. A double tap's target is worked out on the plane, as the
    /// Swift engine's is.
    fn zoom_about_over(&mut self, scale: f64, focus_x: f64, focus_y: f64, over_terrain: bool) {
        if !scale.is_finite() || scale <= 0.0 {
            return;
        }
        self.pan_inertia.cancel();
        let before = self.camera.camera_state();
        let transition = self.transition();
        let globe_radius_scale = self.settings.presentation.globe_radius_scale;
        let terrain = self.flat_tiles.camera_terrain(before.zoom).filter(|_| over_terrain);
        let follow = terrain.as_ref().map(|terrain| terrain.follow(globe_radius_scale));
        self.camera.zoom_by_delta(scale.log2(), follow.as_ref());
        self.constrain();
        let after = self.camera.camera_state();
        let center = zoom_anchor_center(&ZoomAnchorInput {
            anchor_point: [focus_x, focus_y],
            viewport_size: [self.width as f64 / self.pixels_per_point, self.height as f64 / self.pixels_per_point],
            center_world_mercator: before.center_world_mercator,
            zoom_before: before.zoom,
            zoom_after: after.zoom,
            bearing: before.bearing,
            transition_before: transition,
            transition_after: self.transition(),
            globe_radius_scale: self.settings.presentation.globe_radius_scale,
            anchor_factor: self.motion.zoom_anchor_factor,
            center_offset: self.camera_padding.center_offset(),
        });
        if self.transition() >= 1.0 {
            let terrain = self.flat_tiles.camera_terrain(after.zoom).filter(|_| over_terrain);
            let follow = terrain.as_ref().map(|terrain| terrain.follow(globe_radius_scale));
            self.camera.set_center_world_mercator_over_terrain(center, follow.as_ref());
        } else {
            self.camera.set_center_world_mercator(center);
        }
    }

    /// A turn of the map by an angle, radians.
    pub fn rotate(&mut self, delta: f64) {
        self.pan_inertia.cancel();
        self.bearing_follow.cancel();
        self.camera.rotate_yaw(delta);
        self.constrain();
    }

    /// A two-finger turn by the fingers' angle, radians, clockwise on screen
    /// positive: the map turns with them by the settings'
    /// `rotation_gesture_sensitivity`.
    pub fn rotate_by_gesture(&mut self, angle: f64) {
        self.rotate(angle * self.gestures.rotation_gesture_sensitivity);
    }

    /// A double tap at a point of the view, in points from its top left:
    /// the camera flies [`DOUBLE_TAP_ZOOM_DELTA`] levels in toward it over
    /// [`DOUBLE_TAP_FLIGHT_DURATION`] seconds from `now`, in seconds, and
    /// lands with the map under the point still under it. False when there
    /// is nowhere to fly, at the deepest zoom.
    pub fn double_tap_zoom(&mut self, x: f64, y: f64, now: f64) -> bool {
        if !self.gestures.is_double_tap_zoom_enabled {
            return false;
        }
        let start = self.camera.camera_state();
        self.zoom_about_over(DOUBLE_TAP_ZOOM_DELTA.exp2(), x, y, false);
        let target = self.camera.camera_state();
        self.camera.set_camera_state(start);
        self.flight_landing = None;
        self.flight.start(start, target, DOUBLE_TAP_FLIGHT_DURATION, FlightRoute::MercatorShortestPath, FlightAltitude::Direct, now)
    }

    /// A flight of the camera to a latitude and longitude in degrees, the
    /// bearing and the pitch in radians, over `duration` seconds from
    /// `now`, in seconds on the clock `advance_animations` is given. With
    /// no `route` the flight takes the great circle on the globe, and
    /// where it starts or lands below the zoom the globe unrolls at, and
    /// the straight line of the plane otherwise. False when the camera is
    /// there already: nothing flies.
    #[allow(clippy::too_many_arguments)]
    pub fn fly_to(&mut self, latitude: f64, longitude: f64, zoom: f64, bearing: f64, pitch: f64, duration: f64, route: Option<FlightRoute>, altitude: FlightAltitude, now: f64) -> Result<bool, EngineError> {
        self.cancel_animations();
        let start = self.camera.camera_state();
        let was_spherical = self.is_spherical();
        // Where the camera would stand, within its ranges and bounds.
        self.camera.set_camera_position(latitude, longitude, zoom, bearing, pitch).map_err(EngineError::Camera)?;
        self.constrain();
        let target = self.camera.camera_state();
        self.camera.set_camera_state(start);
        let route = route.unwrap_or(if was_spherical || start.zoom.min(target.zoom) < self.settings.presentation.automatic_transition_start_zoom { FlightRoute::GreatCircle } else { FlightRoute::MercatorShortestPath });
        let flies = self.flight.start(start, target, duration, route, altitude, now);
        self.flight_landing = flies.then_some(target);
        Ok(flies)
    }

    /// The camera's padding as the frames draw it: the settings' own, or
    /// the one the host's code last set or flew to, a flight's of the moment.
    pub fn camera_padding(&self) -> CameraPadding {
        self.camera_padding
    }

    /// Puts the camera's padding at once. A flight of the padding ends.
    pub fn set_camera_padding(&mut self, padding: CameraPadding) {
        self.padding_flight = None;
        self.camera_padding = padding;
    }

    /// Eases the camera's padding to another over `duration` seconds from
    /// `now`, on the curve a flight of the camera eases by, so the two
    /// started together move as one. Call it after `fly_to`, which stops
    /// what flew before. False when the padding is there already, and one
    /// of no duration is taken at once.
    pub fn fly_camera_padding(&mut self, padding: CameraPadding, duration: f64, now: f64) -> bool {
        self.padding_flight = None;
        if padding == self.camera_padding {
            return false;
        }
        if duration.is_nan() || duration <= 0.0 {
            self.camera_padding = padding;
            return false;
        }
        self.padding_flight = Some(PaddingFlight { start: self.camera_padding, target: padding, start_time: now, duration });
        true
    }

    /// Travels the camera along `path`, latitudes and longitudes in
    /// degrees joined by great circles, over `duration` seconds from
    /// `now`, in seconds on the clock `advance_animations` is given
    /// (`ImmersiveMapCameraController.follow`). It takes the camera from a
    /// flight and from the inertia, and a gesture takes it from the
    /// travel. False for a path that goes nowhere. A travel of no
    /// duration puts the camera at the path's end at once.
    pub fn follow_path(&mut self, path: &[[f64; 2]], duration: f64, curve: PathCurve, options: FollowOptions, now: f64) -> bool {
        let Some(metrics) = PathMetrics::new(path) else { return false };
        self.cancel_animations();
        if duration.is_nan() || duration <= 0.0 {
            let state = crate::camera_follow::stepped(self.camera.camera_state(), &metrics, 1.0, 1.0, &options);
            self.camera.set_camera_state(state);
            self.constrain();
            self.animated_zoom.snap();
        } else {
            self.path_follow.start(metrics, duration, curve, options, now);
        }
        true
    }

    /// Whether the camera travels along a path: one that no longer does has run out, or was stopped.
    pub fn is_following_path(&self) -> bool {
        self.path_follow.is_active()
    }

    /// Whether the camera is in a flight: one that is no longer has landed, or was stopped.
    pub fn is_flying(&self) -> bool {
        self.flight.is_active() || self.padding_flight.is_some()
    }

    /// Moves the camera's animations to `now`, in seconds on the clock
    /// their start was given: the follows of the tilt and the turn, the
    /// fling's inertia, the flight, and last the pulls of the elastic
    /// bounds and of the upright globe, which act on the camera the others
    /// left this frame. True while one goes on: the host draws another frame.
    pub fn advance_animations(&mut self, now: f64) -> bool {
        let mut goes_on = false;
        // A flight has the whole camera, its angles too.
        if self.flight.is_active() {
            self.pitch_follow.cancel();
            self.bearing_follow.cancel();
        }
        if self.pitch_follow.is_active() {
            let pitch = self.camera.camera_state().pitch;
            let next = self.pitch_follow.advance(pitch, now, std::f64::consts::PI);
            if next != pitch {
                self.camera.set_pitch(next);
                self.constrain();
            }
            goes_on |= self.pitch_follow.is_active();
        }
        if self.bearing_follow.is_active() {
            let state = self.camera.camera_state();
            let limit = self.motion.maximum_absolute_bearing_at(&state, self.is_spherical()).unwrap_or(std::f64::consts::PI);
            let next = self.bearing_follow.advance(state.bearing, now, limit);
            if next != state.bearing {
                self.camera.set_bearing(next);
                self.constrain();
            }
            goes_on |= self.bearing_follow.is_active();
        }
        if self.pan_inertia.is_active() {
            // The plane has no inertia: an unroll into it stops the turn.
            if self.is_spherical() {
                let step = self.pan_inertia.advance(now);
                if step.translation != [0.0, 0.0] {
                    self.pan_camera(step.translation[0], step.translation[1]);
                }
                goes_on |= step.is_active;
            } else {
                self.pan_inertia.cancel();
            }
        }
        // The camera is read back every frame, so an angle the limits held is taken as it is and not fought.
        if let Some(step) = self.path_follow.advance(self.camera.camera_state(), now) {
            self.camera.set_camera_state(step.state);
            self.constrain();
            goes_on |= !step.did_finish;
        }
        if let Some(step) = self.flight.advance(now) {
            let landing = if step.did_finish { self.flight_landing.take() } else { None };
            self.camera.set_camera_state(landing.unwrap_or(step.camera_state));
            self.constrain();
            self.animated_zoom.snap();
            goes_on |= !step.did_finish;
        }
        if let Some(flight) = self.padding_flight {
            let progress = ((now - flight.start_time) / flight.duration).clamp(0.0, 1.0);
            self.camera_padding = flight.start.interpolated(&flight.target, map_camera::flight::ease_in_out_cubic(progress));
            if progress >= 1.0 {
                self.camera_padding = flight.target;
                self.padding_flight = None;
            } else {
                goes_on = true;
            }
        }
        goes_on |= self.advance_pulls(now);
        goes_on
    }

    /// One frame of the pulls, gestures included, so each reads as a
    /// steady force a drag works against: zooming out straightens the
    /// globe while the pinch is still under way. A flight has the camera
    /// outright, and the pulls wait for it to land.
    fn advance_pulls(&mut self, now: f64) -> bool {
        if self.flight.is_active() {
            self.bounds_pull_tick = None;
            self.upright_pull_tick = None;
            return false;
        }
        // The frame gap is capped as the inertia's is: a hitch does not snap the camera back in one step.
        let since = |last: Option<f64>| last.map_or(0.0, |last| map_camera::follow::clamped_delta_time(now - last));
        let returns = self.camera.advance_bounds_pull(since(self.bounds_pull_tick));
        self.bounds_pull_tick = returns.then_some(now);
        let state = self.camera.camera_state();
        let Some(window) = self.motion.upright_window(&state, self.is_spherical(), &self.camera_settings) else {
            self.upright_pull_tick = None;
            return returns;
        };
        let step = window.step(state.bearing, state.pitch, since(self.upright_pull_tick));
        // A follow whose target was set under a wider window would hold
        // the angle against the pull for good: the pull takes the angle.
        if step.bearing != state.bearing {
            self.bearing_follow.cancel();
            self.camera.set_bearing(step.bearing);
        }
        if step.pitch != state.pitch {
            self.pitch_follow.cancel();
            self.camera.set_pitch(step.pitch);
        }
        self.upright_pull_tick = step.is_pulling.then_some(now);
        returns || step.is_pulling
    }

    /// Stops the camera's animations where they are: a gesture takes the camera.
    pub fn cancel_animations(&mut self) {
        // The padding stays where its flight left it.
        self.padding_flight = None;
        self.path_follow.cancel();
        self.flight.cancel();
        self.flight_landing = None;
        self.pan_inertia.cancel();
        self.pitch_follow.cancel();
        self.bearing_follow.cancel();
    }

    /// A tilt of the camera by an angle, radians, within the settings' range, at once.
    pub fn tilt(&mut self, delta: f64) {
        self.pan_inertia.cancel();
        self.pitch_follow.cancel();
        let pitch = self.camera.camera_state().pitch;
        self.camera.set_pitch(pitch + delta);
        self.constrain();
    }

    /// The bearing and the pitch a control asks for, radians: the camera
    /// eases to them by the settings' follows from `now`, in seconds on
    /// the clock `advance_animations` is given, and takes them at once
    /// with a follow off. It takes the camera from a flight.
    pub fn set_angle_target(&mut self, bearing: f64, pitch: f64, now: f64) {
        self.path_follow.cancel();
        self.flight.cancel();
        self.flight_landing = None;
        let state = self.camera.camera_state();
        let is_spherical = self.is_spherical();
        let window = self.motion.upright_window(&state, is_spherical, &self.camera_settings);
        let limit = self.motion.maximum_absolute_bearing_at(&state, is_spherical).unwrap_or(std::f64::consts::PI).min(window.map_or(std::f64::consts::PI, |window| window.maximum_absolute_bearing));
        let bearing = bearing.clamp(-limit, limit);
        if !self.bearing_follow.retarget(bearing, now) {
            self.camera.set_bearing(bearing);
            self.constrain();
        }
        self.set_pitch_target(pitch, now);
    }

    /// The pitch the camera eases to from `now`, within its range and no
    /// further than the globe's upright pull allows: beyond that it would
    /// only be pulled back.
    fn set_pitch_target(&mut self, pitch: f64, now: f64) {
        let state = self.camera.camera_state();
        let window = self.motion.upright_window(&state, self.is_spherical(), &self.camera_settings);
        let ceiling = self.camera_settings.maximum_reachable_pitch(state.zoom).max(0.0);
        let floor = self.camera_settings.minimum_pitch.max(0.0).min(ceiling);
        let target = pitch.max(floor).min(ceiling.min(window.map_or(f64::INFINITY, |window| window.maximum_pitch)));
        if !self.pitch_follow.retarget(target, now) {
            self.camera.set_pitch(target);
            self.constrain();
        }
    }

    /// A two-finger tilt drag by a vertical distance in points, down
    /// tilting further: the view's full height sweeps the reachable pitch
    /// the settings' `tilt_gesture_sensitivity` times over, as on the other
    /// ports. The camera eases to the new pitch by the settings' pitch
    /// follow from `now`, in seconds on the clock `advance_animations` is
    /// given. The step is added to the pitch the follow is still heading
    /// to, so none of the drag is lost to the follow's lag, as on the web.
    pub fn tilt_by_drag(&mut self, translation_y: f64, now: f64) {
        self.pan_inertia.cancel();
        let state = self.camera.camera_state();
        let maximum_pitch = self.camera_settings.maximum_reachable_pitch(state.zoom);
        let view_height = self.height as f64 / self.pixels_per_point;
        let base = self.pitch_follow.pending_target().unwrap_or(state.pitch);
        self.set_pitch_target(base + tilt_drag_pitch_delta(translation_y, view_height, maximum_pitch, self.gestures.tilt_gesture_sensitivity), now);
    }

    /// The debug panel the host draws over the map, as the style file states it.
    pub fn debug_settings(&self) -> crate::settings::DebugSettings {
        self.debug
    }

    /// The zoom the frame's tiles are planned by: the camera's, eased.
    pub fn planning_zoom(&self) -> f64 {
        self.camera.planning_zoom()
    }

    /// Whether and how long the host keeps the engine of a map with no window, as the style file states it.
    pub fn view_reuse_settings(&self) -> crate::settings::ViewReuseSettings {
        self.view_reuse
    }

    /// Lets go of the window, which is going away. The engine keeps all
    /// it drew with, the tiles in memory among them, and draws no frame
    /// until `set_window` gives it another.
    #[cfg(target_os = "android")]
    pub fn leave_window(&mut self) {
        self.output.leave_window();
    }

    /// Draws into another window from now on, `width` by `height` pixels.
    /// False when the engine cannot: the host makes one anew.
    ///
    /// # Safety
    /// `window` is a live native window, and the caller keeps it longer than the engine draws to it.
    #[cfg(target_os = "android")]
    pub unsafe fn set_window(&mut self, window: *mut std::ffi::c_void, width: u32, height: u32) -> bool {
        // Safety: the caller's word.
        match unsafe { self.output.set_window(window.cast(), width.max(1), height.max(1)) } {
            Ok(true) => {
                (self.width, self.height) = self.output.size();
                true
            }
            Ok(false) => false,
            Err(error) => {
                log::error!("the map was not given its new window: {error}");
                false
            }
        }
    }

    /// How often the host draws, as the style file states it.
    pub fn render_loop_settings(&self) -> RenderLoopSettings {
        self.render_loop
    }

    /// Whether the frames to come are the labels' fades alone, or the
    /// buildings' rise, with the camera at rest: the host may draw them at
    /// the fades' own rate (`RenderLoopSettings::label_fade_frames_per_second`).
    /// The pins' moves and the zoom's settling want every frame.
    pub fn is_fading_slowly(&self) -> bool {
        self.is_fading() && !self.animated_zoom.is_settling() && !self.pins.as_ref().is_some_and(PinsSubsystem::is_animating) && !self.models_move() && !self.flat_tiles.is_rising()
    }

    /// Whether a model of the app moves, or a tile of the model archive comes up out of the ground.
    fn models_move(&self) -> bool {
        self.scene_models.as_ref().is_some_and(SceneModelsSubsystem::is_animating) || self.model_tiles.as_ref().is_some_and(ModelTilesSubsystem::is_rising)
    }

    /// A drag in the zoom zone, the bottom trailing corner of the view,
    /// by a vertical distance in points at a velocity in points a second,
    /// in a zone `zone_height` points high: up zooms in, about the
    /// centre of the view (`drag_zoom_delta`).
    pub fn zoom_by_zone_drag(&mut self, translation_y: f64, velocity_y: f64, zone_height: f64) {
        self.pan_inertia.cancel();
        let delta = drag_zoom_delta(translation_y, velocity_y, zone_height, self.gestures.drag_zoom_factor, self.gestures.drag_zoom_velocity_factor, self.gestures.drag_zoom_velocity_limit);
        if delta != 0.0 {
            let terrain = self.flat_tiles.camera_terrain(self.camera.camera_state().zoom);
            let follow = terrain.as_ref().map(|terrain| terrain.follow(self.settings.presentation.globe_radius_scale));
            self.camera.zoom_by_delta(delta, follow.as_ref());
            self.constrain();
        }
    }

    /// A drag in the pitch zone, the bottom leading corner of the view,
    /// by a vertical distance in points in a zone `zone_height` points
    /// high: down tilts further, the whole height sweeping the pitch from
    /// its least to its most. The camera eases to the new pitch from
    /// `now`, as a two-finger tilt does.
    pub fn tilt_by_zone_drag(&mut self, translation_y: f64, zone_height: f64, now: f64) {
        self.pan_inertia.cancel();
        if zone_height.is_nan() || zone_height <= 0.0 {
            return;
        }
        let state = self.camera.camera_state();
        let ceiling = self.camera_settings.maximum_reachable_pitch(state.zoom).max(0.0);
        let floor = self.camera_settings.minimum_pitch.max(0.0).min(ceiling);
        let base = self.pitch_follow.pending_target().unwrap_or(state.pitch);
        self.set_pitch_target(base + translation_y / zone_height * (ceiling - floor), now);
    }

    /// The gestures' settings, as the style file states them: what the host's gesture reading goes by.
    pub fn gesture_settings(&self) -> GestureSettings {
        self.gestures
    }

    fn transition(&self) -> f64 {
        map_camera::Presentation::resolve(&self.camera.camera_state(), &self.settings.presentation, None).transition
    }

    /// Draws a frame and shows it.
    pub fn render(&mut self) -> Result<FrameStats, EngineError> {
        let (stats, is_shown) = self.draw_frame()?;
        if is_shown {
            return Ok(stats);
        }
        // The window changed under the frame, which is drawn again in its new pictures.
        self.remake_output(self.width, self.height)?;
        Ok(self.draw_frame()?.0)
    }

    /// Where the camera's padding puts the point it looks at from the middle of the drawable.
    fn center_offset_ndc(&self) -> [f64; 2] {
        map_camera::CameraFrame::center_offset_ndc(self.camera_padding.center_offset(), self.width as f64, self.height as f64, self.pixels_per_point)
    }

    /// The ground relief's start of a frame (the web's `GroundReliefRuntime.startFrame`):
    /// the terrain landed taken in, the rise and the collapse at the planning
    /// zoom, the world's scale and the light. How far the relief falls and
    /// rises about the plane, `None` without the relief or off it. The
    /// camera keeps over the terrain by its own moves (`pan_camera`,
    /// `zoom_about`), never by a lift here.
    fn start_relief_frame(&mut self, time_seconds: f64) -> Option<(f64, f64)> {
        if !self.flat_tiles.has_relief() {
            return None;
        }
        let camera_state = self.camera.camera_state();
        let presentation = map_camera::Presentation::resolve(&camera_state, &self.settings.presentation, None);
        let camera = map_camera::CameraFrame::resolve_off_center(&camera_state, presentation.transition, self.width as f64, self.height as f64, self.center_offset_ndc());
        // A fixed clock has no time for the relief to rise in.
        let camera_jumped = std::mem::take(&mut self.camera_jumped) || self.fixed_time.is_some();
        let start = crate::relief::ground_relief_runtime::GroundReliefFrameStart {
            planning_zoom: self.camera.planning_zoom(),
            center_world_mercator: camera_state.center_world_mercator,
            // The clock's fields are the tiles' to fill (`FlatTilesSubsystem::start_relief_frame`).
            delta_time: None,
            camera_jumped,
            render_map_size: presentation.flat.render_map_size,
            camera_eye: camera.map_or([0.0, 0.0, 1.0], |camera| camera.eye),
            light_direction: self.scene.light.direction.map(f64::from),
            is_flat: presentation.surface_mode == map_camera::SurfaceMode::Flat,
            now: 0.0,
            debug: Default::default(),
        };
        self.flat_tiles.start_relief_frame(start, time_seconds)
    }

    /// Draws a frame, and says whether the window took it.
    fn draw_frame(&mut self) -> Result<(FrameStats, bool), EngineError> {
        // The model archive's tiles are made by the first frame that draws from their zoom (or landmark zoom).
        let wants_models = (self.model_archive.archive_url.is_some() && self.camera.planning_zoom() >= self.model_archive.minimum_zoom)
            || (self.landmark_archive_url.is_some() && self.camera.planning_zoom() >= LANDMARK_MINIMUM_ZOOM);
        if self.model_tiles.is_none() && wants_models && !self.is_spherical() {
            self.ensure_model_tiles();
        }
        let time_seconds = self.fixed_time.unwrap_or_else(|| self.started.elapsed().as_secs_f64());
        // The relief's frame starts before the coverage, which reaches the tiles it lifts into view.
        let relief_heights = self.start_relief_frame(time_seconds);
        let input = ViewInput { camera_state: self.camera.camera_state(), planning_zoom: self.camera.planning_zoom(), draw_width: self.width as f64, draw_height: self.height as f64, forced_surface: None, relief_heights, center_offset_ndc: self.center_offset_ndc() };
        let Some(view) = self.view.resolve(&self.settings, &input) else { return Ok((FrameStats::default(), true)) };
        // The relief settles once the coverage is resolved, before anything of the frame reads it.
        self.flat_tiles.settle_relief(&view, self.camera.planning_zoom());
        let ground = self.flat_tiles.ground_heights().cloned();
        let mut stats = FrameStats { tiles: view.content.targets.len(), target_zoom: view.target_zoom, coverage_version: view.content.coverage_version, spherical: view.presentation.surface_mode == map_camera::SurfaceMode::Spherical, ..FrameStats::default() };
        // The GPU's far plane is far past the CPU's, which the coverage is cut by.
        let projection_view = matrix::multiply(&RenderCamera::gpu_clip_depth_adjustment(), &view.camera.projection_view).map(|value| value as f32);
        self.frame_number += 1;
        let globe_handover = self.settings.presentation.air_handover(view.presentation.globe.transition);
        // A fixed clock has no time for the zoom to follow in.
        if self.fixed_time.is_some() {
            self.animated_zoom.snap();
        }
        let animated_zoom = self.animated_zoom.advance(view.presentation.camera_state.zoom, time_seconds, self.motion.animated_zoom_half_life);
        let latitude = map_geo::projection::latitude_from_normalized_world_y(view.presentation.camera_state.center_world_mercator[1]);
        // On the terrain the fog's heights count from the plane the ground
        // rises from, and the air is the mountains' as far as the country
        // around the camera reads mountainous (`terrain_surroundings`, read
        // once the relief settled).
        let datum_metres = self.flat_tiles.relief_datum_metres();
        let fog_input = GroundFogInput {
            fog: &self.scene.ground_fog,
            mountain_fog: self.scene.mountain_ground_fog.as_ref(),
            sky: &self.scene.fog,
            presentation: &self.settings.presentation,
            surface: view.presentation.surface_mode,
            eye: view.camera.eye,
            world_units_per_meter: map_geo::projection::world_units_per_meter(latitude, view.presentation.flat.render_map_size),
            zoom: self.camera.planning_zoom(),
            on_ground_relief: datum_metres.is_some(),
            datum_metres: datum_metres.unwrap_or(0.0),
            mountainousness: self.flat_tiles.terrain_surroundings().map_or(0.0, |surroundings| f64::from(surroundings.mountainousness)),
            for_buildings: false,
        };
        let mut ground_fog = ground_fog::resolve(&fog_input);
        let building_fog = ground_fog::resolve(&GroundFogInput { for_buildings: true, ..fog_input });
        if self.endure.is_some() {
            ground_fog.start_softness[3] = f64::from(self.endure_env.night.clamp(0.0, 1.0));
        }
        // The style's colours follow the planning zoom, and nothing of the surface.
        let palette = self.palette.resolve_frame(self.camera.planning_zoom());
        let base_colors = FrameBaseColors::resolve(&self.base_colors, self.camera.planning_zoom());
        // Labels off, no label work at all: the tiles parsed again without them land in their time.
        let labels_enabled = self.label_settings.is_enabled && self.label_settings.is_prepared;
        // The road names hide behind the buildings from their zoom on, on the
        // flat map: the overlay tests them against the world's depth.
        let hides_road_names = labels_enabled
            && view.presentation.surface_mode == map_camera::SurfaceMode::Flat
            && self.screen_labels.as_ref().and_then(ScreenLabelSubsystem::hides_road_names_from_zoom).is_some_and(|zoom| self.camera.planning_zoom() >= zoom);
        // A handle of its own, beside the output the frame is drawn with.
        let scene_depth = self.output.world_depth().clone();
        // The light's windows, before the subsystems say what casts into them.
        // Match Core `shadow_strength = 0.36 * (1.0 - night)` so nighttime Endure scenes cast no daytime sun shadows.
        let shadow_strength_scale = if self.endure.is_some() {
            f64::from((1.0 - self.endure_env.night).clamp(0.0, 1.0))
        } else {
            1.0
        };
        let shadows = self.shadow_windows.resolve(&ShadowInput {
            shadows: &self.scene.shadows,
            strength_scale: shadow_strength_scale,
            light_direction: self.scene.light.direction,
            surface: view.presentation.surface_mode,
            projection_view: view.camera.projection_view,
            eye: view.camera.eye,
            center_world_mercator: view.presentation.camera_state.center_world_mercator,
            flat_render_pan: view.presentation.flat.pan,
            render_map_size: view.presentation.flat.render_map_size,
            // The zoom the eye sees, so a zoom gesture plays the strength and the coverages.
            zoom: view.presentation.camera_state.zoom,
            ground_heights: relief_heights,
        });
        if let Some(shadows) = &shadows {
            self.shadow_targets.prepare(shadows.map_resolution, (self.width, self.height))?;
        }
        let (shadow_map, shadow_mask) = (self.shadow_targets.map().clone(), self.shadow_targets.mask().clone());
        let context = FrameContext { frame_number: self.frame_number, draw_width: self.width, draw_height: self.height, pixels_per_point: self.pixels_per_point, planning_zoom: self.camera.planning_zoom(), animated_zoom, view: &view, projection_view, globe_handover, palette: &palette, base_colors, time_seconds, ground_fog, building_fog, scene_depth: &scene_depth, hides_road_names, shadows: shadows.as_ref(), shadow_map: &shadow_map, shadow_mask: &shadow_mask, ground: ground.as_ref() };
        let clear_color = frame_clear_color(globe_handover, &self.scene.space, self.camera.planning_zoom(), self.uncovered_color.unwrap_or(base_colors.map.map(f64::from))).map(|value| value as f32);
        let mut subsystems: Vec<&mut dyn RenderSubsystem> = vec![&mut self.starfield];
        // Before the tiles, which read what of the models casts into the light's windows.
        if let Some(models) = &mut self.scene_models {
            subsystems.push(models);
        }
        if let Some(skinned) = &mut self.skinned_models {
            subsystems.push(skinned);
        }
        if let Some(tiles) = &mut self.model_tiles {
            subsystems.push(tiles);
        }
        let has_endure = self.endure.is_some();
        let (lamp_cam, lamp_insts) = if let Some(endure) = &self.endure {
            let (cam, insts) = endure.lamp_lights_frame();
            (cam.copied(), insts.to_vec())
        } else {
            (None, Vec::new())
        };
        if let Some(endure) = &mut self.endure {
            subsystems.push(endure);
        }
        // The mask's triangle before the tiles, whose trees lay their shadows over it.
        subsystems.extend::<[&mut dyn RenderSubsystem; 3]>([&mut self.ground_shadow_mask, &mut self.flat_tiles, &mut self.horizon]);
        // After the tiles, which hand it the frame's label sources as they plan.
        if labels_enabled && let Some(labels) = &mut self.screen_labels {
            subsystems.push(labels);
        }
        // After the screen labels, which hand the sources back as they finish with them.
        if labels_enabled && let Some(labels) = &mut self.surface_labels {
            subsystems.push(labels);
        }
        // On the ground, under the names: the frame's layers say where.
        if let Some(layers) = self.app_layers.as_mut().filter(|layers| layers.has_layers()) {
            subsystems.push(layers);
        }
        // Over the world and the names, under the pins.
        if let Some(grid) = &mut self.tile_grid {
            subsystems.push(grid);
        }
        // Over the labels and the grid.
        if let Some(pins) = self.pins.as_mut().filter(|pins| pins.has_pins()) {
            subsystems.push(pins);
        }
        if self.show_coverage_grid {
            subsystems.push(&mut self.coverage_grid);
        }
        if has_endure {
            self.output.set_endure_post_params(self.endure_env, time_seconds as f32, lamp_cam.as_ref(), &lamp_insts);
        }
        let is_shown = self.output.draw(availability(view.presentation.surface_mode), clear_color, &self.shadow_targets, &context, &mut subsystems)?;
        stats.tile_stats = self.flat_tiles.stats();
        self.projection = Some(ScreenProjection::new(&context));
        stats.pins_shown = self.pins.as_ref().map_or(0, |pins| pins.drawn_count() as usize);
        stats.scene_models_shown = self.scene_models.as_ref().map_or(0, SceneModelsSubsystem::drawn_count)
            + self.skinned_models.as_ref().map_or(0, SkinnedSceneModelsSubsystem::drawn_count);
        stats.model_tiles = self.model_tiles.as_ref().map_or_else(ModelTileStats::default, ModelTilesSubsystem::stats);
        (stats.grid_tiles, stats.grid_glyphs) = self.tile_grid.as_ref().map_or((0, 0), |grid| (grid.drawn_tiles(), grid.drawn_glyphs()));
        if let Some(layers) = self.app_layers.as_ref().filter(|layers| layers.has_layers()) {
            (stats.layers_drawn, stats.layer_draws, stats.layers_pending) = (layers.drawn_layers(), layers.draw_count(), layers.pending());
        }
        if labels_enabled {
            stats.labels_shown = self.screen_labels.as_ref().map_or(0, ScreenLabelSubsystem::shown_count);
            stats.road_names_shown = self.screen_labels.as_ref().map_or(0, ScreenLabelSubsystem::road_names_shown);
            stats.labels_on_roofs = self.screen_labels.as_ref().map_or(0, ScreenLabelSubsystem::labels_on_roofs);
            stats.surface_names_shown = self.surface_labels.as_ref().map_or(0, SurfaceLabelSubsystem::shown_count);
        }
        Ok((stats, is_shown))
    }

    /// The last frame of an offscreen engine as RGBA rows, top first, `None` for one that draws to a window.
    pub fn read_pixels(&self) -> Option<Vec<u8>> {
        self.output.read_pixels()?.map_err(|error| log::error!("the frame was not read back: {error}")).ok()
    }

    /// The last frame of an offscreen engine as a video encoder takes it:
    /// 4:2:0 YUV in `out`, with `pictures` laid over the map first, each
    /// at the annotation of its index (`set_annotations`) and as much of
    /// it as the globe's horizon leaves. False, and `out` empty, for an
    /// engine that draws to a window and for a frame that was not read back.
    pub fn video_frame(&self, pictures: &[crate::yuv::FramePicture], layout: crate::yuv::ChromaLayout, out: &mut Vec<u8>) -> bool {
        out.clear();
        let Some(mut pixels) = self.read_pixels() else { return false };
        let (width, height) = (self.width as usize, self.height as usize);
        if !pictures.is_empty() {
            let mut points = Vec::new();
            self.annotation_points(&mut points);
            let scale = self.pixels_per_point;
            for (picture, point) in pictures.iter().zip(points.as_chunks::<3>().0) {
                let x = (f64::from(point[0]) * scale + picture.offset[0]).round() as i64;
                let y = (f64::from(point[1]) * scale + picture.offset[1]).round() as i64;
                crate::yuv::blend_premultiplied(&mut pixels, width, height, &picture.rgba, picture.width, x, y, point[2]);
            }
        }
        crate::yuv::rgba_to_yuv420(&pixels, width, height, layout, out);
        !out.is_empty()
    }

    /// The GPU the engine draws with: the device, what it can, its memory.
    pub fn gpu_report(&self) -> String {
        self.device.report()
    }

    /// How long the GPU worked on the last frame known to be done, in seconds, where the device says.
    pub fn last_gpu_seconds(&self) -> Option<f64> {
        self.output.last_gpu_seconds()
    }

    /// The device, for a host that asks what it can do or watches for errors.
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }
}
