// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The binding. Kotlin takes a `Surface`'s native window with
//! `NativeWindows.acquire` (JNI, below) and makes an `ImmersiveMapEngine`
//! over it, which owns the window from then on. The engine's calls come
//! from the view's render thread; the lock UniFFI's objects need is never
//! contended. A call that fails logs why and leaves the engine as it was,
//! except the constructor and `set_style_file`, which throw `MapEngineError`.
//!
//! Every setting of the map is a style file's (.imstyle): the engine is made
//! with one and holds no value of its own. What the app's code sets beside
//! it, the labels on or off and their language, is laid over the file's.

use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard};

use jni::JNIEnv;
use jni::objects::{JClass, JObject};
use jni::sys::jlong;
use map_renderer::endure::{
    EndureCircle2D, EndureDrapedRoute, EndureEnvironmentConfig, EndureInstanceInput,
    EndureKitBuildingPickSpan, EndureLightningBolt, EndureMvtRouteHit, EndureOverlayVolume,
    EndureOverlayVolumeKind, EndurePickKind, EndurePickResult, EndurePin2D, EndurePolygon2D,
    EndurePolyline2D, EndurePrecipSpecies, EndureVector2DHit, EndureVector2DKind,
    EndureWeatherConfig,
};
use map_renderer::labels::atlases::LabelImages;
use map_renderer::layers::{FlatShapes, GeoJsonError, Layer, LayerSourceData, LayerSourceError, LayerStyles};
use map_renderer::pins::{Pin, PinImages};
use map_renderer::settings::PinShape;
use map_renderer::tiles::trees::{TreeAssets, TreeKind};
use map_renderer::{
    ClusterInputPoint, ClusterOutput, EndureStylePreset, FlightAltitude, FlightRoute, GlyphChoice,
    GlyphHost, GroundReliefEncoding, LabelLanguage, LabelSettings, MapEngine, MapSettings,
    SystemFonts, TileArchiveLocation, TileSettings,
};
use ndk::native_window::NativeWindow;

fn init_logging() {
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("ImmersiveMap"));
}

/// The native window of a `Surface`, with a reference of its own, as a
/// number: 0 for a `Surface` with none. The reference is the caller's to
/// hand to `ImmersiveMapEngine`, which takes it over.
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_artembobkin_immersivemap_NativeWindows_acquire(env: JNIEnv, _class: JClass, surface: JObject) -> jlong {
    init_logging();
    // Safety: `surface` is a live `android.view.Surface` for the length of this call.
    match unsafe { NativeWindow::from_surface(env.get_raw().cast(), surface.as_raw().cast()) } {
        Some(window) => {
            let pointer = window.ptr().as_ptr() as jlong;
            // The reference goes with the number, to the engine that takes it.
            std::mem::forget(window);
            pointer
        }
        None => {
            log::error!("the Surface has no native window");
            0
        }
    }
}

/// Why an engine could not be made, a style file not taken, a 3D model not
/// loaded, or a procedural building tile buffer rejected.
#[derive(Debug, uniffi::Error)]
pub enum MapEngineError {
    /// The window, the GPU or the device refused: the reason says which.
    Creation { reason: String },
    /// The bytes are not a style file the engine draws by: not one at all,
    /// damaged, of another layout, or not whole.
    StyleFile { reason: String },
    /// A 3D scene model (GLB) could not be parsed or uploaded.
    SceneModel { reason: String },
    /// A procedural building tile failed strict v2 14-float vertex validation.
    BuildingTile { reason: String },
}

impl std::fmt::Display for MapEngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Creation { reason } => write!(f, "the engine could not be made: {reason}"),
            Self::StyleFile { reason } => write!(f, "the style file could not be read: {reason}"),
            Self::SceneModel { reason } => write!(f, "the scene model could not be loaded: {reason}"),
            Self::BuildingTile { reason } => write!(f, "the procedural building tile was rejected: {reason}"),
        }
    }
}

impl std::error::Error for MapEngineError {}

/// The images the labels are drawn from, as the app ships them (the
/// library's `atlas.webp`, `atlas_thin.webp` and `poi_sprites.webp` assets,
/// from the core's `map-assets`), each read when the engine asks for it and
/// nothing for one the app was packaged without. With the POI sprites the
/// tiles lay their labels out. The two text atlases are asked for only
/// when the style file's `labels.glyphs` says the text is drawn from them.
#[uniffi::export(with_foreign)]
pub trait EngineLabelImages: Send + Sync {
    fn poi_sprites(&self) -> Option<Vec<u8>>;
    fn text_atlas(&self) -> Option<Vec<u8>>;
    fn thin_text_atlas(&self) -> Option<Vec<u8>>;
}

/// The system's fonts, as the app's Kotlin gives them (`SystemFonts`, over
/// `android.graphics.Paint`): what measures and draws the pieces of the
/// map's text, so the names are written in every script the device has a
/// font for, shaped and fallen back as the system does. Measured from the
/// and drawn from the threads that load the tiles, several at once. The core's
/// `map_renderer::SystemFonts`; sizes are in pixels at the atlas's em, 48.
#[uniffi::export(with_foreign)]
pub trait EngineFonts: Send + Sync {
    /// A piece's advance and the box of its picture from its place on the
    /// baseline, y up: advance, left, bottom, right, top. The box is whole
    /// pixels with a margin of 8 round the ink, empty for a piece that
    /// draws nothing or is wider than 1536 or taller than 256.
    fn measure(&self, text: String, bold: bool) -> Vec<f32>;
    /// The starts of the words of a text, as UTF-16 offsets.
    fn word_starts(&self, text: String) -> Vec<u32>;
    /// The height of a line in ems.
    fn line_height(&self, bold: bool) -> f32;
    /// What tells these fonts from another system's.
    fn identity(&self) -> String;
    /// The coverage of a piece in the box `measure` gave it, white on
    /// nothing: `width` by `height` bytes, the top row first, the pen at
    /// `-left` across and `top` down.
    fn draw(&self, text: String, bold: bool, left: i32, top: i32, width: u32, height: u32) -> Vec<u8>;
}

/// The app's fonts as the core takes them.
struct Fonts(Arc<dyn EngineFonts>);

impl GlyphHost for Fonts {
    fn measure(&self, text: &str, bold: bool) -> [f32; 5] {
        // A measure that is not five numbers draws nothing.
        self.0.measure(text.to_owned(), bold).try_into().unwrap_or([f32::NAN; 5])
    }

    fn word_starts(&self, text: &str) -> Vec<u32> {
        self.0.word_starts(text.to_owned())
    }

    fn line_height(&self, bold: bool) -> f32 {
        self.0.line_height(bold)
    }

    fn identity(&self) -> String {
        self.0.identity()
    }
}

impl SystemFonts for Fonts {
    fn draw(&self, text: &str, bold: bool, left: i32, top: i32, width: u32, height: u32) -> Vec<u8> {
        self.0.draw(text.to_owned(), bold, left, top, width, height)
    }
}

/// The pictures of the app's pins, as the app's Kotlin draws them
/// (`PinPictures`, over `android.graphics`): asked for on the thread that
/// draws the map, a few a frame, when a pin that shows one is first in view.
/// A picture is RGBA with the colour multiplied by its alpha, the top row
/// first. The core's `map_renderer::pins::PinImages`.
#[uniffi::export(with_foreign)]
pub trait EnginePinImages: Send + Sync {
    /// The picture `image` at `size` texels a side, nothing for one the app let go of.
    fn picture(&self, image: u64, size: u32) -> Option<Vec<u8>>;
    /// A counter reading `text`.
    fn count_badge(&self, text: String, size: u32) -> Option<Vec<u8>>;
    /// The coverage of the pins' shape, `side` bytes a side, the top row
    /// first, 255 inside the shape: the outlines `paths`, SVG path data in
    /// a unit square, filled, or the picture at `mask_url` where it is
    /// light. The unit square is inset by `margin` sides.
    fn shape_coverage(&self, paths: Vec<String>, mask_url: Option<String>, side: u32, margin: f64) -> Option<Vec<u8>>;
}

/// The app's pictures as the core takes them.
struct PinPictures(Arc<dyn EnginePinImages>);

impl PinImages for PinPictures {
    fn picture(&self, image: u64, size: u32) -> Option<Vec<u8>> {
        self.0.picture(image, size)
    }

    fn count_badge(&self, text: &str, size: u32) -> Option<Vec<u8>> {
        self.0.count_badge(text.to_owned(), size)
    }

    fn shape_coverage(&self, shape: &PinShape, side: u32, margin: f64) -> Option<Vec<u8>> {
        self.0.shape_coverage(shape.paths.clone(), shape.mask_url.clone(), side, margin)
    }
}

/// What reads the files of the app's 3D models, as the app's Kotlin
/// reads them: from its assets, its files or a content provider. Asked on
/// a thread of the models' own, never the one that draws the map. The
/// core's `map_renderer::ModelFiles`.
#[uniffi::export(with_foreign)]
pub trait EngineModelFiles: Send + Sync {
    /// The bytes at `path`, nothing where there is no such file: a model's
    /// own source, or a file its source names beside it.
    fn read(&self, path: String) -> Option<Vec<u8>>;
}

/// The app's files as the core takes them.
struct ModelFilesOfHost(Arc<dyn EngineModelFiles>);

impl map_renderer::ModelFiles for ModelFilesOfHost {
    fn read(&self, path: &str) -> Option<Vec<u8>> {
        self.0.read(path.to_owned())
    }
}

/// A 3D model of the app's (the Kotlin `ImmersiveMapSceneModel`, the core's `SceneModel`).
#[derive(uniffi::Record)]
pub struct EngineSceneModel {
    pub id: u64,
    /// The model's file, as `EngineModelFiles::read` knows it.
    pub source: String,
    pub latitude: f64,
    pub longitude: f64,
    pub altitude_meters: f64,
    pub heading_degrees: f64,
    pub pitch_degrees: f64,
    pub roll_degrees: f64,
    pub scale: f64,
    /// The metres the mesh's longest edge spans before the scale, nothing for a mesh whose unit is a metre.
    pub fit_diameter_meters: Option<f64>,
    pub cuts_into_ground: bool,
}

/// The seconds a model takes to its new orientation, scale and altitude.
#[derive(uniffi::Record)]
pub struct EngineSceneModelTurn {
    pub id: u64,
    pub duration: f64,
}

/// A flight of a model along a path.
#[derive(uniffi::Record)]
pub struct EngineSceneModelFlight {
    pub id: u64,
    /// The waypoints: latitudes and longitudes in degrees, one after the other.
    pub path: Vec<f64>,
    pub base_altitude_meters: f64,
    pub peak_altitude_meters: f64,
    pub duration: f64,
    pub eases_out: bool,
    pub applies_heading: bool,
    pub applies_pitch: bool,
    /// What tells the flight from the ones asked for before it.
    pub generation: u64,
}

/// How a model's flight along a path ended, and where it left the model.
#[derive(uniffi::Record)]
pub struct EngineSceneModelFlightEnd {
    pub id: u64,
    pub generation: u64,
    /// True for a flight that reached the path's end.
    pub finished: bool,
    pub latitude: f64,
    pub longitude: f64,
    pub altitude_meters: f64,
    pub heading_degrees: f64,
    pub pitch_degrees: f64,
}

/// The model a tap found, and where the frame drew it.
#[derive(uniffi::Record)]
pub struct EngineSceneModelHit {
    pub id: u64,
    pub latitude: f64,
    pub longitude: f64,
}

/// Where a flight along a path leaves a model: its latitude, longitude,
/// altitude, heading and pitch at the path's end. The waypoints are
/// latitudes and longitudes in degrees, one after the other. Nothing for
/// a path with no way to go.
#[uniffi::export]
pub fn scene_model_path_end(path: Vec<f64>, base_altitude_meters: f64, peak_altitude_meters: f64) -> Option<Vec<f64>> {
    map_renderer::PathAnimation::end(path.as_chunks::<2>().0, base_altitude_meters, peak_altitude_meters).map(Vec::from)
}

/// The line a flight of the camera takes over the Earth.
#[derive(uniffi::Enum)]
pub enum FlightRouteStyle {
    /// The great circle on the globe and where the flight starts or lands on it, the plane's straight line otherwise.
    Automatic,
    MercatorShortestPath,
    GreatCircle,
}

/// How a flight's zoom goes from the start's to the target's.
#[derive(uniffi::Enum)]
pub enum FlightAltitudeStyle {
    Direct,
    /// Up first, the farther the higher, most of the way from above, then down to the target.
    OverviewFirst,
}

/// A pin of the app's (the Kotlin `ImmersiveMapPin`, the core's `Pin`).
#[derive(uniffi::Record)]
pub struct EnginePin {
    pub id: u64,
    pub latitude: f64,
    pub longitude: f64,
    /// The picture it shows, as `EnginePinImages::picture` knows it.
    pub image: u64,
    /// The number on its counter, zero for none.
    pub count: u32,
    /// The outline's colour, red, green, blue and alpha, the settings' for `None`.
    pub border_color: Option<Vec<f32>>,
    pub screen_size_scale: f32,
    pub is_selected: bool,
    pub draw_priority: i32,
    pub is_event: bool,
}

/// The gestures the view reads by the style file (`camera`).
#[derive(uniffi::Record)]
pub struct Gestures {
    pub is_double_tap_zoom_enabled: bool,
    pub is_pitch_zone_enabled: bool,
    pub is_zoom_zone_enabled: bool,
    /// Whether the controls drawn over the map are hidden for a clean frame (`controls.isHidden`).
    pub are_controls_hidden: bool,
}

/// The data of a layer's source, as the app's Kotlin holds it
/// (`ImmersiveMapLayersController`): asked for on a thread of the layers'
/// own when the source's shapes are needed, to build a layer's mesh or to
/// test a tap against, and not kept by the engine past that.
#[uniffi::export(with_foreign)]
pub trait EngineLayerSource: Send + Sync {
    /// The GeoJSON document, nothing for a source the app let go of.
    fn geo_json(&self) -> Option<Vec<u8>>;
    /// The shapes built in code, nothing for a source the app let go of.
    fn shapes(&self) -> Option<EngineLayerShapes>;
}

/// Shapes built in code, in flat arrays (the core's `FlatShapes`): the
/// zones first, then the lines, then the points, the coordinates of all of
/// them one after the other in that order.
#[derive(uniffi::Record)]
pub struct EngineLayerShapes {
    /// Longitude and latitude, degrees, as little-endian doubles.
    pub coordinates: Vec<u8>,
    /// The rings of each zone, the exterior first.
    pub polygon_ring_counts: Vec<u32>,
    /// The coordinates of each ring.
    pub ring_sizes: Vec<u32>,
    /// The coordinates of each line.
    pub polyline_sizes: Vec<u32>,
    pub point_count: u32,
    /// One a shape, nothing for a shape that goes by its place.
    pub ids: Vec<Option<u64>>,
    /// The styles shapes carry of their own: nine floats a zone's (fill,
    /// stroke, stroke width), five a line's (colour, width), ten a point's
    /// (colour, radius, stroke, stroke width). Colours are red, green, blue
    /// and alpha from 0 to 1, sizes are points.
    pub polygon_styles: Vec<f32>,
    pub polyline_styles: Vec<f32>,
    pub point_styles: Vec<f32>,
    /// One a shape: the place of its style among its kind's, negative for a shape that draws in its layer's.
    pub style_of: Vec<i32>,
}

/// A layer of the app's data (the Kotlin `ImmersiveMapLayer`, the core's `Layer`).
#[derive(uniffi::Record)]
pub struct EngineLayer {
    pub id: String,
    /// The name of the registered source it draws.
    pub source: String,
    /// The styles of the three kinds of shape, 24 floats: a zone's nine, a line's five, a point's ten, as in `EngineLayerShapes`.
    pub styles: Vec<f32>,
    pub is_visible: bool,
    pub minimum_zoom: f64,
    pub maximum_zoom: f64,
    pub hides_behind_terrain: bool,
}

/// The shape of a layer under a point, with the place on the map there, degrees.
#[derive(uniffi::Record)]
pub struct LayerShapeHit {
    pub layer_id: String,
    pub shape_id: u64,
    pub latitude: f64,
    pub longitude: f64,
}

/// Why a source cannot be drawn.
#[derive(uniffi::Enum)]
pub enum LayerSourceFailureKind {
    /// The file could not be read: `message` says why.
    UnreadableFile,
    /// The document is not JSON.
    InvalidJson,
    /// The document's `type` is `message`, which GeoJSON has none of.
    UnknownType,
    /// The coordinates at the path `message` are not coordinates.
    InvalidCoordinates,
    /// The shapes take `bytes`, over the input limit of `limit` bytes with the other sources drawn.
    LimitExceeded,
}

#[derive(uniffi::Record)]
pub struct LayerSourceFailure {
    /// The source's name.
    pub source: String,
    pub kind: LayerSourceFailureKind,
    pub message: String,
    pub bytes: u64,
    pub limit: u64,
}

/// The sources that cannot be drawn, and the ones among them the app has not been told of.
#[derive(uniffi::Record)]
pub struct LayerSourceFailures {
    pub current: Vec<LayerSourceFailure>,
    pub reported: Vec<LayerSourceFailure>,
}

fn layer_source_failure((source, error): (String, LayerSourceError)) -> LayerSourceFailure {
    let (kind, message, bytes, limit) = match error {
        LayerSourceError::UnreadableFile(why) => (LayerSourceFailureKind::UnreadableFile, why, 0, 0),
        LayerSourceError::InvalidGeoJson(GeoJsonError::InvalidJson) => (LayerSourceFailureKind::InvalidJson, String::new(), 0, 0),
        LayerSourceError::InvalidGeoJson(GeoJsonError::UnknownType(name)) => (LayerSourceFailureKind::UnknownType, name, 0, 0),
        LayerSourceError::InvalidGeoJson(GeoJsonError::InvalidCoordinates(path)) => (LayerSourceFailureKind::InvalidCoordinates, path, 0, 0),
        LayerSourceError::LimitExceeded { bytes, limit } => (LayerSourceFailureKind::LimitExceeded, String::new(), bytes, limit),
    };
    LayerSourceFailure { source, kind, message, bytes, limit }
}

/// A tile of the grid under a point, with the place on the map there, degrees.
#[derive(uniffi::Record)]
pub struct TileGridHit {
    pub zoom: i32,
    pub x: i32,
    pub y: i32,
    pub latitude: f64,
    pub longitude: f64,
}

/// How a tap picks a tile of the grid (`tileGrid`).
#[derive(uniffi::Record)]
pub struct TileGridSelection {
    pub is_tap_selection_enabled: bool,
    /// The gesture that picks: 0 the tap, 1 the double tap, 2 the long press.
    pub gesture: u8,
    /// Whether a tap on another tile moves the selection to it.
    pub is_single: bool,
    /// The most tiles the taps select, nothing for any number.
    pub limit: Option<u32>,
    /// The bounds a tile has to overlap to be selected: south, west, north, east, degrees.
    pub bounds: Option<Vec<f64>>,
}

/// The camera as a frame draws it (`ImmersiveMapCameraSnapshot`).
#[derive(uniffi::Record)]
pub struct CameraSnapshot {
    /// The latitude and longitude the camera looks at, degrees, its zoom, and its bearing and pitch, radians.
    pub position: Vec<f64>,
    /// How far from north the camera may turn where it stands, radians.
    pub maximum_absolute_bearing: f64,
    pub minimum_pitch: f64,
    pub maximum_pitch: f64,
    pub is_spherical: bool,
    /// The zoom the map is planned by: the tiles', the rings' and the relief's thresholds'.
    pub planning_zoom: f64,
    /// Metres of ground a point of the view spans at the point the camera looks at.
    pub meters_per_point: Option<f64>,
    /// The globe's size on the screen, which the scale of the ground goes by.
    pub globe_radius_scale: f64,
    /// The camera's padding as the frame draws it, points from the view's top, left, bottom and right.
    pub padding: Vec<f64>,
}

/// Metres of ground a point of a view `view_height` points high spans at
/// its centre, on the flat map, at a zoom and a latitude in degrees. Zero
/// for a view or a globe of no size.
#[uniffi::export]
pub fn ground_meters_per_point(zoom: f64, latitude: f64, view_height: f64, globe_radius_scale: f64) -> f64 {
    map_renderer::ground_scale::metres_per_point(zoom, latitude.to_radians(), view_height, globe_radius_scale, 1.0)
}

/// The zoom at which a point of the view spans `meters` of ground, the other way round.
#[uniffi::export]
pub fn ground_zoom(meters: f64, latitude: f64, view_height: f64, globe_radius_scale: f64) -> Option<f64> {
    map_renderer::ground_scale::zoom_for(meters, latitude.to_radians(), view_height, globe_radius_scale)
}

/// The latitude and longitude of the middle of a region, degrees, and the
/// zoom that fits it into `width` by `height` points of a view
/// `view_height` points high, seen from straight above at `bearing`,
/// radians. The corners are latitudes and longitudes in degrees.
#[uniffi::export]
#[allow(clippy::too_many_arguments)]
pub fn camera_fitting_region(south: f64, west: f64, north: f64, east: f64, width: f64, height: f64, view_height: f64, bearing: f64, globe_radius_scale: f64) -> Option<Vec<f64>> {
    let (center, zoom) = map_renderer::ground_scale::fitting_region([south, west], [north, east], (width, height), view_height, bearing, globe_radius_scale)?;
    Some(vec![center[0], center[1], zoom])
}

/// Where the camera looks while it travels along a path.
#[derive(uniffi::Enum)]
pub enum PathFollowBearing {
    /// Turned to the path, the way it goes up the screen.
    Course,
    /// The bearing the camera has.
    Unchanged,
    /// A bearing of its own.
    Fixed { radians: f64 },
}

/// How the camera travels along a path (`ImmersiveMapCameraFollowOptions`).
#[derive(uniffi::Record)]
pub struct PathFollowOptions {
    /// The zoom and the pitch the camera eases to, and its own without one.
    pub zoom: Option<f64>,
    pub pitch: Option<f64>,
    pub bearing: PathFollowBearing,
    /// The half life the camera closes the gap to its point by, seconds.
    pub smoothing_half_life: f64,
    /// Whether the way runs fast at first and slows into the end, or evenly.
    pub eases_out: bool,
}

/// The debug panel over the map (the style file's `debug`): whether it is
/// shown, with the zoom badge or not, and its sizes in pixels of a screen
/// at three pixels a point.
#[derive(uniffi::Record)]
pub struct DebugPanel {
    pub is_enabled: bool,
    pub shows_zoom_badge: bool,
    pub coordinate_scale: f32,
    pub diagnostics_scale: f32,
    pub left_padding: f32,
    pub top_padding: f32,
    pub section_spacing: f32,
    pub text_color: Vec<f32>,
}

/// What a frame drew, for the debug panel.
#[derive(uniffi::Record, Clone, Copy)]
pub struct FrameReport {
    pub tiles: u32,
    pub target_zoom: i32,
    /// The tiles in memory, and what their meshes take there.
    pub resident_tiles: u32,
    pub resident_megabytes: f64,
    pub labels: u32,
    pub pins: u32,
    /// The app's 3D models and the model archive's tiles the frame draws.
    pub scene_models: u32,
    pub model_tiles: u32,
    pub is_spherical: bool,
}

/// What the debug panel shows.
#[derive(uniffi::Record)]
pub struct DebugReport {
    /// The camera's latitude and longitude, degrees, its zoom, and its bearing and pitch, radians.
    pub camera: Vec<f64>,
    pub planning_zoom: f64,
    pub pending_tiles: u32,
    /// How long the GPU worked on the last frame known to be done, where the device says.
    pub gpu_milliseconds: Option<f64>,
    pub frame: FrameReport,
}

/// Mountains or a plain (the Swift `ImmersiveMapTerrainSurroundings.Kind`).
#[derive(uniffi::Enum, Clone, Copy, PartialEq, Eq)]
pub enum EngineTerrainSurroundingsKind {
    Plain,
    Mountains,
}

/// What the country around the point the camera looks at is like, read
/// off the relief's heights (the Swift `ImmersiveMapTerrainSurroundings`):
/// the span of the heights over a disc around the point, smoothed, placed
/// between the style file's two thresholds (`tiles.groundRelief.surroundings`).
#[derive(uniffi::Record, Clone, Copy, PartialEq)]
pub struct EngineTerrainSurroundings {
    /// Mountains or a plain, held in the band between the thresholds.
    pub kind: EngineTerrainSurroundingsKind,
    /// 0 on a plain and 1 in the mountains, linear between the thresholds.
    pub mountainousness: f32,
    /// The span of the heights over the disc, in metres, as smoothed.
    pub height_span_metres: f32,
    /// The terrain under the point the camera looks at, in metres over the sea.
    pub ground_metres: f32,
}

impl From<map_renderer::TerrainSurroundings> for EngineTerrainSurroundings {
    fn from(surroundings: map_renderer::TerrainSurroundings) -> EngineTerrainSurroundings {
        EngineTerrainSurroundings {
            kind: match surroundings.kind {
                map_renderer::TerrainSurroundingsKind::Plain => EngineTerrainSurroundingsKind::Plain,
                map_renderer::TerrainSurroundingsKind::Mountains => EngineTerrainSurroundingsKind::Mountains,
            },
            mountainousness: surroundings.mountainousness,
            height_span_metres: surroundings.height_span_metres,
            ground_metres: surroundings.ground_metres,
        }
    }
}

/// A new reading of the country around the camera, for the app's
/// `onTerrainSurroundingsChange`: `surroundings` is null while the map is
/// off the terrain or nothing of it is known yet.
#[derive(uniffi::Record)]
pub struct TerrainSurroundingsChange {
    pub surroundings: Option<EngineTerrainSurroundings>,
}

/// Whether a map that left the screen keeps its engine, and for how many seconds (the style file's `viewReuse`).
#[derive(uniffi::Record)]
pub struct ViewReuse {
    pub is_enabled: bool,
    pub parked_time_to_live: f64,
}

/// How often the map is drawn (the style file's `renderLoop`).
#[derive(uniffi::Record)]
pub struct RenderLoop {
    /// Whether a frame is drawn at every refresh of the screen, with nothing moving too.
    pub force_continuous_rendering: bool,
    /// The frames a second while the camera moves.
    pub interaction_frames_per_second: u32,
    /// The frames a second of the labels' fades with the camera at rest.
    pub label_fade_frames_per_second: u32,
}

/// The badge of the data's credits, as the style file states it
/// (`attribution`): the view draws it over the map.
#[derive(uniffi::Record)]
pub struct AttributionBadge {
    pub is_visible: bool,
    /// 0 small, 1 regular, 2 large.
    pub size: u8,
    /// 0 bottom trailing, 1 bottom leading, 2 top trailing, 3 top leading, 4 bottom centre, 5 top centre.
    pub position: u8,
    /// The distance between the badge and the view's edges, points.
    pub margin: f64,
    pub respects_bottom_safe_area: bool,
    /// The text's colour, red, green, blue and alpha from 0 to 1, and the badge's own white without one.
    pub text_color: Option<Vec<f32>>,
    pub emphasizes_leading_credit: bool,
    pub scrolls_when_overflowing: bool,
    /// The scroll's speed, points a second.
    pub scroll_speed: f64,
    /// The rest at each end of the scroll, seconds.
    pub scroll_pause_seconds: f64,
    /// Where a tap on the badge leads.
    pub link_url: Option<String>,
    /// Whether the app is to be told that it shows no credit the data's licences ask for.
    pub warrants_hidden_notice: bool,
}

/// What the app's code sets over the style file's labels: `None` leaves
/// what the file says.
#[derive(Default)]
struct LabelModifiers {
    is_enabled: Option<bool>,
    language: Option<String>,
}

impl LabelModifiers {
    /// The file's labels with the modifiers laid over.
    fn over(&self, file: &LabelSettings) -> LabelSettings {
        LabelSettings {
            is_enabled: self.is_enabled.unwrap_or(file.is_enabled),
            is_prepared: file.is_prepared,
            language: self.language.as_deref().map_or_else(|| file.language.clone(), LabelLanguage::new),
            fallback_policy: file.fallback_policy,
        }
    }
}

/// The engine with the window it draws to, which must outlive the surface made of it.
struct Drawing {
    engine: MapEngine,
    /// The labels as the style file states them, under the modifiers.
    file_labels: LabelSettings,
    /// What the app brought to the engine, by which a new style file is
    /// told from one that needs a new engine (`MapEngine::takes`).
    tiles: TileSettings,
    label_modifiers: LabelModifiers,
    /// Runtime tile/terrain overrides preserved across `set_style_file`.
    tile_addresses_override: Option<(String, u8)>,
    terrain_source_override: Option<(String, u8)>,
    ground_relief_enabled_override: Option<bool>,
    /// The window the engine draws to, none for one that draws a picture.
    _window: Option<NativeWindow>,
    /// The pictures a video's frames carry over the map: the app's annotations.
    frame_pictures: Vec<map_renderer::yuv::FramePicture>,
}

/// The settings of a style file's bytes, the names in `system_language` where the file names no language.
fn settings_of(style_file: &[u8], system_language: &str) -> Result<MapSettings, MapEngineError> {
    MapSettings::from_style_file(style_file, system_language).map_err(|error| {
        let reason = error.to_string();
        log::error!("the style file could not be read: {reason}");
        MapEngineError::StyleFile { reason }
    })
}

/// A setting an app's code sets over a style file: its path in the
/// engine's shape (`camera.maximumZoom`) and its value as JSON.
#[derive(uniffi::Record)]
pub struct SettingChange {
    pub path: String,
    pub value: String,
}

/// The style file `style_file` with `changes` made to its settings
/// (`map_renderer::settings::style_file_with`): what the modifiers of the
/// Kotlin `ImmersiveMapSettings` come to. A file that cannot be read, a
/// setting it does not have and a value it may not hold throw.
#[uniffi::export]
pub fn style_file_with(style_file: Vec<u8>, changes: Vec<SettingChange>) -> Result<Vec<u8>, MapEngineError> {
    let changes: Vec<_> = changes.into_iter().map(|change| (change.path, change.value)).collect();
    map_renderer::settings::style_file_with(&style_file, &changes).map_err(|error| MapEngineError::StyleFile { reason: error.to_string() })
}

/// Whether a style file leaves the space round the globe unpainted
/// (`scene.space.isTransparent`): the view then draws the map where what
/// is behind it shows through. False of a file that cannot be read.
#[uniffi::export]
pub fn style_file_space_is_transparent(style_file: Vec<u8>) -> bool {
    MapSettings::from_style_file(&style_file, "en").is_ok_and(|settings| settings.scene.space.is_transparent)
}

/// What the trees are drawn with, the library's assets from the core's
/// `map-assets`: a model for each kind of tree (`tree_palm.immtree` and the
/// others), and the table of where each grows (`tree_zones.imtz`). A kind
/// with no model is not drawn and the others are, and with no table every
/// tree is a broadleaf one.
#[derive(uniffi::Record)]
pub struct EngineTreeAssets {
    pub broadleaf: Option<Vec<u8>>,
    pub palm: Option<Vec<u8>>,
    pub conifer: Option<Vec<u8>>,
    pub umbrella_pine: Option<Vec<u8>>,
    pub acacia: Option<Vec<u8>>,
    pub zones: Option<Vec<u8>>,
}

impl EngineTreeAssets {
    fn into_assets(self) -> TreeAssets {
        let models = [(TreeKind::Broadleaf, self.broadleaf), (TreeKind::Palm, self.palm), (TreeKind::Conifer, self.conifer), (TreeKind::UmbrellaPine, self.umbrella_pine), (TreeKind::Acacia, self.acacia)];
        TreeAssets::new(models.into_iter().filter_map(|(kind, model)| Some((kind, Arc::from(model?)))), self.zones.map(Arc::from))
    }
}

/// What the app brings to an engine: where its tiles are kept, the
/// overview, the labels' pictures and fonts, the trees' models.
fn tile_settings(cache_dir: String, overview_archive: Option<Vec<u8>>, labels: Arc<dyn EngineLabelImages>, fonts: Arc<dyn EngineFonts>, trees: EngineTreeAssets, settings: &MapSettings) -> TileSettings {
    let mut tiles = TileSettings::new(Some(cache_dir.into()));
    if let Some(archive) = overview_archive {
        tiles = tiles.with_overview(Arc::from(archive));
    }
    tiles = tiles.with_trees(trees.into_assets());
    tiles = tiles.with_system_fonts(Arc::new(Fonts(fonts)));
    if let Some(poi_sprites) = labels.poi_sprites() {
        // The baked atlases are read only for a file that draws its text from them.
        let baked = matches!(tiles.glyph_choice(settings), GlyphChoice::Baked);
        let atlas = |bytes: Option<Vec<u8>>| bytes.map(Arc::<[u8]>::from);
        let (text_atlas, thin_text_atlas) = if baked { (atlas(labels.text_atlas()), atlas(labels.thin_text_atlas())) } else { (None, None) };
        tiles = tiles.with_labels(LabelImages { text_atlas, thin_text_atlas, poi_sprites: Arc::from(poi_sprites) });
    }
    tiles
}

/// A picture a video's frames carry over the map at an annotation's place.
#[derive(uniffi::Record)]
pub struct FramePicture {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub offset_x: f64,
    pub offset_y: f64,
}

/// A slippy tile coordinate `(z, x, y)` for procedural building tile coverage suppression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct FfiTileCoord {
    pub z: u8,
    pub x: u32,
    pub y: u32,
}

/// Endure environment uniform (lighting, night/dusk, snow/wetness, fog, highlightSeed).
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndureEnvironment {
    #[uniffi(default = 0.45)]
    pub sun_dir_x: f32,
    #[uniffi(default = -0.45)]
    pub sun_dir_y: f32,
    #[uniffi(default = 0.77)]
    pub sun_dir_z: f32,
    #[uniffi(default = 0.0)]
    pub night: f32,
    #[uniffi(default = 1.0)]
    pub sun_color_r: f32,
    #[uniffi(default = 0.96)]
    pub sun_color_g: f32,
    #[uniffi(default = 0.90)]
    pub sun_color_b: f32,
    #[uniffi(default = 0.0)]
    pub dusk: f32,
    #[uniffi(default = 0.38)]
    pub ambient_color_r: f32,
    #[uniffi(default = 0.44)]
    pub ambient_color_g: f32,
    #[uniffi(default = 0.54)]
    pub ambient_color_b: f32,
    #[uniffi(default = 13.0)]
    pub local_hour: f32,
    #[uniffi(default = 0.76)]
    pub fog_color_r: f32,
    #[uniffi(default = 0.84)]
    pub fog_color_g: f32,
    #[uniffi(default = 0.92)]
    pub fog_color_b: f32,
    #[uniffi(default = 600.0)]
    pub fog_near_m: f32,
    #[uniffi(default = 4200.0)]
    pub fog_far_m: f32,
    #[uniffi(default = 0.0)]
    pub snow_depth: f32,
    #[uniffi(default = 0.0)]
    pub wetness: f32,
    #[uniffi(default = 0.35)]
    pub bloom_strength: f32,
    #[uniffi(default = 0.35)]
    pub ssao_strength: f32,
    #[uniffi(default = 0.0)]
    pub lightning_flash: f32,
    #[uniffi(default = 0.0)]
    pub highlight_seed: f32,
    #[uniffi(default = 0.0)]
    pub avatar_cutout_x: f32,
    #[uniffi(default = 0.0)]
    pub avatar_cutout_y: f32,
    #[uniffi(default = 0.0)]
    pub avatar_cutout_depth: f32,
    #[uniffi(default = 0.0)]
    pub avatar_cutout_radius: f32,
    #[uniffi(default = 0.0)]
    pub ice_cover: f32,
    #[uniffi(default = 0.0)]
    pub river_ice_cover: f32,
    #[uniffi(default = 0.0)]
    pub sea_ice_cover: f32,
    #[uniffi(default = 0.25)]
    pub ice_thickness_m: f32,
    #[uniffi(default = 3.5)]
    pub wind_speed_mps: f32,
    #[uniffi(default = 0.8)]
    pub wind_dir_x: f32,
    #[uniffi(default = 0.6)]
    pub wind_dir_y: f32,
    #[uniffi(default = 0.6)]
    pub swell_height_m: f32,
    #[uniffi(default = 0.0)]
    pub rain_intensity: f32,
    #[uniffi(default = 0.2)]
    pub cloud_cover: f32,
    #[uniffi(default = 0.35)]
    pub sky_color_r: f32,
    #[uniffi(default = 0.60)]
    pub sky_color_g: f32,
    #[uniffi(default = 0.92)]
    pub sky_color_b: f32,
    #[uniffi(default = 0.78)]
    pub horizon_color_r: f32,
    #[uniffi(default = 0.86)]
    pub horizon_color_g: f32,
    #[uniffi(default = 0.94)]
    pub horizon_color_b: f32,
}

impl From<FfiEndureEnvironment> for EndureEnvironmentConfig {
    fn from(v: FfiEndureEnvironment) -> Self {
        Self {
            sun_dir: [v.sun_dir_x, v.sun_dir_y, v.sun_dir_z],
            night: v.night,
            sun_color: [v.sun_color_r, v.sun_color_g, v.sun_color_b],
            dusk: v.dusk,
            ambient_color: [v.ambient_color_r, v.ambient_color_g, v.ambient_color_b],
            local_hour: v.local_hour,
            fog_color: [v.fog_color_r, v.fog_color_g, v.fog_color_b],
            fog_near_m: v.fog_near_m,
            fog_far_m: v.fog_far_m,
            snow_depth: v.snow_depth,
            wetness: v.wetness,
            bloom_strength: v.bloom_strength,
            ssao_strength: v.ssao_strength,
            lightning_flash: v.lightning_flash,
            highlight_seed: v.highlight_seed,
            avatar_cutout: [v.avatar_cutout_x, v.avatar_cutout_y, v.avatar_cutout_depth, v.avatar_cutout_radius],
            ice_cover: v.ice_cover,
            river_ice_cover: v.river_ice_cover,
            sea_ice_cover: v.sea_ice_cover,
            ice_thickness_m: v.ice_thickness_m,
            wind_speed_mps: v.wind_speed_mps,
            wind_dir_xy: [v.wind_dir_x, v.wind_dir_y],
            swell_height_m: v.swell_height_m,
            rain_intensity: v.rain_intensity,
            cloud_cover: v.cloud_cover,
            sky_color: [v.sky_color_r, v.sky_color_g, v.sky_color_b],
            horizon_color: [v.horizon_color_r, v.horizon_color_g, v.horizon_color_b],
        }
    }
}

/// Per-building Z-up tile-local AABB span for non-zero `osm_id` ray picking.
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FfiEndureKitBuildingPickSpan {
    pub osm_id: u64,
    pub seed: f32,
    pub min_x: f32,
    pub min_y: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
}

impl From<FfiEndureKitBuildingPickSpan> for EndureKitBuildingPickSpan {
    fn from(v: FfiEndureKitBuildingPickSpan) -> Self {
        Self { osm_id: v.osm_id, seed: v.seed, min_x: v.min_x, min_y: v.min_y, min_z: v.min_z, max_x: v.max_x, max_y: v.max_y, max_z: v.max_z }
    }
}

/// Classification of what a screen-space pick ray intersected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiEndurePickKind {
    Pin2D,
    RouteMvt,
    InstancedProp,
    ProceduralBuilding,
    GroundWater,
    Terrain,
}

impl From<EndurePickKind> for FfiEndurePickKind {
    fn from(v: EndurePickKind) -> Self {
        match v {
            EndurePickKind::Pin2D => Self::Pin2D,
            EndurePickKind::RouteMvt => Self::RouteMvt,
            EndurePickKind::InstancedProp => Self::InstancedProp,
            EndurePickKind::ProceduralBuilding => Self::ProceduralBuilding,
            EndurePickKind::GroundWater => Self::GroundWater,
            EndurePickKind::Terrain => Self::Terrain,
        }
    }
}

/// Result of `ImmersiveMapEngine::pick(screen_x, screen_y)`.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndurePickResult {
    pub kind: FfiEndurePickKind,
    pub id: u64,
    pub seed: f32,
    pub tile_key: String,
    pub lng: f64,
    pub lat: f64,
    pub elev_m: f32,
    pub distance_m: f32,
    pub model_id: String,
    pub landmark_slug: String,
}

impl From<EndurePickResult> for FfiEndurePickResult {
    fn from(v: EndurePickResult) -> Self {
        Self { kind: v.kind.into(), id: v.id, seed: v.seed, tile_key: v.tile_key, lng: v.lng, lat: v.lat, elev_m: v.elev_m, distance_m: v.distance_m, model_id: v.model_id, landmark_slug: v.landmark_slug }
    }
}

/// One geographic placement of an instanced T1 kit module or T3 environment prop.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndureInstance {
    pub lng: f64,
    pub lat: f64,
    #[uniffi(default = 0.0)]
    pub elev_m: f32,
    #[uniffi(default = 0.0)]
    pub yaw_rad: f32,
    #[uniffi(default = 0.0)]
    pub pitch_rad: f32,
    #[uniffi(default = 0.0)]
    pub roll_rad: f32,
    #[uniffi(default = 1.0)]
    pub scale_x: f32,
    #[uniffi(default = 1.0)]
    pub scale_y: f32,
    #[uniffi(default = 1.0)]
    pub scale_z: f32,
    #[uniffi(default = 1.0)]
    pub tint_r: f32,
    #[uniffi(default = 1.0)]
    pub tint_g: f32,
    #[uniffi(default = 1.0)]
    pub tint_b: f32,
    #[uniffi(default = 0)]
    pub flags: u32,
    #[uniffi(default = 0)]
    pub pick_id: u64,
    #[uniffi(default = false)]
    pub relative_to_ground: bool,
    #[uniffi(default = false)]
    pub clamp_sea_level: bool,
}

impl From<FfiEndureInstance> for EndureInstanceInput {
    fn from(v: FfiEndureInstance) -> Self {
        Self {
            lng: v.lng,
            lat: v.lat,
            elev_m: v.elev_m,
            yaw_rad: v.yaw_rad,
            pitch_rad: v.pitch_rad,
            roll_rad: v.roll_rad,
            scale_xyz: [v.scale_x, v.scale_y, v.scale_z],
            tint_rgb: [v.tint_r, v.tint_g, v.tint_b],
            flags: v.flags,
            pick_id: v.pick_id,
            relative_to_ground: v.relative_to_ground,
            clamp_sea_level: v.clamp_sea_level,
            max_distance_m: 0.0,
        }
    }
}

/// Active volumetric precipitation particle species.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiEndurePrecipSpecies {
    None,
    Rain,
    Snow,
    Hail,
    Dust,
}

impl From<FfiEndurePrecipSpecies> for EndurePrecipSpecies {
    fn from(v: FfiEndurePrecipSpecies) -> Self {
        match v {
            FfiEndurePrecipSpecies::None => Self::None,
            FfiEndurePrecipSpecies::Rain => Self::Rain,
            FfiEndurePrecipSpecies::Snow => Self::Snow,
            FfiEndurePrecipSpecies::Hail => Self::Hail,
            FfiEndurePrecipSpecies::Dust => Self::Dust,
        }
    }
}

/// One geographic segment of a branching lightning bolt.
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FfiEndureLightningSegment {
    pub start_lng: f64,
    pub start_lat: f64,
    pub start_elev_m: f64,
    pub end_lng: f64,
    pub end_lat: f64,
    pub end_elev_m: f64,
    pub intensity: f32,
}

/// One branching lightning bolt defined by geographic segments.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndureLightningBolt {
    pub segments: Vec<FfiEndureLightningSegment>,
}

impl From<FfiEndureLightningBolt> for EndureLightningBolt {
    fn from(v: FfiEndureLightningBolt) -> Self {
        Self {
            segments: v
                .segments
                .into_iter()
                .map(|s| ([s.start_lng, s.start_lat, s.start_elev_m], [s.end_lng, s.end_lat, s.end_elev_m], s.intensity))
                .collect(),
        }
    }
}

/// Dynamic volumetric weather configuration.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndureWeather {
    pub precip_species: FfiEndurePrecipSpecies,
    #[uniffi(default = 0.0)]
    pub precip_intensity: f32,
    #[uniffi(default = 3600)]
    pub particle_count: u32,
    #[uniffi(default = 0.0)]
    pub cloud_cover: f32,
    #[uniffi(default = 1800.0)]
    pub cloud_altitude_m: f32,
    #[uniffi(default = 0.0)]
    pub lightning_flash: f32,
    #[uniffi(default = [])]
    pub lightning_bolts: Vec<FfiEndureLightningBolt>,
}

impl From<FfiEndureWeather> for EndureWeatherConfig {
    fn from(v: FfiEndureWeather) -> Self {
        Self {
            precip_species: v.precip_species.into(),
            precip_intensity: v.precip_intensity,
            particle_count: v.particle_count,
            cloud_cover: v.cloud_cover,
            cloud_altitude_m: v.cloud_altitude_m,
            lightning_flash: v.lightning_flash,
            lightning_bolts: v.lightning_bolts.into_iter().map(Into::into).collect(),
        }
    }
}

/// Geographic 3D waypoint `[lng_deg, lat_deg, fallback_elev_m]`.
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FfiEndureGeoPoint3 {
    pub lng: f64,
    pub lat: f64,
    pub elev_m: f64,
}

/// Terrain-draped 3D route ribbon with glow and active playback progress.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndureDrapedRoute {
    pub id: String,
    pub points: Vec<FfiEndureGeoPoint3>,
    pub width_m: f32,
    pub color_r: f32,
    pub color_g: f32,
    pub color_b: f32,
    pub color_a: f32,
    pub active_progress: f32,
    pub elev_offset_m: f32,
}

impl From<FfiEndureDrapedRoute> for EndureDrapedRoute {
    fn from(v: FfiEndureDrapedRoute) -> Self {
        Self {
            id: v.id,
            points: v.points.into_iter().map(|p| [p.lng, p.lat, p.elev_m]).collect(),
            width_m: v.width_m,
            color_rgba: [v.color_r, v.color_g, v.color_b, v.color_a],
            active_progress: v.active_progress,
            elev_offset_m: v.elev_offset_m,
        }
    }
}

/// Geographic 2D coordinate `[lng_deg, lat_deg]`.
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FfiEndureGeoPoint2 {
    pub lng: f64,
    pub lat: f64,
}

/// Kind of 3D atmospheric/hazard overlay volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiEndureOverlayVolumeKind {
    WildfireHotspot,
    FirePerimeter,
    AqiColumn,
    SmokePlume,
}

impl From<FfiEndureOverlayVolumeKind> for EndureOverlayVolumeKind {
    fn from(v: FfiEndureOverlayVolumeKind) -> Self {
        match v {
            FfiEndureOverlayVolumeKind::WildfireHotspot => Self::WildfireHotspot,
            FfiEndureOverlayVolumeKind::FirePerimeter => Self::FirePerimeter,
            FfiEndureOverlayVolumeKind::AqiColumn => Self::AqiColumn,
            FfiEndureOverlayVolumeKind::SmokePlume => Self::SmokePlume,
        }
    }
}

/// Extruded 3D column or perimeter polygon volume for hazard/environmental overlays.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndureOverlayVolume {
    pub id: String,
    pub kind: FfiEndureOverlayVolumeKind,
    pub ring_lng_lat: Vec<FfiEndureGeoPoint2>,
    pub center_lng: f64,
    pub center_lat: f64,
    pub base_elev_m: f32,
    pub height_m: f32,
    pub radius_m: f32,
    pub color_r: f32,
    pub color_g: f32,
    pub color_b: f32,
    pub color_a: f32,
}

impl From<FfiEndureOverlayVolume> for EndureOverlayVolume {
    fn from(v: FfiEndureOverlayVolume) -> Self {
        Self {
            id: v.id,
            kind: v.kind.into(),
            ring_lng_lat: v.ring_lng_lat.into_iter().map(|p| [p.lng, p.lat]).collect(),
            center_lng_lat: [v.center_lng, v.center_lat],
            base_elev_m: v.base_elev_m,
            height_m: v.height_m,
            radius_m: v.radius_m,
            color_rgba: [v.color_r, v.color_g, v.color_b, v.color_a],
        }
    }
}

/// Geographic 2D coordinate `(lng, lat)` in degrees for 2D overlays and unprojection.
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FfiGeoPoint2 {
    pub lng: f64,
    pub lat: f64,
}

/// Screen-space 2D coordinate `(x, y)` in device pixels.
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FfiScreenPoint {
    pub x: f32,
    pub y: f32,
}

/// Local scene-space AABB in glTF metres for a loaded scene model, plus its
/// vertical `height_meters` (`max_y - min_y`) and `foot_offset_meters` (`max(0, -min_y)`).
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FfiSceneModelBounds {
    pub min_x: f32,
    pub min_y: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
    pub height_meters: f32,
    pub foot_offset_meters: f32,
}

/// Snapshot of the current camera state: `(latitude, longitude)` in degrees, `zoom`,
/// `bearing` (radians), and `pitch` (radians).
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FfiCameraSnapshot {
    pub latitude: f64,
    pub longitude: f64,
    pub zoom: f64,
    pub bearing: f64,
    pub pitch: f64,
}

/// One geographic point input to `ImmersiveMapEngine::cluster_points_2d`.
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FfiClusterInputPoint {
    pub id: u64,
    pub lng: f64,
    pub lat: f64,
}

impl From<FfiClusterInputPoint> for ClusterInputPoint {
    fn from(v: FfiClusterInputPoint) -> Self {
        Self { id: v.id, lng: v.lng, lat: v.lat }
    }
}

/// One clustered or unclustered output point produced by `ImmersiveMapEngine::cluster_points_2d`.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiClusterOutput {
    pub id: u64,
    pub lng: f64,
    pub lat: f64,
    pub count: u32,
    pub is_cluster: bool,
    pub expansion_zoom: f32,
    pub first_member_id: u64,
    pub member_indices: Vec<u32>,
}

impl From<ClusterOutput> for FfiClusterOutput {
    fn from(v: ClusterOutput) -> Self {
        Self {
            id: v.id,
            lng: v.lng,
            lat: v.lat,
            count: v.count,
            is_cluster: v.is_cluster,
            expansion_zoom: v.expansion_zoom,
            first_member_id: v.first_member_id,
            member_indices: v.member_indices,
        }
    }
}

/// One GPU-rendered 2D screen-space pin or cluster marker.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndurePin2D {
    pub id: String,
    pub lng: f64,
    pub lat: f64,
    #[uniffi(default = 0.18)]
    pub color_r: f32,
    #[uniffi(default = 0.48)]
    pub color_g: f32,
    #[uniffi(default = 0.96)]
    pub color_b: f32,
    #[uniffi(default = 1.0)]
    pub color_a: f32,
    #[uniffi(default = 1.0)]
    pub stroke_r: f32,
    #[uniffi(default = 1.0)]
    pub stroke_g: f32,
    #[uniffi(default = 1.0)]
    pub stroke_b: f32,
    #[uniffi(default = 1.0)]
    pub stroke_a: f32,
    #[uniffi(default = 10.0)]
    pub radius_px: f32,
    #[uniffi(default = 2.0)]
    pub stroke_px: f32,
    #[uniffi(default = false)]
    pub is_cluster: bool,
    #[uniffi(default = 1)]
    pub count: u32,
    #[uniffi(default = false)]
    pub selected: bool,
    #[uniffi(default = "")]
    pub category: String,
    #[uniffi(default = "")]
    pub title: String,
    #[uniffi(default = "")]
    pub subtitle: String,
    #[uniffi(default = 0)]
    pub draw_priority: i32,
}

impl From<FfiEndurePin2D> for EndurePin2D {
    fn from(v: FfiEndurePin2D) -> Self {
        Self {
            id: v.id,
            lng: v.lng,
            lat: v.lat,
            color_rgba: [v.color_r, v.color_g, v.color_b, v.color_a],
            stroke_rgba: [v.stroke_r, v.stroke_g, v.stroke_b, v.stroke_a],
            radius_px: v.radius_px,
            stroke_px: v.stroke_px,
            is_cluster: v.is_cluster,
            count: v.count,
            selected: v.selected,
            category: v.category,
            title: v.title,
            subtitle: v.subtitle,
            draw_priority: v.draw_priority,
        }
    }
}

impl From<EndurePin2D> for FfiEndurePin2D {
    fn from(v: EndurePin2D) -> Self {
        Self {
            id: v.id,
            lng: v.lng,
            lat: v.lat,
            color_r: v.color_rgba[0],
            color_g: v.color_rgba[1],
            color_b: v.color_rgba[2],
            color_a: v.color_rgba[3],
            stroke_r: v.stroke_rgba[0],
            stroke_g: v.stroke_rgba[1],
            stroke_b: v.stroke_rgba[2],
            stroke_a: v.stroke_rgba[3],
            radius_px: v.radius_px,
            stroke_px: v.stroke_px,
            is_cluster: v.is_cluster,
            count: v.count,
            selected: v.selected,
            category: v.category,
            title: v.title,
            subtitle: v.subtitle,
            draw_priority: v.draw_priority,
        }
    }
}

/// One GeoJSON-style 2D polygon (exterior + optional holes) rendered in `RenderLayer::AppLayers`.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndurePolygon2D {
    pub id: String,
    pub exterior: Vec<FfiGeoPoint2>,
    #[uniffi(default = [])]
    pub holes: Vec<Vec<FfiGeoPoint2>>,
    pub fill_r: f32,
    pub fill_g: f32,
    pub fill_b: f32,
    pub fill_a: f32,
    #[uniffi(default = 0.0)]
    pub stroke_r: f32,
    #[uniffi(default = 0.0)]
    pub stroke_g: f32,
    #[uniffi(default = 0.0)]
    pub stroke_b: f32,
    #[uniffi(default = 0.0)]
    pub stroke_a: f32,
    #[uniffi(default = 0.0)]
    pub stroke_width_px: f32,
    #[uniffi(default = 0)]
    pub z_order: i32,
}

impl From<FfiEndurePolygon2D> for EndurePolygon2D {
    fn from(v: FfiEndurePolygon2D) -> Self {
        Self {
            id: v.id,
            exterior: v.exterior.into_iter().map(|p| [p.lng, p.lat]).collect(),
            holes: v.holes.into_iter().map(|ring| ring.into_iter().map(|p| [p.lng, p.lat]).collect()).collect(),
            fill_rgba: [v.fill_r, v.fill_g, v.fill_b, v.fill_a],
            stroke_rgba: [v.stroke_r, v.stroke_g, v.stroke_b, v.stroke_a],
            stroke_width_px: v.stroke_width_px,
            z_order: v.z_order,
        }
    }
}

/// One 2D polyline with optional outer casing rendered in `RenderLayer::AppLayers`.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndurePolyline2D {
    pub id: String,
    pub points: Vec<FfiGeoPoint2>,
    pub color_r: f32,
    pub color_g: f32,
    pub color_b: f32,
    pub color_a: f32,
    pub width_px: f32,
    #[uniffi(default = 0.0)]
    pub casing_r: f32,
    #[uniffi(default = 0.0)]
    pub casing_g: f32,
    #[uniffi(default = 0.0)]
    pub casing_b: f32,
    #[uniffi(default = 0.0)]
    pub casing_a: f32,
    #[uniffi(default = 0.0)]
    pub casing_width_px: f32,
    #[uniffi(default = 0)]
    pub z_order: i32,
}

impl From<FfiEndurePolyline2D> for EndurePolyline2D {
    fn from(v: FfiEndurePolyline2D) -> Self {
        Self {
            id: v.id,
            points: v.points.into_iter().map(|p| [p.lng, p.lat]).collect(),
            color_rgba: [v.color_r, v.color_g, v.color_b, v.color_a],
            width_px: v.width_px,
            casing_rgba: [v.casing_r, v.casing_g, v.casing_b, v.casing_a],
            casing_width_px: v.casing_width_px,
            z_order: v.z_order,
        }
    }
}

/// One 2D circle / disc primitive rendered in `RenderLayer::AppLayers`.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndureCircle2D {
    pub id: String,
    pub lng: f64,
    pub lat: f64,
    #[uniffi(default = 8.0)]
    pub radius_px: f32,
    #[uniffi(default = 0.0)]
    pub radius_m: f32,
    pub fill_r: f32,
    pub fill_g: f32,
    pub fill_b: f32,
    pub fill_a: f32,
    #[uniffi(default = 0.0)]
    pub stroke_r: f32,
    #[uniffi(default = 0.0)]
    pub stroke_g: f32,
    #[uniffi(default = 0.0)]
    pub stroke_b: f32,
    #[uniffi(default = 0.0)]
    pub stroke_a: f32,
    #[uniffi(default = 0.0)]
    pub stroke_px: f32,
    #[uniffi(default = 0)]
    pub z_order: i32,
}

impl From<FfiEndureCircle2D> for EndureCircle2D {
    fn from(v: FfiEndureCircle2D) -> Self {
        Self {
            id: v.id,
            lng: v.lng,
            lat: v.lat,
            radius_px: v.radius_px,
            radius_m: v.radius_m,
            fill_rgba: [v.fill_r, v.fill_g, v.fill_b, v.fill_a],
            stroke_rgba: [v.stroke_r, v.stroke_g, v.stroke_b, v.stroke_a],
            stroke_px: v.stroke_px,
            z_order: v.z_order,
        }
    }
}

/// Kind of 2D app vector primitive returned by `FfiEndureVector2DHit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiEndureVector2DKind {
    Polygon,
    Polyline,
    Circle,
}

impl From<EndureVector2DKind> for FfiEndureVector2DKind {
    fn from(v: EndureVector2DKind) -> Self {
        match v {
            EndureVector2DKind::Polygon => Self::Polygon,
            EndureVector2DKind::Polyline => Self::Polyline,
            EndureVector2DKind::Circle => Self::Circle,
        }
    }
}

/// Hit-test result for 2D app vector layers (polygons, polylines, circles).
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndureVector2DHit {
    pub layer_id: String,
    pub feature_id: String,
    pub kind: FfiEndureVector2DKind,
}

impl From<EndureVector2DHit> for FfiEndureVector2DHit {
    fn from(v: EndureVector2DHit) -> Self {
        Self { layer_id: v.layer_id, feature_id: v.feature_id, kind: v.kind.into() }
    }
}

/// Hit-test result for a secondary MVT route feature returned by `pick_mvt_routes`.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiEndureMvtRouteHit {
    pub id: String,
    pub activity_type: String,
    pub username: String,
    pub display_name: String,
    pub distance_m: f64,
    pub created_at: String,
}

impl From<EndureMvtRouteHit> for FfiEndureMvtRouteHit {
    fn from(v: EndureMvtRouteHit) -> Self {
        Self {
            id: v.id,
            activity_type: v.activity_type,
            username: v.username,
            display_name: v.display_name,
            distance_m: v.distance_m,
            created_at: v.created_at,
        }
    }
}

/// Built-in Endure basemap visual presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiEndureStylePreset {
    Light,
    Dark,
    AncientLight,
    AncientDark,
}

impl From<FfiEndureStylePreset> for EndureStylePreset {
    fn from(v: FfiEndureStylePreset) -> Self {
        match v {
            FfiEndureStylePreset::Light => Self::Light,
            FfiEndureStylePreset::Dark => Self::Dark,
            FfiEndureStylePreset::AncientLight => Self::AncientLight,
            FfiEndureStylePreset::AncientDark => Self::AncientDark,
        }
    }
}

/// Parses the 32-byte IMKT v2 header and returns lightweight camelCase JSON metadata without
/// retaining bytes, or `""` on error (logging a warning).
#[uniffi::export]
pub fn parse_immkit_v2_header_json(bytes: Vec<u8>) -> String {
    match map_renderer::parse_immkit_v2_header_json(&bytes) {
        Ok(json) => json,
        Err(why) => {
            log::warn!("failed to parse IMKT v2 header: {why}");
            String::new()
        }
    }
}

/// Parses the IMKT v2 directory block from a prefix slice and returns lightweight camelCase JSON
/// metadata without retaining bytes, or `""` on error (logging a warning).
#[uniffi::export]
pub fn parse_immkit_v2_directory_json(bytes: Vec<u8>) -> String {
    match map_renderer::parse_immkit_v2_directory_json(&bytes) {
        Ok(json) => json,
        Err(why) => {
            log::warn!("failed to parse IMKT v2 directory: {why}");
            String::new()
        }
    }
}

/// The map's engine, drawing to one native window, or to a picture of its own.
#[derive(uniffi::Object)]
pub struct ImmersiveMapEngine {
    drawing: Mutex<Drawing>,
    /// What the last frame drew, for the debug panel.
    last_frame: Mutex<Option<FrameReport>>,
    /// The app's label images, kept for the tile grid's font: a map that
    /// draws its names in the system's fonts reads the bold atlas only when
    /// a grid first has a text in view.
    labels: Arc<dyn EngineLabelImages>,
}

#[uniffi::export]
impl ImmersiveMapEngine {
    /// An engine drawing to `window`, a number `NativeWindows.acquire` gave,
    /// which it takes over (released with the engine, or at once when it
    /// cannot be made). `width` by `height` pixels at `density` pixels a
    /// point, drawn by `style_file`, the bytes of an .imstyle file, the
    /// names in `system_language` (the device's, `"ru-RU"`) where the file
    /// names no language. The tiles it fetches are kept under `cache_dir`,
    /// with the overview of `overview_archive` laid into them when the app
    /// ships one and the file says so, their labels when `labels` brings
    /// the POI sprites, their text as the file's `labels.glyphs` says: in the
    /// system's fonts, which `fonts` brings, or from the baked atlases of
    /// `labels`. The trees of the woods and the parks stand as the models
    /// and the table of `trees` are there (`EngineTreeAssets`).
    #[uniffi::constructor]
    #[allow(clippy::too_many_arguments)]
    pub fn new(window: i64, cache_dir: String, width: i32, height: i32, density: f32, style_file: Vec<u8>, system_language: String, overview_archive: Option<Vec<u8>>, labels: Arc<dyn EngineLabelImages>, fonts: Arc<dyn EngineFonts>, trees: EngineTreeAssets) -> Result<Arc<Self>, MapEngineError> {
        init_logging();
        let failed = |reason: String| {
            log::error!("the engine could not be made: {reason}");
            MapEngineError::Creation { reason }
        };
        let pointer = NonNull::new(window as *mut ndk_sys::ANativeWindow).ok_or_else(|| failed("no native window".to_owned()))?;
        // Safety: the number is `acquire`'s, with the reference it took, handed over once.
        let window = unsafe { NativeWindow::from_ptr(pointer) };
        // Before anything is made of the window: with no file there is nothing to draw by.
        let settings = settings_of(&style_file, &system_language)?;
        let (width, height) = (width.max(1) as u32, height.max(1) as u32);
        let tiles = tile_settings(cache_dir, overview_archive, labels.clone(), fonts, trees, &settings);
        // Safety: the window is kept beside the engine and dropped after it.
        let engine = unsafe { MapEngine::with_window(window.ptr().as_ptr().cast(), width, height, f64::from(density), &tiles, &settings) }.map_err(|error| failed(error.to_string()))?;
        for line in engine.gpu_report().lines() {
            log::info!("{line}");
        }
        Ok(Arc::new(Self {
            drawing: Mutex::new(Drawing {
                engine,
                file_labels: settings.labels,
                tiles,
                label_modifiers: LabelModifiers::default(),
                tile_addresses_override: None,
                terrain_source_override: None,
                ground_relief_enabled_override: None,
                _window: Some(window),
                frame_pictures: Vec::new(),
            }),
            labels,
            last_frame: Mutex::new(None),
        }))
    }

    /// An engine with no window, drawing to a picture of its own of
    /// `width` by `height` pixels at `density` pixels a point: a still of
    /// the map (`read_pixels`). The rest is as an engine over a window
    /// takes it, and the two share the tiles kept under `cache_dir`.
    #[uniffi::constructor]
    #[allow(clippy::too_many_arguments)]
    pub fn offscreen(cache_dir: String, width: i32, height: i32, density: f32, style_file: Vec<u8>, system_language: String, overview_archive: Option<Vec<u8>>, labels: Arc<dyn EngineLabelImages>, fonts: Arc<dyn EngineFonts>, trees: EngineTreeAssets) -> Result<Arc<Self>, MapEngineError> {
        init_logging();
        let settings = settings_of(&style_file, &system_language)?;
        let tiles = tile_settings(cache_dir, overview_archive, labels.clone(), fonts, trees, &settings);
        let engine = MapEngine::offscreen_scaled(width.max(1) as u32, height.max(1) as u32, f64::from(density), &tiles, &settings).map_err(|error| {
            log::error!("the engine could not be made: {error}");
            MapEngineError::Creation { reason: error.to_string() }
        })?;
        Ok(Arc::new(Self {
            drawing: Mutex::new(Drawing {
                engine,
                file_labels: settings.labels,
                tiles,
                label_modifiers: LabelModifiers::default(),
                tile_addresses_override: None,
                terrain_source_override: None,
                ground_relief_enabled_override: None,
                _window: None,
                frame_pictures: Vec::new(),
            }),
            labels,
            last_frame: Mutex::new(None),
        }))
    }

    /// Holds the frames' clock at `seconds`, or lets it run again with
    /// none: a still's frames are drawn at times of its own choosing, the
    /// last at one that does not depend on how long the tiles took.
    pub fn set_frame_time(&self, seconds: Option<f64>) {
        self.engine().set_frame_time(seconds);
    }

    /// The last frame of an engine with no window as RGBA rows, top
    /// first. None for an engine over a window, and for a frame the GPU
    /// did not give back.
    pub fn read_pixels(&self) -> Option<Vec<u8>> {
        self.engine().read_pixels()
    }

    /// The pictures a video's frames carry over the map, one for each
    /// place of `set_annotations` in their order: premultiplied RGBA rows
    /// from the top, `width` pixels a row, the top left corner
    /// `offset_x`, `offset_y` pixels from the place.
    pub fn set_frame_pictures(&self, pictures: Vec<FramePicture>) {
        self.drawing.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).frame_pictures = pictures
            .into_iter()
            .map(|picture| map_renderer::yuv::FramePicture { rgba: picture.rgba, width: picture.width as usize, offset: [picture.offset_x, picture.offset_y] })
            .collect();
    }

    /// The last frame of an engine with no window as a video encoder
    /// takes it: BT.709 4:2:0 in the limited range, the luma and then the
    /// chroma, its two planes in turn or `interleaved` in pairs, with the
    /// frame's pictures laid over the map. None for an engine over a
    /// window, and for a frame the GPU did not give back.
    pub fn read_video_frame(&self, interleaved: bool) -> Option<Vec<u8>> {
        let drawing = self.drawing.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let layout = if interleaved { map_renderer::yuv::ChromaLayout::Interleaved } else { map_renderer::yuv::ChromaLayout::Planar };
        let mut frame = Vec::new();
        drawing.engine.video_frame(&drawing.frame_pictures, layout, &mut frame).then_some(frame)
    }

    pub fn resize(&self, width: i32, height: i32) {
        self.engine().resize(width.max(1) as u32, height.max(1) as u32);
    }

    /// Draws a frame. The number of tiles drawn, -1 for a frame that failed.
    pub fn render(&self) -> i32 {
        let (tiles, wants_font) = {
            let mut engine = self.engine();
            let tiles = match engine.render() {
                Ok(stats) => {
                    let report = FrameReport {
                        tiles: stats.tiles as u32,
                        target_zoom: stats.target_zoom,
                        resident_tiles: stats.tile_stats.resident as u32,
                        resident_megabytes: stats.tile_stats.resident_bytes as f64 / 1_048_576.0,
                        labels: (stats.labels_shown + stats.surface_names_shown) as u32,
                        pins: stats.pins_shown as u32,
                        scene_models: stats.scene_models_shown as u32,
                        model_tiles: stats.model_tiles.drawn as u32,
                        is_spherical: stats.spherical,
                    };
                    *self.last_frame.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(report);
                    stats.tiles as i32
                }
                Err(why) => {
                    log::error!("the frame was not drawn: {why}");
                    -1
                }
            };
            (tiles, engine.tile_grid_wants_font())
        };
        // Once for a grid, and never for a map without one: the app reads the file with the engine let go.
        if wants_font {
            let file = self.labels.text_atlas().map(Arc::<[u8]>::from);
            self.engine().set_tile_grid_font(file);
        }
        tiles
    }

    /// Attaches the grid of tiles the app's user picks on, or takes it
    /// away. A new grid has no tile selected and writes its own texts.
    pub fn set_tile_grid_enabled(&self, enabled: bool) {
        self.engine().set_tile_grid_enabled(enabled);
    }

    /// Replaces the grid's selected tiles: three numbers each, zoom, x and y.
    pub fn set_tile_grid_selection(&self, tiles: Vec<i32>) {
        self.engine().set_tile_grid_selection(&tiles);
    }

    /// Whether the app gives the tiles' texts (`set_tile_grid_labels`), in place of the style file's format.
    pub fn set_tile_grid_host_labels(&self, host_labels: bool) {
        self.engine().set_tile_grid_host_labels(host_labels);
    }

    /// The tiles in view whose text the app has not been asked for, three
    /// numbers each: zoom, x and y. A tile is named once. Empty unless the
    /// app gives the texts.
    pub fn tile_grid_label_misses(&self) -> Vec<i32> {
        self.engine().tile_grid_label_misses().into_flattened()
    }

    /// The app's texts of `tiles`, three numbers each, a text a tile: an empty one for a tile without.
    pub fn set_tile_grid_labels(&self, tiles: Vec<i32>, texts: Vec<String>) {
        self.engine().set_tile_grid_labels(&tiles, &texts);
    }

    /// Forgets the tiles' texts: those in view are asked for again.
    pub fn clear_tile_grid_labels(&self) {
        self.engine().clear_tile_grid_labels();
    }

    /// The tile of the grid under a point of the view, in points from its
    /// top left, by the frame last drawn. Nothing where the point is not
    /// on the map, while the grid shows no zoom, and when the style file
    /// turns the taps off.
    pub fn tile_grid_tile_at(&self, x: f64, y: f64) -> Option<TileGridHit> {
        self.engine().tile_grid_tile_at(x, y).map(|([zoom, x, y], [latitude, longitude])| TileGridHit { zoom, x, y, latitude, longitude })
    }

    /// How a tap picks a tile of the grid, as the style file states it.
    pub fn tile_grid_selection(&self) -> TileGridSelection {
        use map_renderer::settings::{TileGridSelectionGesture as Gesture, TileGridSelectionMode as Mode};
        let engine = self.engine();
        let settings = engine.tile_grid_settings();
        TileGridSelection {
            is_tap_selection_enabled: settings.is_tap_selection_enabled,
            gesture: match settings.selection_gesture {
                Gesture::Tap => 0,
                Gesture::DoubleTap => 1,
                Gesture::SecondaryTap => 2,
            },
            is_single: settings.selection_mode == Mode::Single,
            limit: settings.selection_limit,
            bounds: settings.selectable_bounds.map(Vec::from),
        }
    }

    /// How many tiles the map asked for that are not in yet.
    pub fn pending_tile_count(&self) -> u32 {
        self.engine().pending_tiles() as u32
    }

    /// How many of the relief's terrain tiles the last frames wanted that
    /// are not in yet: what a still or a video of the map waits for beside
    /// its tiles, 0 without the relief.
    pub fn pending_terrain_tile_count(&self) -> u32 {
        self.engine().pending_terrain_tiles() as u32
    }

    /// Mountains or a plain around the point the camera looks at, as the
    /// last frame read it, null off the terrain.
    pub fn terrain_surroundings(&self) -> Option<EngineTerrainSurroundings> {
        self.engine().terrain_surroundings().map(EngineTerrainSurroundings::from)
    }

    /// The reading of `terrain_surroundings` when it differs from the last
    /// one this handed out, or on the first call: the view asks after
    /// every frame and tells the app only of a change. Null with nothing new.
    pub fn take_terrain_surroundings_change(&self) -> Option<TerrainSurroundingsChange> {
        let change = self.engine().take_terrain_surroundings_change()?;
        Some(TerrainSurroundingsChange { surroundings: change.map(EngineTerrainSurroundings::from) })
    }

    /// Forgets what the view was told of the surroundings: the next
    /// `take_terrain_surroundings_change` hands out the reading whatever it
    /// is. For an app that starts listening.
    pub fn forget_reported_terrain_surroundings(&self) {
        self.engine().forget_reported_terrain_surroundings();
    }

    /// The credits of the map's data to show at the camera's zoom now, in
    /// order: the badge's line. A credit comes and goes with the zoom.
    pub fn visible_credits(&self) -> Vec<String> {
        self.engine().visible_credits()
    }

    /// Which of the credits show at the camera's zoom now, a bit for
    /// each: the view asks after every frame, and reads the words only
    /// when the bits change.
    pub fn visible_credits_mask(&self) -> u64 {
        self.engine().visible_credits_mask()
    }

    /// The badge the view draws the credits in, as the style file states it.
    pub fn attribution_badge(&self) -> AttributionBadge {
        use map_renderer::{AttributionPosition as Position, AttributionSize as Size};
        let engine = self.engine();
        let settings = engine.attribution_settings();
        let attribution = engine.attribution();
        AttributionBadge {
            is_visible: settings.is_visible,
            size: match settings.size {
                Size::Small => 0,
                Size::Regular => 1,
                Size::Large => 2,
            },
            position: match settings.position {
                Position::BottomTrailing => 0,
                Position::BottomLeading => 1,
                Position::TopTrailing => 2,
                Position::TopLeading => 3,
                Position::BottomCenter => 4,
                Position::TopCenter => 5,
            },
            margin: settings.margin,
            respects_bottom_safe_area: settings.respects_bottom_safe_area,
            text_color: settings.text_color.map(Vec::from),
            emphasizes_leading_credit: settings.emphasizes_leading_credit,
            scrolls_when_overflowing: settings.scrolls_when_overflowing,
            scroll_speed: settings.scroll_speed,
            scroll_pause_seconds: settings.scroll_pause_seconds,
            link_url: attribution.link_url.clone(),
            warrants_hidden_notice: settings.warrants_hidden_notice(attribution),
        }
    }

    /// Whether tiles are on their way: the view draws again until they land.
    pub fn is_loading(&self) -> bool {
        self.engine().is_loading()
    }

    /// How long until a tile that could not be fetched may be asked for
    /// again, in milliseconds, and nothing with no tile waiting. A tile is
    /// asked for by the frame that wants it, so the view draws one frame
    /// then: without it the map keeps its hole until the next gesture.
    pub fn retry_after_millis(&self) -> Option<i64> {
        self.engine().retry_after().map(|pause| i64::try_from(pause.as_millis()).unwrap_or(i64::MAX))
    }

    /// The network is back, which the view hears from the system: the
    /// tiles whose request never reached a server are asked for by the
    /// next frame. Whether there were any: the view draws a frame then.
    pub fn network_returned(&self) -> bool {
        self.engine().network_returned()
    }

    /// Whether labels are fading: the view draws every vsync until they end.
    pub fn is_fading(&self) -> bool {
        self.engine().is_fading()
    }

    /// A drag by a distance in points.
    pub fn pan(&self, delta_x: f64, delta_y: f64) {
        self.engine().pan(delta_x, delta_y);
    }

    /// The drag ended with no fling: a cancelled touch, or a second finger.
    pub fn end_pan(&self) {
        self.engine().end_pan();
    }

    /// The drag ended with the finger moving at a velocity, points per
    /// second, at `now`, seconds: on the globe a fast enough release keeps it
    /// turning, slowing to a stop. True when it does: the view draws while
    /// `advance_animations` says so.
    pub fn end_pan_with_velocity(&self, velocity_x: f64, velocity_y: f64, now: f64) -> bool {
        self.engine().end_pan_with_velocity(velocity_x, velocity_y, now)
    }

    /// A pinch by `scale` about a point of the view, in points from its top left.
    pub fn zoom_about(&self, scale: f64, focus_x: f64, focus_y: f64) {
        self.engine().zoom_about(scale, focus_x, focus_y);
    }

    /// A turn of the map by an angle, radians.
    pub fn rotate(&self, delta: f64) {
        self.engine().rotate(delta);
    }

    /// A two-finger turn by the fingers' angle, radians, clockwise on screen positive: the map turns with them.
    pub fn rotate_by_gesture(&self, angle: f64) {
        self.engine().rotate_by_gesture(angle);
    }

    /// A double tap at a point, in points from the view's top left: a flight one level in toward it, starting at `now`, seconds.
    pub fn double_tap_zoom(&self, x: f64, y: f64, now: f64) {
        self.engine().double_tap_zoom(x, y, now);
    }

    /// A flight of the camera to a latitude and longitude in degrees, the
    /// bearing and the pitch in radians, over `duration` seconds from
    /// `now`, seconds on the clock of `advance_animations`. True when the
    /// camera flies: false when it is there already, and for a position
    /// it cannot take.
    #[allow(clippy::too_many_arguments)]
    pub fn fly_to(&self, latitude: f64, longitude: f64, zoom: f64, bearing: f64, pitch: f64, duration: f64, route: FlightRouteStyle, altitude: FlightAltitudeStyle, now: f64) -> bool {
        let route = match route {
            FlightRouteStyle::Automatic => None,
            FlightRouteStyle::MercatorShortestPath => Some(FlightRoute::MercatorShortestPath),
            FlightRouteStyle::GreatCircle => Some(FlightRoute::GreatCircle),
        };
        let altitude = match altitude {
            FlightAltitudeStyle::Direct => FlightAltitude::Direct,
            FlightAltitudeStyle::OverviewFirst => FlightAltitude::OverviewFirst,
        };
        self.engine().fly_to(latitude, longitude, zoom, bearing, pitch, duration, route, altitude, now).unwrap_or_else(|why| {
            log::warn!("the camera did not fly: {why}");
            false
        })
    }

    /// Puts the camera's padding at once: points left out of the view at
    /// its top, left, bottom and right when the camera centres.
    pub fn set_camera_padding(&self, top: f64, left: f64, bottom: f64, right: f64) {
        self.engine().set_camera_padding(map_renderer::settings::CameraPadding::new(top, left, bottom, right));
    }

    /// Eases the camera's padding to another over `duration` seconds from
    /// `now`, beside a flight started just before it. True while it eases.
    pub fn fly_camera_padding(&self, top: f64, left: f64, bottom: f64, right: f64, duration: f64, now: f64) -> bool {
        self.engine().fly_camera_padding(map_renderer::settings::CameraPadding::new(top, left, bottom, right), duration, now)
    }

    /// Whether the camera is in a flight.
    pub fn is_flying(&self) -> bool {
        self.engine().is_flying()
    }

    /// Travels the camera along a path over `duration` seconds from
    /// `now`, seconds on the clock of `advance_animations`. `path` is the
    /// waypoints' latitudes and longitudes in degrees, one after the
    /// other. False for a path that goes nowhere.
    pub fn follow_path(&self, path: Vec<f64>, duration: f64, options: PathFollowOptions, now: f64) -> bool {
        use map_renderer::camera_follow::{FollowBearing, FollowOptions, PathCurve};
        let waypoints: Vec<[f64; 2]> = path.as_chunks::<2>().0.to_vec();
        let bearing = match options.bearing {
            PathFollowBearing::Course => FollowBearing::Course,
            PathFollowBearing::Unchanged => FollowBearing::Unchanged,
            PathFollowBearing::Fixed { radians } => FollowBearing::Fixed(radians),
        };
        let curve = if options.eases_out { PathCurve::EaseOut } else { PathCurve::Linear };
        let options = FollowOptions { zoom: options.zoom, pitch: options.pitch, bearing, smoothing_half_life: options.smoothing_half_life };
        self.engine().follow_path(&waypoints, duration, curve, options, now)
    }

    /// Whether the camera travels along a path.
    pub fn is_following_path(&self) -> bool {
        self.engine().is_following_path()
    }

    /// Moves the camera's animations, the fling's inertia and the flights, to `now`, seconds. True while one goes on.
    pub fn advance_animations(&self, now: f64) -> bool {
        self.engine().advance_animations(now)
    }

    /// Stops the camera's animations where they are.
    pub fn cancel_animations(&self) {
        self.engine().cancel_animations();
    }

    /// Draws the map by another style file from now on, the bytes of an
    /// .imstyle file: the night in place of the day, or a file of the
    /// app's own. What `set_labels` set stays over the new file. The tiles
    /// on screen stay until the ones in the new style land: the view draws
    /// frames while `is_loading` says so. A file that cannot be read throws
    /// and leaves the map as it was. False, with the map as it was, for a
    /// file that asks for what an engine reads as it is made
    /// (`MapEngine::takes`): the view makes a new engine by that file, at
    /// this one's `camera_position`.
    pub fn set_style_file(&self, style_file: Vec<u8>, system_language: String) -> Result<bool, MapEngineError> {
        let mut settings = settings_of(&style_file, &system_language)?;
        let mut drawing = self.engine();
        if let Some((ref template, max_zoom)) = drawing.0.tile_addresses_override {
            settings.tile_source = TileArchiveLocation::Addresses { template: template.clone(), max_zoom };
            settings.maximum_zoom_level = i32::from(max_zoom);
        }
        if let Some((ref template, max_zoom)) = drawing.0.terrain_source_override {
            settings.ground_relief.is_enabled = true;
            settings.ground_relief.source.tile_url_template = template.clone();
            settings.ground_relief.source.encoding = GroundReliefEncoding::Terrarium;
            settings.ground_relief.displacement_maximum_zoom = i32::from(max_zoom);
            settings.ground_relief.camera_terrain_zoom = settings.ground_relief.camera_terrain_zoom.min(i32::from(max_zoom));
            settings.ground_relief.collapse_zoom = f64::INFINITY;
        }
        if let Some(enabled) = drawing.0.ground_relief_enabled_override {
            settings.ground_relief.is_enabled = enabled;
        }
        if !drawing.0.engine.takes(&drawing.0.tiles, &settings) {
            return Ok(false);
        }
        drawing.0.engine.set_settings(&settings);
        let labels = drawing.0.label_modifiers.over(&settings.labels);
        drawing.0.engine.set_label_settings(labels);
        drawing.0.file_labels = settings.labels;
        Ok(true)
    }

    /// Where the camera is: the latitude and longitude it looks at,
    /// degrees, its zoom, and its bearing and pitch, radians, as
    /// `set_camera_position` takes them.
    pub fn camera_position(&self) -> Vec<f64> {
        self.engine().camera_position().to_vec()
    }

    /// The camera as a frame draws it: its place, its limits where it
    /// stands, the surface under it and the scale of its ground.
    pub fn camera_snapshot(&self) -> CameraSnapshot {
        let snapshot = self.engine().camera_snapshot();
        CameraSnapshot {
            position: snapshot.position.to_vec(),
            maximum_absolute_bearing: snapshot.maximum_absolute_bearing,
            minimum_pitch: snapshot.minimum_pitch,
            maximum_pitch: snapshot.maximum_pitch,
            is_spherical: snapshot.is_spherical,
            planning_zoom: self.engine().planning_zoom(),
            meters_per_point: snapshot.meters_per_point,
            globe_radius_scale: snapshot.globe_radius_scale,
            padding: vec![snapshot.padding.top, snapshot.padding.left, snapshot.padding.bottom, snapshot.padding.right],
        }
    }

    /// The labels the app's code sets over the style file's: whether the
    /// map has them, and the language of their names by its code (`"en"`,
    /// `"ru"`, `"pt-BR"`; the names are looked up by its language part).
    /// `None` leaves what the file says. The tiles are made again; the
    /// ones on screen stay until the new ones land, and the view draws
    /// frames while `is_loading` says so. Nothing happens when the labels
    /// are already so.
    pub fn set_labels(&self, enabled: Option<bool>, language: Option<String>) {
        let mut drawing = self.engine();
        drawing.0.label_modifiers = LabelModifiers { is_enabled: enabled, language };
        let labels = drawing.0.label_modifiers.over(&drawing.0.file_labels);
        drawing.0.engine.set_label_settings(labels);
    }

    /// Whether the map has labels.
    pub fn labels_enabled(&self) -> bool {
        self.engine().label_settings().is_enabled
    }

    /// The labels' language, its code normalized (`"pt-br"`).
    pub fn label_language(&self) -> String {
        self.engine().label_settings().language.code().to_owned()
    }

    /// What draws the pictures of the app's pins: set before the pins are.
    pub fn set_pin_images(&self, images: Arc<dyn EnginePinImages>) {
        self.engine().set_pin_images(Arc::new(PinPictures(images)));
    }

    /// The app's pins as they are now, all of them: a pin the map had
    /// glides to a new coordinate, and one that is not among them is gone.
    pub fn set_pins(&self, pins: Vec<EnginePin>) {
        let pins = pins
            .into_iter()
            .map(|pin| Pin {
                id: pin.id,
                latitude: pin.latitude,
                longitude: pin.longitude,
                image: pin.image,
                count: pin.count,
                border_color: pin.border_color.and_then(|color| color.try_into().ok()),
                screen_size_scale: pin.screen_size_scale,
                is_selected: pin.is_selected,
                draw_priority: pin.draw_priority,
                is_event: pin.is_event,
            })
            .collect();
        self.engine().set_pins(pins);
    }

    /// What reads the files of the app's 3D models: set before the models are.
    pub fn set_model_files(&self, files: Arc<dyn EngineModelFiles>) {
        self.engine().set_model_files(Arc::new(ModelFilesOfHost(files)));
    }

    /// The app's 3D models as they are now, all of them. A model the map
    /// had glides to a new coordinate, takes its new orientation, scale
    /// and altitude over the seconds `turns` names for it, flies along the
    /// path `flights` gives it, and stops the flight it is on when it is
    /// among `cancelled`. One that is not among `models` is gone.
    pub fn set_scene_models(&self, models: Vec<EngineSceneModel>, turns: Vec<EngineSceneModelTurn>, flights: Vec<EngineSceneModelFlight>, cancelled: Vec<u64>) {
        use map_renderer::camera_follow::PathCurve;
        let models = models
            .into_iter()
            .map(|model| map_renderer::SceneModel {
                id: model.id,
                source: model.source,
                latitude: model.latitude,
                longitude: model.longitude,
                altitude_meters: model.altitude_meters,
                heading_degrees: model.heading_degrees,
                pitch_degrees: model.pitch_degrees,
                roll_degrees: model.roll_degrees,
                scale: model.scale,
                fit_diameter_meters: model.fit_diameter_meters,
                cuts_into_ground: model.cuts_into_ground,
            })
            .collect();
        let turns = turns.into_iter().map(|turn| (turn.id, turn.duration)).collect();
        let flights = flights
            .into_iter()
            .map(|flight| {
                let animation = map_renderer::PathAnimation {
                    waypoints: flight.path.as_chunks::<2>().0.to_vec(),
                    base_altitude_meters: flight.base_altitude_meters,
                    peak_altitude_meters: flight.peak_altitude_meters,
                    duration: flight.duration,
                    curve: if flight.eases_out { PathCurve::EaseOut } else { PathCurve::Linear },
                    applies_heading: flight.applies_heading,
                    applies_pitch: flight.applies_pitch,
                    generation: flight.generation,
                };
                (flight.id, animation)
            })
            .collect();
        self.engine().set_scene_models(models, &turns, flights, &cancelled);
    }

    /// The flights of models along paths that ended since the last call.
    pub fn scene_model_flight_ends(&self) -> Vec<EngineSceneModelFlightEnd> {
        let ends = self.engine().scene_model_path_results();
        ends.into_iter()
            .map(|end| EngineSceneModelFlightEnd { id: end.id, generation: end.generation, finished: end.finished, latitude: end.latitude, longitude: end.longitude, altitude_meters: end.altitude_meters, heading_degrees: end.heading_degrees, pitch_degrees: end.pitch_degrees })
            .collect()
    }

    /// The model the last frame drew at a point, in points from the view's
    /// top left corner: the nearest one under it, what a tap there finds.
    pub fn scene_model_at(&self, x: f64, y: f64) -> Option<EngineSceneModelHit> {
        self.engine().scene_model_at(x, y).map(|hit| EngineSceneModelHit { id: hit.id, latitude: hit.coordinate[0], longitude: hit.coordinate[1] })
    }

    /// The app's models whose mesh is not in, and the model archive's
    /// tiles the last frame wanted that are not in yet: what a still of
    /// the map waits for beside its tiles.
    pub fn pending_model_count(&self) -> u32 {
        let engine = self.engine();
        (engine.pending_scene_models() + engine.pending_model_tiles()) as u32
    }

    /// The files of the app's models the last frame showed whose mesh has
    /// not finished loading (the Swift `pendingSceneModelMeshCount`): the
    /// model archive's tiles are counted apart.
    pub fn pending_scene_model_mesh_count(&self) -> u32 {
        self.engine().pending_scene_models() as u32
    }

    /// The model archive's tiles the last frame wanted: those under the
    /// map tiles in view, at the level of detail it shows. Zero without an
    /// archive, on the globe and below the zoom the models appear at.
    pub fn model_tile_count(&self) -> u32 {
        self.engine().wanted_model_tiles() as u32
    }

    /// Those of `model_tile_count` that are not loaded yet: the buildings
    /// their models stand in for are drawn until they are.
    pub fn pending_model_tile_count(&self) -> u32 {
        self.engine().pending_model_tiles() as u32
    }

    /// Lets go of the models and the model tiles the last frame did not draw: the system is short of memory.
    pub fn trim_models(&self) {
        self.engine().trim_models();
    }

    /// The pin the last frame drew at a point, in points from the view's
    /// top left corner: the topmost one, what a tap there finds.
    pub fn pin_at(&self, x: f64, y: f64) -> Option<u64> {
        self.engine().pin_at(x, y)
    }

    /// The most memory the layers' shapes may take while they are read,
    /// and the most disk their prepared meshes may take, in bytes. A cache
    /// limit of zero keeps nothing on disk.
    pub fn set_layer_limits(&self, input_limit_bytes: u64, cache_limit_bytes: u64) {
        self.engine().set_layer_limits(input_limit_bytes, cache_limit_bytes);
    }

    /// Registers the GeoJSON file at `path` under `name`, in the place of
    /// what was there. The file is read when a layer of it is first drawn
    /// and the disk holds no mesh of it, and the same file again changes nothing.
    pub fn register_layer_geo_json_file(&self, name: String, path: String) {
        self.engine().register_layer_source(&name, LayerSourceData::GeoJsonFile(path.into()));
    }

    /// Registers a GeoJSON document the app holds under `name`. `identity`
    /// tells the data apart from other data given under the name, and
    /// `source` hands the document over when its shapes are needed.
    pub fn register_layer_geo_json(&self, name: String, identity: String, source: Arc<dyn EngineLayerSource>) {
        self.engine().register_layer_source(&name, LayerSourceData::GeoJson { identity, bytes: Arc::new(move || source.geo_json()) });
    }

    /// Registers shapes built in code under `name`, told apart by
    /// `identity`: `source` hands them over when they are needed.
    pub fn register_layer_shapes(&self, name: String, identity: String, source: Arc<dyn EngineLayerSource>) {
        let shapes = move || {
            let shapes = source.shapes()?;
            FlatShapes {
                coordinates: shapes.coordinates,
                polygon_ring_counts: shapes.polygon_ring_counts,
                ring_sizes: shapes.ring_sizes,
                polyline_sizes: shapes.polyline_sizes,
                point_count: shapes.point_count,
                ids: shapes.ids,
                polygon_styles: shapes.polygon_styles,
                polyline_styles: shapes.polyline_styles,
                point_styles: shapes.point_styles,
                style_of: shapes.style_of,
            }
            .into_shapes()
        };
        self.engine().register_layer_source(&name, LayerSourceData::Shapes { identity, shapes: Arc::new(shapes) });
    }

    /// Removes a source. A layer that names it draws nothing until a source is registered under the name again.
    pub fn unregister_layer_source(&self, name: String) {
        self.engine().unregister_layer_source(&name);
    }

    /// The layers of the app's data as they are now, all of them, in the
    /// order they draw. A layer whose styles are not 24 floats is left out.
    pub fn set_layers(&self, layers: Vec<EngineLayer>) {
        let layers = layers
            .into_iter()
            .filter_map(|layer| {
                Some(Layer { id: layer.id, source: layer.source, styles: LayerStyles::from_floats(&layer.styles)?, is_visible: layer.is_visible, zoom_range: (layer.minimum_zoom, layer.maximum_zoom), hides_behind_terrain: layer.hides_behind_terrain })
            })
            .collect();
        self.engine().set_layers(layers);
    }

    /// Whether the shapes of the drawn layers are kept at hand for
    /// `layer_shape_at`: on while the app listens to taps on its layers.
    pub fn set_layer_picks_wanted(&self, wanted: bool) {
        self.engine().set_layer_picks_wanted(wanted);
    }

    /// The shape of a layer the last frame drew at a point, in points from
    /// the view's top left corner: of the layer drawn last first, and
    /// within a layer its points, then its lines, then its zones.
    pub fn layer_shape_at(&self, x: f64, y: f64) -> Option<LayerShapeHit> {
        self.engine().layer_shape_at(x, y).map(|hit| LayerShapeHit { layer_id: hit.layer_id, shape_id: hit.shape_id, latitude: hit.coordinate[0], longitude: hit.coordinate[1] })
    }

    /// The sources that cannot be drawn, when one failed or a failure went
    /// since this was last asked, and nothing otherwise.
    pub fn take_layer_source_failures(&self) -> Option<LayerSourceFailures> {
        let (current, reported) = self.engine().take_layer_source_failures()?;
        Some(LayerSourceFailures { current: current.into_iter().map(layer_source_failure).collect(), reported: reported.into_iter().map(layer_source_failure).collect() })
    }

    /// The layers the last frame drew whose mesh is on its way.
    pub fn pending_layer_meshes(&self) -> u32 {
        self.engine().pending_layer_meshes() as u32
    }

    /// Lets go of the meshes of the layers that are not drawn and of the
    /// shapes nothing needs, for an app short of memory.
    pub fn release_undrawn_layers(&self) {
        self.engine().release_undrawn_layers();
    }

    /// The latitude and longitude, degrees, under a point of the view, in
    /// points from its top left, by the frame last drawn. Nothing where
    /// the point is not on the map, and before the first frame.
    pub fn coordinate_at(&self, x: f64, y: f64) -> Option<Vec<f64>> {
        self.engine().coordinate_at(x, y).map(Vec::from)
    }

    /// The point of the view a coordinate is drawn at, in points from its
    /// top left, by the frame last drawn. Nothing on the far side of the
    /// globe and behind the camera.
    pub fn point_for(&self, latitude: f64, longitude: f64) -> Option<Vec<f64>> {
        self.engine().point_for(latitude, longitude).map(Vec::from)
    }

    /// The places the app keeps views of its own over: latitudes and
    /// longitudes in degrees, one after the other.
    pub fn set_annotations(&self, coordinates: Vec<f64>) {
        self.engine().set_annotations(coordinates.as_chunks::<2>().0);
    }

    /// Where each of those places stands in the frame last drawn: three
    /// floats a place in the machine's byte order, its point of the view,
    /// in points from the top left, and what the globe's horizon leaves
    /// of it. Bytes, so a frame hands them over with no number boxed.
    pub fn annotation_points(&self) -> Vec<u8> {
        let mut points = Vec::new();
        self.engine().annotation_points(&mut points);
        points.iter().flat_map(|value| value.to_ne_bytes()).collect()
    }

    /// A tilt of the camera by an angle, radians.
    pub fn tilt(&self, delta: f64) {
        self.engine().tilt(delta);
    }

    /// A two-finger tilt drag by a vertical distance in points, down
    /// tilting further: the camera eases to the new pitch from `now`,
    /// seconds on the clock of `advance_animations`.
    pub fn tilt_by_drag(&self, translation_y: f64, now: f64) {
        self.engine().tilt_by_drag(translation_y, now);
    }

    /// The bearing and the pitch a control asks for, radians: the camera eases to them from `now`, seconds.
    pub fn set_angle_target(&self, bearing: f64, pitch: f64, now: f64) {
        self.engine().set_angle_target(bearing, pitch, now);
    }

    /// The debug panel the view draws over the map, as the style file states it.
    pub fn debug_panel(&self) -> DebugPanel {
        let settings = self.engine().debug_settings();
        DebugPanel {
            is_enabled: settings.enable_debug_panel,
            shows_zoom_badge: settings.shows_zoom_badge,
            coordinate_scale: settings.coordinate_scale,
            diagnostics_scale: settings.diagnostics_scale,
            left_padding: settings.left_padding,
            top_padding: settings.top_padding,
            section_spacing: settings.section_spacing,
            text_color: settings.text_color.to_vec(),
        }
    }

    /// What the debug panel shows of the frame last drawn and of the
    /// engine now, none before the first frame.
    pub fn debug_report(&self) -> Option<DebugReport> {
        let frame = (*self.last_frame.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))?;
        let engine = self.engine();
        Some(DebugReport {
            camera: engine.camera_position().to_vec(),
            planning_zoom: engine.planning_zoom(),
            pending_tiles: engine.pending_tiles() as u32,
            gpu_milliseconds: engine.last_gpu_seconds().map(|seconds| seconds * 1000.0),
            frame,
        })
    }

    /// Whether and how long the view keeps the engine of a map with no window, as the style file states it.
    pub fn view_reuse(&self) -> ViewReuse {
        let settings = self.engine().view_reuse_settings();
        ViewReuse { is_enabled: settings.is_enabled, parked_time_to_live: settings.parked_time_to_live }
    }

    /// Lets go of the window, which is going away: the engine keeps what
    /// it drew with and draws nothing until `set_window`.
    pub fn leave_window(&self) {
        let mut drawing = self.drawing.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        drawing.engine.leave_window();
        // After the engine's pictures of it.
        drawing._window = None;
    }

    /// Draws into another window from now on, a number
    /// `NativeWindows.acquire` gave, which the engine takes over, `width`
    /// by `height` pixels. False when it cannot, the window let go of:
    /// the view makes an engine anew.
    pub fn set_window(&self, window: i64, width: i32, height: i32) -> bool {
        let Some(pointer) = NonNull::new(window as *mut ndk_sys::ANativeWindow) else { return false };
        // Safety: the number is `acquire`'s, with the reference it took, handed over once.
        let window = unsafe { NativeWindow::from_ptr(pointer) };
        let mut drawing = self.drawing.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // Safety: the window is kept beside the engine and dropped after its pictures.
        if !unsafe { drawing.engine.set_window(window.ptr().as_ptr().cast(), width.max(1) as u32, height.max(1) as u32) } {
            // Whatever was made over the window goes before the window does.
            drawing.engine.leave_window();
            drawing._window = None;
            return false;
        }
        drawing._window = Some(window);
        true
    }

    /// How often the view draws, as the style file states it.
    pub fn render_loop(&self) -> RenderLoop {
        let settings = self.engine().render_loop_settings();
        RenderLoop { force_continuous_rendering: settings.force_continuous_rendering, interaction_frames_per_second: settings.interaction_frames_per_second, label_fade_frames_per_second: settings.label_fade_frames_per_second }
    }

    /// Whether the frames to come are the labels' fades alone, the camera at rest: the view may draw them at the fades' own rate.
    pub fn is_fading_slowly(&self) -> bool {
        self.engine().is_fading_slowly()
    }

    /// The gestures the view reads by the style file: whether a double
    /// tap zooms in (with it off a tap need not wait for a second one),
    /// and whether the bottom corners are the pitch's and the zoom's drag zones.
    pub fn gestures(&self) -> Gestures {
        let settings = self.engine().gesture_settings();
        Gestures { is_double_tap_zoom_enabled: settings.is_double_tap_zoom_enabled, is_pitch_zone_enabled: settings.is_pitch_zone_enabled, is_zoom_zone_enabled: settings.is_zoom_zone_enabled, are_controls_hidden: settings.are_controls_hidden }
    }

    /// A drag in the zoom zone by a vertical distance in points at a velocity in points a second, in a zone `zone_height` points high: up zooms in.
    pub fn zoom_by_zone_drag(&self, translation_y: f64, velocity_y: f64, zone_height: f64) {
        self.engine().zoom_by_zone_drag(translation_y, velocity_y, zone_height);
    }

    /// A drag in the pitch zone by a vertical distance in points, in a zone `zone_height` points high: down tilts further, eased from `now`, seconds.
    pub fn tilt_by_zone_drag(&self, translation_y: f64, zone_height: f64, now: f64) {
        self.engine().tilt_by_zone_drag(translation_y, zone_height, now);
    }

    /// The camera at a latitude and longitude in degrees, the bearing and the pitch in radians. True when taken.
    pub fn set_camera_position(&self, latitude: f64, longitude: f64, zoom: f64, bearing: f64, pitch: f64) -> bool {
        match self.engine().set_camera_position(latitude, longitude, zoom, bearing, pitch) {
            Ok(()) => true,
            Err(why) => {
                log::warn!("the camera position was not taken: {why}");
                false
            }
        }
    }

    // ---- Endure Run 1 & Run 2: Archives, Terrain, Buildings, Kits, Props, Water, Weather, Overlays, Avatar & Picking ----

    /// Configures the primary model-tile archive URL (PMTiles path/URL or addressed `{z}/{x}/{y}.tile` template).
    pub fn set_model_archive(&self, url: Option<String>) {
        self.engine().set_model_archive_url(url);
    }

    /// Configures the dedicated distant-horizon landmark archive URL (PMTiles or addressed `{z}/{x}/{y}.tile`).
    pub fn set_landmark_archive(&self, url: Option<String>) {
        self.engine().set_landmark_archive_url(url);
    }

    /// Overrides the vector tile URL template (`{z}`, `{x}`, `{y}`) and its maximum zoom at runtime.
    pub fn set_tile_addresses(&self, template: String, max_zoom: u8) {
        let mut drawing = self.engine();
        drawing.0.tile_addresses_override = Some((template.clone(), max_zoom));
        drawing.0.engine.set_tile_addresses(template, max_zoom);
    }

    /// Configures and enables a Terrarium terrain tile source (`{z}`, `{x}`, `{y}`) for 3D ground relief.
    pub fn set_terrain_source(&self, template: String, max_zoom: u8) {
        let mut drawing = self.engine();
        drawing.0.terrain_source_override = Some((template.clone(), max_zoom));
        drawing.0.ground_relief_enabled_override = Some(true);
        drawing.0.engine.set_terrain_source(template, max_zoom);
    }

    /// Enables or disables 3D ground relief rendering.
    pub fn set_ground_relief_enabled(&self, enabled: bool) {
        let mut drawing = self.engine();
        drawing.0.ground_relief_enabled_override = Some(enabled);
        drawing.0.engine.set_ground_relief_enabled(enabled);
    }

    /// Enables or disables automatic low-zoom 3D globe presentation.
    pub fn set_globe_enabled(&self, enabled: bool) {
        self.engine().set_globe_enabled(enabled);
    }

    /// Enables or disables directional shadow mapping.
    pub fn set_shadows_enabled(&self, enabled: bool) {
        self.engine().set_shadows_enabled(enabled);
    }

    /// Enables or disables Data Saver mode (skips speculative around-tile prefetching; visible tiles unaffected).
    pub fn set_save_data(&self, enabled: bool) {
        self.engine().set_save_data(enabled);
    }

    /// Whether directional shadow mapping is enabled.
    pub fn shadows_enabled(&self) -> bool {
        self.engine().shadows_enabled()
    }

    /// Suppresses plain extruded basemap buildings matching `ids` (raw 44-bit OSM IDs or Protomaps feature IDs).
    pub fn set_hidden_building_ids(&self, ids: Vec<u64>) {
        self.engine().set_suppressed_building_ids(&ids);
    }

    /// Suppresses plain extruded buildings atomically for every `(z, x, y)` tile covered by
    /// procedural Endure buildings (including z15 children of z14 quartered tiles).
    pub fn set_procedural_covered_tiles(&self, tiles: Vec<FfiTileCoord>) {
        let coords = tiles.into_iter().map(|t| (i32::from(t.z), t.x as i32, t.y as i32)).collect();
        self.engine().set_procedural_covered_tiles(coords);
    }

    /// Returns the sorted, deduplicated 44-bit OSM IDs currently replaced by drawn 3D model tiles.
    pub fn model_archive_replaced_osm_ids(&self) -> Vec<u64> {
        self.engine().model_archive_replaced_osm_ids()
    }

    /// Number of 3D model tiles drawn in the most recent frame.
    pub fn model_tile_drawn_count(&self) -> u32 {
        self.engine().model_tile_drawn_count()
    }

    /// Total instanced prop/tree instances actively scheduled for drawing in the last frame.
    pub fn endure_drawn_instanced_prop_count(&self) -> u32 {
        self.engine().endure_drawn_instanced_prop_count()
    }

    /// Monotonically incremented whenever any new ground relief tile finishes loading or welds.
    pub fn relief_revision(&self) -> u64 {
        self.engine().relief_revision()
    }

    /// Bilinearly samples terrain elevation in metres at `(longitude, latitude)`
    /// from the finest loaded relief tile, or `None` if no relief tile covers the point yet.
    pub fn elevation(&self, longitude: f64, latitude: f64) -> Option<f32> {
        self.engine().elevation(longitude, latitude).map(|v| v as f32)
    }

    /// Returns the current camera snapshot `(latitude, longitude, zoom, bearing, pitch)`.
    pub fn camera_state_snapshot(&self) -> FfiCameraSnapshot {
        let pos = self.engine().camera_state_snapshot().position;
        FfiCameraSnapshot { latitude: pos[0], longitude: pos[1], zoom: pos[2], bearing: pos[3], pitch: pos[4] }
    }

    /// Smoothly flies (or snaps when `duration_sec <= 0`) to frame the geographic bounding box
    /// within the padded viewport, capped at `max_zoom`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_bounds(
        &self,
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
        self.engine().fit_bounds(south_lat, west_lng, north_lat, east_lng, pad_top, pad_left, pad_bottom, pad_right, max_zoom, duration_sec);
    }

    /// Projects geographic `(lng, lat)` in degrees to device screen pixels `(x, y)`.
    pub fn project_coordinate(&self, lng: f64, lat: f64) -> Option<FfiScreenPoint> {
        self.engine().project_coordinate(lng, lat).map(|[x, y]| FfiScreenPoint { x, y })
    }

    /// Projects geographic `(lng, lat)` in degrees at `altitude_meters` above local ground
    /// to device screen pixels `(x, y)`.
    pub fn project_coordinate_at_altitude(&self, lng: f64, lat: f64, altitude_meters: f64) -> Option<FfiScreenPoint> {
        self.engine().project_coordinate_at_altitude(lng, lat, altitude_meters).map(|[x, y]| FfiScreenPoint { x, y })
    }

    /// Unprojects device screen pixels `(screen_x, screen_y)` back to geographic `(lng, lat)` in degrees.
    pub fn unproject_point(&self, screen_x: f32, screen_y: f32) -> Option<FfiGeoPoint2> {
        self.engine().unproject_point(screen_x, screen_y).map(|[lng, lat]| FfiGeoPoint2 { lng, lat })
    }

    /// Clusters geographic points deterministically via shared `map_frame::cluster::cluster_points`.
    pub fn cluster_points_2d(&self, points: Vec<FfiClusterInputPoint>, zoom: f64, radius_px: f64, max_zoom: f64) -> Vec<FfiClusterOutput> {
        let converted: Vec<ClusterInputPoint> = points.into_iter().map(Into::into).collect();
        self.engine().cluster_points_2d(&converted, zoom, radius_px, max_zoom).into_iter().map(Into::into).collect()
    }

    /// Updates the Endure environment uniform (sun/night/dusk/fog/snow/wetness/highlightSeed)
    /// and syncs `night` to the model-tile subsystem.
    pub fn set_endure_environment(&self, env: FfiEndureEnvironment) {
        self.engine().set_endure_environment(env.into());
    }

    /// Hot-swaps the active map style, scene colors, and label visibility to one of the
    /// 4 built-in Endure `.imstyle` presets (`Light`, `Dark`, `AncientLight`, `AncientDark`).
    pub fn set_endure_style_preset(&self, preset: FfiEndureStylePreset) {
        let mut drawing = self.engine();
        drawing.0.engine.set_endure_style_preset(preset.into());
        let preset_labels = drawing.0.engine.label_settings();
        drawing.0.file_labels = preset_labels.clone();
        let labels = drawing.0.label_modifiers.over(&preset_labels);
        drawing.0.engine.set_label_settings(labels);
    }

    /// Uploads procedural building palette v4 (sRGB Nearest) and facade atlas v2 (sRGB linear-mipmapped).
    pub fn set_procedural_building_textures(&self, palette_rgba: Vec<u8>, pal_w: u32, pal_h: u32, facade_rgba: Vec<u8>, fac_w: u32, fac_h: u32) {
        if let Err(err) = self.engine().set_procedural_building_textures(&palette_rgba, pal_w, pal_h, &facade_rgba, fac_w, fac_h) {
            log::error!("failed to upload procedural building textures: {err}");
        }
    }

    /// Uploads or replaces a strict v2 14-float procedural building tile with optional relief anchors
    /// and pick spans. Rejects legacy v1 (12-float) and malformed buffers loudly with `MapEngineError::BuildingTile`.
    #[uniffi::method(default(building_anchors = [], building_spans = []))]
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_procedural_building_tile(
        &self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: Vec<f32>,
        opaque_indices: Vec<u32>,
        contact_indices: Vec<u32>,
        byte_budget_bytes: u64,
        building_anchors: Vec<f32>,
        building_spans: Vec<FfiEndureKitBuildingPickSpan>,
    ) -> Result<(), MapEngineError> {
        let budget = usize::try_from(byte_budget_bytes).unwrap_or(usize::MAX);
        let spans: Vec<EndureKitBuildingPickSpan> = building_spans.into_iter().map(Into::into).collect();
        self.engine()
            .try_upsert_procedural_building_tile_with_spans(key, tile_lat, tile_lng, &vertices, &opaque_indices, &contact_indices, &building_anchors, spans, budget)
            .map_err(|reason| {
                log::error!("procedural building tile rejected: {reason}");
                MapEngineError::BuildingTile { reason }
            })
    }

    /// Removes a procedural building tile by key.
    pub fn remove_procedural_building_tile(&self, key: String) -> bool {
        self.engine().remove_procedural_building_tile(&key)
    }

    /// Sets the highlighted procedural building seed (`0.0` clears highlight).
    pub fn set_highlighted_building_seed(&self, seed: f32) {
        self.engine().set_highlighted_building_seed(seed);
    }

    /// Currently highlighted procedural building seed (`0.0` = none).
    pub fn highlighted_building_seed(&self) -> f32 {
        self.engine().highlighted_building_seed()
    }

    // ---- Pack-Building Kit Tiles & IMKT v1/v2 ----

    /// Uploads or replaces a shared sRGB pack palette texture (`Nearest` + `ClampToEdge`)
    /// referenced by pack-building kit modules via `palette_id`.
    pub fn set_kit_palette_rgba(&self, palette_id: String, rgba: Vec<u8>, width: u32, height: u32) {
        if let Err(err) = self.engine().set_kit_palette_rgba(palette_id, &rgba, width, height) {
            log::error!("failed to upload kit palette texture: {err}");
        }
    }

    /// Registers or replaces a pack-building kit module mesh (`pos3 + normal3 + uv2`)
    /// with standard and night-lit submesh index lists.
    pub fn register_kit_module(&self, module_key: String, palette_id: String, vertices: Vec<f32>, std_indices: Vec<u32>, night_indices: Vec<u32>) {
        if let Err(why) = self.engine().register_kit_module(module_key.clone(), palette_id, &vertices, &std_indices, &night_indices) {
            log::warn!("failed to register kit module '{module_key}': {why}");
        }
    }

    /// Returns `true` if `module_key` is currently cached on the GPU.
    pub fn has_kit_module(&self, module_key: String) -> bool {
        self.engine().has_kit_module(&module_key)
    }

    /// Validates and retains a raw `.immkit` binary pack in CPU memory without uploading unused
    /// module geometry to the GPU. Returns the number of modules in the pack, or `0` on error.
    pub fn load_kit_pack_immkit(&self, pack_name: String, bytes: Vec<u8>) -> u32 {
        match self.engine().load_kit_pack_immkit(pack_name.clone(), bytes) {
            Ok(count) => count as u32,
            Err(why) => {
                log::warn!("failed to load .immkit pack '{pack_name}': {why}");
                0
            }
        }
    }

    /// Returns `true` if the `.immkit` pack `pack_name` is currently loaded in CPU memory.
    pub fn has_kit_pack_immkit(&self, pack_name: String) -> bool {
        self.engine().has_kit_pack_immkit(&pack_name)
    }

    /// Uploads one module from a loaded `.immkit` pack directly into GPU buffers.
    pub fn register_kit_module_from_immkit(&self, pack_name: String, module_id: String, module_key: String, palette_id: String) -> bool {
        match self.engine().register_kit_module_from_immkit(&pack_name, &module_id, module_key.clone(), palette_id) {
            Ok(()) => true,
            Err(why) => {
                log::warn!("failed to register kit module '{module_key}' from pack '{pack_name}': {why}");
                false
            }
        }
    }

    /// Releases the retained `.immkit` pack bytes for `pack_name` from CPU memory.
    pub fn unload_kit_pack_immkit(&self, pack_name: String) {
        let _ = self.engine().unload_kit_pack_immkit(&pack_name);
    }

    /// Parses the 32-byte IMKT v2 header and returns lightweight camelCase JSON metadata, or `""` on error.
    pub fn parse_immkit_v2_header_json(&self, bytes: Vec<u8>) -> String {
        parse_immkit_v2_header_json(bytes)
    }

    /// Parses the IMKT v2 directory block from a prefix slice and returns lightweight camelCase JSON metadata, or `""` on error.
    pub fn parse_immkit_v2_directory_json(&self, bytes: Vec<u8>) -> String {
        parse_immkit_v2_directory_json(bytes)
    }

    /// Decodes a single IMKT v2 module chunk (raw or RFC 1951 deflate-raw), uploads its GPU
    /// buffers, and immediately drops any temporary CPU buffer so zero whole-pack CPU memory is retained.
    #[allow(clippy::too_many_arguments)]
    pub fn register_kit_module_immkit_v2_chunk(
        &self,
        module_key: String,
        palette_id: String,
        vertex_count: u32,
        std_index_count: u32,
        night_index_count: u32,
        codec: u32,
        chunk_bytes: Vec<u8>,
    ) -> bool {
        match self.engine().register_kit_module_immkit_v2_chunk(module_key.clone(), palette_id, vertex_count, std_index_count, night_index_count, codec, &chunk_bytes) {
            Ok(()) => true,
            Err(why) => {
                log::warn!("failed to register IMKT v2 chunk '{module_key}': {why}");
                false
            }
        }
    }

    /// Configures the LRU GPU memory cap for cached pack-building kit module meshes.
    pub fn set_kit_mesh_budget_bytes(&self, budget_bytes: u64) {
        self.engine().set_kit_mesh_budget_bytes(budget_bytes);
    }

    /// Uploads or replaces a single tile's pack-building kit instances (`16 floats` / 64 bytes per instance)
    /// grouped by `module_key` matching `ranges_json`, together with optional per-building pick spans.
    #[uniffi::method(default(building_spans = []))]
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_kit_tile_instances(
        &self,
        tile_key: String,
        tile_lat: f64,
        tile_lng: f64,
        instances: Vec<f32>,
        ranges_json: String,
        building_spans: Vec<FfiEndureKitBuildingPickSpan>,
    ) {
        let ranges = match map_renderer::parse_kit_tile_ranges_json(&ranges_json) {
            Ok(parsed) => parsed,
            Err(why) => {
                log::warn!("invalid kit tile ranges JSON for tile '{tile_key}': {why}");
                return;
            }
        };
        let spans: Vec<EndureKitBuildingPickSpan> = building_spans.into_iter().map(Into::into).collect();
        if let Err(why) = self.engine().upsert_kit_tile_instances(tile_key.clone(), tile_lat, tile_lng, &instances, ranges, spans) {
            log::warn!("failed to upsert kit tile instances '{tile_key}': {why}");
        }
    }

    /// Removes a single tile's pack-building kit instance buffer by key.
    pub fn remove_kit_tile_instances(&self, tile_key: String) {
        let _ = self.engine().remove_kit_tile_instances(&tile_key);
    }

    /// Clears all per-tile pack-building kit instance buffers.
    pub fn clear_kit_tile_instances(&self) {
        self.engine().clear_kit_tile_instances();
    }

    /// Registers per-building kit pick spans for nearest-hit ray picking.
    pub fn upsert_kit_pick_spans(&self, key: String, tile_lat: f64, tile_lng: f64, building_spans: Vec<FfiEndureKitBuildingPickSpan>) {
        let spans: Vec<EndureKitBuildingPickSpan> = building_spans.into_iter().map(Into::into).collect();
        self.engine().upsert_kit_pick_spans(key, tile_lat, tile_lng, spans);
    }

    /// Removes kit pick spans for a tile.
    pub fn remove_kit_pick_spans(&self, key: String) {
        self.engine().remove_kit_pick_spans(&key);
    }

    // ---- Instanced Environmental Props ----

    /// Registers an instanced mesh asset for T1 kits & T3 props.
    pub fn register_instanced_mesh(&self, asset_id: String, vertices: Vec<f32>, indices: Vec<u32>, texture_rgba: Option<Vec<u8>>, tex_w: u32, tex_h: u32) {
        let texture = texture_rgba.as_deref().map(|bytes| (bytes, tex_w, tex_h));
        if let Err(why) = self.engine().register_instanced_mesh(asset_id.clone(), &vertices, &indices, texture) {
            log::warn!("failed to register instanced mesh '{asset_id}': {why}");
        }
    }

    /// Sets or replaces an instanced placement batch for `asset_id`.
    pub fn set_instanced_batch(&self, batch_key: String, asset_id: String, instances: Vec<FfiEndureInstance>) {
        let converted = instances.into_iter().map(Into::into).collect();
        if let Err(why) = self.engine().set_instanced_batch(batch_key.clone(), asset_id, converted) {
            log::warn!("failed to set instanced batch '{batch_key}': {why}");
        }
    }

    /// Removes an instanced placement batch by key.
    pub fn remove_instanced_batch(&self, batch_key: String) -> bool {
        self.engine().remove_instanced_batch(&batch_key)
    }

    // ---- Ground Water & Pool Coping ----

    /// Uploads or replaces a ground water tile.
    pub fn upsert_ground_water_tile(&self, key: String, tile_lat: f64, tile_lng: f64, vertices: Vec<f32>, indices: Vec<u32>) {
        if let Err(why) = self.engine().upsert_ground_water_tile(key.clone(), tile_lat, tile_lng, &vertices, &indices) {
            log::warn!("failed to upsert ground water tile '{key}': {why}");
        }
    }

    /// Removes a ground water tile by key.
    pub fn remove_ground_water_tile(&self, key: String) -> bool {
        self.engine().remove_ground_water_tile(&key)
    }

    // ---- Weather, Overlays, 2D Vectors, Pins, Routes & User Location ----

    /// Updates volumetric precipitation, clouds, and lightning bolt state.
    pub fn set_weather_state(&self, weather: FfiEndureWeather) {
        self.engine().set_weather_state(weather.into());
    }

    /// Sets terrain-draped 3D route ribbons.
    pub fn set_draped_routes(&self, routes: Vec<FfiEndureDrapedRoute>) {
        let converted = routes.into_iter().map(Into::into).collect();
        self.engine().set_draped_routes(converted);
    }

    /// Updates the live user-location blue dot, pulsing accuracy ring, and compass heading cone.
    pub fn set_user_location(&self, lng: f64, lat: f64, accuracy_m: f32, heading_deg: Option<f32>, visible: bool) {
        self.engine().set_user_location(lng, lat, accuracy_m, heading_deg, visible);
    }

    /// Replaces the active set of GPU-rendered 2D screen-space pins & clusters.
    pub fn set_pins_2d(&self, pins: Vec<FfiEndurePin2D>) {
        let converted = pins.into_iter().map(Into::into).collect();
        self.engine().set_pins_2d(converted);
    }

    /// Hit-tests GPU 2D pins at `(screen_x, screen_y)` in device pixels.
    pub fn pick_pin_2d(&self, screen_x: f32, screen_y: f32) -> Option<FfiEndurePin2D> {
        self.engine().pick_pin_2d(screen_x, screen_y).map(Into::into)
    }

    /// Sets 2D circles/discs (screen-pixel or ground-metre radius) for `layer_id`.
    pub fn set_circles_2d(&self, layer_id: String, circles: Vec<FfiEndureCircle2D>) {
        let converted = circles.into_iter().map(Into::into).collect();
        self.engine().set_circles_2d(layer_id, converted);
    }

    /// Sets mitered 2D polylines (with optional casing) for `layer_id`.
    pub fn set_polylines_2d(&self, layer_id: String, polylines: Vec<FfiEndurePolyline2D>) {
        let converted = polylines.into_iter().map(Into::into).collect();
        self.engine().set_polylines_2d(layer_id, converted);
    }

    /// Sets GeoJSON polygons (exterior + holes, earcut-triangulated) for `layer_id`.
    pub fn set_geojson_polygons_2d(&self, layer_id: String, polygons: Vec<FfiEndurePolygon2D>) {
        let converted = polygons.into_iter().map(Into::into).collect();
        self.engine().set_geojson_polygons_2d(layer_id, converted);
    }

    /// Removes a 2D vector overlay layer by ID.
    pub fn remove_vector_layer_2d(&self, layer_id: String) -> bool {
        self.engine().remove_vector_layer_2d(&layer_id)
    }

    /// Hit-tests 2D app vector layers (circles -> polylines -> polygons) at `(screen_x, screen_y)`.
    pub fn pick_vector_layer_2d(&self, screen_x: f32, screen_y: f32, radius_px: f32) -> Option<FfiEndureVector2DHit> {
        self.engine().pick_vector_layer_2d(screen_x, screen_y, radius_px).map(Into::into)
    }

    /// Sets 3D extruded hazard/AQI/smoke overlay volumes.
    pub fn set_overlay_volumes(&self, volumes: Vec<FfiEndureOverlayVolume>) {
        let converted = volumes.into_iter().map(Into::into).collect();
        self.engine().set_overlay_volumes(converted);
    }

    /// Configures or updates an external `{z}/{x}/{y}` raster tile overlay.
    #[allow(clippy::too_many_arguments)]
    pub fn set_raster_overlay(&self, id: String, url_template: String, min_zoom: u8, max_zoom: u8, opacity: f32, fade_start_zoom: f32, fade_end_zoom: f32, visible: bool) {
        self.engine().set_raster_overlay(id, url_template, min_zoom, max_zoom, opacity, fade_start_zoom, fade_end_zoom, visible);
    }

    /// Removes an external raster tile overlay and releases its cached GPU tiles.
    pub fn remove_raster_overlay(&self, id: String) -> bool {
        self.engine().remove_raster_overlay(&id)
    }

    /// Uploads a decoded RGBA8 tile directly into an external raster tile overlay.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_raster_overlay_tile_rgba(&self, overlay_id: String, z: u8, x: u32, y: u32, width: u32, height: u32, rgba: Vec<u8>) -> bool {
        match self.engine().upsert_raster_overlay_tile_rgba(&overlay_id, z, x, y, width, height, &rgba) {
            Ok(()) => true,
            Err(why) => {
                log::warn!("failed to upsert raster overlay tile '{overlay_id}' {z}/{x}/{y}: {why}");
                false
            }
        }
    }

    /// Configures or updates a secondary MVT route vector tile overlay (e.g. `endure-martin`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_mvt_route_overlay(
        &self,
        id: String,
        url_template: String,
        source_layer: String,
        min_zoom: u8,
        max_zoom: u8,
        visible: bool,
        filter_activity_types: Vec<String>,
        selected_route_ids: Vec<String>,
    ) {
        self.engine().set_mvt_route_overlay(id, url_template, source_layer, min_zoom, max_zoom, visible, filter_activity_types, selected_route_ids);
    }

    /// Removes a secondary MVT route overlay by ID.
    pub fn remove_mvt_route_overlay(&self, id: String) -> bool {
        self.engine().remove_mvt_route_overlay(&id)
    }

    /// Clears cached tiles for an MVT route overlay so it re-fetches fresh tiles on next frame.
    pub fn refresh_mvt_route_overlay(&self, id: String) -> bool {
        self.engine().refresh_mvt_route_overlay(&id)
    }

    /// Tap hit-tests secondary MVT routes within `radius_px` (e.g. 22px for a 44x44px tap box).
    pub fn pick_mvt_routes(&self, screen_x: f32, screen_y: f32, radius_px: f32) -> Vec<FfiEndureMvtRouteHit> {
        self.engine().pick_mvt_routes(screen_x, screen_y, radius_px).into_iter().map(Into::into).collect()
    }

    // ---- Skinned GLB Scene Models (Avatar & Activity Props) ----

    /// Registers or replaces a static or skinned GLB scene model by numeric `u32` ID.
    #[allow(clippy::too_many_arguments)]
    pub fn set_scene_model_from_glb(
        &self,
        id: u32,
        glb_bytes: Vec<u8>,
        lng: f64,
        lat: f64,
        elevation_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
    ) -> Result<(), MapEngineError> {
        self.engine()
            .set_scene_model_from_glb(id as i32, &glb_bytes, lng, lat, elevation_m, bearing_deg, pitch_deg, roll_deg, scale, visible)
            .map_err(|reason| {
                log::error!("the scene model could not be loaded: {reason}");
                MapEngineError::SceneModel { reason }
            })
    }

    /// Updates a numeric-ID static or skinned scene model's pose, visibility, and optional joint matrices.
    #[uniffi::method(default(joint_matrices = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn update_scene_model(
        &self,
        id: u32,
        lng: f64,
        lat: f64,
        elevation_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
        joint_matrices: Option<Vec<f32>>,
    ) -> bool {
        self.engine().update_scene_model(id as i32, lng, lat, elevation_m, bearing_deg, pitch_deg, roll_deg, scale, visible, joint_matrices.as_deref())
    }

    /// Toggles visibility of a numeric-ID scene model.
    pub fn set_scene_model_visible(&self, id: u32, visible: bool) -> bool {
        self.engine().set_scene_model_visible(id as i32, visible)
    }

    /// Removes a numeric-ID scene model.
    pub fn remove_scene_model(&self, id: u32) -> bool {
        self.engine().remove_scene_model(id as i32)
    }

    /// Returns the local scene-space AABB in glTF metres for a loaded numeric-ID scene model,
    /// or `None` before load or after removal.
    pub fn scene_model_local_bounds(&self, id: u64) -> Option<FfiSceneModelBounds> {
        self.engine().scene_model_local_bounds(id as i32).map(|b| FfiSceneModelBounds {
            min_x: b.min_x,
            min_y: b.min_y,
            min_z: b.min_z,
            max_x: b.max_x,
            max_y: b.max_y,
            max_z: b.max_z,
            height_meters: b.height_meters,
            foot_offset_meters: b.foot_offset_meters.max(0.0),
        })
    }

    // ---- Picking, Memory Stats & Render-on-Demand ----

    /// Nearest-hit ray picking at `(screen_x, screen_y)` in device pixels across 2D pins, MVT routes,
    /// instanced props, kit building spans, archive/landmark models, procedural buildings, ground water, and terrain.
    pub fn pick(&self, screen_x: f32, screen_y: f32) -> Option<FfiEndurePickResult> {
        self.engine().pick_endure(screen_x, screen_y).map(Into::into)
    }

    /// Separate-category resident GPU memory stats across Endure world & 2D subsystems as camelCase JSON.
    pub fn endure_gpu_stats_json(&self) -> String {
        self.engine().endure_gpu_stats_json()
    }

    /// Alias of `endure_gpu_stats_json` matching pre-Vulkan Kotlin bindings.
    pub fn get_endure_gpu_stats_json(&self) -> String {
        self.engine().endure_gpu_stats_json()
    }

    /// Resident GPU memory used exclusively by procedural building and ground water tiles (bytes).
    pub fn get_building_and_water_gpu_bytes(&self) -> u64 {
        self.engine().building_and_water_gpu_bytes()
    }

    /// Total GPU memory currently used by the Endure world subsystem (bytes).
    pub fn endure_gpu_bytes(&self) -> u64 {
        self.engine().endure_gpu_bytes()
    }

    /// Total GPU frames rendered on this engine instance.
    pub fn frame_count(&self) -> u64 {
        self.engine().frame_count()
    }

    /// Returns `true` when ambient animated effects (water, clouds, precip, wind, routes, or location pulse) exist.
    pub fn has_ambient_animation(&self) -> bool {
        self.engine().has_ambient_animation()
    }

    /// Returns `true` when ambient animations, camera flights, or fades require continuous redraws.
    pub fn needs_continuous_redraw(&self) -> bool {
        self.engine().needs_continuous_redraw()
    }

    /// Releases all dynamic Endure GPU resources (buildings, water, kits, props, routes, volumes).
    pub fn clear_endure_resources(&self) {
        self.engine().clear_endure_resources();
    }

    /// Returns `true` when a live Vulkan window/offscreen surface is attached (not parked via `leave_window`).
    pub fn is_surface_attached(&self) -> bool {
        self.engine().is_surface_attached()
    }

    /// Returns the active GPU backend identifier (`"vulkan"`).
    pub fn backend_name(&self) -> String {
        self.engine().backend_name().to_owned()
    }
}

impl ImmersiveMapEngine {
    /// The engine, for one call. A call that panicked mid-way leaves it as it left it.
    fn engine(&self) -> EngineGuard<'_> {
        EngineGuard(self.drawing.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))
    }
}

struct EngineGuard<'a>(MutexGuard<'a, Drawing>);

impl std::ops::Deref for EngineGuard<'_> {
    type Target = MapEngine;
    fn deref(&self) -> &MapEngine {
        &self.0.engine
    }
}

impl std::ops::DerefMut for EngineGuard<'_> {
    fn deref_mut(&mut self) -> &mut MapEngine {
        &mut self.0.engine
    }
}
