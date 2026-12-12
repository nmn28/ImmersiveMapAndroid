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
use map_render::labels::atlases::LabelImages;
use map_render::{LabelLanguage, LabelSettings, MapEngine, MapSettings, TileSettings};
use ndk::native_window::NativeWindow;
use raw_window_handle::{AndroidDisplayHandle, AndroidNdkWindowHandle, RawDisplayHandle, RawWindowHandle};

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

/// Why an engine could not be made, a style file not taken, or a 3D model not loaded.
#[derive(Debug, uniffi::Error)]
pub enum MapEngineError {
    /// The window, the GPU or the device refused: the reason says which.
    Creation { reason: String },
    /// The bytes are not a style file the engine draws by: not one at all,
    /// damaged, of another layout, or not whole.
    StyleFile { reason: String },
    /// A 3D scene model (GLB) could not be parsed or uploaded.
    SceneModel { reason: String },
}

impl std::fmt::Display for MapEngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Creation { reason } => write!(f, "the engine could not be made: {reason}"),
            Self::StyleFile { reason } => write!(f, "the style file could not be read: {reason}"),
            Self::SceneModel { reason } => write!(f, "the scene model could not be loaded: {reason}"),
        }
    }
}

impl std::error::Error for MapEngineError {}

/// The images the labels are drawn from, as the app ships them (the
/// library's `atlas.webp`, `atlas_thin.webp` and `poi_sprites.webp` assets,
/// from the core's `map-assets`). With them the tiles lay their labels out.
#[derive(uniffi::Record)]
pub struct EngineLabelImages {
    pub text_atlas: Vec<u8>,
    pub thin_text_atlas: Vec<u8>,
    pub poi_sprites: Vec<u8>,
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
    label_modifiers: LabelModifiers,
    /// Runtime tile address override, preserved across `set_style_file` calls.
    tile_addresses_override: Option<(String, u8)>,
    _window: NativeWindow,
}

/// The settings of a style file's bytes, the names in `system_language` where the file names no language.
fn settings_of(style_file: &[u8], system_language: &str) -> Result<MapSettings, MapEngineError> {
    MapSettings::from_style_file(style_file, system_language).map_err(|error| {
        let reason = error.to_string();
        log::error!("the style file could not be read: {reason}");
        MapEngineError::StyleFile { reason }
    })
}

/// The map's engine, drawing to one native window.
#[derive(uniffi::Object)]
pub struct ImmersiveMapEngine {
    drawing: Mutex<Drawing>,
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
    /// the images, and the trees of the woods and the parks when
    /// `tree_model` brings the model (the library's
    /// `tree_broadleaf.immtree` asset, from the core's `map-assets`).
    #[uniffi::constructor(default(
        tile_url_template = None,
        tile_url_max_zoom = None,
        terrain_url_template = None,
        terrain_max_zoom = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        window: i64,
        cache_dir: String,
        width: i32,
        height: i32,
        density: f32,
        style_file: Vec<u8>,
        system_language: String,
        overview_archive: Option<Vec<u8>>,
        labels: Option<EngineLabelImages>,
        tree_model: Option<Vec<u8>>,
        tile_url_template: Option<String>,
        tile_url_max_zoom: Option<u8>,
        terrain_url_template: Option<String>,
        terrain_max_zoom: Option<u8>,
    ) -> Result<Arc<Self>, MapEngineError> {
        init_logging();
        let failed = |reason: String| {
            log::error!("the engine could not be made: {reason}");
            MapEngineError::Creation { reason }
        };
        let pointer = NonNull::new(window as *mut ndk_sys::ANativeWindow).ok_or_else(|| failed("no native window".to_owned()))?;
        // Safety: the number is `acquire`'s, with the reference it took, handed over once.
        let window = unsafe { NativeWindow::from_ptr(pointer) };
        // Before anything is made of the window: with no file there is nothing to draw by.
        let mut settings = settings_of(&style_file, &system_language)?;
        let mut tile_addresses_override = None;
        if let Some(template) = tile_url_template {
            let max_zoom = tile_url_max_zoom.unwrap_or(14);
            settings = settings.with_tile_addresses(template.clone(), max_zoom);
            tile_addresses_override = Some((template, max_zoom));
        }
        if let Some(template) = terrain_url_template {
            let max_zoom = terrain_max_zoom.unwrap_or(12);
            settings = settings.with_terrain_source(template, max_zoom);
        }
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let window_handle = AndroidNdkWindowHandle::new(window.ptr().cast());
        let target = wgpu::SurfaceTargetUnsafe::RawHandle { raw_display_handle: Some(RawDisplayHandle::Android(AndroidDisplayHandle::new())), raw_window_handle: RawWindowHandle::AndroidNdk(window_handle) };
        // Safety: the window is kept beside the engine and dropped after it, so it outlives the surface.
        let surface = unsafe { instance.create_surface_unsafe(target) }.map_err(|error| failed(error.to_string()))?;
        let (width, height) = (width.max(1) as u32, height.max(1) as u32);
        let mut tiles = TileSettings::new(Some(cache_dir.into()));
        if let Some(archive) = overview_archive {
            tiles = tiles.with_overview(Arc::from(archive));
        }
        if let Some(model) = tree_model {
            tiles = tiles.with_tree_model(Arc::from(model));
        }
        if let Some(images) = labels {
            tiles = tiles.with_labels(LabelImages { text_atlas: Arc::from(images.text_atlas), thin_text_atlas: Arc::from(images.thin_text_atlas), poi_sprites: Arc::from(images.poi_sprites) });
        }
        let engine = pollster::block_on(MapEngine::with_surface(&instance, surface, width, height, f64::from(density), &tiles, &settings)).map_err(|error| failed(error.to_string()))?;
        for line in engine.gpu_report().lines() {
            log::info!("{line}");
        }
        Ok(Arc::new(Self {
            drawing: Mutex::new(Drawing {
                engine,
                file_labels: settings.labels,
                label_modifiers: LabelModifiers::default(),
                tile_addresses_override,
                _window: window,
            }),
        }))
    }

    pub fn resize(&self, width: i32, height: i32) {
        self.engine().resize(width.max(1) as u32, height.max(1) as u32);
    }

    /// Draws a frame. The number of tiles drawn, -1 for a frame that failed.
    pub fn render(&self) -> i32 {
        match self.engine().render() {
            Ok(stats) => stats.tiles as i32,
            Err(why) => {
                log::error!("the frame was not drawn: {why}");
                -1
            }
        }
    }

    /// The credits of the map's data to show at the camera's zoom now, in
    /// order: the badge's line. A credit comes and goes with the zoom.
    pub fn visible_credits(&self) -> Vec<String> {
        self.engine().visible_credits()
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

    /// Moves the camera's animations, the fling's inertia and the double tap's flight, to `now`, seconds. True while one goes on.
    pub fn advance_animations(&self, now: f64) -> bool {
        self.engine().advance_animations(now)
    }

    /// Stops the camera's animations where they are.
    pub fn cancel_animations(&self) {
        self.engine().cancel_animations();
    }

    /// Draws the map by another style file from now on, the bytes of an
    /// .imstyle file: the night in place of the day, or a file of the
    /// app's own. Everything the file states is taken, but where the tiles
    /// come from and whether the overview is laid in, which the engine
    /// reads when it is made. What `set_labels` set stays over the new
    /// file. The tiles on screen stay until the ones in the new style land:
    /// the view draws frames while `is_loading` says so. A file that
    /// cannot be read throws and leaves the map as it was.
    pub fn set_style_file(&self, style_file: Vec<u8>, system_language: String) -> Result<(), MapEngineError> {
        let mut settings = settings_of(&style_file, &system_language)?;
        let mut drawing = self.engine();
        if let Some((ref template, max_zoom)) = drawing.0.tile_addresses_override {
            settings = settings.with_tile_addresses(template.clone(), max_zoom);
        }
        drawing.0.engine.set_settings(&settings);
        let labels = drawing.0.label_modifiers.over(&settings.labels);
        drawing.0.engine.set_label_settings(labels);
        drawing.0.file_labels = settings.labels;
        Ok(())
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

    /// A tilt of the camera by an angle, radians.
    pub fn tilt(&self, delta: f64) {
        self.engine().tilt(delta);
    }

    /// A two-finger tilt drag by a vertical distance in points, down tilting further.
    pub fn tilt_by_drag(&self, translation_y: f64) {
        self.engine().tilt_by_drag(translation_y);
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

    /// Overrides the vector tile URL template (`{z}`, `{x}`, `{y}`) and its maximum zoom at runtime.
    pub fn set_tile_addresses(&self, template: String, max_zoom: u8) {
        let mut drawing = self.engine();
        drawing.0.tile_addresses_override = Some((template.clone(), max_zoom));
        drawing.0.engine.set_tile_addresses(template, max_zoom);
    }

    /// Configures and enables a Terrarium terrain tile source (`{z}`, `{x}`, `{y}`) for 3D ground relief.
    pub fn set_terrain_source(&self, template: String, max_zoom: u8) {
        self.engine().set_terrain_source(template, max_zoom);
    }

    /// Enables or disables 3D ground relief rendering.
    pub fn set_ground_relief_enabled(&self, enabled: bool) {
        self.engine().set_ground_relief_enabled(enabled);
    }

    /// Bilinearly samples terrain elevation in metres at `(longitude, latitude)`
    /// from the finest loaded relief tile, or `None` if no relief tile covers the point yet.
    pub fn elevation(&self, longitude: f64, latitude: f64) -> Option<f32> {
        self.engine().elevation(longitude, latitude)
    }

    /// Monotonically incremented whenever any new ground relief tile finishes loading.
    pub fn relief_revision(&self) -> u64 {
        self.engine().relief_revision()
    }

    /// Registers or replaces a skinned GLB scene model anchored at `(longitude, latitude, altitude_m)`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_skinned_model_from_glb(
        &self,
        id: String,
        glb_bytes: Vec<u8>,
        longitude: f64,
        latitude: f64,
        altitude_m: f32,
        bearing_deg: f32,
        scale: f32,
    ) -> Result<(), MapEngineError> {
        self.engine()
            .set_skinned_model_from_glb(id, &glb_bytes, longitude, latitude, altitude_m, bearing_deg, scale)
            .map_err(|error| {
                let reason = error.to_string();
                log::error!("the scene model could not be loaded: {reason}");
                MapEngineError::SceneModel { reason }
            })
    }

    /// Updates a registered skinned model's placement and skeletal joint matrices (`16 * N` column-major `f32` values).
    #[allow(clippy::too_many_arguments)]
    pub fn update_skinned_model_pose(
        &self,
        id: String,
        longitude: f64,
        latitude: f64,
        altitude_m: f32,
        bearing_deg: f32,
        scale: f32,
        joint_matrices: Vec<f32>,
    ) -> bool {
        self.engine().update_skinned_model_pose(&id, longitude, latitude, altitude_m, bearing_deg, scale, &joint_matrices)
    }

    /// Removes a skinned scene model by ID.
    pub fn remove_skinned_model(&self, id: String) -> bool {
        self.engine().remove_skinned_model(&id)
    }

    /// Configures the PMTiles 3D model archive URL (HTTP(S) or `file://`), or `None` to disable.
    pub fn set_model_archive(&self, url: Option<String>) {
        self.engine().set_model_archive(url);
    }

    /// Number of 3D model tiles drawn in the most recent frame.
    pub fn model_tile_drawn_count(&self) -> u32 {
        self.engine().model_tile_drawn_count() as u32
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
