// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The binding. Kotlin takes a `Surface`'s native window with
//! `NativeWindows.acquire` (JNI, below) and makes an `ImmersiveMapEngine`
//! over it, which owns the window from then on. The engine's calls come
//! from the view's render thread; the lock UniFFI's objects need is never
//! contended. A call that fails logs why and leaves the engine as it was,
//! except the constructor, `set_style_file`, `set_skinned_model_from_glb`,
//! and `set_scene_model_from_glb`, which throw `MapEngineError`.
//!
//! Every setting of the map is a style file's (.imstyle): the engine is made
//! with one and holds no value of its own. What the app's code sets beside
//! it, the labels on or off and their language, is laid over the file's.

use std::sync::{Arc, Mutex, MutexGuard};

#[cfg(target_os = "android")]
use std::ptr::NonNull;

#[cfg(target_os = "android")]
use jni::JNIEnv;
#[cfg(target_os = "android")]
use jni::objects::{JClass, JObject};
#[cfg(target_os = "android")]
use jni::sys::jlong;
#[cfg(target_os = "android")]
use map_render::labels::atlases::LabelImages;
#[cfg(target_os = "android")]
use map_render::TileSettings;
use map_render::{
    EndureDrapedRoute, EndureEnvironmentConfig, EndureInstanceInput, EndureLightningBolt,
    EndureOverlayVolume, EndureOverlayVolumeKind, EndurePickKind, EndurePickResult,
    EndurePrecipSpecies, EndureWeatherConfig, LabelLanguage, LabelSettings, MapEngine, MapSettings,
};
#[cfg(target_os = "android")]
use ndk::native_window::NativeWindow;
#[cfg(target_os = "android")]
use raw_window_handle::{AndroidDisplayHandle, AndroidNdkWindowHandle, RawDisplayHandle, RawWindowHandle};

#[cfg(target_os = "android")]
fn init_logging() {
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("ImmersiveMap"));
}

/// The native window of a `Surface`, with a reference of its own, as a
/// number: 0 for a `Surface` with none. The reference is the caller's to
/// hand to `ImmersiveMapEngine`, which takes it over.
#[cfg(target_os = "android")]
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

/// A slippy tile coordinate `(z, x, y)` for procedural building tile coverage suppression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct FfiTileCoord {
    pub z: u8,
    pub x: u32,
    pub y: u32,
}

/// High-level lighting, atmosphere, snow/wetness, water, and FX state for the Endure world.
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
                .map(|s| {
                    (
                        [s.start_lng, s.start_lat, s.start_elev_m],
                        [s.end_lng, s.end_lat, s.end_elev_m],
                        s.intensity,
                    )
                })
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

/// Classification of what a screen-space pick ray intersected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiEndurePickKind {
    InstancedProp,
    ProceduralBuilding,
    GroundWater,
    Terrain,
}

impl From<EndurePickKind> for FfiEndurePickKind {
    fn from(v: EndurePickKind) -> Self {
        match v {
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
}

impl From<EndurePickResult> for FfiEndurePickResult {
    fn from(v: EndurePickResult) -> Self {
        Self {
            kind: v.kind.into(),
            id: v.id,
            seed: v.seed,
            tile_key: v.tile_key,
            lng: v.lng,
            lat: v.lat,
            elev_m: v.elev_m,
            distance_m: v.distance_m,
        }
    }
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
    #[cfg(target_os = "android")]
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
        #[cfg(target_os = "android")]
        {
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
        #[cfg(not(target_os = "android"))]
        {
            let _ = (
                window,
                cache_dir,
                width,
                height,
                density,
                style_file,
                system_language,
                overview_archive,
                labels,
                tree_model,
                tile_url_template,
                tile_url_max_zoom,
                terrain_url_template,
                terrain_max_zoom,
            );
            Err(MapEngineError::Creation {
                reason: "ImmersiveMapEngine::new requires an Android ANativeWindow".to_owned(),
            })
        }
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

    /// Registers or replaces a static or skinned GLB scene model by numeric `u32` ID
    /// with full geographic placement, orientation (`bearing_deg`, `pitch_deg`, `roll_deg`),
    /// uniform `scale`, and `visible` flag.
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
            .set_scene_model_from_glb(id, &glb_bytes, lng, lat, elevation_m, bearing_deg, pitch_deg, roll_deg, scale, visible)
            .map_err(|error| {
                let reason = error.to_string();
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
        self.engine().update_scene_model(
            id,
            lng,
            lat,
            elevation_m,
            bearing_deg,
            pitch_deg,
            roll_deg,
            scale,
            visible,
            joint_matrices.as_deref(),
        )
    }

    /// Toggles visibility of a numeric-ID scene model.
    pub fn set_scene_model_visible(&self, id: u32, visible: bool) -> bool {
        self.engine().set_scene_model_visible(id, visible)
    }

    /// Removes a numeric-ID scene model.
    pub fn remove_scene_model(&self, id: u32) -> bool {
        self.engine().remove_scene_model(id)
    }

    /// Configures the PMTiles 3D model archive URL (HTTP(S) or `file://`), or `None` to disable.
    pub fn set_model_archive(&self, url: Option<String>) {
        self.engine().set_model_archive(url);
    }

    /// Number of 3D model tiles drawn in the most recent frame.
    pub fn model_tile_drawn_count(&self) -> u32 {
        self.engine().model_tile_drawn_count() as u32
    }

    /// Suppresses plain extruded buildings for the given OSM IDs (raw 44-bit or Protomaps feature IDs).
    pub fn set_hidden_building_ids(&self, ids: Vec<u64>) {
        self.engine().set_hidden_building_ids(ids);
    }

    /// Suppresses plain extruded buildings atomically for every `(z, x, y)` tile covered by
    /// procedural Endure buildings (including z15 children of z14 quartered tiles).
    pub fn set_procedural_covered_tiles(&self, tiles: Vec<FfiTileCoord>) {
        let coords = tiles.into_iter().map(|t| (t.z, t.x, t.y)).collect();
        self.engine().set_procedural_covered_tiles(coords);
    }

    /// Returns the sorted, deduplicated 44-bit OSM IDs currently replaced by drawn 3D model tiles
    /// so the client can skip them when generating procedural building meshes or props.
    pub fn model_archive_replaced_osm_ids(&self) -> Vec<u64> {
        self.engine().model_archive_replaced_osm_ids()
    }

    /// Enables or disables 2-cascade directional CSM shadows.
    pub fn set_shadows_enabled(&self, enabled: bool) {
        self.engine().set_shadows_enabled(enabled);
    }

    /// Whether 2-cascade directional CSM shadows are enabled.
    pub fn shadows_enabled(&self) -> bool {
        self.engine().shadows_enabled()
    }

    /// Updates the Endure environment uniform and syncs the map's sun direction,
    /// ground fog / replay haze, and horizon sky/stars settings.
    pub fn set_endure_environment(&self, env: FfiEndureEnvironment) {
        self.engine().set_endure_environment(env.into());
    }

    /// Uploads the procedural building palette texture and facade atlas v2 texture (RGBA8).
    pub fn set_procedural_building_textures(
        &self,
        palette_rgba: Vec<u8>,
        pal_w: u32,
        pal_h: u32,
        facade_rgba: Vec<u8>,
        fac_w: u32,
        fac_h: u32,
    ) {
        self.engine()
            .set_procedural_building_textures(&palette_rgba, pal_w, pal_h, &facade_rgba, fac_w, fac_h);
    }

    /// Uploads or replaces a procedural building tile and enforces `byte_budget_bytes` via LRU eviction.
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
    ) {
        let budget = usize::try_from(byte_budget_bytes).unwrap_or(usize::MAX);
        self.engine().upsert_procedural_building_tile(
            key,
            tile_lat,
            tile_lng,
            &vertices,
            &opaque_indices,
            &contact_indices,
            budget,
        );
    }

    /// Removes a procedural building tile by key.
    pub fn remove_procedural_building_tile(&self, key: String) -> bool {
        self.engine().remove_procedural_building_tile(&key)
    }

    /// Uploads or replaces a ground water tile.
    pub fn upsert_ground_water_tile(
        &self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: Vec<f32>,
        indices: Vec<u32>,
    ) {
        self.engine()
            .upsert_ground_water_tile(key, tile_lat, tile_lng, &vertices, &indices);
    }

    /// Removes a ground water tile by key.
    pub fn remove_ground_water_tile(&self, key: String) -> bool {
        self.engine().remove_ground_water_tile(&key)
    }

    /// Registers an instanced mesh asset for T1 kits & T3 props.
    pub fn register_instanced_mesh(
        &self,
        asset_id: String,
        vertices: Vec<f32>,
        indices: Vec<u32>,
        texture_rgba: Option<Vec<u8>>,
        tex_w: u32,
        tex_h: u32,
    ) {
        let texture = texture_rgba.as_deref().map(|bytes| (bytes, tex_w, tex_h));
        self.engine()
            .register_instanced_mesh(asset_id, &vertices, &indices, texture);
    }

    /// Sets or replaces an instanced placement batch for `asset_id`.
    pub fn set_instanced_batch(
        &self,
        batch_key: String,
        asset_id: String,
        instances: Vec<FfiEndureInstance>,
    ) {
        let converted = instances.into_iter().map(Into::into).collect();
        self.engine().set_instanced_batch(batch_key, asset_id, converted);
    }

    /// Removes an instanced placement batch by key.
    pub fn remove_instanced_batch(&self, batch_key: String) -> bool {
        self.engine().remove_instanced_batch(&batch_key)
    }

    /// Updates volumetric precipitation, clouds, and lightning bolt state.
    pub fn set_weather_state(&self, weather: FfiEndureWeather) {
        self.engine().set_weather_state(weather.into());
    }

    /// Sets terrain-draped 3D route ribbons.
    pub fn set_draped_routes(&self, routes: Vec<FfiEndureDrapedRoute>) {
        let converted = routes.into_iter().map(Into::into).collect();
        self.engine().set_draped_routes(converted);
    }

    /// Sets 3D extruded hazard/AQI/smoke overlay volumes.
    pub fn set_overlay_volumes(&self, volumes: Vec<FfiEndureOverlayVolume>) {
        let converted = volumes.into_iter().map(Into::into).collect();
        self.engine().set_overlay_volumes(converted);
    }

    /// Unprojects `(screen_x, screen_y)` in device pixels and tests instanced props ->
    /// procedural buildings -> ground water -> terrain heightfield raymarch.
    pub fn pick(&self, screen_x: f32, screen_y: f32) -> Option<FfiEndurePickResult> {
        self.engine().pick(screen_x, screen_y).map(Into::into)
    }

    /// Starts a smooth camera flight to `(lat, lon)` in degrees, `zoom`, `bearing` (radians),
    /// `pitch` (radians), over `duration_sec` seconds.
    pub fn fly_to(
        &self,
        lat: f64,
        lon: f64,
        zoom: f64,
        bearing: f64,
        pitch: f64,
        duration_sec: f64,
    ) -> bool {
        self.engine().fly_to(lat, lon, zoom, bearing, pitch, duration_sec)
    }

    /// Sets the highlighted procedural building seed (`0.0` clears highlight).
    pub fn set_highlighted_building_seed(&self, seed: f32) {
        self.engine().set_highlighted_building_seed(seed);
    }

    /// Total GPU memory currently used by the Endure world subsystem (bytes).
    pub fn endure_gpu_bytes(&self) -> u64 {
        self.engine().endure_gpu_bytes()
    }

    /// Returns `true` when dynamic weather, water, wind sway, active routes, or label fades require continuous redraws.
    pub fn needs_continuous_redraw(&self) -> bool {
        self.engine().needs_continuous_redraw()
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

#[cfg(all(test, not(target_os = "android")))]
mod tests {
    use super::*;
    use map_render::{
        ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_FLAG_WIND_ENABLED, ENDURE_KIT_VERTEX_FLOATS,
        ENDURE_WATER_VERTEX_FLOATS, TileArchiveLocation, TileSettings,
    };

    fn make_offscreen_wrapper() -> Arc<ImmersiveMapEngine> {
        let mut settings = MapSettings::day("en");
        settings.tile_source = TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = TileSettings::new(None);
        let engine = pollster::block_on(MapEngine::offscreen(160, 160, &tiles, &settings))
            .expect("offscreen MapEngine");
        let file_labels = settings.labels;
        Arc::new(ImmersiveMapEngine {
            drawing: Mutex::new(Drawing {
                engine,
                file_labels,
                label_modifiers: LabelModifiers::default(),
                tile_addresses_override: None,
            }),
        })
    }

    #[test]
    fn ffi_environment_conversion_matches_core_defaults() {
        let ffi_env = FfiEndureEnvironment {
            sun_dir_x: 0.45,
            sun_dir_y: -0.45,
            sun_dir_z: 0.77,
            night: 0.0,
            sun_color_r: 1.0,
            sun_color_g: 0.96,
            sun_color_b: 0.90,
            dusk: 0.0,
            ambient_color_r: 0.38,
            ambient_color_g: 0.44,
            ambient_color_b: 0.54,
            local_hour: 13.0,
            fog_color_r: 0.76,
            fog_color_g: 0.84,
            fog_color_b: 0.92,
            fog_near_m: 600.0,
            fog_far_m: 4200.0,
            snow_depth: 0.0,
            wetness: 0.0,
            bloom_strength: 0.35,
            ssao_strength: 0.35,
            lightning_flash: 0.0,
            highlight_seed: 0.0,
            avatar_cutout_x: 0.0,
            avatar_cutout_y: 0.0,
            avatar_cutout_depth: 0.0,
            avatar_cutout_radius: 0.0,
            ice_cover: 0.0,
            river_ice_cover: 0.0,
            sea_ice_cover: 0.0,
            ice_thickness_m: 0.25,
            wind_speed_mps: 3.5,
            wind_dir_x: 0.8,
            wind_dir_y: 0.6,
            swell_height_m: 0.6,
            rain_intensity: 0.0,
            cloud_cover: 0.2,
            sky_color_r: 0.35,
            sky_color_g: 0.60,
            sky_color_b: 0.92,
            horizon_color_r: 0.78,
            horizon_color_g: 0.86,
            horizon_color_b: 0.94,
        };
        let converted: EndureEnvironmentConfig = ffi_env.into();
        assert_eq!(converted, EndureEnvironmentConfig::default());
    }

    #[test]
    fn ffi_wrapper_exercises_all_endure_t1_to_t7_and_shadow_and_building_suppression_apis() {
        let wrapper = make_offscreen_wrapper();
        assert!(wrapper.set_camera_position(46.0207, 7.7491, 16.5, 0.0, 0.0));
        wrapper.engine().set_frame_time(Some(1.0));

        // Building suppression + shadows
        wrapper.set_hidden_building_ids(vec![12345, 67890]);
        wrapper.set_procedural_covered_tiles(vec![FfiTileCoord { z: 15, x: 17089, y: 11641 }]);
        assert!(wrapper.model_archive_replaced_osm_ids().is_empty());
        wrapper.set_shadows_enabled(true);
        assert!(wrapper.shadows_enabled());
        wrapper.set_shadows_enabled(false);
        assert!(!wrapper.shadows_enabled());
        wrapper.set_shadows_enabled(true);

        // Numeric scene model APIs (missing IDs return false cleanly)
        assert!(!wrapper.set_scene_model_visible(99, false));
        assert!(!wrapper.update_scene_model(99, 7.7491, 46.0207, 0.0, 0.0, 0.0, 0.0, 1.0, true, None));
        assert!(!wrapper.remove_scene_model(99));
        assert!(wrapper.set_scene_model_from_glb(99, vec![0, 1, 2], 7.7491, 46.0207, 0.0, 0.0, 0.0, 0.0, 1.0, true).is_err());

        // Environment + textures
        let env = EndureEnvironmentConfig {
            night: 0.25,
            snow_depth: 0.4,
            ..Default::default()
        };
        wrapper.set_endure_environment(FfiEndureEnvironment {
            sun_dir_x: env.sun_dir[0],
            sun_dir_y: env.sun_dir[1],
            sun_dir_z: env.sun_dir[2],
            night: env.night,
            sun_color_r: env.sun_color[0],
            sun_color_g: env.sun_color[1],
            sun_color_b: env.sun_color[2],
            dusk: env.dusk,
            ambient_color_r: env.ambient_color[0],
            ambient_color_g: env.ambient_color[1],
            ambient_color_b: env.ambient_color[2],
            local_hour: env.local_hour,
            fog_color_r: env.fog_color[0],
            fog_color_g: env.fog_color[1],
            fog_color_b: env.fog_color[2],
            fog_near_m: env.fog_near_m,
            fog_far_m: env.fog_far_m,
            snow_depth: env.snow_depth,
            wetness: env.wetness,
            bloom_strength: env.bloom_strength,
            ssao_strength: env.ssao_strength,
            lightning_flash: env.lightning_flash,
            highlight_seed: env.highlight_seed,
            avatar_cutout_x: env.avatar_cutout[0],
            avatar_cutout_y: env.avatar_cutout[1],
            avatar_cutout_depth: env.avatar_cutout[2],
            avatar_cutout_radius: env.avatar_cutout[3],
            ice_cover: env.ice_cover,
            river_ice_cover: env.river_ice_cover,
            sea_ice_cover: env.sea_ice_cover,
            ice_thickness_m: env.ice_thickness_m,
            wind_speed_mps: env.wind_speed_mps,
            wind_dir_x: env.wind_dir_xy[0],
            wind_dir_y: env.wind_dir_xy[1],
            swell_height_m: env.swell_height_m,
            rain_intensity: env.rain_intensity,
            cloud_cover: env.cloud_cover,
            sky_color_r: env.sky_color[0],
            sky_color_g: env.sky_color[1],
            sky_color_b: env.sky_color[2],
            horizon_color_r: env.horizon_color[0],
            horizon_color_g: env.horizon_color[1],
            horizon_color_b: env.horizon_color[2],
        });
        let tex = vec![200u8, 120, 90, 255, 200, 120, 90, 255, 200, 120, 90, 255, 200, 120, 90, 255];
        wrapper.set_procedural_building_textures(tex.clone(), 2, 2, tex.clone(), 2, 2);

        // Procedural building tile
        let bv = |x: f32, y: f32, z: f32| -> [f32; ENDURE_BUILDING_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, 0.5, 0.5, -1.0, 0.0, 0.4242, 1.0, 3.2, 0.0]
        };
        let mut b_verts = Vec::new();
        b_verts.extend_from_slice(&bv(-40.0, -40.0, 25.0));
        b_verts.extend_from_slice(&bv(40.0, -40.0, 25.0));
        b_verts.extend_from_slice(&bv(40.0, 40.0, 25.0));
        b_verts.extend_from_slice(&bv(-40.0, 40.0, 25.0));
        wrapper.upsert_procedural_building_tile(
            "15/17089/11641".to_owned(),
            46.0207,
            7.7491,
            b_verts,
            vec![0, 1, 2, 0, 2, 3],
            vec![],
            128 * 1024 * 1024,
        );

        // Ground water tile
        let wv = |x: f32, y: f32| -> [f32; ENDURE_WATER_VERTEX_FLOATS] {
            [x, y, 0.5, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 16.0]
        };
        let mut w_verts = Vec::new();
        w_verts.extend_from_slice(&wv(-80.0, -80.0));
        w_verts.extend_from_slice(&wv(-50.0, -80.0));
        w_verts.extend_from_slice(&wv(-50.0, -50.0));
        wrapper.upsert_ground_water_tile("water-0".to_owned(), 46.0207, 7.7491, w_verts, vec![0, 1, 2]);

        // Instanced mesh + batch
        let kv = |x: f32, y: f32, z: f32| -> [f32; ENDURE_KIT_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5]
        };
        let mut k_verts = Vec::new();
        k_verts.extend_from_slice(&kv(-2.0, -2.0, 0.0));
        k_verts.extend_from_slice(&kv(2.0, -2.0, 0.0));
        k_verts.extend_from_slice(&kv(0.0, 2.0, 5.0));
        wrapper.register_instanced_mesh("pine-tree".to_owned(), k_verts, vec![0, 1, 2], Some(tex), 2, 2);
        wrapper.set_instanced_batch(
            "trees-0".to_owned(),
            "pine-tree".to_owned(),
            vec![FfiEndureInstance {
                lng: 7.7498,
                lat: 46.0211,
                elev_m: 0.0,
                yaw_rad: 0.0,
                pitch_rad: 0.0,
                roll_rad: 0.0,
                scale_x: 2.0,
                scale_y: 2.0,
                scale_z: 2.0,
                tint_r: 0.2,
                tint_g: 0.6,
                tint_b: 0.3,
                flags: ENDURE_FLAG_WIND_ENABLED,
                pick_id: 77,
            }],
        );

        // Weather + routes + overlay volumes
        wrapper.set_weather_state(FfiEndureWeather {
            precip_species: FfiEndurePrecipSpecies::Rain,
            precip_intensity: 0.6,
            particle_count: 600,
            cloud_cover: 0.5,
            cloud_altitude_m: 1500.0,
            lightning_flash: 0.0,
            lightning_bolts: vec![FfiEndureLightningBolt {
                segments: vec![FfiEndureLightningSegment {
                    start_lng: 7.7491,
                    start_lat: 46.0207,
                    start_elev_m: 800.0,
                    end_lng: 7.7492,
                    end_lat: 46.0208,
                    end_elev_m: 0.0,
                    intensity: 1.0,
                }],
            }],
        });
        assert!(wrapper.needs_continuous_redraw());

        wrapper.set_draped_routes(vec![FfiEndureDrapedRoute {
            id: "r1".to_owned(),
            points: vec![
                FfiEndureGeoPoint3 { lng: 7.7488, lat: 46.0204, elev_m: 2.0 },
                FfiEndureGeoPoint3 { lng: 7.7494, lat: 46.0210, elev_m: 2.0 },
            ],
            width_m: 5.0,
            color_r: 0.2,
            color_g: 0.8,
            color_b: 1.0,
            color_a: 0.9,
            active_progress: 0.7,
            elev_offset_m: 1.0,
        }]);
        wrapper.set_overlay_volumes(vec![FfiEndureOverlayVolume {
            id: "v1".to_owned(),
            kind: FfiEndureOverlayVolumeKind::WildfireHotspot,
            ring_lng_lat: vec![],
            center_lng: 7.7495,
            center_lat: 46.0205,
            base_elev_m: 0.0,
            height_m: 80.0,
            radius_m: 12.0,
            color_r: 1.0,
            color_g: 0.3,
            color_b: 0.05,
            color_a: 0.65,
        }]);
        assert!(wrapper.endure_gpu_bytes() > 0);

        // Render & pick
        assert!(wrapper.render() >= 0);
        let hit = wrapper.pick(80.0, 80.0).expect("building pick");
        assert_eq!(hit.kind, FfiEndurePickKind::ProceduralBuilding);
        assert_eq!(hit.tile_key, "15/17089/11641");
        assert!((hit.seed - 0.4242).abs() < 1e-4);

        // Highlight seed & fly_to
        wrapper.set_highlighted_building_seed(0.4242);
        assert!(wrapper.fly_to(46.03, 7.75, 15.0, 0.2, 0.4, 1.0));
        assert!(wrapper.advance_animations(1.5));
        assert!(!wrapper.advance_animations(2.1));

        // Cleanup removals
        assert!(wrapper.remove_instanced_batch("trees-0".to_owned()));
        assert!(!wrapper.remove_instanced_batch("trees-0".to_owned()));
        assert!(wrapper.remove_ground_water_tile("water-0".to_owned()));
        assert!(wrapper.remove_procedural_building_tile("15/17089/11641".to_owned()));
    }
}
