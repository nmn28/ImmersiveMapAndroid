// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The binding. Kotlin takes a `Surface`'s native window with
//! `NativeWindows.acquire` (JNI, below) and makes an `ImmersiveMapEngine`
//! over it, which owns the window from then on. The engine's calls come
//! from the view's render thread; the lock UniFFI's objects need is never
//! contended. A call that fails logs why and leaves the engine as it was,
//! except the constructor, `set_style_file`, `set_skinned_model_from_glb`,
//! `set_scene_model_from_glb`, and `upsert_procedural_building_tile`, which
//! throw `MapEngineError`.
//!
//! Every setting of the map is a style file's (.imstyle): the engine is made
//! with one and holds no value of its own. What the app's code sets beside
//! it, the labels on or off and their language, is laid over the file's.

use std::collections::BTreeMap;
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
    ClusterInputPoint, ClusterOutput, EndureCircle2D, EndureDrapedRoute, EndureEnvironmentConfig,
    EndureGpuStats, EndureInstanceInput, EndureKitBuildingPickSpan, EndureLightningBolt,
    EndureMvtRouteHit, EndureOverlayVolume, EndureOverlayVolumeKind, EndurePickKind,
    EndurePickResult, EndurePin2D, EndurePolygon2D, EndurePolyline2D, EndurePrecipSpecies,
    EndureStylePreset, EndureVector2DHit, EndureVector2DKind, EndureWeatherConfig,
    ImmKitV2Directory, ImmKitV2Header, KitTileRange, LabelLanguage, LabelSettings, MapEngine,
    MapSettings,
};
use serde::{Deserialize, Serialize};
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
    /// A procedural building tile buffer failed strict v2 (14-float) layout validation
    /// (for example legacy v1 12-float vertices or out-of-bounds indices).
    BuildingTile { reason: String },
}

impl std::fmt::Display for MapEngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Creation { reason } => write!(f, "the engine could not be made: {reason}"),
            Self::StyleFile { reason } => write!(f, "the style file could not be read: {reason}"),
            Self::SceneModel { reason } => write!(f, "the scene model could not be loaded: {reason}"),
            Self::BuildingTile { reason } => {
                write!(f, "the procedural building tile could not be uploaded: {reason}")
            }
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
    /// Model ID when picking an archive/landmark model from `ModelTileSubsystem`, else empty.
    pub model_id: String,
    /// Landmark slug (`lmk_*`) when picking a landmark model from `ModelTileSubsystem`, else empty.
    pub landmark_slug: String,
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
            model_id: v.model_id,
            landmark_slug: v.landmark_slug,
        }
    }
}

/// Per-building Z-up tile-local AABB span (metres: `[east, north, up]`, base `min_z = 0.0`,
/// top `max_z = top_y`) for relief-lifted ray picking of pack-building kit tiles.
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
        Self {
            osm_id: v.osm_id,
            seed: v.seed,
            min_x: v.min_x,
            min_y: v.min_y,
            min_z: v.min_z,
            max_x: v.max_x,
            max_y: v.max_y,
            max_z: v.max_z,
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
        Self {
            id: v.id,
            lng: v.lng,
            lat: v.lat,
        }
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
            holes: v
                .holes
                .into_iter()
                .map(|ring| ring.into_iter().map(|p| [p.lng, p.lat]).collect())
                .collect(),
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
        Self {
            layer_id: v.layer_id,
            feature_id: v.feature_id,
            kind: v.kind.into(),
        }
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

#[derive(Deserialize)]
struct KitTileRangeWire {
    #[serde(alias = "moduleKey")]
    module_key: String,
    #[serde(alias = "firstInstance")]
    first_instance: u32,
    #[serde(alias = "instanceCount")]
    instance_count: u32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EndureGpuStatsWire {
    building_and_water_bytes: u64,
    kit_palette_bytes: u64,
    kit_palette_count: u32,
    kit_module_bytes: u64,
    kit_module_count: u32,
    kit_tile_instance_bytes: u64,
    kit_tile_count: u32,
    kit_instance_count: u32,
    kit_drawn_instances_last_frame: u32,
    kit_module_evictions_total: u64,
    kit_cpu_pack_bytes: u64,
    kit_module_refcounted_count: u32,
    props_and_other_bytes: u64,
    total_bytes: u64,
    gpu_memory_bytes: u64,
    buffer_count: u32,
    texture_count: u32,
    tile_count: u32,
    frame_count: u64,
}

fn serialize_endure_gpu_stats(stats: &EndureGpuStats) -> String {
    let wire = EndureGpuStatsWire {
        building_and_water_bytes: stats.building_and_water_bytes,
        kit_palette_bytes: stats.kit_palette_bytes,
        kit_palette_count: stats.kit_palette_count,
        kit_module_bytes: stats.kit_module_bytes,
        kit_module_count: stats.kit_module_count,
        kit_tile_instance_bytes: stats.kit_tile_instance_bytes,
        kit_tile_count: stats.kit_tile_count,
        kit_instance_count: stats.kit_instance_count,
        kit_drawn_instances_last_frame: stats.kit_drawn_instances_last_frame,
        kit_module_evictions_total: stats.kit_module_evictions_total,
        kit_cpu_pack_bytes: stats.kit_cpu_pack_bytes,
        kit_module_refcounted_count: stats.kit_module_refcounted_count,
        props_and_other_bytes: stats.props_and_other_bytes,
        total_bytes: stats.total_bytes,
        gpu_memory_bytes: stats.gpu_memory_bytes,
        buffer_count: stats.buffer_count,
        texture_count: stats.texture_count,
        tile_count: stats.tile_count,
        frame_count: stats.frame_count,
    };
    serde_json::to_string(&wire).unwrap_or_else(|_| "{}".to_owned())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImmKitV2HeaderWire {
    version: u32,
    module_count: u32,
    dir_codec: u32,
    dir_offset: u32,
    dir_compressed_bytes: u32,
    dir_uncompressed_bytes: u32,
    dir_end_offset: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImmKitV2DirEntryWire {
    offset: u64,
    compressed_bytes: u32,
    uncompressed_bytes: u32,
    vertex_count: u32,
    std_index_count: u32,
    night_index_count: u32,
    codec: u32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImmKitV2DirectoryWire<'a> {
    version: u32,
    module_count: u32,
    dir_end_offset: u64,
    entries: BTreeMap<&'a str, ImmKitV2DirEntryWire>,
}

fn serialize_immkit_v2_header_json(bytes: &[u8]) -> Result<String, String> {
    let hdr = ImmKitV2Header::read(bytes)?;
    let wire = ImmKitV2HeaderWire {
        version: ImmKitV2Header::FORMAT_VERSION,
        module_count: hdr.module_count,
        dir_codec: hdr.dir_codec,
        dir_offset: hdr.dir_offset,
        dir_compressed_bytes: hdr.dir_compressed_bytes,
        dir_uncompressed_bytes: hdr.dir_uncompressed_bytes,
        dir_end_offset: hdr.dir_end_offset(),
    };
    serde_json::to_string(&wire).map_err(|e| format!("failed to serialize immkit v2 header: {e}"))
}

fn serialize_immkit_v2_directory_json(bytes: &[u8]) -> Result<String, String> {
    let dir = ImmKitV2Directory::read(bytes)?;
    let mut entries = BTreeMap::new();
    for m in &dir.modules {
        entries.insert(
            m.id.as_str(),
            ImmKitV2DirEntryWire {
                offset: m.payload_offset,
                compressed_bytes: m.compressed_bytes,
                uncompressed_bytes: m.uncompressed_bytes,
                vertex_count: m.vertex_count,
                std_index_count: m.std_index_count,
                night_index_count: m.night_index_count,
                codec: m.module_codec,
            },
        );
    }
    let wire = ImmKitV2DirectoryWire {
        version: ImmKitV2Header::FORMAT_VERSION,
        module_count: dir.header.module_count,
        dir_end_offset: dir.header.dir_end_offset(),
        entries,
    };
    serde_json::to_string(&wire)
        .map_err(|e| format!("failed to serialize immkit v2 directory: {e}"))
}

/// Parses the 32-byte IMKT v2 header and returns lightweight camelCase JSON metadata without
/// retaining bytes, or `""` on error (logging a warning).
#[uniffi::export]
pub fn parse_immkit_v2_header_json(bytes: Vec<u8>) -> String {
    match serialize_immkit_v2_header_json(&bytes) {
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
    match serialize_immkit_v2_directory_json(&bytes) {
        Ok(json) => json,
        Err(why) => {
            log::warn!("failed to parse IMKT v2 directory: {why}");
            String::new()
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
/// Field declaration order guarantees `engine` (and its `wgpu::Surface`) is dropped BEFORE `window`.
struct Drawing {
    engine: MapEngine,
    /// The labels as the style file states them, under the modifiers.
    file_labels: LabelSettings,
    label_modifiers: LabelModifiers,
    /// Runtime tile address override, preserved across `set_style_file` calls.
    tile_addresses_override: Option<(String, u8)>,
    #[cfg(target_os = "android")]
    adapter: wgpu::Adapter,
    #[cfg(target_os = "android")]
    instance: wgpu::Instance,
    #[cfg(target_os = "android")]
    window: Option<NativeWindow>,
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
            descriptor.backends = wgpu::Backends::VULKAN | wgpu::Backends::GL;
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
                tiles = tiles.with_labels(LabelImages {
                    text_atlas: Some(Arc::from(images.text_atlas)),
                    thin_text_atlas: Some(Arc::from(images.thin_text_atlas)),
                    poi_sprites: Arc::from(images.poi_sprites),
                });
            }
            let adapter = pollster::block_on(map_render::request_preferred_adapter(
                Some(&surface),
                &instance,
                &[wgpu::Backends::VULKAN, wgpu::Backends::GL],
                true,
            ))
            .map_err(&failed)?;
            let engine = pollster::block_on(MapEngine::with_adapter_and_surface(
                adapter.clone(),
                surface,
                width,
                height,
                f64::from(density),
                &tiles,
                &settings,
            ))
            .map_err(|error| failed(error.to_string()))?;
            log::warn!(target: "3D-PERF", "backend={}", engine.backend_name());
            for line in engine.gpu_report().lines() {
                log::info!("{line}");
            }
            Ok(Arc::new(Self {
                drawing: Mutex::new(Drawing {
                    engine,
                    file_labels: settings.labels,
                    label_modifiers: LabelModifiers::default(),
                    tile_addresses_override,
                    adapter,
                    instance,
                    window: Some(window),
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

    /// Detaches and drops the `wgpu::Surface` and releases the `ANativeWindow` reference
    /// (called on Android `onPause` and `surfaceDestroyed`) so ZERO GPU submissions occur
    /// while paused or without a valid surface.
    pub fn detach_surface(&self) -> bool {
        let mut drawing = self.drawing.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let detached = drawing.engine.detach_surface();
        #[cfg(target_os = "android")]
        {
            drawing.window = None;
        }
        detached
    }

    /// Rebuilds and attaches a fresh `wgpu::Surface` from a newly acquired `ANativeWindow`
    /// (`NativeWindows.acquire`), called on Android `surfaceCreated` / `onResume`.
    pub fn attach_surface(&self, window: i64, width: i32, height: i32) -> Result<(), MapEngineError> {
        #[cfg(target_os = "android")]
        {
            let failed = |reason: String| {
                log::error!("the surface could not be attached: {reason}");
                MapEngineError::Creation { reason }
            };
            let pointer = NonNull::new(window as *mut ndk_sys::ANativeWindow)
                .ok_or_else(|| failed("no native window".to_owned()))?;
            // Safety: `window` is `NativeWindows.acquire`'s reference, handed over once.
            let native_window = unsafe { NativeWindow::from_ptr(pointer) };
            let mut drawing = self.drawing.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            // Always drop any prior wgpu::Surface BEFORE releasing its ANativeWindow.
            drawing.engine.detach_surface();
            drawing.window = None;

            let window_handle = AndroidNdkWindowHandle::new(native_window.ptr().cast());
            let target = wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(RawDisplayHandle::Android(AndroidDisplayHandle::new())),
                raw_window_handle: RawWindowHandle::AndroidNdk(window_handle),
            };
            // Safety: `native_window` is kept in `drawing.window` and dropped only after `detach_surface` or `engine` drop.
            let surface = unsafe { drawing.instance.create_surface_unsafe(target) }
                .map_err(|error| failed(error.to_string()))?;
            let adapter = drawing.adapter.clone();
            drawing
                .engine
                .attach_surface(&adapter, surface, width.max(1) as u32, height.max(1) as u32)
                .map_err(|error| failed(error.to_string()))?;
            drawing.window = Some(native_window);
            Ok(())
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (window, width, height);
            Err(MapEngineError::Creation {
                reason: "attach_surface requires an Android ANativeWindow".to_owned(),
            })
        }
    }

    /// Returns `true` when a live render target (`wgpu::Surface` or offscreen texture) is attached.
    pub fn is_surface_attached(&self) -> bool {
        self.engine().is_surface_attached()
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

    /// Returns the local scene-space AABB in glTF metres for a loaded numeric-ID scene model,
    /// or `None` before load or after removal.
    pub fn scene_model_local_bounds(&self, id: u64) -> Option<FfiSceneModelBounds> {
        self.engine()
            .scene_model_local_bounds(id)
            .map(|(min, max)| FfiSceneModelBounds {
                min_x: min[0],
                min_y: min[1],
                min_z: min[2],
                max_x: max[0],
                max_y: max[1],
                max_z: max[2],
                height_meters: (max[1] - min[1]).max(0.0),
                foot_offset_meters: (-min[1]).max(0.0),
            })
    }

    /// Configures the PMTiles 3D model archive URL (HTTP(S) or `file://`), or `None` to disable.
    pub fn set_model_archive(&self, url: Option<String>) {
        self.engine().set_model_archive(url);
    }

    /// Configures the dedicated PMTiles landmark horizon archive URL (HTTP(S) or `file://`), or `None` to disable.
    pub fn set_landmark_archive(&self, url: Option<String>) {
        self.engine().set_landmark_archive(url);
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

    /// Uploads or replaces a procedural building tile (with optional per-building footprint anchors,
    /// `6 floats` per building: `[centroidEastM, centroidNorthM, minEastM, minNorthM, maxEastM, maxNorthM]`,
    /// for GPU displacement-terrain grounding, and optional per-building pick spans for non-zero
    /// `osm_id` ray picking) and enforces `byte_budget_bytes` via LRU eviction.
    ///
    /// Strictly requires the v2 14-float vertex layout (`pos3 + normal3 + uv2 + wall_uv2 + seed_facade4`);
    /// legacy v1 (12-float) and wrong-stride/out-of-bounds buffers fail loudly with `MapEngineError::BuildingTile`.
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
        let spans: Vec<EndureKitBuildingPickSpan> =
            building_spans.into_iter().map(Into::into).collect();
        self.engine()
            .try_upsert_procedural_building_tile_with_spans(
                key,
                tile_lat,
                tile_lng,
                &vertices,
                &opaque_indices,
                &contact_indices,
                &building_anchors,
                spans,
                budget,
            )
            .map_err(|reason| {
                log::error!("procedural building tile rejected: {reason}");
                MapEngineError::BuildingTile { reason }
            })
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

    /// Total instanced prop/tree instances actively scheduled for drawing in the last frame
    /// (after distance culling and archive-model footprint suppression).
    pub fn endure_drawn_instanced_prop_count(&self) -> u32 {
        self.engine().endure_drawn_instanced_prop_count()
    }

    // ---- Tree-Pattern Pack-Building Kit Tiles ----

    /// Uploads or replaces a shared sRGB pack palette texture (`Nearest` + `ClampToEdge`)
    /// referenced by pack-building kit modules via `palette_id`.
    pub fn set_kit_palette_rgba(&self, palette_id: String, rgba: Vec<u8>, width: u32, height: u32) {
        self.engine()
            .set_kit_palette_rgba(palette_id, &rgba, width, height);
    }

    /// Registers or replaces a pack-building kit module mesh (`pos3 + normal3 + uv2`)
    /// with standard and night-lit submesh index lists.
    pub fn register_kit_module(
        &self,
        module_key: String,
        palette_id: String,
        vertices: Vec<f32>,
        std_indices: Vec<u32>,
        night_indices: Vec<u32>,
    ) {
        self.engine().register_kit_module(
            module_key,
            palette_id,
            &vertices,
            &std_indices,
            &night_indices,
        );
    }

    /// Returns `true` if `module_key` is currently cached on the GPU.
    pub fn has_kit_module(&self, module_key: String) -> bool {
        self.engine().has_kit_module(&module_key)
    }

    /// Validates and retains a raw `.immkit` binary pack in CPU memory without uploading unused
    /// module geometry to the GPU. Returns the number of modules in the pack, or `0` on error.
    pub fn load_kit_pack_immkit(&self, pack_name: String, bytes: Vec<u8>) -> u32 {
        match self.engine().load_kit_pack_immkit(pack_name.clone(), bytes) {
            Ok(count) => count,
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

    /// Uploads one module from a loaded `.immkit` pack directly into GPU buffers (zero per-vertex loop).
    pub fn register_kit_module_from_immkit(
        &self,
        pack_name: String,
        module_id: String,
        module_key: String,
        palette_id: String,
    ) -> bool {
        self.engine()
            .register_kit_module_from_immkit(&pack_name, &module_id, module_key, palette_id)
    }

    /// Releases the retained `.immkit` pack bytes for `pack_name` from CPU memory.
    pub fn unload_kit_pack_immkit(&self, pack_name: String) {
        self.engine().unload_kit_pack_immkit(&pack_name);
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
        match self.engine().register_kit_module_immkit_v2_chunk(
            module_key.clone(),
            palette_id,
            vertex_count,
            std_index_count,
            night_index_count,
            codec,
            &chunk_bytes,
        ) {
            Ok(registered) => registered,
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
    /// grouped by `module_key` matching `ranges_json` (`[{"moduleKey","firstInstance","instanceCount"}]`),
    /// together with optional per-building pick spans for relief-lifted ray picking.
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
        let items: Vec<KitTileRangeWire> = match serde_json::from_str(&ranges_json) {
            Ok(parsed) => parsed,
            Err(why) => {
                log::warn!("invalid kit tile ranges JSON for tile '{tile_key}': {why}");
                return;
            }
        };
        let ranges = items
            .into_iter()
            .map(|item| KitTileRange {
                module_key: item.module_key,
                first_instance: item.first_instance,
                instance_count: item.instance_count,
            })
            .collect();
        let spans: Vec<EndureKitBuildingPickSpan> =
            building_spans.into_iter().map(Into::into).collect();
        self.engine().upsert_kit_tile_instances_with_spans(
            tile_key, tile_lat, tile_lng, &instances, ranges, spans,
        );
    }

    /// Removes a single tile's pack-building kit instance buffer by key.
    pub fn remove_kit_tile_instances(&self, tile_key: String) {
        let _ = self.engine().remove_kit_tile_instances(&tile_key);
    }

    /// Clears all per-tile pack-building kit instance buffers.
    pub fn clear_kit_tile_instances(&self) {
        self.engine().clear_kit_tile_instances();
    }

    /// Resident GPU memory used exclusively by procedural building and ground water tiles (bytes).
    pub fn get_building_and_water_gpu_bytes(&self) -> u64 {
        self.engine().endure_gpu_stats().building_and_water_bytes
    }

    /// Separate-category resident GPU memory stats across Endure world & 2D subsystems as camelCase JSON.
    pub fn get_endure_gpu_stats_json(&self) -> String {
        serialize_endure_gpu_stats(&self.engine().endure_gpu_stats())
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

    /// Unprojects `(screen_x, screen_y)` in device pixels and tests in priority order:
    /// `Pin2D` -> `RouteMvt` -> `InstancedProp` -> `ProceduralBuilding` -> `GroundWater` -> `Terrain`.
    pub fn pick(&self, screen_x: f32, screen_y: f32) -> Option<FfiEndurePickResult> {
        self.engine().pick(screen_x, screen_y).map(Into::into)
    }

    // ---- Phase 3B: 2D GPU Pins, Clustering & User Location ----

    /// Replaces the active set of GPU-rendered 2D screen-space pins & clusters.
    pub fn set_pins_2d(&self, pins: Vec<FfiEndurePin2D>) {
        let converted = pins.into_iter().map(Into::into).collect();
        self.engine().set_pins_2d(converted);
    }

    /// Clusters geographic points deterministically via shared `map_frame::cluster::cluster_points`.
    pub fn cluster_points_2d(
        &self,
        points: Vec<FfiClusterInputPoint>,
        zoom: f64,
        radius_px: f64,
        max_zoom: f64,
    ) -> Vec<FfiClusterOutput> {
        let converted: Vec<ClusterInputPoint> = points.into_iter().map(Into::into).collect();
        self.engine()
            .cluster_points_2d(&converted, zoom, radius_px, max_zoom)
            .into_iter()
            .map(Into::into)
            .collect()
    }

    /// Hit-tests GPU 2D pins at `(screen_x, screen_y)` in device pixels.
    pub fn pick_pin_2d(&self, screen_x: f32, screen_y: f32) -> Option<FfiEndurePin2D> {
        self.engine().pick_pin_2d(screen_x, screen_y).map(Into::into)
    }

    /// Updates the live user-location blue dot, pulsing accuracy ring, and compass heading cone.
    pub fn set_user_location(
        &self,
        lng: f64,
        lat: f64,
        accuracy_m: f32,
        heading_deg: Option<f32>,
        visible: bool,
    ) {
        self.engine()
            .set_user_location(lng, lat, accuracy_m, heading_deg, visible);
    }

    // ---- Phase 3B: 2D App Vector Layers ----

    /// Sets GeoJSON polygons (exterior + holes, earcut-triangulated) for `layer_id`.
    pub fn set_geojson_polygons_2d(&self, layer_id: String, polygons: Vec<FfiEndurePolygon2D>) {
        let converted = polygons.into_iter().map(Into::into).collect();
        self.engine().set_geojson_polygons_2d(layer_id, converted);
    }

    /// Sets mitered 2D polylines (with optional casing) for `layer_id`.
    pub fn set_polylines_2d(&self, layer_id: String, polylines: Vec<FfiEndurePolyline2D>) {
        let converted = polylines.into_iter().map(Into::into).collect();
        self.engine().set_polylines_2d(layer_id, converted);
    }

    /// Sets 2D circles/discs (screen-pixel or ground-metre radius) for `layer_id`.
    pub fn set_circles_2d(&self, layer_id: String, circles: Vec<FfiEndureCircle2D>) {
        let converted = circles.into_iter().map(Into::into).collect();
        self.engine().set_circles_2d(layer_id, converted);
    }

    /// Removes a 2D vector overlay layer by ID.
    pub fn remove_vector_layer_2d(&self, layer_id: String) -> bool {
        self.engine().remove_vector_layer_2d(&layer_id)
    }

    /// Hit-tests 2D app vector layers (circles -> polylines -> polygons) at `(screen_x, screen_y)`.
    pub fn pick_vector_layer_2d(
        &self,
        screen_x: f32,
        screen_y: f32,
        radius_px: f32,
    ) -> Option<FfiEndureVector2DHit> {
        self.engine()
            .pick_vector_layer_2d(screen_x, screen_y, radius_px)
            .map(Into::into)
    }

    // ---- Phase 3B: External Raster Tile Overlays ----

    /// Configures or updates an external `{z}/{x}/{y}` raster tile overlay
    /// (RainViewer / NOAA MRMS precipitation radar, CAMS AQI heatmap).
    #[allow(clippy::too_many_arguments)]
    pub fn set_raster_overlay(
        &self,
        id: String,
        url_template: String,
        min_zoom: u8,
        max_zoom: u8,
        opacity: f32,
        fade_start_zoom: f32,
        fade_end_zoom: f32,
        visible: bool,
    ) {
        self.engine().set_raster_overlay(
            id,
            url_template,
            min_zoom,
            max_zoom,
            opacity,
            fade_start_zoom,
            fade_end_zoom,
            visible,
        );
    }

    /// Removes an external raster tile overlay and releases its cached GPU tiles.
    pub fn remove_raster_overlay(&self, id: String) -> bool {
        self.engine().remove_raster_overlay(&id)
    }

    // ---- Phase 3B: Secondary MVT Route Overlays ----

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
        self.engine().set_mvt_route_overlay(
            id,
            url_template,
            source_layer,
            min_zoom,
            max_zoom,
            visible,
            filter_activity_types,
            selected_route_ids,
        );
    }

    /// Clears cached tiles for an MVT route overlay so it re-fetches fresh tiles on next frame.
    pub fn refresh_mvt_route_overlay(&self, id: String) -> bool {
        self.engine().refresh_mvt_route_overlay(&id)
    }

    /// Removes a secondary MVT route overlay by ID.
    pub fn remove_mvt_route_overlay(&self, id: String) -> bool {
        self.engine().remove_mvt_route_overlay(&id)
    }

    /// Tap hit-tests secondary MVT routes within `radius_px` (e.g. 22px for a 44x44px tap box).
    pub fn pick_mvt_routes(
        &self,
        screen_x: f32,
        screen_y: f32,
        radius_px: f32,
    ) -> Vec<FfiEndureMvtRouteHit> {
        self.engine()
            .pick_mvt_routes(screen_x, screen_y, radius_px)
            .into_iter()
            .map(Into::into)
            .collect()
    }

    // ---- Phase 3B: Camera, Projection & Endure Preset Helpers ----

    /// Returns the current camera snapshot `(latitude, longitude, zoom, bearing, pitch)`.
    pub fn camera_state_snapshot(&self) -> FfiCameraSnapshot {
        let (latitude, longitude, zoom, bearing, pitch) = self.engine().camera_state_snapshot();
        FfiCameraSnapshot {
            latitude,
            longitude,
            zoom,
            bearing,
            pitch,
        }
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
        self.engine().fit_bounds(
            south_lat,
            west_lng,
            north_lat,
            east_lng,
            pad_top,
            pad_left,
            pad_bottom,
            pad_right,
            max_zoom,
            duration_sec,
        );
    }

    /// Projects geographic `(lng, lat)` in degrees to device screen pixels `(x, y)`.
    pub fn project_coordinate(&self, lng: f64, lat: f64) -> Option<FfiScreenPoint> {
        self.engine()
            .project_coordinate(lng, lat)
            .map(|(x, y)| FfiScreenPoint { x, y })
    }

    /// Projects geographic `(lng, lat)` in degrees at `altitude_meters` above local ground
    /// to device screen pixels `(x, y)`.
    pub fn project_coordinate_at_altitude(
        &self,
        lng: f64,
        lat: f64,
        altitude_meters: f64,
    ) -> Option<FfiScreenPoint> {
        self.engine()
            .project_coordinate_at_altitude(lng, lat, altitude_meters)
            .map(|(x, y)| FfiScreenPoint { x, y })
    }

    /// Unprojects device screen pixels `(screen_x, screen_y)` back to geographic `(lng, lat)` in degrees.
    pub fn unproject_point(&self, screen_x: f32, screen_y: f32) -> Option<FfiGeoPoint2> {
        self.engine()
            .unproject_point(screen_x, screen_y)
            .map(|(lng, lat)| FfiGeoPoint2 { lng, lat })
    }

    /// Enables or disables the automatic low-zoom 3D globe presentation.
    pub fn set_globe_enabled(&self, enabled: bool) {
        self.engine().set_globe_enabled(enabled);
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

    /// Releases all dynamic Endure GPU resources (buildings, water, kits, props, routes, volumes).
    pub fn clear_endure_resources(&self) {
        self.engine().clear_endure_resources();
    }

    /// Total GPU frames rendered on this engine instance.
    pub fn frame_count(&self) -> u64 {
        self.engine().frame_count()
    }

    /// Returns `true` when ambient animated effects (water, `cloud_cover > 0.01`, precip, wind,
    /// draped routes, or user-location pulse) exist. Used for 20 fps idle throttling -> 0 fps after 10 s.
    pub fn has_ambient_animation(&self) -> bool {
        self.engine().has_ambient_animation()
    }

    /// Returns `true` when dynamic weather, water, wind sway, active routes, or label fades require continuous redraws.
    pub fn needs_continuous_redraw(&self) -> bool {
        self.engine().needs_continuous_redraw()
    }

    /// Returns the active GPU backend identifier (`"vulkan"`, `"gl"`, `"metal"`, `"dx12"`, etc.).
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
        assert_eq!(wrapper.scene_model_local_bounds(99), None);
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
        wrapper
            .upsert_procedural_building_tile(
                "15/17089/11641".to_owned(),
                46.0207,
                7.7491,
                b_verts,
                vec![0, 1, 2, 0, 2, 3],
                vec![],
                128 * 1024 * 1024,
                vec![0.0, 0.0, -40.0, -40.0, 40.0, 40.0],
                vec![FfiEndureKitBuildingPickSpan {
                    osm_id: 987_654_321,
                    seed: 0.4242,
                    min_x: -40.0,
                    min_y: -40.0,
                    min_z: 0.0,
                    max_x: 40.0,
                    max_y: 40.0,
                    max_z: 25.0,
                }],
            )
            .expect("valid v2 procedural building tile uploads");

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
                relative_to_ground: true,
                clamp_sea_level: false,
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
        assert_eq!(hit.id, 987_654_321);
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

    #[test]
    fn ffi_wrapper_exercises_all_phase_3b_2d_apis() {
        let wrapper = make_offscreen_wrapper();
        assert!(wrapper.set_camera_position(46.0207, 7.7491, 14.0, 0.0, 0.0));
        wrapper.engine().set_frame_time(Some(1.0));

        // Camera snapshot + project/unproject round-trip
        let snap = wrapper.camera_state_snapshot();
        assert!((snap.latitude - 46.0207).abs() < 1e-4);
        assert!((snap.longitude - 7.7491).abs() < 1e-4);
        assert!((snap.zoom - 14.0).abs() < 1e-4);

        let pt = wrapper
            .project_coordinate(7.7491, 46.0207)
            .expect("center projects to screen");
        let pt_alt0 = wrapper
            .project_coordinate_at_altitude(7.7491, 46.0207, 0.0)
            .expect("center at altitude 0 projects to screen");
        assert!((pt.x - pt_alt0.x).abs() < 1e-3);
        assert!((pt.y - pt_alt0.y).abs() < 1e-3);
        assert!((pt.x - 80.0).abs() < 2.0);
        assert!((pt.y - 80.0).abs() < 2.0);
        let unproj = wrapper
            .unproject_point(pt.x, pt.y)
            .expect("center unprojects to geo");
        assert!((unproj.lng - 7.7491).abs() < 1e-3);
        assert!((unproj.lat - 46.0207).abs() < 1e-3);

        // Clustering
        let cluster_inputs = vec![
            FfiClusterInputPoint { id: 1, lng: 7.7491, lat: 46.0207 },
            FfiClusterInputPoint { id: 2, lng: 7.7492, lat: 46.0208 },
            FfiClusterInputPoint { id: 3, lng: 8.5417, lat: 47.3769 },
        ];
        let low_zoom = wrapper.cluster_points_2d(cluster_inputs.clone(), 8.0, 50.0, 14.0);
        assert_eq!(low_zoom.len(), 2);
        assert!(low_zoom.iter().any(|c| c.is_cluster && c.count == 2));
        let high_zoom = wrapper.cluster_points_2d(cluster_inputs, 16.0, 50.0, 14.0);
        assert_eq!(high_zoom.len(), 3);
        assert!(high_zoom.iter().all(|c| !c.is_cluster && c.count == 1));

        // GPU 2D pins + hit-testing (direct and unified pick)
        wrapper.set_pins_2d(vec![FfiEndurePin2D {
            id: "pin-zermatt".to_owned(),
            lng: 7.7491,
            lat: 46.0207,
            color_r: 0.9,
            color_g: 0.2,
            color_b: 0.2,
            color_a: 1.0,
            stroke_r: 1.0,
            stroke_g: 1.0,
            stroke_b: 1.0,
            stroke_a: 1.0,
            radius_px: 14.0,
            stroke_px: 2.0,
            is_cluster: false,
            count: 1,
            selected: true,
            category: "trailhead".to_owned(),
            title: "Zermatt".to_owned(),
            subtitle: "Base".to_owned(),
            draw_priority: 10,
        }]);
        assert!(wrapper.render() >= 0);
        let pin_hit = wrapper.pick_pin_2d(pt.x, pt.y).expect("pin hit");
        assert_eq!(pin_hit.id, "pin-zermatt");
        assert_eq!(pin_hit.title, "Zermatt");
        let unified_hit = wrapper.pick(pt.x, pt.y).expect("unified pick pin");
        assert_eq!(unified_hit.kind, FfiEndurePickKind::Pin2D);
        assert_eq!(unified_hit.tile_key, "pin-zermatt");
        wrapper.set_pins_2d(vec![]);

        // User location
        wrapper.set_user_location(7.7491, 46.0207, 15.0, Some(90.0), true);
        assert!(wrapper.needs_continuous_redraw());
        assert!(wrapper.render() >= 0);
        wrapper.set_user_location(7.7491, 46.0207, 15.0, None, false);

        // 2D App vector layers: polygons, polylines, circles + hit-testing
        wrapper.set_geojson_polygons_2d(
            "layer-poly".to_owned(),
            vec![FfiEndurePolygon2D {
                id: "poly-1".to_owned(),
                exterior: vec![
                    FfiGeoPoint2 { lng: 7.745, lat: 46.018 },
                    FfiGeoPoint2 { lng: 7.753, lat: 46.018 },
                    FfiGeoPoint2 { lng: 7.753, lat: 46.023 },
                    FfiGeoPoint2 { lng: 7.745, lat: 46.023 },
                ],
                holes: vec![],
                fill_r: 0.2,
                fill_g: 0.6,
                fill_b: 0.9,
                fill_a: 0.4,
                stroke_r: 0.1,
                stroke_g: 0.4,
                stroke_b: 0.8,
                stroke_a: 0.9,
                stroke_width_px: 2.0,
                z_order: 1,
            }],
        );
        wrapper.set_polylines_2d(
            "layer-line".to_owned(),
            vec![FfiEndurePolyline2D {
                id: "line-1".to_owned(),
                points: vec![
                    FfiGeoPoint2 { lng: 7.746, lat: 46.0207 },
                    FfiGeoPoint2 { lng: 7.752, lat: 46.0207 },
                ],
                color_r: 1.0,
                color_g: 0.4,
                color_b: 0.1,
                color_a: 1.0,
                width_px: 4.0,
                casing_r: 1.0,
                casing_g: 1.0,
                casing_b: 1.0,
                casing_a: 1.0,
                casing_width_px: 1.5,
                z_order: 2,
            }],
        );
        wrapper.set_circles_2d(
            "layer-circle".to_owned(),
            vec![FfiEndureCircle2D {
                id: "circle-1".to_owned(),
                lng: 7.7491,
                lat: 46.0207,
                radius_px: 12.0,
                radius_m: 0.0,
                fill_r: 0.1,
                fill_g: 0.9,
                fill_b: 0.4,
                fill_a: 0.8,
                stroke_r: 1.0,
                stroke_g: 1.0,
                stroke_b: 1.0,
                stroke_a: 1.0,
                stroke_px: 2.0,
                z_order: 3,
            }],
        );
        assert!(wrapper.render() >= 0);
        let vec_hit = wrapper
            .pick_vector_layer_2d(pt.x, pt.y, 16.0)
            .expect("circle hit");
        assert_eq!(vec_hit.layer_id, "layer-circle");
        assert_eq!(vec_hit.feature_id, "circle-1");
        assert_eq!(vec_hit.kind, FfiEndureVector2DKind::Circle);
        assert!(wrapper.remove_vector_layer_2d("layer-circle".to_owned()));
        assert!(!wrapper.remove_vector_layer_2d("layer-circle".to_owned()));
        assert!(wrapper.remove_vector_layer_2d("layer-line".to_owned()));
        assert!(wrapper.remove_vector_layer_2d("layer-poly".to_owned()));

        // Raster overlay lifecycle
        wrapper.set_raster_overlay(
            "radar".to_owned(),
            "file:///nonexistent/{z}/{x}/{y}.png".to_owned(),
            0,
            10,
            0.7,
            8.0,
            12.0,
            false,
        );
        assert!(wrapper.remove_raster_overlay("radar".to_owned()));
        assert!(!wrapper.remove_raster_overlay("radar".to_owned()));

        // MVT route overlay lifecycle
        wrapper.set_mvt_route_overlay(
            "routes".to_owned(),
            "file:///nonexistent/{z}/{x}/{y}.pbf".to_owned(),
            "routes".to_owned(),
            4,
            14,
            false,
            vec!["run".to_owned(), "hike".to_owned()],
            vec!["route-42".to_owned()],
        );
        assert!(wrapper.refresh_mvt_route_overlay("routes".to_owned()));
        assert!(wrapper.pick_mvt_routes(pt.x, pt.y, 22.0).is_empty());
        assert!(wrapper.remove_mvt_route_overlay("routes".to_owned()));
        assert!(!wrapper.remove_mvt_route_overlay("routes".to_owned()));

        // fit_bounds (snap with duration_sec = 0.0)
        wrapper.fit_bounds(46.01, 7.73, 46.04, 7.77, 16.0, 16.0, 16.0, 16.0, 16.0, 0.0);
        let fitted = wrapper.camera_state_snapshot();
        assert!((fitted.latitude - 46.025).abs() < 0.02);
        assert!((fitted.longitude - 7.75).abs() < 0.02);

        // Globe toggle & style presets
        wrapper.set_globe_enabled(false);
        wrapper.set_globe_enabled(true);
        wrapper.set_endure_style_preset(FfiEndureStylePreset::AncientLight);
        assert!(!wrapper.engine().scene_settings().trees.is_enabled);
        wrapper.set_endure_style_preset(FfiEndureStylePreset::Dark);
        assert!(wrapper.labels_enabled());
        wrapper.set_endure_style_preset(FfiEndureStylePreset::AncientDark);
        assert!(!wrapper.engine().scene_settings().trees.is_enabled);
        wrapper.set_endure_style_preset(FfiEndureStylePreset::Light);
        assert!(wrapper.labels_enabled());
        assert!(wrapper.render() >= 0);
    }

    #[test]
    fn backend_name_is_exposed_and_non_empty() {
        let wrapper = make_offscreen_wrapper();
        let backend = wrapper.backend_name();
        assert!(!backend.is_empty(), "backend_name() should report a non-empty GPU backend");
    }

    #[test]
    fn ffi_wrapper_exercises_tree_pattern_kit_tile_apis() {
        use map_render::ENDURE_KIT_TILE_VERTEX_FLOATS;

        let wrapper = make_offscreen_wrapper();
        assert!(wrapper.set_camera_position(46.0207, 7.7491, 16.5, 0.0, 0.0));
        wrapper.engine().set_frame_time(Some(1.0));
        let baseline_bldg_water_bytes = wrapper.get_building_and_water_gpu_bytes();

        let palette_rgba = vec![
            215u8, 110, 80, 255, 215, 110, 80, 255,
            215, 110, 80, 255, 50, 65, 90, 255,
        ];
        wrapper.set_kit_palette_rgba("default".to_owned(), palette_rgba, 2, 2);

        let kv = |x: f32, y: f32, z: f32, u: f32, v: f32| -> [f32; ENDURE_KIT_TILE_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, u, v]
        };
        let mut verts = Vec::new();
        verts.extend_from_slice(&kv(-5.0, -5.0, 10.0, 0.25, 0.25));
        verts.extend_from_slice(&kv(5.0, -5.0, 10.0, 0.25, 0.25));
        verts.extend_from_slice(&kv(5.0, 5.0, 10.0, 0.25, 0.25));
        verts.extend_from_slice(&kv(-5.0, 5.0, 10.0, 0.25, 0.25));

        assert!(!wrapper.has_kit_module("alpine/chalet".to_owned()));
        wrapper.register_kit_module(
            "alpine/chalet".to_owned(),
            "default".to_owned(),
            verts,
            vec![0, 1, 2, 0, 2, 3],
            vec![0, 1, 2],
        );
        assert!(wrapper.has_kit_module("alpine/chalet".to_owned()));

        let instances = vec![
            1.0, 0.0, 0.0, 12.0,
            0.0, 1.0, 0.0, 18.0,
            0.0, 0.0, 1.0, 5.0,
            0.0, 0.0, 0.0, 0.0,
        ];
        let ranges_json = r#"[{"moduleKey":"alpine/chalet","firstInstance":0,"instanceCount":1}]"#.to_owned();
        wrapper.upsert_kit_tile_instances(
            "15/17089/11641".to_owned(),
            46.0207,
            7.7491,
            instances,
            ranges_json,
            vec![],
        );
        assert!(wrapper.render() >= 0);

        // Building+water GPU bytes must exclude kit module/palette/tile buffers.
        assert_eq!(wrapper.get_building_and_water_gpu_bytes(), baseline_bldg_water_bytes);
        let stats_json = wrapper.get_endure_gpu_stats_json();
        assert!(stats_json.contains("\"kitPaletteCount\":1"), "stats={stats_json}");
        assert!(stats_json.contains("\"kitModuleCount\":1"), "stats={stats_json}");
        assert!(stats_json.contains("\"kitTileCount\":1"), "stats={stats_json}");
        assert!(stats_json.contains("\"kitInstanceCount\":1"), "stats={stats_json}");

        wrapper.remove_kit_tile_instances("15/17089/11641".to_owned());
        let after_remove = wrapper.get_endure_gpu_stats_json();
        assert!(after_remove.contains("\"kitTileCount\":0"), "stats={after_remove}");

        wrapper.clear_kit_tile_instances();
    }

    #[test]
    fn ffi_wrapper_exercises_immkit_pack_apis() {
        use map_render::{ENDURE_KIT_TILE_VERTEX_FLOATS, ImmKitModuleInput, write_immkit};

        let wrapper = make_offscreen_wrapper();
        assert!(wrapper.set_camera_position(46.0207, 7.7491, 16.5, 0.0, 0.0));
        wrapper.engine().set_frame_time(Some(1.0));

        // Invalid pack bytes return 0 and do not register the pack.
        assert_eq!(wrapper.load_kit_pack_immkit("bad-pack".to_owned(), b"NOT_IMKT".to_vec()), 0);
        assert!(!wrapper.has_kit_pack_immkit("bad-pack".to_owned()));

        let palette_rgba = vec![
            215u8, 110, 80, 255, 215, 110, 80, 255,
            215, 110, 80, 255, 50, 65, 90, 255,
        ];
        wrapper.set_kit_palette_rgba("default".to_owned(), palette_rgba, 2, 2);

        let kv = |x: f32, y: f32, z: f32, u: f32, v: f32| -> [f32; ENDURE_KIT_TILE_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, u, v]
        };
        let mut verts = Vec::new();
        verts.extend_from_slice(&kv(-5.0, -5.0, 10.0, 0.25, 0.25));
        verts.extend_from_slice(&kv(5.0, -5.0, 10.0, 0.25, 0.25));
        verts.extend_from_slice(&kv(5.0, 5.0, 10.0, 0.25, 0.25));
        verts.extend_from_slice(&kv(-5.0, 5.0, 10.0, 0.25, 0.25));

        let pack_bytes = write_immkit(&[
            ImmKitModuleInput::from_geometry("chalet", &verts, &[0, 1, 2, 0, 2, 3], &[0, 1, 2]),
            ImmKitModuleInput::from_geometry("unused_barn", &verts, &[0, 1, 2], &[]),
        ]);

        assert_eq!(wrapper.load_kit_pack_immkit("pack-alpine".to_owned(), pack_bytes), 2);
        assert!(wrapper.has_kit_pack_immkit("pack-alpine".to_owned()));
        assert!(!wrapper.has_kit_module("pack-alpine/chalet".to_owned()));

        assert!(wrapper.register_kit_module_from_immkit(
            "pack-alpine".to_owned(),
            "chalet".to_owned(),
            "pack-alpine/chalet".to_owned(),
            "default".to_owned(),
        ));
        assert!(wrapper.has_kit_module("pack-alpine/chalet".to_owned()));
        assert!(!wrapper.has_kit_module("pack-alpine/unused_barn".to_owned()));
        assert!(!wrapper.register_kit_module_from_immkit(
            "pack-alpine".to_owned(),
            "nonexistent".to_owned(),
            "pack-alpine/nonexistent".to_owned(),
            "default".to_owned(),
        ));

        wrapper.unload_kit_pack_immkit("pack-alpine".to_owned());
        assert!(!wrapper.has_kit_pack_immkit("pack-alpine".to_owned()));
        assert!(!wrapper.register_kit_module_from_immkit(
            "pack-alpine".to_owned(),
            "unused_barn".to_owned(),
            "pack-alpine/unused_barn".to_owned(),
            "default".to_owned(),
        ));
    }

    #[test]
    fn ffi_wrapper_exercises_immkit_v2_directory_chunk_and_budget_apis() {
        use map_render::{
            ENDURE_KIT_TILE_VERTEX_FLOATS, ImmKitModuleInput, write_immkit_v2,
        };

        let wrapper = make_offscreen_wrapper();
        assert!(wrapper.set_camera_position(46.0207, 7.7491, 16.5, 0.0, 0.0));
        wrapper.engine().set_frame_time(Some(1.0));

        // Invalid bytes return "" cleanly.
        assert!(parse_immkit_v2_header_json(b"BAD".to_vec()).is_empty());
        assert!(parse_immkit_v2_directory_json(b"BAD".to_vec()).is_empty());

        let palette_rgba = vec![
            215u8, 110, 80, 255, 215, 110, 80, 255,
            215, 110, 80, 255, 50, 65, 90, 255,
        ];
        wrapper.set_kit_palette_rgba("default".to_owned(), palette_rgba, 2, 2);

        let kv = |x: f32, y: f32, z: f32, u: f32, v: f32| -> [f32; ENDURE_KIT_TILE_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, u, v]
        };
        let mut verts = Vec::new();
        verts.extend_from_slice(&kv(-5.0, -5.0, 10.0, 0.25, 0.25));
        verts.extend_from_slice(&kv(5.0, -5.0, 10.0, 0.25, 0.25));
        verts.extend_from_slice(&kv(5.0, 5.0, 10.0, 0.25, 0.25));
        verts.extend_from_slice(&kv(-5.0, 5.0, 10.0, 0.25, 0.25));

        let v2_bytes = write_immkit_v2(&[
            ImmKitModuleInput::from_geometry("chalet", &verts, &[0, 1, 2, 0, 2, 3], &[0, 1, 2]),
            ImmKitModuleInput::from_geometry("barn", &verts, &[0, 1, 2], &[]),
        ]);

        // Parse 32-byte header only
        let header_json = wrapper.parse_immkit_v2_header_json(v2_bytes[..32].to_vec());
        let header_val: serde_json::Value = serde_json::from_str(&header_json).expect("header json");
        assert_eq!(header_val["version"], 2);
        assert_eq!(header_val["moduleCount"], 2);
        let dir_end = header_val["dirEndOffset"].as_u64().expect("dirEndOffset") as usize;
        assert!(dir_end > 32 && dir_end <= v2_bytes.len());

        // Parse directory prefix only (no module payload bytes!)
        let dir_json = wrapper.parse_immkit_v2_directory_json(v2_bytes[..dir_end].to_vec());
        let dir_val: serde_json::Value = serde_json::from_str(&dir_json).expect("dir json");
        assert_eq!(dir_val["version"], 2);
        assert_eq!(dir_val["moduleCount"], 2);
        let chalet = &dir_val["entries"]["chalet"];
        let offset = chalet["offset"].as_u64().expect("offset") as usize;
        let compressed_bytes = chalet["compressedBytes"].as_u64().expect("compressedBytes") as usize;
        let vertex_count = chalet["vertexCount"].as_u64().expect("vertexCount") as u32;
        let std_index_count = chalet["stdIndexCount"].as_u64().expect("stdIndexCount") as u32;
        let night_index_count = chalet["nightIndexCount"].as_u64().expect("nightIndexCount") as u32;
        let codec = chalet["codec"].as_u64().expect("codec") as u32;

        // Register single range-sliced chunk -> zero retained CPU pack bytes
        let chunk = v2_bytes[offset..offset + compressed_bytes].to_vec();
        assert!(wrapper.register_kit_module_immkit_v2_chunk(
            "pack-v2/chalet".to_owned(),
            "default".to_owned(),
            vertex_count,
            std_index_count,
            night_index_count,
            codec,
            chunk,
        ));
        assert!(wrapper.has_kit_module("pack-v2/chalet".to_owned()));
        assert!(!wrapper.has_kit_module("pack-v2/barn".to_owned()));

        // Corrupted chunk fails cleanly without crashing
        assert!(!wrapper.register_kit_module_immkit_v2_chunk(
            "pack-v2/corrupt".to_owned(),
            "default".to_owned(),
            vertex_count,
            std_index_count,
            night_index_count,
            codec,
            vec![0xFF, 0x00, 0xAA],
        ));

        // Verify EndureGpuStatsWire exposes new IMKT v2 / LRU fields
        let stats_json = wrapper.get_endure_gpu_stats_json();
        let stats: serde_json::Value = serde_json::from_str(&stats_json).expect("stats json");
        assert_eq!(stats["kitCpuPackBytes"], 0);
        assert_eq!(stats["kitModuleCount"], 1);
        assert_eq!(stats["kitModuleRefcountedCount"], 0);
        assert_eq!(stats["kitModuleEvictionsTotal"], 0);

        // Enforce tight kit mesh budget (1 byte) to trigger LRU eviction of unreferenced module
        wrapper.set_kit_mesh_budget_bytes(1);
        let after_evict: serde_json::Value =
            serde_json::from_str(&wrapper.get_endure_gpu_stats_json()).expect("stats json");
        assert_eq!(after_evict["kitModuleCount"], 0);
        assert!(after_evict["kitModuleEvictionsTotal"].as_u64().unwrap_or(0) >= 1);
        assert!(!wrapper.has_kit_module("pack-v2/chalet".to_owned()));
    }
}

#[cfg(all(test, not(target_os = "android")))]
#[path = "native_proofs.rs"]
mod native_proofs;
