// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Public configuration, geometry contract constants, and picking / 2D overlay types for
//! the Android Vulkan Endure subsystem (`renderer/src/endure/`).

use serde::{Deserialize, Serialize};

/// Byte size of `EndureEnvironmentUniform` in `endure-common.wgsl` (10 × vec4f).
pub const ENDURE_ENVIRONMENT_UNIFORM_BYTES: u64 = 160;
/// Byte size of `EndureBuildingCamera` in `endure-buildings.wgsl` (`mat4x4f` + `vec4f` + `mat4x4f` + `vec4f`).
pub const ENDURE_BUILDING_CAMERA_BYTES: u64 = 160;
/// Byte size of `EndureBuildingTile` / `EndureKitTile` / `EndureWaterTile` (`mat4x4f` + `vec4f`).
pub const ENDURE_BUILDING_TILE_BYTES: u64 = 80;
/// Byte size of `EndureReliefLiftUniform` in `endure-buildings.wgsl` (2 × vec4f).
pub const ENDURE_BUILDING_RELIEF_UNIFORM_BYTES: u64 = 32;
/// Byte size of `EndureKitReliefUniform` / `EndureWaterReliefUniform` (2 × vec4f).
pub const ENDURE_SURFACE_RELIEF_UNIFORM_BYTES: u64 = 32;
/// Float count per strict v2 procedural building vertex (`pos3 + normal3 + uv2 + wall_uv2 + seed_facade4`).
pub const ENDURE_BUILDING_VERTEX_FLOATS: usize = 14;
/// Byte stride per strict v2 procedural building vertex (56 bytes).
pub const ENDURE_BUILDING_VERTEX_STRIDE: u32 = (ENDURE_BUILDING_VERTEX_FLOATS * 4) as u32;

/// Byte size of `EndureKitCamera` in `endure-kits.wgsl` & `endure-kit-tiles.wgsl`.
pub const ENDURE_KIT_CAMERA_BYTES: u64 = 160;
/// Float count per pack-building kit module vertex (`pos3 + normal3 + uv2` = 8 floats).
pub const ENDURE_KIT_TILE_VERTEX_FLOATS: usize = 8;
/// Byte stride per pack-building kit module vertex (32 bytes).
pub const ENDURE_KIT_TILE_VERTEX_STRIDE: u32 = (ENDURE_KIT_TILE_VERTEX_FLOATS * 4) as u32;
/// Float count per pack-building kit tile instance (`col0..col3` = 16 floats).
pub const ENDURE_KIT_TILE_INSTANCE_FLOATS: usize = 16;
/// Byte stride per pack-building kit tile instance (64 bytes).
pub const ENDURE_KIT_TILE_INSTANCE_STRIDE: u32 = (ENDURE_KIT_TILE_INSTANCE_FLOATS * 4) as u32;
/// Dynamic-offset alignment slot stride for `EndureKitTile` uniforms (256 bytes).
pub const ENDURE_KIT_TILE_SLOT_BYTES: u64 = 256;

/// Float count per instanced environmental prop vertex (`pos3 + normal3 + uv2 + wind_flex1` = 9 floats).
pub const ENDURE_KIT_VERTEX_FLOATS: usize = 9;
/// Byte stride per instanced environmental prop vertex (36 bytes).
pub const ENDURE_KIT_VERTEX_STRIDE: u32 = (ENDURE_KIT_VERTEX_FLOATS * 4) as u32;
/// Byte size of one `EndureInstance` storage record (`mat4x4f` + `vec4f` = 80 bytes).
pub const ENDURE_INSTANCE_BYTES: u64 = 80;

/// Byte size of `EndureWaterCamera` in `endure-water.wgsl` (`mat4x4f` + 2 × `vec4f`).
pub const ENDURE_WATER_CAMERA_BYTES: u64 = 96;
/// Float count per ground water vertex (`pos3 + normal3 + color3 + material_id1` = 10 floats).
pub const ENDURE_WATER_VERTEX_FLOATS: usize = 10;
/// Byte stride per ground water vertex (40 bytes).
pub const ENDURE_WATER_VERTEX_STRIDE: u32 = (ENDURE_WATER_VERTEX_FLOATS * 4) as u32;

/// Byte size of `EndureWeatherCamera` in `endure-weather.wgsl` (`mat4x4f` + 4 × `vec4f`).
pub const ENDURE_WEATHER_CAMERA_BYTES: u64 = 128;
/// Default GPU precipitation particle count.
pub const DEFAULT_PRECIP_PARTICLE_COUNT: u32 = 3600;

/// Byte size of `EndureOverlayCamera` in `endure-overlays.wgsl` (`mat4x4f` + 2 × `vec4f`).
pub const ENDURE_OVERLAY_CAMERA_BYTES: u64 = 96;
/// Byte size of `EndurePostUniform` in `endure-post.wgsl` (3 × `vec4f`).
pub const ENDURE_POST_UNIFORM_BYTES: u64 = 48;
/// Byte size of `EndureLightCamera` in `endure-lights.wgsl` (`mat4x4f` + 5 × `vec4f`).
pub const ENDURE_LIGHT_CAMERA_BYTES: u64 = 144;
/// Byte stride of `LightInstanceIn` in `endure-lights.wgsl` (2 × `vec4f`).
pub const ENDURE_LIGHT_INSTANCE_STRIDE: u32 = 32;

/// Instance flags for `EndureInstanceInput::flags` (bitmask matching `endure-kits.wgsl`).
pub const ENDURE_FLAG_NIGHT_LIT: u32 = 1 << 0;
pub const ENDURE_FLAG_LANDMARK: u32 = 1 << 1;
pub const ENDURE_FLAG_MIRRORED: u32 = 1 << 2;
pub const ENDURE_FLAG_HIGHLIGHTED: u32 = 1 << 3;
pub const ENDURE_FLAG_WIND_ENABLED: u32 = 1 << 4;

/// Coarsest camera zoom at which pack-building kit tiles draw & pick (matches Core & Swift).
pub const KIT_MINIMUM_ZOOM: f64 = 14.5;
/// Zoom at which pack-building kit tiles reach 100% density.
pub const KIT_FULL_DENSITY_ZOOM: f64 = 16.5;
/// Maximum distance from the camera eye (in metres) for kit building tiles & spans (matches Core & Swift).
pub const KIT_MAX_DRAW_DISTANCE_METRES: f32 = 600.0;
/// Default LRU byte budget for cached pack-building kit module meshes (96 MiB).
pub const DEFAULT_KIT_MESH_BUDGET_BYTES: u64 = 96 * 1024 * 1024;

/// High-level lighting, atmosphere, snow/wetness, water, and FX state for the Endure world.
/// Matches Core `EndureEnvironmentConfig` and `endure-common.wgsl` `EndureEnvironmentUniform` bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndureEnvironmentConfig {
    /// Compass sun direction in Z-up map space: `(cos(alt)*sin(az), -cos(alt)*cos(az), sin(alt))`.
    pub sun_dir: [f32; 3],
    /// Night blend factor in `[0, 1]`.
    pub night: f32,
    /// Key directional sun color multiplied by intensity.
    pub sun_color: [f32; 3],
    /// Golden-hour / dusk blend factor in `[0, 1]`.
    pub dusk: f32,
    /// Ambient hemisphere color multiplied by intensity.
    pub ambient_color: [f32; 3],
    /// Local solar hour in `[0, 24)`.
    pub local_hour: f32,
    /// Distance fog / haze RGB color.
    pub fog_color: [f32; 3],
    /// Fog near distance in metres.
    pub fog_near_m: f32,
    /// Fog far distance in metres (0 or <= fog_near disables fog).
    pub fog_far_m: f32,
    /// Snow accumulation depth in `[0, 1]`.
    pub snow_depth: f32,
    /// Surface rain wetness in `[0, 1]`.
    pub wetness: f32,
    /// Post-process emissive bloom strength.
    pub bloom_strength: f32,
    /// Post-process SSAO strength.
    pub ssao_strength: f32,
    /// Transient lightning flash intensity in `[0, 1]`.
    pub lightning_flash: f32,
    /// Currently highlighted procedural building seed (`0.0` = none).
    pub highlight_seed: f32,
    /// Avatar screen-space Bayer cutout `(screen_x_px, screen_y_px, cutout_ndc_depth, radius_px)`.
    pub avatar_cutout: [f32; 4],
    /// Seasonal lake ice coverage in `[0, 1]`.
    pub ice_cover: f32,
    /// Seasonal river ice coverage in `[0, 1]`.
    pub river_ice_cover: f32,
    /// Seasonal sea ice coverage in `[0, 1]`.
    pub sea_ice_cover: f32,
    /// Ice sheet thickness in metres.
    pub ice_thickness_m: f32,
    /// Wind speed in m/s.
    pub wind_speed_mps: f32,
    /// Wind direction unit vector in map XY (East, North).
    pub wind_dir_xy: [f32; 2],
    /// Ocean swell height in metres.
    pub swell_height_m: f32,
    /// Rain intensity in `[0, 1]`.
    pub rain_intensity: f32,
    /// Cloud cover in `[0, 1]`.
    pub cloud_cover: f32,
    /// Sky zenith RGB color synced to the horizon subsystem.
    pub sky_color: [f32; 3],
    /// Horizon RGB color synced to the horizon subsystem.
    pub horizon_color: [f32; 3],
}

impl Default for EndureEnvironmentConfig {
    fn default() -> Self {
        Self {
            sun_dir: [0.45, -0.45, 0.77],
            night: 0.0,
            sun_color: [1.0, 0.96, 0.90],
            dusk: 0.0,
            ambient_color: [0.38, 0.44, 0.54],
            local_hour: 13.0,
            fog_color: [0.76, 0.84, 0.92],
            fog_near_m: 600.0,
            fog_far_m: 4200.0,
            snow_depth: 0.0,
            wetness: 0.0,
            bloom_strength: 0.35,
            ssao_strength: 0.35,
            lightning_flash: 0.0,
            highlight_seed: 0.0,
            avatar_cutout: [0.0; 4],
            ice_cover: 0.0,
            river_ice_cover: 0.0,
            sea_ice_cover: 0.0,
            ice_thickness_m: 0.25,
            wind_speed_mps: 3.5,
            wind_dir_xy: [0.8, 0.6],
            swell_height_m: 0.6,
            rain_intensity: 0.0,
            cloud_cover: 0.2,
            sky_color: [0.35, 0.60, 0.92],
            horizon_color: [0.78, 0.86, 0.94],
        }
    }
}

impl EndureEnvironmentConfig {
    /// Serializes this configuration into the exact 160-byte `EndureEnvironmentUniform` layout.
    pub fn to_uniform_bytes(&self, time_sec: f32, camera_dist_scale: f32, viewport_aspect: f32) -> [u8; ENDURE_ENVIRONMENT_UNIFORM_BYTES as usize] {
        let len = (self.sun_dir[0] * self.sun_dir[0] + self.sun_dir[1] * self.sun_dir[1] + self.sun_dir[2] * self.sun_dir[2]).sqrt();
        let sun = if len > 1e-6 { [self.sun_dir[0] / len, self.sun_dir[1] / len, self.sun_dir[2] / len] } else { [0.0, 0.0, 1.0] };
        let wind_vx = self.wind_dir_xy[0] * self.wind_speed_mps;
        let wind_vy = self.wind_dir_xy[1] * self.wind_speed_mps;

        let floats: [f32; 40] = [
            sun[0],
            sun[1],
            sun[2],
            self.night.clamp(0.0, 1.0),
            self.sun_color[0],
            self.sun_color[1],
            self.sun_color[2],
            self.dusk.clamp(0.0, 1.0),
            self.ambient_color[0],
            self.ambient_color[1],
            self.ambient_color[2],
            self.local_hour.rem_euclid(24.0),
            self.fog_color[0],
            self.fog_color[1],
            self.fog_color[2],
            self.fog_near_m,
            self.fog_far_m,
            self.snow_depth.clamp(0.0, 1.0),
            self.wetness.clamp(0.0, 1.0),
            time_sec,
            self.bloom_strength,
            self.ssao_strength,
            self.lightning_flash.clamp(0.0, 2.0),
            self.highlight_seed,
            self.avatar_cutout[0],
            self.avatar_cutout[1],
            self.avatar_cutout[2],
            self.avatar_cutout[3],
            self.ice_cover.clamp(0.0, 1.0),
            self.river_ice_cover.clamp(0.0, 1.0),
            self.sea_ice_cover.clamp(0.0, 1.0),
            self.ice_thickness_m.max(0.0),
            self.wind_speed_mps.max(0.0),
            self.swell_height_m.max(0.0),
            self.rain_intensity.clamp(0.0, 1.0),
            self.cloud_cover.clamp(0.0, 1.0),
            wind_vx,
            wind_vy,
            camera_dist_scale,
            viewport_aspect,
        ];
        let mut out = [0u8; ENDURE_ENVIRONMENT_UNIFORM_BYTES as usize];
        for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
            *chunk = v.to_le_bytes();
        }
        out
    }
}

/// One geographic placement of an instanced T1 kit module or T3 environment prop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndureInstanceInput {
    pub lng: f64,
    pub lat: f64,
    pub elev_m: f32,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub roll_rad: f32,
    pub scale_xyz: [f32; 3],
    pub tint_rgb: [f32; 3],
    pub flags: u32,
    pub pick_id: u64,
    /// When `true`, `elev_m` is interpreted as a ground-relative offset in metres above
    /// the active displacement terrain.
    pub relative_to_ground: bool,
    /// When `true` (with `relative_to_ground == true`), clamps sampled terrain height to `>= 0.0 m`.
    pub clamp_sea_level: bool,
    /// Optional explicit max draw distance in metres (`<= 0.0` defaults to `4500.0` for
    /// `ENDURE_FLAG_LANDMARK` else `600.0`). Also selects the zoom prefix-thinning LOD tier.
    pub max_distance_m: f32,
}

impl Default for EndureInstanceInput {
    fn default() -> Self {
        Self {
            lng: 0.0,
            lat: 0.0,
            elev_m: 0.0,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
            scale_xyz: [1.0, 1.0, 1.0],
            tint_rgb: [1.0, 1.0, 1.0],
            flags: 0,
            pick_id: 0,
            relative_to_ground: false,
            clamp_sea_level: false,
            max_distance_m: 0.0,
        }
    }
}

/// One contiguous module slice inside a per-tile pack-building kit instance buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KitTileRange {
    pub module_key: String,
    pub first_instance: u32,
    pub instance_count: u32,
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

/// Parses a JSON array of kit tile ranges (`[{"moduleKey","firstInstance","instanceCount"}]`).
pub fn parse_kit_tile_ranges_json(json: &str) -> Result<Vec<KitTileRange>, String> {
    let items: Vec<KitTileRangeWire> = serde_json::from_str(json).map_err(|e| e.to_string())?;
    Ok(items
        .into_iter()
        .map(|item| KitTileRange {
            module_key: item.module_key,
            first_instance: item.first_instance,
            instance_count: item.instance_count,
        })
        .collect())
}

/// Active volumetric precipitation particle species.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EndurePrecipSpecies {
    #[default]
    None,
    Rain,
    Snow,
    Hail,
    Dust,
}

impl EndurePrecipSpecies {
    pub fn shader_species_index(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Rain => Some(0),
            Self::Snow => Some(1),
            Self::Hail => Some(2),
            Self::Dust => Some(3),
        }
    }
}

/// Named segment helper for constructing branching lightning bolts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndureLightningSegment {
    pub start: [f64; 3],
    pub end: [f64; 3],
    pub intensity: f32,
}

/// One branching lightning bolt defined by geographic line segments `(start, end, intensity)`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureLightningBolt {
    /// Each segment is `(start_lng_lat_elev, end_lng_lat_elev, intensity)`.
    pub segments: Vec<([f64; 3], [f64; 3], f32)>,
}

impl EndureLightningBolt {
    pub fn from_segments(segments: impl IntoIterator<Item = EndureLightningSegment>) -> Self {
        Self {
            segments: segments.into_iter().map(|s| (s.start, s.end, s.intensity)).collect(),
        }
    }
}

/// Dynamic volumetric weather configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureWeatherConfig {
    pub precip_species: EndurePrecipSpecies,
    pub precip_intensity: f32,
    pub particle_count: u32,
    pub cloud_cover: f32,
    pub cloud_altitude_m: f32,
    pub lightning_flash: f32,
    pub lightning_bolts: Vec<EndureLightningBolt>,
}

impl Default for EndureWeatherConfig {
    fn default() -> Self {
        Self {
            precip_species: EndurePrecipSpecies::None,
            precip_intensity: 0.0,
            particle_count: DEFAULT_PRECIP_PARTICLE_COUNT,
            cloud_cover: 0.0,
            cloud_altitude_m: 1800.0,
            lightning_flash: 0.0,
            lightning_bolts: Vec::new(),
        }
    }
}

impl EndureWeatherConfig {
    pub fn is_animating(&self) -> bool {
        (self.precip_species != EndurePrecipSpecies::None && self.precip_intensity > 0.01)
            || self.cloud_cover > 0.01
            || self.lightning_flash > 0.01
            || !self.lightning_bolts.is_empty()
    }
}

/// Terrain-draped 3D route ribbon with glow and active playback progress.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureDrapedRoute {
    pub id: String,
    /// Polyline waypoints `[lng_deg, lat_deg, fallback_elev_m]`.
    pub points: Vec<[f64; 3]>,
    /// Full ribbon width in metres.
    pub width_m: f32,
    /// Linear/sRGB RGBA tint.
    pub color_rgba: [f32; 4],
    /// Active playback progress in `[0, 1]`.
    pub active_progress: f32,
    /// Vertical lift above terrain in metres (prevents Z-fighting).
    pub elev_offset_m: f32,
}

/// Kind of 3D atmospheric/hazard overlay volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndureOverlayVolumeKind {
    WildfireHotspot,
    FirePerimeter,
    AqiColumn,
    SmokePlume,
}

/// Extruded 3D column or perimeter polygon volume for hazard/environmental overlays.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureOverlayVolume {
    pub id: String,
    pub kind: EndureOverlayVolumeKind,
    /// Optional closed/open perimeter ring `[lng_deg, lat_deg]`. When empty, extrudes a
    /// cylindrical column of `radius_m` centered at `center_lng_lat`.
    pub ring_lng_lat: Vec<[f64; 2]>,
    pub center_lng_lat: [f64; 2],
    pub base_elev_m: f32,
    pub height_m: f32,
    pub radius_m: f32,
    pub color_rgba: [f32; 4],
}

/// One GPU-rendered 2D screen-space pin or cluster marker.
#[derive(Debug, Clone, PartialEq)]
pub struct EndurePin2D {
    pub id: String,
    pub lng: f64,
    pub lat: f64,
    pub color_rgba: [f32; 4],
    pub stroke_rgba: [f32; 4],
    pub radius_px: f32,
    pub stroke_px: f32,
    pub is_cluster: bool,
    pub count: u32,
    pub selected: bool,
    pub category: String,
    pub title: String,
    pub subtitle: String,
    pub draw_priority: i32,
}

impl Default for EndurePin2D {
    fn default() -> Self {
        Self {
            id: String::new(),
            lng: 0.0,
            lat: 0.0,
            color_rgba: [0.18, 0.48, 0.96, 1.0],
            stroke_rgba: [1.0, 1.0, 1.0, 1.0],
            radius_px: 10.0,
            stroke_px: 2.0,
            is_cluster: false,
            count: 1,
            selected: false,
            category: String::new(),
            title: String::new(),
            subtitle: String::new(),
            draw_priority: 0,
        }
    }
}

/// Live GPS user-location indicator (blue dot, pulsing accuracy ring, heading cone).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EndureUserLocation2D {
    pub lng: f64,
    pub lat: f64,
    pub accuracy_m: f32,
    pub heading_deg: Option<f32>,
    pub visible: bool,
}

/// One GeoJSON-style 2D polygon (exterior + optional holes) rendered in `RenderLayer::AppLayers`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndurePolygon2D {
    pub id: String,
    /// Exterior ring vertices `[lng_deg, lat_deg]`.
    pub exterior: Vec<[f64; 2]>,
    /// Optional interior hole rings `[lng_deg, lat_deg]`.
    pub holes: Vec<Vec<[f64; 2]>>,
    pub fill_rgba: [f32; 4],
    pub stroke_rgba: [f32; 4],
    pub stroke_width_px: f32,
    pub z_order: i32,
}

/// One 2D polyline with optional outer casing rendered in `RenderLayer::AppLayers`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndurePolyline2D {
    pub id: String,
    /// Ordered vertices `[lng_deg, lat_deg]`.
    pub points: Vec<[f64; 2]>,
    pub color_rgba: [f32; 4],
    pub width_px: f32,
    pub casing_rgba: [f32; 4],
    pub casing_width_px: f32,
    pub z_order: i32,
}

/// One 2D circle / disc primitive rendered in `RenderLayer::AppLayers`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureCircle2D {
    pub id: String,
    pub lng: f64,
    pub lat: f64,
    /// Screen-space radius in logical points (used when `radius_m <= 0`).
    pub radius_px: f32,
    /// Optional ground radius in metres (when `> 0`, scales with ground units).
    pub radius_m: f32,
    pub fill_rgba: [f32; 4],
    pub stroke_rgba: [f32; 4],
    pub stroke_px: f32,
    pub z_order: i32,
}

/// Kind of 2D app vector primitive returned by [`EndureVector2DHit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndureVector2DKind {
    Polygon,
    Polyline,
    Circle,
}

/// Hit-test result for 2D app vector layers (polygons, polylines, circles).
#[derive(Debug, Clone, PartialEq)]
pub struct EndureVector2DHit {
    pub layer_id: String,
    pub feature_id: String,
    pub kind: EndureVector2DKind,
}

/// Configuration for an external `{z}/{x}/{y}` raster tile overlay
/// (e.g. RainViewer / NOAA MRMS precipitation radar, CAMS AQI heatmap).
#[derive(Debug, Clone, PartialEq)]
pub struct EndureRasterOverlayConfig {
    pub id: String,
    pub url_template: String,
    pub min_zoom: u8,
    pub max_zoom: u8,
    pub opacity: f32,
    pub fade_start_zoom: f32,
    pub fade_end_zoom: f32,
    pub visible: bool,
}

/// Configuration for a secondary MVT route vector tile overlay (e.g. `endure-martin`).
#[derive(Debug, Clone, PartialEq)]
pub struct EndureMvtRouteOverlayConfig {
    pub id: String,
    pub url_template: String,
    pub source_layer: String,
    pub min_zoom: u8,
    pub max_zoom: u8,
    pub visible: bool,
    pub filter_activity_types: Vec<String>,
    pub selected_route_ids: Vec<String>,
}

/// Hit-test result for a secondary MVT route feature returned by `pick_mvt_routes`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureMvtRouteHit {
    pub id: String,
    pub activity_type: String,
    pub username: String,
    pub display_name: String,
    pub distance_m: f64,
    pub created_at: String,
}

/// Deterministic 64-bit FNV-1a hash helper for turning string feature/pin IDs
/// into numeric `EndurePickResult::id` values when not directly numeric.
pub fn string_id_to_u64(id: &str) -> u64 {
    if let Ok(parsed) = id.parse::<u64>() {
        return parsed;
    }
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    for byte in id.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Classification of what a screen-space pick ray intersected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndurePickKind {
    Pin2D,
    RouteMvt,
    InstancedProp,
    ProceduralBuilding,
    GroundWater,
    Terrain,
}

/// Result of nearest-hit ray picking across pins, MVT routes, instanced props,
/// procedural buildings, archive/landmark models, kit spans, water, and terrain.
#[derive(Debug, Clone, PartialEq)]
pub struct EndurePickResult {
    pub kind: EndurePickKind,
    /// OSM element ID (for procedural buildings, kit buildings, and archive/landmark models) or prop pick ID.
    pub id: u64,
    pub seed: f32,
    pub tile_key: String,
    pub lng: f64,
    pub lat: f64,
    pub elev_m: f32,
    pub distance_m: f32,
    /// Model ID when picking an archive/landmark model from `ModelTilesSubsystem`, else empty.
    pub model_id: String,
    /// Landmark slug (`lmk_*`) when picking a landmark model from `ModelTilesSubsystem`, else empty.
    pub landmark_slug: String,
}

/// Per-building Z-up tile-local AABB span (metres: `[east, north, up]`, base `min_z = 0.0`,
/// top `max_z = top_y`) for relief-lifted ray picking of procedural and kit building tiles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndureKitBuildingPickSpan {
    pub osm_id: u64,
    pub seed: f32,
    pub min_x: f32,
    pub min_y: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
}

/// Summary telemetry of resident Endure procedural building tiles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EndureBuildingStats {
    pub resident_tiles: usize,
    pub resident_bytes: u64,
    pub drawn_tiles: usize,
}

/// Separate-category resident GPU memory stats for `EndureWorldSubsystem`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EndureGpuStats {
    pub building_and_water_bytes: u64,
    pub kit_palette_bytes: u64,
    pub kit_palette_count: u32,
    pub kit_module_bytes: u64,
    pub kit_module_count: u32,
    pub kit_tile_instance_bytes: u64,
    pub kit_tile_count: u32,
    pub kit_instance_count: u32,
    pub kit_drawn_instances_last_frame: u32,
    pub kit_module_evictions_total: u64,
    pub kit_cpu_pack_bytes: u64,
    pub kit_module_refcounted_count: u32,
    pub props_and_other_bytes: u64,
    pub total_bytes: u64,
    pub gpu_memory_bytes: u64,
    pub buffer_count: u32,
    pub texture_count: u32,
    pub tile_count: u32,
    pub frame_count: u64,
}
