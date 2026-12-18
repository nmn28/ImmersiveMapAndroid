// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Public configuration, geometry contract constants, and picking types for
//! the Android Vulkan Endure subsystem (`renderer/src/endure/`).

/// Byte size of `EndureEnvironmentUniform` in `endure-common.wgsl` (10 × vec4f).
pub const ENDURE_ENVIRONMENT_UNIFORM_BYTES: u64 = 160;
/// Byte size of `EndureBuildingCamera` in `endure-buildings.wgsl` (`mat4x4f` + `vec4f` + `mat4x4f`).
pub const ENDURE_BUILDING_CAMERA_BYTES: u64 = 144;
/// Byte size of `EndureBuildingTile` in `endure-buildings.wgsl` (`mat4x4f` + `vec4f`).
pub const ENDURE_BUILDING_TILE_BYTES: u64 = 80;
/// Byte size of `EndureReliefLiftUniform` in `endure-buildings.wgsl` (2 × vec4f).
pub const ENDURE_BUILDING_RELIEF_UNIFORM_BYTES: u64 = 32;
/// Float count per strict v2 procedural building vertex (`pos3 + normal3 + uv2 + wall_uv2 + seed_facade4`).
pub const ENDURE_BUILDING_VERTEX_FLOATS: usize = 14;
/// Byte stride per strict v2 procedural building vertex (56 bytes).
pub const ENDURE_BUILDING_VERTEX_STRIDE: u32 = (ENDURE_BUILDING_VERTEX_FLOATS * 4) as u32;
/// Coarsest camera zoom at which pack-building kit spans are pickable (matches Core & Swift).
pub const KIT_MINIMUM_ZOOM: f64 = 14.5;
/// Maximum distance from the camera eye (in metres) for kit building spans (matches Core & Swift).
pub const KIT_MAX_DRAW_DISTANCE_METRES: f32 = 600.0;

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

/// Result of nearest-hit ray picking across procedural buildings, archive/landmark models,
/// kit building spans, and terrain.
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
