// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Float64 floating-origin coordinate transforms, unified Flat + Globe surface
//! projection, strict v2 procedural building buffer validation, route/volume/cloud
//! mesh builders, and archive-model footprint suppression helpers.

use std::collections::{BTreeSet, HashMap};
use std::f64::consts::PI;

use map_camera::{CameraFrame, Presentation, SurfaceMode};
use map_frame::planner::T;
use map_geo::FlatRenderState;
use map_geo::matrix::{self, Mat4};
use map_geo::projection::{
    EARTH_CIRCUMFERENCE_METERS, latitude_from_normalized_world_y, longitude_from_normalized_world_x,
    max_mercator_latitude, world_mercator, world_units_per_meter, wrap_normalized_world_x,
    y_mercator_normalized,
};

use crate::globe::{GlobeFrameConstants, earth_direction};
use crate::tiles::hidden_buildings::ArchiveModelFootprint;

use super::picking::unproject_screen_ray;
use super::types::{
    ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_FLAG_LANDMARK, EndureDrapedRoute, EndureInstanceInput,
    EndureKitBuildingPickSpan, EndureOverlayVolume, KIT_FULL_DENSITY_ZOOM, KIT_MINIMUM_ZOOM,
};

/// Active ground-relief scaling state for a single frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct EndureReliefFrame {
    pub is_active: bool,
    pub datum_metres: f64,
    /// `world_units_per_metre * strength`
    pub rise_per_metre: f64,
}

fn wrap_signed(x: f64, size: f64) -> f64 {
    if !size.is_finite() || size <= 0.0 {
        return x;
    }
    x - size * ((x + size * 0.5) / size).floor()
}

/// Converts geographic `(lng_deg, lat_deg, elev_m)` into flat render world space
/// `(world_pos, local_world_units_per_meter)` using exact float64 Mercator + pan.
pub fn geo_to_flat_world(lng_deg: f64, lat_deg: f64, elev_m: f64, flat: &FlatRenderState) -> ([f64; 3], f64) {
    let limit = max_mercator_latitude();
    let clamped_lat = lat_deg.to_radians().clamp(-limit, limit);
    let lon_rad = lng_deg.to_radians();
    let [nx, _ny] = world_mercator(clamped_lat, lon_rad);
    let merc_y = y_mercator_normalized(clamped_lat);
    let map_size = flat.render_map_size;
    let half = map_size * 0.5;
    let x_world = wrap_signed(nx * map_size - half + flat.pan[0] * half, map_size);
    let y_world = (merc_y - flat.pan[1]) * half;
    let units_per_m = world_units_per_meter(clamped_lat, map_size);
    ([x_world, y_world, elev_m * units_per_m], units_per_m)
}

/// Converts geographic `(lng_deg, lat_deg, elev_m)` into flat render world space accounting
/// for active ground relief (`(elev_m - datum_metres) * rise_per_metre`).
pub fn geo_to_flat_world_relief(lng_deg: f64, lat_deg: f64, elev_m: f64, flat: &FlatRenderState, relief: EndureReliefFrame) -> ([f64; 3], f64) {
    let (mut pos, units_per_m) = geo_to_flat_world(lng_deg, lat_deg, elev_m, flat);
    if relief.is_active {
        pos[2] = (elev_m - relief.datum_metres) * relief.rise_per_metre;
    }
    (pos, units_per_m)
}

/// Inverse of [`geo_to_flat_world`] for horizontal `(x_world, y_world)` -> `(lng_deg, lat_deg)`.
pub fn flat_world_to_geo(world_xy: [f64; 2], flat: &FlatRenderState) -> (f64, f64) {
    let map_size = flat.render_map_size.max(1e-12);
    let half = map_size * 0.5;
    let nx = wrap_normalized_world_x((world_xy[0] + half - flat.pan[0] * half) / map_size);
    let merc_y = world_xy[1] / half + flat.pan[1];
    let norm_y = ((1.0 - merc_y) * 0.5).clamp(0.0, 1.0);
    let lon_deg = longitude_from_normalized_world_x(nx).to_degrees();
    let lat_deg = latitude_from_normalized_world_y(norm_y).to_degrees();
    (lon_deg, lat_deg)
}

/// Converts slippy tile `(z, x, y)` + local `(u, v)` in `[0, 1]` (north-down `v`) to `(lng_deg, lat_deg)`.
pub fn tile_uv_to_geo(z: u8, x: u32, y: u32, u: f64, v: f64) -> (f64, f64) {
    let n = f64::from(1u32 << u32::from(z.min(24)));
    let nx = wrap_normalized_world_x((f64::from(x) + u) / n);
    let ny = ((f64::from(y) + v) / n).clamp(0.0, 1.0);
    (longitude_from_normalized_world_x(nx).to_degrees(), latitude_from_normalized_world_y(ny).to_degrees())
}

/// Parses an Endure tile key of the form `"z/x/y"` (or `"prefix:z/x/y"`) into a Mercator tile `T`.
pub fn parse_endure_tile_key(key: &str) -> Option<T> {
    let tail = key.rsplit(':').next().unwrap_or(key).trim();
    let mut parts = tail.split('/');
    let (Some(zs), Some(xs), Some(ys), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
        return None;
    };
    let z: i32 = zs.trim().parse().ok()?;
    let x: i32 = xs.trim().parse().ok()?;
    let y: i32 = ys.trim().parse().ok()?;
    if !(0..=22).contains(&z) {
        return None;
    }
    let count = 1i32 << z;
    if x < 0 || x >= count || y < 0 || y >= count {
        return None;
    }
    Some(T { z, x, y })
}

/// Exact Mercator ground side length in metres at the midpoint latitude of `tile`.
pub fn mercator_tile_size_meters(tile: T) -> f64 {
    let z = tile.z.clamp(0, 22);
    let count = f64::from(1u32 << z);
    let mid_lat = latitude_from_normalized_world_y((f64::from(tile.y) + 0.5) / count);
    40_075_016.686 * mid_lat.cos().abs().max(0.05) / count
}

/// Computes the float64 tile model matrix mapping ground-relative tile-local Z-up metres -> render world space.
pub fn tile_local_model_matrix(tile_lat: f64, tile_lng: f64, flat: &FlatRenderState) -> (Mat4, [f64; 3], f64) {
    let (mut origin, u) = geo_to_flat_world(tile_lng, tile_lat, 0.0, flat);
    origin[2] = 0.0;
    #[rustfmt::skip]
    let model: Mat4 = [
        u,   0.0, 0.0, 0.0,
        0.0, u,   0.0, 0.0,
        0.0, 0.0, u,   0.0,
        origin[0], origin[1], 0.0, 1.0,
    ];
    (model, origin, u)
}

/// Linearly ramps drawn kit instance share from `0.25` at `KIT_MINIMUM_ZOOM` (14.5)
/// to `1.0` at `KIT_FULL_DENSITY_ZOOM` (16.5), returning `0.0` below `KIT_MINIMUM_ZOOM`.
pub fn kit_density_share(zoom: f64) -> f32 {
    if zoom < KIT_MINIMUM_ZOOM {
        return 0.0;
    }
    let span = (KIT_FULL_DENSITY_ZOOM - KIT_MINIMUM_ZOOM).max(1e-6);
    let t = ((zoom - KIT_MINIMUM_ZOOM) / span).clamp(0.0, 1.0);
    (0.25 + 0.75 * t) as f32
}

/// Prefix-slices one non-empty `KitTileRange` using `ceil(count * share).clamp(1, count)` semantics.
pub fn kit_thinned_count(instance_count: u32, share: f32) -> u32 {
    if instance_count == 0 || share <= 0.0 {
        return 0;
    }
    ((instance_count as f32 * share).ceil() as u32).clamp(1, instance_count)
}

/// Resolves an instanced prop's effective max draw distance in metres (`> 0` explicit,
/// else `4500.0` for `ENDURE_FLAG_LANDMARK`, else `600.0`).
pub fn resolve_prop_max_distance_m(inst: &EndureInstanceInput) -> f64 {
    if inst.max_distance_m > 0.0 && inst.max_distance_m.is_finite() {
        f64::from(inst.max_distance_m)
    } else if (inst.flags & ENDURE_FLAG_LANDMARK) != 0 {
        4500.0
    } else {
        600.0
    }
}

/// Computes the zoom prefix-thinning density share in `[0.0, 1.0]` for an instanced prop
/// batch from its `max_draw_distance_m` tier (matching Core/Web/Swift `instance_ranges` semantics):
/// - Small ground scatter (`<= 160 m`): `z15.2..16.8` linearly ramps `0.30 -> 1.0` (`0` below `15.2`)
/// - Medium props (`160..=320 m`): `z14.5..16.2` linearly ramps `0.35 -> 1.0` (`0` below `14.5`)
/// - Trees / large props (`320..=700 m`): `z13.5..15.5` linearly ramps `0.40 -> 1.0` (`0` below `13.5`)
/// - Landmarks (`> 700 m`): `1.0` at all zooms (never thinned).
pub fn prop_density_share(max_draw_distance_m: f64, zoom: f64) -> f32 {
    if max_draw_distance_m > 700.0 {
        return 1.0;
    }
    let (min_zoom, full_zoom, min_share) = if max_draw_distance_m <= 160.0 {
        (15.2, 16.8, 0.30)
    } else if max_draw_distance_m <= 320.0 {
        (14.5, 16.2, 0.35)
    } else {
        (13.5, 15.5, 0.40)
    };
    if zoom < min_zoom {
        return 0.0;
    }
    let t = ((zoom - min_zoom) / (full_zoom - min_zoom)).clamp(0.0, 1.0);
    (min_share + (1.0 - min_share) * t) as f32
}

/// Prefix-slices a priority-ordered instanced batch (`ceil(count * share).clamp(1, count)`).
pub fn prop_thinned_count(instance_count: usize, share: f32) -> usize {
    if instance_count == 0 || share <= 0.0 {
        return 0;
    }
    if share >= 1.0 {
        return instance_count;
    }
    ((instance_count as f64 * f64::from(share) - 1e-5).ceil() as usize).clamp(1, instance_count)
}

/// Upstream `TreeSettings` defaults (`ImmersiveMap` / `ImmersiveMapWeb` / `ImmersiveMapCore` / `ImmersiveMapAndroid`).
pub const TILE_PROP_MINIMUM_ZOOM: f64 = 14.0;
pub const TILE_PROP_GROUND_SCATTER_MIN_ZOOM: f64 = 15.2;
pub const TILE_PROP_FULL_DENSITY_ZOOM: f64 = 18.4;
pub const TILE_PROP_NEAR_DETAIL_ZOOM: f64 = 16.5;
pub const TILE_PROP_FULL_DETAIL_ZOOM: f64 = 17.5;
pub const TILE_PROP_QUARTER_LOD0_MAX_DISTANCE_M: f64 = 180.0;
pub const TILE_PROP_MAXIMUM_PER_TILE: usize = 4000;

/// G3 Selective Upstream-Tree Suppression constants across all 4 engines.
pub const ENDURE_TREE_SUPPRESSION_MIN_ZOOM: i32 = 15;
pub const ENDURE_TREE_CHM_TILE_THRESHOLD: usize = 30;
pub const ENDURE_TREE_SUPPRESSION_RADIUS_M: f64 = 8.0;

/// Returns `true` when `asset_id` identifies an Endure tree prop (`tree_*`, `h4bp_tree_*`,
/// `tp_tree_*`) and NOT bushes, grass tufts, flowers, benches, tables, chairs, umbrellas, or playgrounds.
pub fn is_endure_tree_asset_id(asset_id: &str) -> bool {
    let starts_icase = |prefix: &str| {
        asset_id.len() >= prefix.len()
            && asset_id.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
    };
    starts_icase("tree_") || starts_icase("h4bp_tree_") || starts_icase("tp_tree_")
}

/// Returns `true` when `asset_id` identifies low groundcover (`grass`, `flower`, `bush`)
/// that skips shadow-map rendering. Trees, landmarks, benches, lamps, tables, and structures
/// return `false` and keep casting shadows.
pub fn is_low_groundcover_asset_id(asset_id: &str) -> bool {
    let lower = asset_id.to_ascii_lowercase();
    lower.contains("grass") || lower.contains("flower") || lower.contains("bush")
}

/// Returns `true` when `asset_id` identifies foliage (trees, palms, bushes, shrubs, cacti,
/// grass, flowers) that enforces horizontal crown-radius clearance against every building
/// footprint (procedural, kit, and archive/landmark). Street furniture (benches, lamps,
/// café tables, umbrellas) returns `false` so props placed near building walls stay visible.
pub fn is_endure_foliage_asset_id(asset_id: &str) -> bool {
    if is_endure_tree_asset_id(asset_id) || is_low_groundcover_asset_id(asset_id) {
        return true;
    }
    let lower = asset_id.to_ascii_lowercase();
    lower.contains("tree")
        || lower.contains("palm")
        || lower.contains("bush")
        || lower.contains("shrub")
        || lower.contains("cactus")
        || lower.contains("saguaro")
        || lower.contains("grass")
        || lower.contains("flower")
}

/// Computes the horizontal building-clearance radius in metres for an instanced prop:
/// - Foliage (`is_endure_foliage_asset_id(asset_id)`): `max(local_radius_xz_m * max(|sx|, |sy|), 0.5)`.
/// - Non-foliage street furniture: `0.0` (exact origin-only test; preserves café tables near walls).
pub fn prop_building_clearance_radius_m(asset_id: &str, local_radius_xz_m: f32, scale_xyz: [f32; 3]) -> f32 {
    if !is_endure_foliage_asset_id(asset_id) {
        return 0.0;
    }
    let horiz_scale = scale_xyz[0].abs().max(scale_xyz[1].abs());
    let safe_scale = if horiz_scale.is_finite() { horiz_scale } else { 1.0 };
    let safe_radius = if local_radius_xz_m.is_finite() && local_radius_xz_m > 0.0 { local_radius_xz_m } else { 0.0 };
    (safe_radius * safe_scale).max(0.5)
}

/// Precomputed tile-origin projection and local span envelope for O(1) cross-tile prechecks.
#[derive(Debug, Clone, Copy)]
pub struct BuildingSpanBounds {
    pub o_nx: f64,
    pub o_ny: f64,
    pub m_per_norm: f64,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
}

pub fn compute_building_span_bounds(tile_lat: f64, tile_lng: f64, spans: &[EndureKitBuildingPickSpan]) -> Option<BuildingSpanBounds> {
    if spans.is_empty() {
        return None;
    }
    let limit = max_mercator_latitude();
    let o_lat_rad = tile_lat.to_radians().clamp(-limit, limit);
    let [o_nx, o_ny] = world_mercator(o_lat_rad, tile_lng.to_radians());
    let m_per_norm = 40_075_016.686 * o_lat_rad.cos().abs().max(1e-6);
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for s in spans {
        min_x = min_x.min(s.min_x.min(s.max_x));
        max_x = max_x.max(s.min_x.max(s.max_x));
        min_y = min_y.min(s.min_y.min(s.max_y));
        max_y = max_y.max(s.min_y.max(s.max_y));
    }
    if !(min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite()) {
        return None;
    }
    Some(BuildingSpanBounds { o_nx, o_ny, m_per_norm, min_x, max_x, min_y, max_y })
}

#[inline]
pub fn building_spans_hit_expanded(
    inst_nx: f64,
    inst_ny: f64,
    crown_r_m: f32,
    bounds: BuildingSpanBounds,
    spans: &[EndureKitBuildingPickSpan],
) -> bool {
    let mut dnx = inst_nx - bounds.o_nx;
    if dnx > 0.5 {
        dnx -= 1.0;
    } else if dnx < -0.5 {
        dnx += 1.0;
    }
    let east_m = (dnx * bounds.m_per_norm) as f32;
    let north_m = ((bounds.o_ny - inst_ny) * bounds.m_per_norm) as f32;
    let r = crown_r_m.max(0.0);
    if east_m < bounds.min_x - r || east_m > bounds.max_x + r || north_m < bounds.min_y - r || north_m > bounds.max_y + r {
        return false;
    }
    spans.iter().any(|s| {
        let min_x = s.min_x.min(s.max_x) - r;
        let max_x = s.min_x.max(s.max_x) + r;
        let min_y = s.min_y.min(s.max_y) - r;
        let max_y = s.min_y.max(s.max_y) + r;
        east_m >= min_x && east_m <= max_x && north_m >= min_y && north_m <= max_y
    })
}

/// Pure building-clearance predicate across archive/landmark footprints and arbitrary
/// procedural/kit building span sources (cross-tile, crown-radius expanded for foliage).
/// Landmarks (`ENDURE_FLAG_LANDMARK`) are never suppressed.
pub fn is_instance_suppressed_by_building_clearance(
    asset_id: &str,
    local_radius_xz_m: f32,
    inst: &EndureInstanceInput,
    is_static_tile_prop: bool,
    model_footprints: &[ArchiveModelFootprint],
    building_span_sources: &[(Option<BuildingSpanBounds>, &[EndureKitBuildingPickSpan])],
) -> bool {
    if (inst.flags & ENDURE_FLAG_LANDMARK) != 0 {
        return false;
    }
    let is_foliage = is_endure_foliage_asset_id(asset_id);
    let crown_r_m = prop_building_clearance_radius_m(asset_id, local_radius_xz_m, inst.scale_xyz);
    let limit = max_mercator_latitude();
    let inst_lat_rad = inst.lat.to_radians().clamp(-limit, limit);
    let [inst_nx, inst_ny] = world_mercator(inst_lat_rad, inst.lng.to_radians());

    if !model_footprints.is_empty() {
        let pad_norm = if crown_r_m > 0.0 {
            f64::from(crown_r_m) / (40_075_016.686 * inst_lat_rad.cos().abs().max(1e-6))
        } else {
            0.0
        };
        if model_footprints.iter().any(|fp| fp.contains_mercator_xyz_expanded(inst_nx, inst_ny, inst.elev_m, pad_norm)) {
            return true;
        }
    }

    if (is_static_tile_prop || is_foliage) && !building_span_sources.is_empty() {
        for &(bounds_opt, spans) in building_span_sources {
            if let Some(bounds) = bounds_opt
                && building_spans_hit_expanded(inst_nx, inst_ny, crown_r_m, bounds, spans)
            {
                return true;
            }
        }
    }
    false
}

/// Computes G3 selective upstream-tree suppression sets from all resident Endure tree prop batches:
/// - `z15` tiles with `>= 30` Endure trees -> `(15, x, y)` in `covered_z15_tiles` (O(1) whole-tile skip at `z >= 15`).
/// - `z15` tiles with `1..29` Endure trees -> `8.0 m` normalized Mercator clearance boxes in `sparse_footprints`.
/// - Uncovered `z15` tiles (`0` Endure trees) -> nothing suppressed.
pub fn build_endure_tree_suppression<'a>(
    tree_batches: impl IntoIterator<Item = &'a [EndureInstanceInput]>,
) -> (BTreeSet<(i32, i32, i32)>, Vec<ArchiveModelFootprint>) {
    const Z15_TILES_PER_AXIS: f64 = 32_768.0;
    let limit = max_mercator_latitude();
    let mut by_z15: HashMap<(i32, i32), Vec<(f64, f64, f64)>> = HashMap::new();
    for instances in tree_batches {
        for inst in instances {
            if !inst.lat.is_finite() || !inst.lng.is_finite() {
                continue;
            }
            let lat_rad = inst.lat.to_radians().clamp(-limit, limit);
            let lng_rad = inst.lng.to_radians();
            let [nx, ny] = world_mercator(lat_rad, lng_rad);
            let tx = (nx * Z15_TILES_PER_AXIS).floor().clamp(0.0, Z15_TILES_PER_AXIS - 1.0) as i32;
            let ty = (ny * Z15_TILES_PER_AXIS).floor().clamp(0.0, Z15_TILES_PER_AXIS - 1.0) as i32;
            by_z15.entry((tx, ty)).or_default().push((nx, ny, lat_rad));
        }
    }
    let mut covered_z15_tiles = BTreeSet::new();
    let mut sparse_tiles: Vec<((i32, i32), Vec<(f64, f64, f64)>)> = Vec::new();
    for (tile_xy, points) in by_z15 {
        if points.len() >= ENDURE_TREE_CHM_TILE_THRESHOLD {
            covered_z15_tiles.insert((15, tile_xy.0, tile_xy.1));
        } else {
            sparse_tiles.push((tile_xy, points));
        }
    }
    sparse_tiles.sort_by_key(|&(xy, _)| xy);
    let mut sparse_footprints = Vec::new();
    for (_, points) in sparse_tiles {
        for (nx, ny, lat_rad) in points {
            let half_n = ENDURE_TREE_SUPPRESSION_RADIUS_M * world_units_per_meter(lat_rad, 1.0);
            if half_n > 0.0 && half_n.is_finite() {
                sparse_footprints.push(ArchiveModelFootprint {
                    min_x: nx - half_n,
                    min_y: ny - half_n,
                    max_x: nx + half_n,
                    max_y: ny + half_n,
                    min_z_m: 0.0,
                    max_z_m: 1_000.0,
                });
            }
        }
    }
    (covered_z15_tiles, sparse_footprints)
}

/// Exact upstream `tile-parse/src/trees/scatter.rs::hash(cell_x, cell_y, salt)`.
pub fn tree_priority_hash(x: u32, y: u32, salt: u32) -> u32 {
    let mut h = x.wrapping_mul(0x8DA6_B343);
    h ^= y.wrapping_mul(0xD816_3841);
    h ^= salt.wrapping_mul(0xCB1A_B31F);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    h
}

/// Deterministic priority key from quantized Web Mercator `(lng, lat)` at LATTICE_ZOOM=16, TILE_EXTENT=4096.
pub fn tree_instance_priority(lng: f64, lat: f64) -> (u32, u32, u32) {
    const LATTICE_SCALE: f64 = 4096.0 * 65536.0;
    const MAPPED_SALT: u32 = 0x7EE5_0001;
    let limit = max_mercator_latitude();
    let [nx, ny] = world_mercator(lat.to_radians().clamp(-limit, limit), lng.to_radians());
    let cx = (nx * LATTICE_SCALE).floor() as i64 as u32;
    let cy = (ny * LATTICE_SCALE).floor() as i64 as u32;
    let h = tree_priority_hash(cx, cy, MAPPED_SALT);
    let prio = tree_priority_hash(h, 0x9E37_79B9, MAPPED_SALT);
    (prio, cx, cy)
}

/// Parses `z/x/y` tile coordinates from any `:`-separated segment of `batch_key`.
pub fn parse_tile_prop_key(batch_key: &str) -> Option<(i32, i32, i32)> {
    for part in batch_key.split(':') {
        let trimmed = part.trim();
        let mut segs = trimmed.split('/');
        let (Some(zs), Some(xs), Some(ys), None) = (segs.next(), segs.next(), segs.next(), segs.next()) else {
            continue;
        };
        let (Ok(z), Ok(x), Ok(y)) = (zs.parse::<i32>(), xs.parse::<i32>(), ys.parse::<i32>()) else {
            continue;
        };
        if !(0..=22).contains(&z) {
            continue;
        }
        let n = 1i32 << z;
        if x >= 0 && x < n && y >= 0 && y < n {
            return Some((z, x, y));
        }
    }
    None
}

/// Center `(lat_deg, lng_deg)` of slippy-map Mercator tile `(z, x, y)`.
pub fn tile_center_geo(z: i32, x: i32, y: i32) -> (f64, f64) {
    let n = f64::from(1u32 << (z.clamp(0, 22) as u32));
    let nx = (f64::from(x) + 0.5) / n;
    let ny = (f64::from(y) + 0.5) / n;
    let lng_deg = longitude_from_normalized_world_x(nx).to_degrees();
    let lat_deg = latitude_from_normalized_world_y(ny).to_degrees();
    (lat_deg, lng_deg)
}

/// Upstream `TileQuarters` quadrant (`0=NW, 1=NE, 2=SW, 3=SE`) relative to tile `(z, x, y)` Mercator midpoint.
pub fn tile_prop_quarter(z: i32, x: i32, y: i32, lng: f64, lat: f64) -> usize {
    let n = f64::from(1u32 << (z.clamp(0, 22) as u32));
    let mid_nx = (f64::from(x) + 0.5) / n;
    let mid_ny = (f64::from(y) + 0.5) / n;
    let limit = max_mercator_latitude();
    let [nx, ny] = world_mercator(lat.to_radians().clamp(-limit, limit), lng.to_radians());
    let qx = usize::from(nx >= mid_nx);
    let qy = usize::from(ny >= mid_ny);
    qx | (qy << 1)
}

/// Upstream smooth zoom thinning: `share = min(1.0, 2^(zoom - fullDensityZoom))`.
pub fn tile_prop_density_share(max_draw_distance_m: f64, zoom: f64) -> f32 {
    if max_draw_distance_m > 700.0 {
        return 1.0;
    }
    let min_zoom = if max_draw_distance_m <= 160.0 {
        TILE_PROP_GROUND_SCATTER_MIN_ZOOM
    } else {
        TILE_PROP_MINIMUM_ZOOM
    };
    if zoom < min_zoom {
        return 0.0;
    }
    2.0_f64.powf(zoom - TILE_PROP_FULL_DENSITY_ZOOM).min(1.0) as f32
}

/// Upstream `TreeDrawer.Item.instanceRanges` per-quarter prefix count:
/// `min(quarter_len, max(ceil(quarter_len * share), 1))` when `share > 0 && quarter_len > 0`, else `0`.
pub fn tile_prop_quarter_drawn_count(quarter_len: usize, share: f32) -> usize {
    if quarter_len == 0 || share <= 0.0 {
        return 0;
    }
    if share >= 1.0 {
        return quarter_len;
    }
    ((quarter_len as f32 * share).ceil() as usize).clamp(1, quarter_len)
}

/// Upstream `TreeRenderSubsystem`: `detail 0` at `zoom >= 16.5`, `detail 1` below `16.5`.
pub fn tile_prop_detail_level(zoom: f64) -> u8 {
    if zoom >= TILE_PROP_NEAR_DETAIL_ZOOM { 0 } else { 1 }
}

/// G2 Per-Quarter Distance-Aware LOD:
/// - `zoom < 16.5`: detail `1` (`_lod1`).
/// - `zoom >= 17.5`: detail `0` (`d0`, full detail out to full draw distance).
/// - `16.5 <= zoom < 17.5`: detail `0` when `quarter_center_dist_m <= 180.0 m`, else detail `1` (`_lod1`).
pub fn tile_prop_quarter_detail_level(zoom: f64, quarter_center_dist_m: f64) -> u8 {
    if zoom < TILE_PROP_NEAR_DETAIL_ZOOM {
        1
    } else if zoom >= TILE_PROP_FULL_DETAIL_ZOOM {
        0
    } else if quarter_center_dist_m <= TILE_PROP_QUARTER_LOD0_MAX_DISTANCE_M {
        0
    } else {
        1
    }
}

/// Partitions `instances` into 4 geographic quarters (`TileQuarters`), sorts each deterministically
/// by `scatter.rs::hash` priority, and enforces `cap <= TILE_PROP_MAXIMUM_PER_TILE (4000)`.
pub fn partition_and_sort_tile_quarters(
    tile: (i32, i32, i32),
    instances: Vec<EndureInstanceInput>,
    cap: usize,
) -> (Vec<EndureInstanceInput>, [usize; 5]) {
    let mut quarters: [Vec<(u32, u32, u32, u64, EndureInstanceInput)>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for inst in instances {
        let q = tile_prop_quarter(tile.0, tile.1, tile.2, inst.lng, inst.lat);
        let (prio, cx, cy) = tree_instance_priority(inst.lng, inst.lat);
        let pid = inst.pick_id;
        quarters[q].push((prio, cx, cy, pid, inst));
    }
    for q in &mut quarters {
        q.sort_by_key(|&(prio, cx, cy, pid, _)| (prio, cx, cy, pid));
    }
    let total: usize = quarters.iter().map(Vec::len).sum();
    let max_total = cap.min(TILE_PROP_MAXIMUM_PER_TILE);
    if total > max_total {
        let mut keep = [0usize; 4];
        let mut kept = 0usize;
        for q in 0..4 {
            let k = (quarters[q].len() * max_total) / total;
            keep[q] = k;
            kept += k;
        }
        let mut rem = max_total.saturating_sub(kept);
        for q in 0..4 {
            if rem == 0 {
                break;
            }
            if keep[q] < quarters[q].len() {
                keep[q] += 1;
                rem -= 1;
            }
        }
        for q in 0..4 {
            quarters[q].truncate(keep[q]);
        }
    }
    let mut flat = Vec::with_capacity(total.min(max_total));
    let mut starts = [0usize; 5];
    for q in 0..4 {
        starts[q] = flat.len();
        flat.extend(quarters[q].drain(..).map(|(_, _, _, _, inst)| inst));
    }
    starts[4] = flat.len();
    (flat, starts)
}

/// Camera-independent tile-local Z-up metres model matrix relative to `(tile_lng, tile_lat, 0.0)`.
pub fn instance_tile_local_matrix(
    inst: &EndureInstanceInput,
    tile_lat: f64,
    tile_lng: f64,
    ground_m: Option<f32>,
    relief_strength: f64,
) -> Mat4 {
    let limit = max_mercator_latitude();
    let tile_lat_rad = tile_lat.to_radians().clamp(-limit, limit);
    let inst_lat_rad = inst.lat.to_radians().clamp(-limit, limit);
    let [tile_nx, tile_ny] = world_mercator(tile_lat_rad, tile_lng.to_radians());
    let [inst_nx, inst_ny] = world_mercator(inst_lat_rad, inst.lng.to_radians());
    let tile_cos = tile_lat_rad.cos().abs().max(1e-6);
    let inst_cos = inst_lat_rad.cos().abs().max(1e-6);
    let tile_m_per_norm = EARTH_CIRCUMFERENCE_METERS * tile_cos;
    let mut dnx = inst_nx - tile_nx;
    if dnx > 0.5 {
        dnx -= 1.0;
    } else if dnx < -0.5 {
        dnx += 1.0;
    }
    let east_m = dnx * tile_m_per_norm;
    let north_m = (tile_ny - inst_ny) * tile_m_per_norm;
    let scale_ratio = tile_cos / inst_cos;
    let local_z_m = if relief_strength > 0.0 && inst.relative_to_ground {
        let g = f64::from(ground_m.unwrap_or(0.0));
        let gm = if inst.clamp_sea_level { g.max(0.0) } else { g };
        gm * relief_strength + f64::from(inst.elev_m) * scale_ratio
    } else {
        f64::from(inst.elev_m) * scale_ratio
    };
    let sx = f64::from(inst.scale_xyz[0]) * scale_ratio;
    let sy = f64::from(inst.scale_xyz[1]) * scale_ratio;
    let sz = f64::from(inst.scale_xyz[2]) * scale_ratio;
    #[rustfmt::skip]
    let scale_m: Mat4 = [
        sx,  0.0, 0.0, 0.0,
        0.0, sy,  0.0, 0.0,
        0.0, 0.0, sz,  0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let r = matrix::multiply(
        &rot_z(f64::from(inst.yaw_rad)),
        &matrix::multiply(&rot_x(f64::from(inst.pitch_rad)), &rot_y(f64::from(inst.roll_rad))),
    );
    let mut m = matrix::multiply(&r, &scale_m);
    m[12] = east_m;
    m[13] = north_m;
    m[14] = local_z_m;
    m
}

/// Content-hash deduplication key for shared RGBA palette textures across instanced prop meshes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SharedPropTexKey {
    pub width: u32,
    pub height: u32,
    pub byte_len: usize,
    pub hash: u64,
}

pub fn compute_rgba_content_key(rgba: &[u8], width: u32, height: u32) -> SharedPropTexKey {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h ^= u64::from(width);
    h = h.wrapping_mul(0x0100_0000_01b3);
    h ^= u64::from(height);
    h = h.wrapping_mul(0x0100_0000_01b3);
    for &b in rgba {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    SharedPropTexKey { width, height, byte_len: rgba.len(), hash: h }
}

fn rot_z(a: f64) -> Mat4 {
    let (s, c) = a.sin_cos();
    #[rustfmt::skip]
    let m = [
        c,   s,   0.0, 0.0,
        -s,  c,   0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    m
}

fn rot_x(a: f64) -> Mat4 {
    let (s, c) = a.sin_cos();
    #[rustfmt::skip]
    let m = [
        1.0, 0.0, 0.0, 0.0,
        0.0, c,   s,   0.0,
        0.0, -s,  c,   0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    m
}

fn rot_y(a: f64) -> Mat4 {
    let (s, c) = a.sin_cos();
    #[rustfmt::skip]
    let m = [
        c,   0.0, -s,  0.0,
        0.0, 1.0, 0.0, 0.0,
        s,   0.0, c,   0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    m
}

/// Computes the float64 world matrix for an instanced environmental prop with optional
/// ground-relief height (`ground_m`) when `inst.relative_to_ground` is set.
pub fn instance_world_matrix_with_ground(
    inst: &EndureInstanceInput,
    ground_m: Option<f32>,
    flat: &FlatRenderState,
    relief: EndureReliefFrame,
) -> (Mat4, [f64; 3], f64) {
    let elev_m = if inst.relative_to_ground {
        let base = if relief.is_active {
            let g = f64::from(ground_m.unwrap_or(relief.datum_metres as f32));
            if inst.clamp_sea_level { g.max(0.0) } else { g }
        } else {
            0.0
        };
        base + f64::from(inst.elev_m)
    } else {
        f64::from(inst.elev_m)
    };
    let (pos, u) = geo_to_flat_world_relief(inst.lng, inst.lat, elev_m, flat, relief);
    let sx = f64::from(inst.scale_xyz[0]) * u;
    let sy = f64::from(inst.scale_xyz[1]) * u;
    let sz = f64::from(inst.scale_xyz[2]) * u;
    #[rustfmt::skip]
    let scale_m: Mat4 = [
        sx,  0.0, 0.0, 0.0,
        0.0, sy,  0.0, 0.0,
        0.0, 0.0, sz,  0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let r = matrix::multiply(&rot_z(f64::from(inst.yaw_rad)), &matrix::multiply(&rot_x(f64::from(inst.pitch_rad)), &rot_y(f64::from(inst.roll_rad))));
    let mut m = matrix::multiply(&r, &scale_m);
    m[12] = pos[0];
    m[13] = pos[1];
    m[14] = pos[2];
    (m, pos, u)
}

/// Computes local-space AABB `(min, max)` over an interleaved vertex slice.
pub fn compute_vertex_aabb(vertices: &[f32], stride_floats: usize) -> Option<([f32; 3], [f32; 3])> {
    if stride_floats < 3 || vertices.len() < stride_floats {
        return None;
    }
    let mut min = [f32::MAX; 3];
    let mut max = [f32::MIN; 3];
    for chunk in vertices.chunks_exact(stride_floats) {
        for i in 0..3 {
            min[i] = min[i].min(chunk[i]);
            max[i] = max[i].max(chunk[i]);
        }
    }
    Some((min, max))
}

/// Computes horizontal local half-extent `max_i hypot(v.x, v.y)` (metres) over a Z-up
/// interleaved vertex buffer (`pos3` at offsets `0..3` where X=east, Y=north, Z=up).
pub fn compute_vertex_horizontal_radius_xy(vertices: &[f32], stride_floats: usize) -> f32 {
    if stride_floats < 3 || vertices.len() < stride_floats {
        return 0.0;
    }
    let mut max_r2 = 0.0_f32;
    for chunk in vertices.chunks_exact(stride_floats) {
        let x = chunk[0];
        let y = chunk[1];
        if x.is_finite() && y.is_finite() {
            max_r2 = max_r2.max(x * x + y * y);
        }
    }
    max_r2.sqrt()
}

/// Builds a smooth mitered 3D terrain-draped route ribbon for `endure-overlays.wgsl` (`vs_route`).
/// Vertex layout: `pos: [f32; 3], uv: [f32; 2], color: [f32; 4]` (9 floats = 36 bytes).
pub fn build_draped_route_mesh(
    route: &EndureDrapedRoute,
    flat: &FlatRenderState,
    relief: EndureReliefFrame,
    elev_sampler: &dyn Fn(f64, f64) -> Option<f32>,
) -> (Vec<f32>, Vec<u32>) {
    if route.points.len() < 2 {
        return (Vec::new(), Vec::new());
    }
    let mut world_pts = Vec::with_capacity(route.points.len());
    let mut half_widths = Vec::with_capacity(route.points.len());
    let mut cum_dist = Vec::with_capacity(route.points.len());
    let mut total_dist = 0.0f64;

    for (i, &[lng, lat, fallback_elev]) in route.points.iter().enumerate() {
        let terrain_elev = elev_sampler(lng, lat).map_or(fallback_elev, f64::from);
        let elev = terrain_elev + f64::from(route.elev_offset_m);
        let (p, u) = geo_to_flat_world_relief(lng, lat, elev, flat, relief);
        if i > 0 {
            let prev: [f64; 3] = world_pts[i - 1];
            total_dist += (p[0] - prev[0]).hypot(p[1] - prev[1]);
        }
        world_pts.push(p);
        half_widths.push(f64::from(route.width_m.max(0.5)) * 0.5 * u);
        cum_dist.push(total_dist);
    }

    let inv_total = if total_dist > 1e-12 { 1.0 / total_dist } else { 0.0 };
    let n = world_pts.len();
    let mut verts = Vec::with_capacity(n * 2 * 9);
    let mut indices = Vec::with_capacity((n - 1) * 6);

    for i in 0..n {
        let p = world_pts[i];
        let hw = half_widths[i];
        let v = (cum_dist[i] * inv_total) as f32;

        let dir_prev = if i > 0 {
            let d = [p[0] - world_pts[i - 1][0], p[1] - world_pts[i - 1][1]];
            let l = d[0].hypot(d[1]);
            (l > 1e-12).then(|| [d[0] / l, d[1] / l])
        } else {
            None
        };
        let dir_next = if i + 1 < n {
            let d = [world_pts[i + 1][0] - p[0], world_pts[i + 1][1] - p[1]];
            let l = d[0].hypot(d[1]);
            (l > 1e-12).then(|| [d[0] / l, d[1] / l])
        } else {
            None
        };

        let (miter_x, miter_y) = match (dir_prev, dir_next) {
            (Some(a), Some(b)) => {
                let n0 = [-a[1], a[0]];
                let n1 = [-b[1], b[0]];
                let mx = n0[0] + n1[0];
                let my = n0[1] + n1[1];
                let ml = mx.hypot(my);
                if ml > 1e-6 {
                    let ux = mx / ml;
                    let uy = my / ml;
                    let dot = (ux * n0[0] + uy * n0[1]).max(0.35);
                    let scale = (1.0 / dot).min(2.2);
                    (ux * hw * scale, uy * hw * scale)
                } else {
                    (n0[0] * hw, n0[1] * hw)
                }
            }
            (Some(a), None) => (-a[1] * hw, a[0] * hw),
            (None, Some(b)) => (-b[1] * hw, b[0] * hw),
            (None, None) => (hw, 0.0),
        };

        let left = [(p[0] + miter_x) as f32, (p[1] + miter_y) as f32, p[2] as f32];
        let right = [(p[0] - miter_x) as f32, (p[1] - miter_y) as f32, p[2] as f32];
        verts.extend_from_slice(&[left[0], left[1], left[2], -1.0, v, route.color_rgba[0], route.color_rgba[1], route.color_rgba[2], route.color_rgba[3]]);
        verts.extend_from_slice(&[right[0], right[1], right[2], 1.0, v, route.color_rgba[0], route.color_rgba[1], route.color_rgba[2], route.color_rgba[3]]);

        if i + 1 < n {
            let base = (i * 2) as u32;
            indices.extend_from_slice(&[base, base + 1, base + 2, base + 1, base + 3, base + 2]);
        }
    }

    (verts, indices)
}

/// Builds extruded 3D column or perimeter geometry for `endure-overlays.wgsl` (`vs_volume`).
/// Vertex layout: `pos: [f32; 3], normal: [f32; 3], color: [f32; 4], height_frac: f32` (11 floats = 44 bytes).
pub fn build_overlay_volume_mesh(
    volume: &EndureOverlayVolume,
    flat: &FlatRenderState,
    relief: EndureReliefFrame,
    elev_sampler: &dyn Fn(f64, f64) -> Option<f32>,
) -> (Vec<f32>, Vec<u32>) {
    let mut ring_world: Vec<[f64; 2]> = Vec::new();
    let base_elev = elev_sampler(volume.center_lng_lat[0], volume.center_lng_lat[1])
        .map_or(f64::from(volume.base_elev_m), |e| f64::from(e) + f64::from(volume.base_elev_m));
    let (center_w, u) = geo_to_flat_world_relief(volume.center_lng_lat[0], volume.center_lng_lat[1], base_elev, flat, relief);
    let top_z = if relief.is_active {
        center_w[2] + f64::from(volume.height_m.max(1.0)) * relief.rise_per_metre
    } else {
        center_w[2] + f64::from(volume.height_m.max(1.0)) * u
    };
    let bot_z = center_w[2];

    if volume.ring_lng_lat.len() >= 3 {
        for &[lng, lat] in &volume.ring_lng_lat {
            let (p, _) = geo_to_flat_world_relief(lng, lat, base_elev, flat, relief);
            ring_world.push([p[0], p[1]]);
        }
    } else {
        let segs = 16usize;
        let r = f64::from(volume.radius_m.max(2.0)) * u;
        for i in 0..segs {
            let a = (i as f64 / segs as f64) * 2.0 * PI;
            ring_world.push([center_w[0] + r * a.cos(), center_w[1] + r * a.sin()]);
        }
    }

    let n = ring_world.len();
    if n < 3 {
        return (Vec::new(), Vec::new());
    }

    let mut verts = Vec::with_capacity(n * 4 * 11);
    let mut indices = Vec::with_capacity(n * 6 + n * 3);
    let c = volume.color_rgba;

    for i in 0..n {
        let p0 = ring_world[i];
        let p1 = ring_world[(i + 1) % n];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = dx.hypot(dy).max(1e-12);
        let nx = (dy / len) as f32;
        let ny = (-dx / len) as f32;

        let base_v = (verts.len() / 11) as u32;
        verts.extend_from_slice(&[p0[0] as f32, p0[1] as f32, bot_z as f32, nx, ny, 0.0, c[0], c[1], c[2], c[3], 0.0]);
        verts.extend_from_slice(&[p1[0] as f32, p1[1] as f32, bot_z as f32, nx, ny, 0.0, c[0], c[1], c[2], c[3], 0.0]);
        verts.extend_from_slice(&[p1[0] as f32, p1[1] as f32, top_z as f32, nx, ny, 0.0, c[0], c[1], c[2], c[3], 1.0]);
        verts.extend_from_slice(&[p0[0] as f32, p0[1] as f32, top_z as f32, nx, ny, 0.0, c[0], c[1], c[2], c[3], 1.0]);
        indices.extend_from_slice(&[base_v, base_v + 1, base_v + 2, base_v, base_v + 2, base_v + 3]);
    }

    let center_idx = (verts.len() / 11) as u32;
    verts.extend_from_slice(&[center_w[0] as f32, center_w[1] as f32, top_z as f32, 0.0, 0.0, 1.0, c[0], c[1], c[2], c[3], 1.0]);
    for p in &ring_world {
        verts.extend_from_slice(&[p[0] as f32, p[1] as f32, top_z as f32, 0.0, 0.0, 1.0, c[0], c[1], c[2], c[3], 1.0]);
    }
    for i in 0..n {
        let a = center_idx + 1 + i as u32;
        let b = center_idx + 1 + ((i + 1) % n) as u32;
        indices.extend_from_slice(&[center_idx, a, b]);
    }

    (verts, indices)
}

/// Builds a unit upper-hemisphere dome mesh (`vec3f` vertices) for `endure-weather.wgsl` (`vs_clouds`).
pub fn build_cloud_dome_mesh(rings: u32, sectors: u32) -> (Vec<f32>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    for r in 0..=rings {
        let elev = (r as f64 / rings as f64) * (PI * 0.5);
        let z = elev.sin() as f32;
        let rad = elev.cos();
        for s in 0..=sectors {
            let az = (s as f64 / sectors as f64) * (2.0 * PI);
            verts.push((rad * az.cos()) as f32);
            verts.push((rad * az.sin()) as f32);
            verts.push(z);
        }
    }
    let stride = sectors + 1;
    for r in 0..rings {
        for s in 0..sectors {
            let i0 = r * stride + s;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }
    (verts, indices)
}

/// Validates that a procedural building tile buffer strictly uses the v2 14-float (56-byte) layout
/// (`pos3 + normal3 + uv2 + wall_uv2 + seed_facade4`). Legacy v1 (12-float, no `wall_uv`)
/// and wrong-stride / out-of-bounds buffers are rejected loudly with an explicit `Err(String)`.
pub fn validate_procedural_building_buffer(vertices: &[f32], opaque_indices: &[u32], contact_indices: &[u32]) -> Result<(), String> {
    if vertices.is_empty() && opaque_indices.is_empty() && contact_indices.is_empty() {
        return Ok(());
    }
    if !vertices.len().is_multiple_of(ENDURE_BUILDING_VERTEX_FLOATS) {
        let v1_hint = if vertices.len() >= 12 && vertices.len().is_multiple_of(12) {
            " (buffer length is a multiple of 12 floats — looks like legacy v1 12-float layout without wall_uv!)"
        } else {
            ""
        };
        return Err(format!(
            "procedural building vertices length {} is not a multiple of v2 stride {} floats (56 bytes){v1_hint}",
            vertices.len(),
            ENDURE_BUILDING_VERTEX_FLOATS
        ));
    }
    let vertex_count = (vertices.len() / ENDURE_BUILDING_VERTEX_FLOATS) as u32;
    let check_indices = |label: &str, indices: &[u32]| -> Result<(), String> {
        if !indices.len().is_multiple_of(3) {
            return Err(format!("procedural building {label} index count {} is not a multiple of 3", indices.len()));
        }
        if let Some(&bad) = indices.iter().find(|&&i| i >= vertex_count) {
            let v1_hint = if vertices.len().is_multiple_of(12) && bad < (vertices.len() / 12) as u32 {
                " (index fits legacy v1 12-float vertex count — verify client emits v2 14-float vertices!)"
            } else {
                ""
            };
            return Err(format!("procedural building {label} index {bad} out of bounds for {vertex_count} v2 vertices{v1_hint}"));
        }
        Ok(())
    };
    check_indices("opaque", opaque_indices)?;
    check_indices("contact", contact_indices)?;
    Ok(())
}

/// Checks whether a non-landmark environmental prop at `(lng, lat, elev_m)` is suppressed
/// by any active archive model footprint (`ReplacedBuildings::model_footprints`).
pub fn is_prop_suppressed_by_model_footprints(lng: f64, lat: f64, elev_m: f32, is_landmark: bool, footprints: &[ArchiveModelFootprint]) -> bool {
    if is_landmark || footprints.is_empty() {
        return false;
    }
    let [nx, ny] = world_mercator(lat.to_radians(), lng.to_radians());
    footprints.iter().any(|fp| fp.contains_mercator_xyz(nx, ny, elev_m))
}

#[inline]
pub fn transform_point(m: &Mat4, p: [f64; 3]) -> [f64; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

#[inline]
pub fn transform_dir(m: &Mat4, d: [f64; 3]) -> [f64; 3] {
    [
        m[0] * d[0] + m[4] * d[1] + m[8] * d[2],
        m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
        m[2] * d[0] + m[6] * d[1] + m[10] * d[2],
    ]
}

/// Point-to-segment distance in 2D Euclidean space (e.g. device pixels).
pub fn point_to_segment_distance_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    if len2 <= 1e-8 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2).clamp(0.0, 1.0);
    let qx = a[0] + abx * t;
    let qy = a[1] + aby * t;
    (p[0] - qx).hypot(p[1] - qy)
}

/// Even-odd ray-casting point-in-polygon ring test (`ring` in `[x, y]` or `[lng, lat]`).
pub fn point_in_ring(p: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = ring[i][0];
        let yi = ring[i][1];
        let xj = ring[j][0];
        let yj = ring[j][1];
        let intersects = ((yi > p[1]) != (yj > p[1])) && (p[0] < (xj - xi) * (p[1] - yi) / ((yj - yi) + 1e-18) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Unified Flat + Globe/Unroll projection snapshot shared by 2D overlays, pins, raster tiles,
/// MVT routes, and `MapEngine::project_coordinate*` / `unproject_point`.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceProjection {
    pub presentation: Presentation,
    pub cpu_projection_view: Mat4,
    pub eye: [f64; 3],
    pub draw_width: u32,
    pub draw_height: u32,
    pub pixels_per_point: f64,
    pub relief: EndureReliefFrame,
    pub globe_constants: GlobeFrameConstants,
}

impl SurfaceProjection {
    pub fn from_frame(
        presentation: Presentation,
        camera: &CameraFrame,
        draw_width: u32,
        draw_height: u32,
        pixels_per_point: f64,
        relief: EndureReliefFrame,
    ) -> Self {
        let globe_constants = GlobeFrameConstants::new(&presentation.globe, &camera.projection_view);
        Self {
            presentation,
            cpu_projection_view: camera.projection_view,
            eye: camera.eye,
            draw_width: draw_width.max(1),
            draw_height: draw_height.max(1),
            pixels_per_point: pixels_per_point.max(0.1),
            relief,
            globe_constants,
        }
    }

    pub fn world_units_per_point(&self) -> f64 {
        let zoom = self.presentation.camera_state.zoom;
        let lat_rad = latitude_from_normalized_world_y(self.presentation.camera_state.center_world_mercator[1]);
        let meters_per_world_unit = 1.0 / world_units_per_meter(lat_rad, self.presentation.flat.render_map_size).max(1e-12);
        let meters_per_point = (EARTH_CIRCUMFERENCE_METERS * lat_rad.cos().max(0.05)) / (512.0 * 2.0_f64.powf(zoom));
        meters_per_point / meters_per_world_unit.max(1e-12)
    }

    pub fn world_units_per_meter_at(&self, lat_deg: f64) -> f64 {
        let limit = max_mercator_latitude();
        let lat_rad = lat_deg.to_radians().clamp(-limit, limit);
        match self.presentation.surface_mode {
            SurfaceMode::Flat => world_units_per_meter(lat_rad, self.presentation.flat.render_map_size),
            SurfaceMode::Spherical => {
                let sphere_u = (2.0 * PI * self.presentation.globe.radius) / EARTH_CIRCUMFERENCE_METERS;
                let flat_u = world_units_per_meter(lat_rad, self.globe_constants.map_size);
                let t = self.presentation.globe.transition.clamp(0.0, 1.0);
                sphere_u * (1.0 - t) + flat_u * t
            }
        }
    }

    pub fn geo_to_world(&self, lng_deg: f64, lat_deg: f64, elev_m: f64) -> Option<[f64; 3]> {
        match self.presentation.surface_mode {
            SurfaceMode::Flat => Some(geo_to_flat_world_relief(lng_deg, lat_deg, elev_m, &self.presentation.flat, self.relief).0),
            SurfaceMode::Spherical => {
                let unit_dir = earth_direction(lat_deg, lng_deg);
                let sphere_world = transform_point(&self.globe_constants.sphere_world, unit_dir);
                let t = self.presentation.globe.transition;
                let radius = self.presentation.globe.radius;
                let (mut world, visible) = if t <= 1e-9 {
                    let horizon = map_geo::unroll::horizon_alpha(sphere_world, self.eye, 0.0, radius);
                    (sphere_world, horizon > 0.02)
                } else {
                    let limit = max_mercator_latitude();
                    let lat_rad = lat_deg.to_radians().clamp(-limit, limit);
                    let lon_rad = lng_deg.to_radians();
                    let [nx, _] = world_mercator(lat_rad, lon_rad);
                    let merc_y = y_mercator_normalized(lat_rad);
                    let map_size = self.globe_constants.map_size;
                    let half = map_size * 0.5;
                    let pan_offset = self.presentation.globe.pan_x * half - half;
                    let flat_x = wrap_signed(nx * map_size + pan_offset, map_size);
                    let flat_y = (merc_y - self.globe_constants.pan_mercator_y) * half;
                    let clearance = map_geo::unroll::cut_clearance(sphere_world, [flat_x, flat_y], t, radius);
                    let w = map_geo::unroll::world_position(sphere_world, [flat_x, flat_y], t, radius);
                    let horizon = map_geo::unroll::horizon_alpha(w, self.eye, t, radius);
                    (w, clearance >= 0.0 && horizon > 0.02)
                };
                if !visible {
                    return None;
                }
                if elev_m.abs() > 1e-9 {
                    let u = self.world_units_per_meter_at(lat_deg);
                    let lift = elev_m * u;
                    let r = &self.globe_constants.rotation;
                    let rotated_up = [
                        r[0] * unit_dir[0] + r[1] * unit_dir[1] + r[2] * unit_dir[2],
                        r[4] * unit_dir[0] + r[5] * unit_dir[1] + r[6] * unit_dir[2],
                        r[8] * unit_dir[0] + r[9] * unit_dir[1] + r[10] * unit_dir[2],
                    ];
                    let tc = t.clamp(0.0, 1.0);
                    let up_raw = [rotated_up[0] * (1.0 - tc), rotated_up[1] * (1.0 - tc), rotated_up[2] * (1.0 - tc) + tc];
                    let ulen = (up_raw[0] * up_raw[0] + up_raw[1] * up_raw[1] + up_raw[2] * up_raw[2]).sqrt();
                    let up = if ulen > 1e-12 { [up_raw[0] / ulen, up_raw[1] / ulen, up_raw[2] / ulen] } else { [0.0, 0.0, 1.0] };
                    world[0] += up[0] * lift;
                    world[1] += up[1] * lift;
                    world[2] += up[2] * lift;
                }
                Some(world)
            }
        }
    }

    pub fn geo_to_world_unchecked(&self, lng_deg: f64, lat_deg: f64, elev_m: f64) -> [f64; 3] {
        match self.presentation.surface_mode {
            SurfaceMode::Flat => geo_to_flat_world_relief(lng_deg, lat_deg, elev_m, &self.presentation.flat, self.relief).0,
            SurfaceMode::Spherical => {
                let unit_dir = earth_direction(lat_deg, lng_deg);
                let sphere_world = transform_point(&self.globe_constants.sphere_world, unit_dir);
                let t = self.presentation.globe.transition;
                let radius = self.presentation.globe.radius;
                let mut world = if t <= 1e-9 {
                    sphere_world
                } else {
                    let limit = max_mercator_latitude();
                    let lat_rad = lat_deg.to_radians().clamp(-limit, limit);
                    let lon_rad = lng_deg.to_radians();
                    let [nx, _] = world_mercator(lat_rad, lon_rad);
                    let merc_y = y_mercator_normalized(lat_rad);
                    let map_size = self.globe_constants.map_size;
                    let half = map_size * 0.5;
                    let pan_offset = self.presentation.globe.pan_x * half - half;
                    let flat_x = wrap_signed(nx * map_size + pan_offset, map_size);
                    let flat_y = (merc_y - self.globe_constants.pan_mercator_y) * half;
                    map_geo::unroll::world_position(sphere_world, [flat_x, flat_y], t, radius)
                };
                if elev_m.abs() > 1e-6 {
                    let u = self.world_units_per_meter_at(lat_deg);
                    world[2] += elev_m * u;
                }
                world
            }
        }
    }

    pub fn world_to_screen(&self, world: [f64; 3]) -> Option<[f32; 2]> {
        let m = &self.cpu_projection_view;
        let cx = m[0] * world[0] + m[4] * world[1] + m[8] * world[2] + m[12];
        let cy = m[1] * world[0] + m[5] * world[1] + m[9] * world[2] + m[13];
        let cw = m[3] * world[0] + m[7] * world[1] + m[11] * world[2] + m[15];
        if cw <= 1e-9 || !cw.is_finite() {
            return None;
        }
        let ndc_x = cx / cw;
        let ndc_y = cy / cw;
        if !ndc_x.is_finite() || !ndc_y.is_finite() {
            return None;
        }
        let sx = ((ndc_x + 1.0) * 0.5 * f64::from(self.draw_width)) as f32;
        let sy = ((1.0 - ndc_y) * 0.5 * f64::from(self.draw_height)) as f32;
        Some([sx, sy])
    }

    pub fn project_coordinate_above_ground(&self, lng_deg: f64, lat_deg: f64, ground_elevation_m: Option<f64>, altitude_meters: f64) -> Option<[f32; 2]> {
        let world = match self.presentation.surface_mode {
            SurfaceMode::Flat => {
                let (mut pos, local_u) = geo_to_flat_world_relief(lng_deg, lat_deg, ground_elevation_m.unwrap_or(self.relief.datum_metres), &self.presentation.flat, self.relief);
                if !self.relief.is_active {
                    pos[2] = 0.0;
                }
                pos[2] += altitude_meters * local_u;
                pos
            }
            SurfaceMode::Spherical => self.geo_to_world(lng_deg, lat_deg, altitude_meters)?,
        };
        self.world_to_screen(world)
    }

    pub fn project_coordinate(&self, lng_deg: f64, lat_deg: f64) -> Option<[f32; 2]> {
        self.project_coordinate_above_ground(lng_deg, lat_deg, None, 0.0)
    }

    fn globe_flat_xy_to_geo(&self, xy: [f64; 2]) -> [f64; 2] {
        let map_size = self.globe_constants.map_size.max(1e-12);
        let half = map_size * 0.5;
        let nx = wrap_normalized_world_x((xy[0] + half - self.presentation.globe.pan_x * half) / map_size);
        let merc_y = xy[1] / half + self.globe_constants.pan_mercator_y;
        let norm_y = ((1.0 - merc_y) * 0.5).clamp(0.0, 1.0);
        [longitude_from_normalized_world_x(nx).to_degrees(), latitude_from_normalized_world_y(norm_y).to_degrees()]
    }

    pub fn unproject_point(&self, screen_x: f32, screen_y: f32) -> Option<[f64; 2]> {
        let (origin, dir) = unproject_screen_ray(screen_x, screen_y, self.draw_width, self.draw_height, &self.cpu_projection_view, self.eye)?;
        match self.presentation.surface_mode {
            SurfaceMode::Flat => {
                if dir[2].abs() < 1e-12 {
                    return None;
                }
                let t = -origin[2] / dir[2];
                if !t.is_finite() || t <= 0.0 {
                    return None;
                }
                let (lng, lat) = flat_world_to_geo([origin[0] + dir[0] * t, origin[1] + dir[1] * t], &self.presentation.flat);
                Some([lng, lat])
            }
            SurfaceMode::Spherical => {
                let transition = self.presentation.globe.transition;
                let radius = self.presentation.globe.radius;
                let curvature = (1.0 - transition) / radius.max(1e-6);
                if curvature <= 1e-9 {
                    if dir[2].abs() < 1e-12 {
                        return None;
                    }
                    let t = -origin[2] / dir[2];
                    if !t.is_finite() || t <= 0.0 {
                        return None;
                    }
                    return Some(self.globe_flat_xy_to_geo([origin[0] + dir[0] * t, origin[1] + dir[1] * t]));
                }
                let r_eff = 1.0 / curvature;
                let oc = [origin[0], origin[1], origin[2] + r_eff];
                let b = oc[0] * dir[0] + oc[1] * dir[1] + oc[2] * dir[2];
                let c = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - r_eff * r_eff;
                let disc = b * b - c;
                if disc < 0.0 {
                    return None;
                }
                let sqrt_d = disc.sqrt();
                let mut t = -b - sqrt_d;
                if t <= 0.0 {
                    t = -b + sqrt_d;
                }
                if t <= 0.0 || !t.is_finite() {
                    return None;
                }
                let p = [origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t];
                if transition <= 1e-6 {
                    let v = [p[0] / radius, p[1] / radius, (p[2] + radius) / radius];
                    let r = &self.globe_constants.rotation;
                    let ex = r[0] * v[0] + r[4] * v[1] + r[8] * v[2];
                    let ey = r[1] * v[0] + r[5] * v[1] + r[9] * v[2];
                    let ez = r[2] * v[0] + r[6] * v[1] + r[10] * v[2];
                    let lat_deg = ey.clamp(-1.0, 1.0).asin().to_degrees();
                    let lng_deg = ex.atan2(ez).to_degrees();
                    return Some([lng_deg, lat_deg]);
                }
                let rho = p[0].hypot(p[1]);
                let angle = rho.atan2(p[2] + r_eff);
                let arc = angle * r_eff;
                let chart = if rho > 1e-9 { [p[0] / rho * arc, p[1] / rho * arc] } else { [0.0, 0.0] };
                let [mut lng, mut lat] = self.globe_flat_xy_to_geo(chart);
                let eps = 1e-4;
                for _ in 0..4 {
                    let w0 = self.geo_to_world_unchecked(lng, lat, 0.0);
                    let w_lng = self.geo_to_world_unchecked(lng + eps, lat, 0.0);
                    let w_lat = self.geo_to_world_unchecked(lng, (lat + eps).clamp(-85.0, 85.0), 0.0);
                    let j00 = (w_lng[0] - w0[0]) / eps;
                    let j10 = (w_lng[1] - w0[1]) / eps;
                    let j01 = (w_lat[0] - w0[0]) / eps;
                    let j11 = (w_lat[1] - w0[1]) / eps;
                    let det = j00 * j11 - j01 * j10;
                    if det.abs() < 1e-12 {
                        break;
                    }
                    let rx = p[0] - w0[0];
                    let ry = p[1] - w0[1];
                    let dlng = (j11 * rx - j01 * ry) / det;
                    let dlat = (-j10 * rx + j00 * ry) / det;
                    lng = ((lng + dlng + 540.0) % 360.0) - 180.0;
                    lat = (lat + dlat).clamp(-85.05112878, 85.05112878);
                    if dlng.hypot(dlat) < 1e-6 {
                        break;
                    }
                }
                Some([lng, lat])
            }
        }
    }
}
