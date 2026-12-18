// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Float64 floating-origin coordinate transforms, strict v2 procedural building
//! buffer validation, and archive-model footprint suppression helpers.

use map_frame::planner::T;
use map_geo::FlatRenderState;
use map_geo::matrix::Mat4;
use map_geo::projection::{
    latitude_from_normalized_world_y, longitude_from_normalized_world_x, max_mercator_latitude,
    world_mercator, world_units_per_meter, wrap_normalized_world_x, y_mercator_normalized,
};

use crate::tiles::hidden_buildings::ArchiveModelFootprint;

use super::types::ENDURE_BUILDING_VERTEX_FLOATS;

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

/// Validates that a procedural building tile buffer strictly uses the v2 14-float (56-byte) layout
/// (`pos3 + normal3 + uv2 + wall_uv2 + seed_facade4`). Legacy v1 (12-float, no `wall_uv`)
/// and wrong-stride / out-of-bounds buffers are rejected loudly with an explicit `Err(String)`.
pub fn validate_procedural_building_buffer(vertices: &[f32], opaque_indices: &[u32], contact_indices: &[u32]) -> Result<(), String> {
    if vertices.is_empty() && opaque_indices.is_empty() && contact_indices.is_empty() {
        return Ok(());
    }
    if !vertices.len().is_multiple_of(ENDURE_BUILDING_VERTEX_FLOATS) {
        let v1_hint = if vertices.len() >= 12 && vertices.len().is_multiple_of(12) {
            " (looks like unsupported legacy v1 12-float layout without wall_uv; v1 fallback has been removed)"
        } else {
            ""
        };
        return Err(format!(
            "invalid procedural building vertex buffer length {}: must be a multiple of {} floats (v2 layout with wall_uv){v1_hint}",
            vertices.len(),
            ENDURE_BUILDING_VERTEX_FLOATS
        ));
    }
    let vertex_count = (vertices.len() / ENDURE_BUILDING_VERTEX_FLOATS) as u32;
    if let Some(&bad) = opaque_indices.iter().chain(contact_indices.iter()).find(|&&idx| idx >= vertex_count) {
        let v1_hint = if vertices.len() >= 12 && vertices.len().is_multiple_of(12) && bad < (vertices.len() / 12) as u32 {
            " (index matches legacy v1 12-float vertex count; v1 layout fallback is unsupported)"
        } else {
            ""
        };
        return Err(format!("procedural building index {bad} out of bounds for {vertex_count} v2 ({ENDURE_BUILDING_VERTEX_FLOATS}-float) vertices{v1_hint}"));
    }
    Ok(())
}

/// Returns `true` if a non-landmark instanced prop at `(lng_deg, lat_deg, elev_m)` falls inside
/// any currently drawn archive model's 3D footprint and should be suppressed.
pub fn is_prop_suppressed_by_model_footprints(lng_deg: f64, lat_deg: f64, elev_m: f32, is_landmark: bool, footprints: &[ArchiveModelFootprint]) -> bool {
    if is_landmark || footprints.is_empty() {
        return false;
    }
    let [nx, ny] = world_mercator(lat_deg.to_radians(), lng_deg.to_radians());
    footprints.iter().any(|fp| fp.contains_mercator_xyz(nx, ny, elev_m))
}

/// Transforms a 3D point by a column-major 4×4 matrix.
pub fn transform_point(m: &Mat4, p: [f64; 3]) -> [f64; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

/// Transforms a 3D direction (no translation) by a column-major 4×4 matrix.
pub fn transform_dir(m: &Mat4, d: [f64; 3]) -> [f64; 3] {
    [
        m[0] * d[0] + m[4] * d[1] + m[8] * d[2],
        m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
        m[2] * d[0] + m[6] * d[1] + m[10] * d[2],
    ]
}
