// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Screen-ray picking math mirroring Swift `EndurePickMath.swift` and Core `endure/geometry.rs`:
//! exact ray unprojection, slab AABB test, Möller–Trumbore ray-triangle test with relief lifts,
//! and OSM ID resolution for procedural buildings, kit spans, and archive/landmark models.

use map_geo::matrix::{self, Mat4};

use super::types::{ENDURE_BUILDING_VERTEX_FLOATS, EndureKitBuildingPickSpan};

/// Unprojects screen coordinates `(screen_x, screen_y)` in device pixels into a world-space
/// ray `(origin, unit_dir)` using `cpu_projection_view.inverse()` and camera `eye`.
pub fn unproject_screen_ray(screen_x: f32, screen_y: f32, viewport_w: u32, viewport_h: u32, cpu_projection_view: &Mat4, eye: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
    if viewport_w == 0 || viewport_h == 0 {
        return None;
    }
    let inv = matrix::inverted(cpu_projection_view)?;
    let ndc_x = (2.0 * f64::from(screen_x) / f64::from(viewport_w)) - 1.0;
    let ndc_y = 1.0 - (2.0 * f64::from(screen_y) / f64::from(viewport_h));

    let x = inv[0] * ndc_x + inv[4] * ndc_y + inv[8] + inv[12];
    let y = inv[1] * ndc_x + inv[5] * ndc_y + inv[9] + inv[13];
    let z = inv[2] * ndc_x + inv[6] * ndc_y + inv[10] + inv[14];
    let w = inv[3] * ndc_x + inv[7] * ndc_y + inv[11] + inv[15];
    if w.abs() <= 1e-12 || !w.is_finite() {
        return None;
    }
    let far = [x / w, y / w, z / w];
    let d = [far[0] - eye[0], far[1] - eye[1], far[2] - eye[2]];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len <= 1e-12 || !len.is_finite() {
        return None;
    }
    Some((eye, [d[0] / len, d[1] / len, d[2] / len]))
}

/// Slab ray-AABB intersection returning nearest non-negative `t` if hit.
pub fn ray_aabb_intersect(origin: [f64; 3], dir: [f64; 3], aabb_min: [f64; 3], aabb_max: [f64; 3]) -> Option<f64> {
    let mut tmin = 0.0f64;
    let mut tmax = f64::INFINITY;
    for i in 0..3 {
        if dir[i].abs() < 1e-12 {
            if origin[i] < aabb_min[i] || origin[i] > aabb_max[i] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[i];
            let mut t0 = (aabb_min[i] - origin[i]) * inv;
            let mut t1 = (aabb_max[i] - origin[i]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    Some(tmin)
}

/// Möller–Trumbore ray-triangle intersection returning positive `t`.
pub fn ray_triangle_intersect(origin: [f64; 3], dir: [f64; 3], v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> Option<f64> {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let h = [dir[1] * e2[2] - dir[2] * e2[1], dir[2] * e2[0] - dir[0] * e2[2], dir[0] * e2[1] - dir[1] * e2[0]];
    let a = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = [origin[0] - v0[0], origin[1] - v0[1], origin[2] - v0[2]];
    let u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
    let v = f * (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]);
    (t > 1e-6).then_some(t)
}

/// Raycasts a local-space procedural building tile accounting for per-building cached
/// `[upperLiftM, baseLiftM]` relief lifts. Returns `(t_local, seed, hit_elev_m, building_ordinal, hit_local_xy)`.
pub fn raycast_building_tile_local_with_lifts_and_ordinal(
    local_origin: [f64; 3],
    local_dir: [f64; 3],
    vertices: &[f32],
    indices: &[u32],
    lifts: &[[f32; 2]],
    datum_metres: f64,
    lift_to_local_z: f64,
) -> Option<(f64, f32, f32, usize, [f32; 2])> {
    let apply_lifts = !lifts.is_empty() && lift_to_local_z > 0.0;
    let lifted_vertex = |idx: usize| -> ([f64; 3], f32) {
        let x = f64::from(vertices[idx]);
        let y = f64::from(vertices[idx + 1]);
        let z = f64::from(vertices[idx + 2]);
        if apply_lifts {
            let ord = (vertices[idx + 13].max(0.0) + 0.5) as usize;
            let [upper_m, base_m] = lifts[ord.min(lifts.len() - 1)];
            let lift_m = if vertices[idx + 2] <= 0.01 { base_m } else { upper_m };
            let dz = (f64::from(lift_m) - datum_metres) * lift_to_local_z;
            ([x, y, z + dz], upper_m)
        } else {
            ([x, y, z], 0.0)
        }
    };
    let mut best: Option<(f64, f32, f32, usize, [f32; 2])> = None;
    for tri in indices.as_chunks::<3>().0 {
        let i0 = tri[0] as usize * ENDURE_BUILDING_VERTEX_FLOATS;
        let i1 = tri[1] as usize * ENDURE_BUILDING_VERTEX_FLOATS;
        let i2 = tri[2] as usize * ENDURE_BUILDING_VERTEX_FLOATS;
        if i0 + ENDURE_BUILDING_VERTEX_FLOATS > vertices.len() || i1 + ENDURE_BUILDING_VERTEX_FLOATS > vertices.len() || i2 + ENDURE_BUILDING_VERTEX_FLOATS > vertices.len() {
            continue;
        }
        let (v0, upper0) = lifted_vertex(i0);
        let (v1, _) = lifted_vertex(i1);
        let (v2, _) = lifted_vertex(i2);
        if let Some(t) = ray_triangle_intersect(local_origin, local_dir, v0, v1, v2)
            && best.is_none_or(|(bt, _, _, _, _)| t < bt)
        {
            let seed = vertices[i0 + 10]; // seed_facade.x
            let ordinal = (vertices[i0 + 13].max(0.0) + 0.5) as usize; // seed_facade.w
            let hit_local_x = (local_origin[0] + local_dir[0] * t) as f32;
            let hit_local_y = (local_origin[1] + local_dir[1] * t) as f32;
            let hit_local_z = local_origin[2] + local_dir[2] * t;
            let elev_m = if apply_lifts {
                let lift_offset = (f64::from(upper0) - datum_metres) * lift_to_local_z;
                (f64::from(upper0) + (hit_local_z - lift_offset)) as f32
            } else {
                hit_local_z as f32
            };
            best = Some((t, seed, elev_m, ordinal, [hit_local_x, hit_local_y]));
        }
    }
    best
}

/// Resolves a non-zero `osm_id` for a procedural building ray hit from `spans`, trying:
/// 1. Direct `ordinal` index when its `osm_id > 0` and seed agrees (or seed is unspecified),
/// 2. Matching `seed` within `0.001`,
/// 3. Local XY AABB containment (`min_x..=max_x`, `min_y..=max_y`).
pub fn resolve_procedural_span_osm_id(spans: &[EndureKitBuildingPickSpan], ordinal: usize, seed: f32, hit_local_xy: [f32; 2]) -> Option<u64> {
    if spans.is_empty() {
        return None;
    }
    if let Some(span) = spans.get(ordinal)
        && span.osm_id > 0
        && (span.seed == 0.0 || seed == 0.0 || (span.seed - seed).abs() < 0.001)
    {
        return Some(span.osm_id);
    }
    if seed > 0.0
        && let Some(span) = spans.iter().find(|s| s.osm_id > 0 && (s.seed - seed).abs() < 0.001)
    {
        return Some(span.osm_id);
    }
    let [hx, hy] = hit_local_xy;
    spans
        .iter()
        .find(|s| s.osm_id > 0 && s.max_x > s.min_x && s.max_y > s.min_y && hx >= s.min_x.min(s.max_x) && hx <= s.min_x.max(s.max_x) && hy >= s.min_y.min(s.max_y) && hy <= s.min_y.max(s.max_y))
        .map(|s| s.osm_id)
}

/// Fallback lookup of a non-zero `osm_id` from a tile's pick spans covering geographic `(lng, lat)`.
pub fn lookup_span_osm_id_in_tile(tile_lat: f64, tile_lng: f64, spans: &[EndureKitBuildingPickSpan], lng: f64, lat: f64) -> Option<u64> {
    if spans.is_empty() {
        return None;
    }
    let cos_lat = tile_lat.to_radians().cos().max(0.01);
    let local_x = ((lng - tile_lng) * 111_320.0 * cos_lat) as f32;
    let local_y = ((lat - tile_lat) * 111_320.0) as f32;
    spans
        .iter()
        .find(|s| s.osm_id > 0 && s.max_x > s.min_x && s.max_y > s.min_y && local_x >= s.min_x.min(s.max_x) && local_x <= s.min_x.max(s.max_x) && local_y >= s.min_y.min(s.max_y) && local_y <= s.min_y.max(s.max_y))
        .map(|s| s.osm_id)
}
