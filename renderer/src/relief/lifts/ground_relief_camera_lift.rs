// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Draws the terrain from under the point the camera looks at (the web's
//! `ground-relief-camera-lift.ts`, the Swift `GroundReliefCameraLift`). The
//! flattened ground rises by its heights less the terrain under that point,
//! the datum: the point lies at the world's origin, on the ground, so the
//! frame's pose, made for a point on the plane, holds as it is, the camera
//! turns about a point on the ground and a zoom closes in on it. One
//! terrain lookup a frame, a datum every receiver subtracts: nothing per
//! vertex.

use crate::relief::frame::GroundReliefFrame;

/// The terrain under the point the camera looks at, in metres before the
/// exaggeration: the frame's datum. Read off the camera's map, the one map
/// the camera flies over at every zoom, or, while that map is on its way,
/// off the terrain the frame's near ring draws there. Zero over tiles
/// coarser than the relief's zoom, which lie on the plane. `None` while no
/// terrain under the point is in.
pub fn datum_metres<X>(relief: &GroundReliefFrame<'_, X>, center_world_mercator: [f64; 2], tile_zoom: i32) -> Option<f64> {
    if tile_zoom < relief.from_tile_zoom {
        return Some(0.0);
    }
    relief.elevation(center_world_mercator, relief.camera_terrain_zoom()).or_else(|| relief.elevation(center_world_mercator, relief.terrain_zoom(tile_zoom)))
}

/// The view depth of the point where the centre of the screen meets the
/// terrain, drawn from the frame's datum: what the point-locked road widths
/// are stated at. `None` where the terrain under the centre is on its way
/// or the centre ray misses the ground. `camera` is the frame's
/// projection-view (column-major, its w the view depth). The ray is walked
/// onto the bilinear terrain in three steps: from where it meets the plane,
/// to the plane of the terrain's height there, and again.
pub fn centre_ground_depth<X>(relief: &GroundReliefFrame<'_, X>, camera: &[f64; 16], center_world_mercator: [f64; 2], tile_zoom: i32, render_map_size: f64) -> Option<f64> {
    if tile_zoom < relief.from_tile_zoom {
        return None;
    }
    let m = map_geo::matrix::inverted(camera)?;
    let unproject = |z: f64| {
        let w = m[11] * z + m[15];
        (w.abs() > f64::MIN_POSITIVE).then(|| [(m[8] * z + m[12]) / w, (m[9] * z + m[13]) / w, (m[10] * z + m[14]) / w])
    };
    let (near, far) = (unproject(0.0)?, unproject(1.0)?);
    let descent = near[2] - far[2];
    if descent.abs() <= f64::MIN_POSITIVE {
        return None;
    }
    let zoom = relief.terrain_zoom(tile_zoom);
    let (mut height, mut gx, mut gy) = (0.0, near[0], near[1]);
    for _ in 0..3 {
        let t = (near[2] - height) / descent;
        if !t.is_finite() || t <= 0.0 {
            return None;
        }
        gx = near[0] + (far[0] - near[0]) * t;
        gy = near[1] + (far[1] - near[1]) * t;
        let point = [center_world_mercator[0] + gx / render_map_size, center_world_mercator[1] - gy / render_map_size];
        let drawn = relief.drawn_metres(point, zoom)?;
        // The ground's rise, the frame's.
        height = (drawn - relief.datum_metres) * relief.world_units_per_metre;
    }
    let depth = camera[3] * gx + camera[7] * gy + camera[11] * height + camera[15];
    (depth.is_finite() && depth > 0.0).then_some(depth)
}
