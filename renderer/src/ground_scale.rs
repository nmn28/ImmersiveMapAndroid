// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The scale of the ground at the point the camera looks at, and the
//! camera that fits a place into the view: the port of the Swift
//! `CameraGroundScale` and `ImmersiveMapCameraPosition+Fitting`.
//!
//! The model is the renderer's own: a perspective camera with the render
//! camera's field of view, `1 - frac(zoom) / 2` times the globe's
//! proximity away from a world of `2π · globeRadiusScale · 2^floor(zoom)`.
//! The scale is the one across the view through its centre, which a
//! bearing and a pitch do not change, and it goes by the view's height
//! alone. Lengths of the view are points, latitudes radians unless said.

use map_camera::RenderCamera;
use map_camera::surface_scale::{proximity_distance_factor, surface_scale};
use map_geo::projection::{EARTH_CIRCUMFERENCE_METERS, latitude_from_normalized_world_y, longitude_from_normalized_world_x, max_mercator_latitude, world_mercator, wrap_normalized_world_x};

/// Normalized world units a point of the view spans at its centre.
/// `transition` is the globe's unroll, 1 the plane.
pub fn normalized_world_units_per_point(zoom: f64, transition: f64, latitude: f64, view_height: f64, globe_radius_scale: f64) -> f64 {
    let camera_distance = 1.0 - 0.5 * (zoom % 1.0);
    let proximity = proximity_distance_factor(latitude, transition, zoom);
    let render_map_size = std::f64::consts::TAU * globe_radius_scale * zoom.floor().exp2();
    let half_fov_tangent = (RenderCamera::VERTICAL_FOV_RADIANS * 0.5).tan();
    (2.0 * camera_distance * proximity * half_fov_tangent) / (view_height * render_map_size * surface_scale(latitude, transition))
}

/// A normalized world unit at a latitude, in metres of ground.
pub fn metres_per_world(latitude: f64) -> f64 {
    let limit = max_mercator_latitude();
    EARTH_CIRCUMFERENCE_METERS * latitude.clamp(-limit, limit).cos()
}

/// Metres of ground a point of the view spans at its centre. On the plane
/// (`transition` 1) and on the globe from zoom 4 the two are one scale.
/// Below that the globe shows more ground away from the equator.
pub fn metres_per_point(zoom: f64, latitude: f64, view_height: f64, globe_radius_scale: f64, transition: f64) -> f64 {
    if !(view_height > 0.0 && globe_radius_scale > 0.0) {
        return 0.0;
    }
    normalized_world_units_per_point(zoom, transition, latitude, view_height, globe_radius_scale) * metres_per_world(latitude)
}

/// The zoom at which a point of the view spans `metres_per_point` of
/// ground on the plane, exact: the eye's distance falls with the zoom in
/// straight pieces, one a whole zoom. None for a scale or a view that is
/// not positive.
pub fn zoom_for(metres: f64, latitude: f64, view_height: f64, globe_radius_scale: f64) -> Option<f64> {
    if !(metres > 0.0 && view_height > 0.0 && globe_radius_scale > 0.0) {
        return None;
    }
    // The scale at a zoom is the scale at zoom 0 times `(1 - fraction / 2) / 2^floor(zoom)`.
    let relative = metres / metres_per_point(0.0, latitude, view_height, globe_radius_scale, 1.0);
    if !(relative.is_finite() && relative > 0.0) {
        return None;
    }
    let fraction_at = |whole: f64| 2.0 * (1.0 - relative * whole.exp2());
    let mut whole = (-relative.log2()).floor();
    // The float may leave the fraction a hair outside its zoom.
    if fraction_at(whole) < 0.0 {
        whole -= 1.0;
    } else if fraction_at(whole) >= 1.0 {
        whole += 1.0;
    }
    Some(whole + fraction_at(whole).clamp(0.0, 1.0))
}

/// The zoom that fits a circle of `radius_metres` round a latitude,
/// degrees, into a view of `view` points, seen from straight above. None
/// for a radius that is not positive or a view of no size.
pub fn zoom_fitting_circle(latitude_degrees: f64, radius_metres: f64, view: (f64, f64), view_height: f64, globe_radius_scale: f64) -> Option<f64> {
    let side = view.0.min(view.1);
    if !(radius_metres > 0.0 && radius_metres.is_finite() && side > 0.0) {
        return None;
    }
    zoom_for(2.0 * radius_metres / side, latitude_degrees.to_radians(), view_height, globe_radius_scale)
}

/// The middle of the region between two corners, latitude and longitude
/// in degrees, and the zoom that fits it into a view of `view` points
/// seen from straight above at `bearing`: a turned camera fits the turned
/// rectangle. The region is the Mercator rectangle of the corners, and a
/// west longitude greater than the east one spans the antimeridian. A
/// region that is one point gives the zoom of a region a metre across.
pub fn fitting_region(south_west: [f64; 2], north_east: [f64; 2], view: (f64, f64), view_height: f64, bearing: f64, globe_radius_scale: f64) -> Option<([f64; 2], f64)> {
    if !(view.0 > 0.0 && view.1 > 0.0) {
        return None;
    }
    let (south, north) = (south_west[0].min(north_east[0]).to_radians(), south_west[0].max(north_east[0]).to_radians());
    let east = if north_east[1] < south_west[1] { north_east[1] + 360.0 } else { north_east[1] };
    // The rectangle in normalized world Mercator, whose whole width is one and whose y runs south.
    let world_width = (east - south_west[1]) / 360.0;
    let (top, bottom) = (world_mercator(north, 0.0)[1], world_mercator(south, 0.0)[1]);
    let world_height = bottom - top;
    let center_latitude = latitude_from_normalized_world_y((top + bottom) * 0.5);
    let center_longitude = longitude_from_normalized_world_x(wrap_normalized_world_x((south_west[1] + east) * 0.5 / 360.0 + 0.5)).to_degrees();
    // What the rectangle spans across and down a view turned by the bearing.
    let (cos, sin) = (bearing.cos().abs(), bearing.sin().abs());
    let (across, down) = (world_width * cos + world_height * sin, world_width * sin + world_height * cos);
    let metres = metres_per_world(center_latitude);
    let scale = (across * metres / view.0).max(down * metres / view.1).max(1.0 / view.0.min(view.1));
    let zoom = zoom_for(scale, center_latitude, view_height, globe_radius_scale)?;
    Some(([center_latitude.to_degrees(), center_longitude], zoom))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCALE: f64 = 0.14;

    #[test]
    fn the_zoom_of_a_scale_is_the_scales_inverse() {
        for zoom in [0.0, 0.5, 3.25, 9.999, 15.0, 17.75] {
            let metres = metres_per_point(zoom, 0.97, 800.0, SCALE, 1.0);
            let back = zoom_for(metres, 0.97, 800.0, SCALE).expect("a zoom");
            assert!((back - zoom).abs() < 1e-9, "{zoom} became {back}");
        }
        // A zoom deeper halves the ground a point spans.
        let ratio = metres_per_point(10.0, 0.5, 800.0, SCALE, 1.0) / metres_per_point(11.0, 0.5, 800.0, SCALE, 1.0);
        assert!((ratio - 2.0).abs() < 1e-12);
        assert_eq!(zoom_for(0.0, 0.5, 800.0, SCALE), None);
        assert_eq!(metres_per_point(10.0, 0.5, 0.0, SCALE, 1.0), 0.0);
    }

    #[test]
    fn a_circle_and_a_region_fit_the_view() {
        // A circle of 60 metres across the narrower side of the view.
        let zoom = zoom_fitting_circle(55.75, 60.0, (400.0, 800.0), 800.0, SCALE).expect("a zoom");
        let metres = metres_per_point(zoom, 55.75f64.to_radians(), 800.0, SCALE, 1.0);
        assert!((metres * 400.0 - 120.0).abs() < 1e-6, "{}", metres * 400.0);
        assert_eq!(zoom_fitting_circle(55.75, 0.0, (400.0, 800.0), 800.0, SCALE), None);
        // A region wider than tall fits by its width, and turned a quarter by its height.
        let (center, zoom) = fitting_region([10.0, 20.0], [11.0, 24.0], (400.0, 800.0), 800.0, 0.0, SCALE).expect("a fit");
        assert!((center[1] - 22.0).abs() < 1e-9 && center[0] > 10.0 && center[0] < 11.0);
        let across = 4.0 / 360.0 * metres_per_world(center[0].to_radians());
        let metres = metres_per_point(zoom, center[0].to_radians(), 800.0, SCALE, 1.0);
        assert!((metres * 400.0 - across).abs() < 1e-3, "{} {across}", metres * 400.0);
        let (_, turned) = fitting_region([10.0, 20.0], [11.0, 24.0], (400.0, 800.0), 800.0, std::f64::consts::FRAC_PI_2, SCALE).expect("a fit");
        assert!(turned > zoom, "down the long side the region is nearer");
        // Across the antimeridian the middle is on it.
        let (center, _) = fitting_region([0.0, 170.0], [1.0, -170.0], (400.0, 800.0), 800.0, 0.0, SCALE).expect("a fit");
        assert!((center[1].abs() - 180.0).abs() < 1e-9, "{}", center[1]);
        // One point is a region a metre across.
        let (_, point) = fitting_region([10.0, 20.0], [10.0, 20.0], (400.0, 800.0), 800.0, 0.0, SCALE).expect("a fit");
        assert!((metres_per_point(point, 10f64.to_radians(), 800.0, SCALE, 1.0) * 400.0 - 1.0).abs() < 1e-6);
    }
}
