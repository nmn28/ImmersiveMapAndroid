// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Between a place on the Earth and a point of the screen, by the
//! projection a frame drew with (the web's `GeoScreenProjectionMath` and
//! `GeoScreenPlaceMath`, the Swift ones): where a coordinate is drawn, on
//! the plane, the globe and the unroll between them, and back from a pixel
//! to the place under it, found by Newton's method over the way forward
//! (`LayerPickMath.place`), so one search serves all three.

use std::f64::consts::PI;

use map_camera::SurfaceMode;
use map_geo::unroll;

use crate::frame::FrameContext;
use crate::globe::GlobeFrameConstants;

/// What the projection reads of a coordinate, worked out once for a pin that stands still.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectionBasis {
    /// The unit direction from the earth's centre.
    pub sphere_unit: [f64; 3],
    /// The longitude across the world, 0 to 1.
    pub normalized_world_x: f64,
    /// The Mercator y, -1 at the south edge to 1 at the north.
    pub mercator_y: f64,
}

impl ProjectionBasis {
    pub fn new([latitude, longitude]: [f64; 2]) -> ProjectionBasis {
        let (latitude, longitude) = (latitude.to_radians(), longitude.to_radians());
        ProjectionBasis {
            sphere_unit: [latitude.cos() * longitude.sin(), latitude.sin(), latitude.cos() * longitude.cos()],
            normalized_world_x: (longitude + PI) / (2.0 * PI),
            mercator_y: map_geo::projection::y_mercator_normalized(latitude),
        }
    }
}


/// `value` wrapped into a world copy of `size` centred on zero.
fn wrap_centered(value: f64, size: f64) -> f64 {
    value - size * ((value + size * 0.5) / size).floor()
}

/// A frame's projection of a coordinate onto the screen (the web's `GeoScreenProjectionMath`).
#[derive(Debug, Clone)]
pub struct ScreenProjection {
    is_flat: bool,
    /// The CPU's projection-view, column-major.
    matrix: [f64; 16],
    half_viewport: [f64; 2],
    flat_map_size: f64,
    flat_pan: [f64; 2],
    globe: map_geo::GlobeUniform,
    constants: GlobeFrameConstants,
    eye: [f64; 3],
    /// Where the camera looks in the Mercator world, x east and y south, 0 to 1 across it.
    centre: [f64; 2],
    /// The picture's height, device pixels.
    height: f64,
}

impl ScreenProjection {
    pub fn new(context: &FrameContext) -> ScreenProjection {
        let view = context.view;
        let presentation = &view.presentation;
        ScreenProjection {
            is_flat: presentation.surface_mode == SurfaceMode::Flat,
            matrix: view.camera.projection_view,
            half_viewport: [f64::from(context.draw_width) * 0.5, f64::from(context.draw_height) * 0.5],
            flat_map_size: presentation.flat.render_map_size,
            flat_pan: presentation.flat.pan,
            globe: presentation.globe,
            // The sphere's world matrix does not depend on the camera.
            constants: GlobeFrameConstants::new(&presentation.globe, &map_geo::matrix::IDENTITY),
            eye: view.camera.eye,
            centre: presentation.camera_state.center_world_mercator,
            height: f64::from(context.draw_height),
        }
    }

    /// Where a coordinate is on the screen, device pixels from the bottom
    /// left, and how much of it the globe's horizon leaves: `None` behind
    /// the camera or the planet.
    pub fn project(&self, basis: &ProjectionBasis) -> Option<([f32; 2], f32)> {
        let (world, alpha) = if self.is_flat {
            let half = self.flat_map_size * 0.5;
            let x = wrap_centered(basis.normalized_world_x * self.flat_map_size - half + self.flat_pan[0] * half, self.flat_map_size);
            ([x, (basis.mercator_y - self.flat_pan[1]) * half, 0.0], None)
        } else {
            let (w, unit) = (&self.constants.sphere_world, basis.sphere_unit);
            let sphere = [0, 1, 2].map(|row| w[row] * unit[0] + w[4 + row] * unit[1] + w[8 + row] * unit[2] + w[12 + row]);
            let map_geo::GlobeUniform { transition, radius, pan_x, .. } = self.globe;
            let (mut world, mut clearance) = (sphere, None);
            if transition > 0.0 {
                let (map_size, half) = (self.constants.map_size, self.constants.map_size * 0.5);
                let flat = [wrap_centered(basis.normalized_world_x * map_size - half + pan_x * half, map_size), (basis.mercator_y - self.constants.pan_mercator_y) * half];
                world = unroll::world_position(sphere, flat, transition, radius);
                clearance = Some(unroll::cut_clearance(sphere, flat, transition, radius));
            }
            // A pin fades over the limb, and where the unroll cuts the sphere open.
            let mut alpha = unroll::horizon_alpha(world, self.eye, transition, radius);
            if let Some(clearance) = clearance {
                alpha *= map_geo::ease::smooth(clearance / 0.05);
            }
            (world, Some(alpha))
        };
        let (m, [x, y, z]) = (&self.matrix, world);
        let clip_w = m[3] * x + m[7] * y + m[11] * z + m[15];
        if clip_w.is_nan() || clip_w <= 0.0 {
            return None;
        }
        let alpha = alpha.unwrap_or(1.0);
        if alpha.is_nan() || alpha <= 0.0 {
            return None;
        }
        let clip = [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13]];
        Some(([((clip[0] / clip_w + 1.0) * self.half_viewport[0]) as f32, ((clip[1] / clip_w + 1.0) * self.half_viewport[1]) as f32], alpha as f32))
    }
}

impl ScreenProjection {
    /// The pixel a place of the Mercator world is drawn at, from the bottom left, `None` where the map does not show it.
    fn pixel_of(&self, world: World) -> Option<[f64; 2]> {
        let [latitude, longitude] = coordinate_of(world);
        let ([x, y], _) = self.project(&ProjectionBasis::new([latitude, longitude]))?;
        (x.is_finite() && y.is_finite()).then_some([f64::from(x), f64::from(y)])
    }

    /// The place under a pixel, device pixels from the top left: `None`
    /// where the pixel is not on the map, off the globe's disc or above a
    /// tilted map's horizon.
    pub fn place_at(&self, x: f64, y: f64) -> Option<Place> {
        place([x, self.height - y], self.centre, |world| self.pixel_of(world))
    }

    /// The coordinate under a pixel, device pixels from the top left: latitude and longitude, degrees.
    pub fn coordinate_at(&self, x: f64, y: f64) -> Option<[f64; 2]> {
        self.place_at(x, y).map(|place| coordinate_of(place.world))
    }

    /// The pixel a coordinate is drawn at, from the top left: `None` on the far side of the globe and behind the camera.
    pub fn point_for(&self, latitude: f64, longitude: f64) -> Option<[f64; 2]> {
        let ([x, y], _) = self.project(&ProjectionBasis::new([latitude, longitude]))?;
        Some([f64::from(x), self.height - f64::from(y)])
    }
}

/// A place of the Mercator world or a step in it: x east and y south, 0 to 1 across the world.
pub type World = [f64; 2];

/// The coordinate of a place of the world: latitude and longitude, degrees.
pub fn coordinate_of(world: World) -> [f64; 2] {
    let x = world[0] - world[0].floor();
    [(PI * (1.0 - 2.0 * world[1])).sinh().atan().to_degrees(), x * 360.0 - 180.0]
}

/// The place of the world a coordinate is at, the longitude not wrapped.
pub fn world_of(latitude: f64, longitude: f64) -> World {
    let limit = map_geo::projection::max_mercator_latitude();
    let phi = latitude.to_radians().clamp(-limit, limit);
    [(longitude + 180.0) / 360.0, (1.0 - (phi.tan() + 1.0 / phi.cos()).ln() / PI) / 2.0]
}

/// A place on the map under a pixel, with how the screen moves round it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    pub world: World,
    /// Pixels per world unit at the place, the columns one after the other:
    /// a step in the world times this is the step on screen.
    pub pixels_per_world: [f64; 4],
}

impl Place {
    /// How far `other` is from the place on screen, in pixels.
    pub fn pixel_offset(&self, other: World) -> [f64; 2] {
        let (dx, dy, m) = (other[0] - self.world[0], other[1] - self.world[1], &self.pixels_per_world);
        [m[0] * dx + m[2] * dy, m[1] * dx + m[3] * dy]
    }

    /// The most a step of `pixels` on screen can be in the world.
    pub fn world_reach(&self, pixels: f64) -> f64 {
        invert(&self.pixels_per_world).map_or(f64::INFINITY, |inverse| pixels * inverse.iter().map(|value| value * value).sum::<f64>().sqrt())
    }
}

fn invert(m: &[f64; 4]) -> Option<[f64; 4]> {
    let determinant = m[0] * m[3] - m[2] * m[1];
    (determinant != 0.0 && determinant.is_finite()).then(|| [m[3] / determinant, -m[1] / determinant, -m[2] / determinant, m[0] / determinant])
}

/// The step the slope is measured over: a few pixels on screen.
const SLOPE_STEP_PIXELS: f64 = 4.0;

/// The slope of `project` at `world`, whose pixel is `here`, measured over
/// a step of a few pixels, and that step. It starts from `step`, shortened
/// while it is longer than a few pixels on screen (under a tilted camera
/// the slope over a longer step is not the slope here) and while it leaves
/// the map.
fn slope_at(world: World, here: [f64; 2], mut step: f64, project: &impl Fn(World) -> Option<[f64; 2]>) -> Option<([f64; 4], f64)> {
    for attempt in 0..16 {
        let (Some(east), Some(south)) = (project([world[0] + step, world[1]]), project([world[0], world[1] + step])) else {
            step /= 8.0;
            if step.is_nan() || step <= 1e-13 {
                return None;
            }
            continue;
        };
        let jacobian = [(east[0] - here[0]) / step, (east[1] - here[1]) / step, (south[0] - here[0]) / step, (south[1] - here[1]) / step];
        let slope = jacobian[0].hypot(jacobian[1]).max(jacobian[2].hypot(jacobian[3]));
        let fitting = (SLOPE_STEP_PIXELS / slope).clamp(1e-13, 1e-3);
        // Within a factor of two of a few pixels: the slope is the one here.
        if step <= fitting * 2.0 || attempt == 15 {
            return Some((jacobian, fitting));
        }
        step = fitting;
    }
    None
}

/// The place whose projection is `pixel`, found from `start` by Newton's
/// method over `project`, which gives a place's pixel and `None` where the
/// map does not show it. `None` when the pixel is not on the map.
pub fn place(pixel: [f64; 2], start: World, project: impl Fn(World) -> Option<[f64; 2]>) -> Option<Place> {
    let mut world = start;
    let mut step = 1e-3;
    for _ in 0..32 {
        let here = project(world)?;
        let (jacobian, fitting) = slope_at(world, here, step, &project)?;
        step = fitting;
        let inverse = invert(&jacobian)?;
        let residual = [pixel[0] - here[0], pixel[1] - here[1]];
        let distance = residual[0].hypot(residual[1]);
        if distance < 0.25 {
            return Some(Place { world, pixels_per_world: jacobian });
        }
        // The whole step, or the largest part of it that comes nearer: under a tilted camera a whole step can cross the horizon.
        let step_in_world = [inverse[0] * residual[0] + inverse[2] * residual[1], inverse[1] * residual[0] + inverse[3] * residual[1]];
        world = (0..8).map(|halving| 0.5f64.powi(halving)).find_map(|fraction| {
            let candidate = [world[0] + step_in_world[0] * fraction, (world[1] + step_in_world[1] * fraction).clamp(0.0, 1.0)];
            let there = project(candidate)?;
            ((pixel[0] - there[0]).hypot(pixel[1] - there[1]) < distance).then_some(candidate)
        })?;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_coordinate_and_its_place_in_the_world_are_each_other() {
        assert_eq!(world_of(0.0, 0.0), [0.5, 0.5]);
        let world = world_of(55.75, 37.62);
        let [latitude, longitude] = coordinate_of(world);
        assert!((latitude - 55.75).abs() < 1e-9 && (longitude - 37.62).abs() < 1e-9);
        assert!((coordinate_of([1.25, 0.5])[1] + 90.0).abs() < 1e-9, "a world copy over is the same longitude");
    }

    #[test]
    fn a_place_is_found_through_a_projection_that_bends() {
        // A screen that shows the world stretched, sheared and curved, and nothing south of y = 0.9.
        let project = |[x, y]: World| (y < 0.9).then(|| [4000.0 * x + 300.0 * y * y, 2500.0 * y + 200.0 * (x * 3.0).sin()]);
        let target = [0.31, 0.62];
        let found = place(project(target).unwrap(), [0.5, 0.5], project).expect("on the map");
        assert!((found.world[0] - target[0]).abs() < 1e-4 && (found.world[1] - target[1]).abs() < 1e-4, "{found:?}");
        let offset = found.pixel_offset([found.world[0] + 1e-4, found.world[1]]);
        assert!((offset[0] - 0.4).abs() < 0.02, "{offset:?}");
        assert!(place([1.0e7, 1.0e7], [0.5, 0.5], project).is_none(), "a pixel the map never reaches");
    }
}
