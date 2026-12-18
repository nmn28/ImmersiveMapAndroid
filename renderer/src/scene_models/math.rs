// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where a scene model stands in a frame and what a tap finds of it: the
//! Swift engine's `GeoSurfaceFrameMath`, `SceneModelAnchorMath`,
//! `SceneModelAnimationMath` and `SceneModelPickMath`. A model's anchor is
//! resolved once a frame on the CPU, the globe's unroll baked into its
//! matrix, so the model stays rigid through the morph.

use map_camera::SurfaceMode;
use map_geo::matrix::{self, Mat4};
use map_geo::unroll;

use crate::frame::FrameContext;
use crate::globe::GlobeFrameConstants;
use crate::screen::ProjectionBasis;

pub type Vec3 = [f64; 3];
/// A rotation: x, y, z and w.
pub type Quaternion = [f64; 4];

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn subtract(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scaled(a: Vec3, by: f64) -> Vec3 {
    [a[0] * by, a[1] * by, a[2] * by]
}

pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn length(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

pub fn normalized(a: Vec3) -> Vec3 {
    let length = length(a);
    if length > 0.0 { scaled(a, 1.0 / length) } else { a }
}

/// A point through a matrix, column-major.
pub fn transform_point(m: &Mat4, [x, y, z]: Vec3) -> Vec3 {
    [0, 1, 2].map(|row| m[row] * x + m[4 + row] * y + m[8 + row] * z + m[12 + row])
}

/// The inverse of a matrix that turns, scales and moves, whatever its
/// scale: a model's is a few hundredths of a world unit a metre, and its
/// determinant too small for a general inverse to trust.
pub fn affine_inverted(m: &Mat4) -> Option<Mat4> {
    let (a, b, c) = ([m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]);
    let (bc, ca, ab) = (cross(b, c), cross(c, a), cross(a, b));
    let determinant = dot(a, bc);
    let size = length(a) * length(b) * length(c);
    if !determinant.is_finite() || size <= 0.0 || determinant.abs() <= size * 1e-12 {
        return None;
    }
    // The rows of the inverse are the cofactors over the determinant.
    let rows = [scaled(bc, 1.0 / determinant), scaled(ca, 1.0 / determinant), scaled(ab, 1.0 / determinant)];
    let moved = [m[12], m[13], m[14]];
    let mut inverse = matrix::IDENTITY;
    for (row, cofactors) in rows.iter().enumerate() {
        for column in 0..3 {
            inverse[column * 4 + row] = cofactors[column];
        }
        inverse[12 + row] = -dot(*cofactors, moved);
    }
    Some(inverse)
}

/// A direction through a matrix: its translation left out.
pub fn transform_direction(m: &Mat4, [x, y, z]: Vec3) -> Vec3 {
    [0, 1, 2].map(|row| m[row] * x + m[4 + row] * y + m[8 + row] * z)
}

fn axis_angle(axis: Vec3, angle: f64) -> Quaternion {
    let (sin, cos) = (angle * 0.5).sin_cos();
    [axis[0] * sin, axis[1] * sin, axis[2] * sin, cos]
}

fn multiplied(a: Quaternion, b: Quaternion) -> Quaternion {
    [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]]
}

/// The rotation of a quaternion as a matrix, column-major.
pub fn rotation_matrix([x, y, z, w]: Quaternion) -> Mat4 {
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + z * w),
        2.0 * (x * z - y * w),
        0.0,
        2.0 * (x * y - z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z + x * w),
        0.0,
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

/// A model's orientation in its anchor's frame, x east, y north and z up:
/// the heading clockwise from north, then the pitch about the model's
/// east, nose up, then the roll about its forward axis.
pub fn orientation_quaternion(heading_degrees: f64, pitch_degrees: f64, roll_degrees: f64) -> Quaternion {
    let heading = axis_angle([0.0, 0.0, 1.0], -heading_degrees.to_radians());
    let pitch = axis_angle([1.0, 0.0, 0.0], pitch_degrees.to_radians());
    let roll = axis_angle([0.0, 1.0, 0.0], roll_degrees.to_radians());
    multiplied(multiplied(heading, pitch), roll)
}

/// The heading, pitch and roll of an orientation, degrees: the inverse of
/// `orientation_quaternion`, the roll given up where the pitch is straight
/// up or down and the two turn about one axis.
pub fn orientation_angles(orientation: Quaternion) -> [f64; 3] {
    let m = rotation_matrix(orientation);
    let at = |column: usize, row: usize| m[column * 4 + row];
    let sin_pitch = at(1, 2).clamp(-1.0, 1.0);
    let cos_pitch = (1.0 - sin_pitch * sin_pitch).max(0.0).sqrt();
    let (heading, roll) = if cos_pitch > 1e-5 { (-(-at(1, 0)).atan2(at(1, 1)), (-at(0, 2)).atan2(at(2, 2))) } else { (-at(0, 1).atan2(at(0, 0)), 0.0) };
    [heading.to_degrees(), sin_pitch.asin().to_degrees(), roll.to_degrees()]
}

/// From one orientation to another the short way round, `progress` of the way.
pub fn slerp(start: Quaternion, target: Quaternion, progress: f64) -> Quaternion {
    let progress = progress.clamp(0.0, 1.0);
    if progress <= 0.0 {
        return start;
    }
    if progress >= 1.0 {
        return target;
    }
    let mut cosine: f64 = (0..4).map(|index| start[index] * target[index]).sum();
    let mut target = target;
    if cosine < 0.0 {
        cosine = -cosine;
        target = target.map(|value| -value);
    }
    let (from, to) = if cosine > 0.9995 {
        (1.0 - progress, progress)
    } else {
        let angle = cosine.clamp(-1.0, 1.0).acos();
        (((1.0 - progress) * angle).sin() / angle.sin(), (progress * angle).sin() / angle.sin())
    };
    let mixed: Quaternion = std::array::from_fn(|index| start[index] * from + target[index] * to);
    let norm = mixed.iter().map(|value| value * value).sum::<f64>().sqrt();
    mixed.map(|value| value / norm)
}

/// `value` wrapped into a world copy of `size` centred on zero.
fn wrap_centered(value: f64, size: f64) -> f64 {
    value - size * ((value + size * 0.5) / size).floor()
}

/// What a frame's surface is to a place on it (`GeoScreenProjectionMath.FrameConstants`).
pub struct SurfaceConstants {
    is_flat: bool,
    flat_map_size: f64,
    flat_pan: [f64; 2],
    globe: map_geo::GlobeUniform,
    constants: GlobeFrameConstants,
    eye: Vec3,
}

/// The surface under a coordinate (`GeoSurfaceFrame`): where it is in the
/// frame's world, the east, north and up there, and the world units a metre takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceFrame {
    pub world: Vec3,
    pub east: Vec3,
    pub north: Vec3,
    pub up: Vec3,
    pub units_per_meter: f64,
    /// False behind the globe's horizon and where the unroll cuts the sphere open.
    pub is_visible: bool,
}

impl SurfaceConstants {
    pub fn new(context: &FrameContext) -> SurfaceConstants {
        let presentation = &context.view.presentation;
        SurfaceConstants {
            is_flat: presentation.surface_mode == SurfaceMode::Flat,
            flat_map_size: presentation.flat.render_map_size,
            flat_pan: presentation.flat.pan,
            globe: presentation.globe,
            // The sphere's world matrix does not depend on the camera.
            constants: GlobeFrameConstants::new(&presentation.globe, &matrix::IDENTITY),
            eye: context.view.camera.eye,
        }
    }

    pub fn resolve(&self, basis: &ProjectionBasis) -> SurfaceFrame {
        let unit = basis.sphere_unit;
        // The Mercator scale is held where the projection ends.
        let cos_latitude = unit[0].hypot(unit[2]).max(map_geo::projection::max_mercator_latitude().cos());
        let circumference = map_geo::projection::EARTH_CIRCUMFERENCE_METERS;
        if self.is_flat {
            let half = self.flat_map_size * 0.5;
            let x = wrap_centered(basis.normalized_world_x * self.flat_map_size - half + self.flat_pan[0] * half, self.flat_map_size);
            return SurfaceFrame {
                world: [x, (basis.mercator_y - self.flat_pan[1]) * half, 0.0],
                east: [1.0, 0.0, 0.0],
                north: [0.0, 1.0, 0.0],
                up: [0.0, 0.0, 1.0],
                units_per_meter: self.flat_map_size / (circumference * cos_latitude),
                is_visible: true,
            };
        }
        let map_geo::GlobeUniform { transition, radius, pan_x, .. } = self.globe;
        let sphere_world = &self.constants.sphere_world;
        let sphere = transform_point(sphere_world, unit);
        let (map_size, half) = (self.constants.map_size, self.constants.map_size * 0.5);
        let flat = [wrap_centered(basis.normalized_world_x * map_size - half + pan_x * half, map_size), (basis.mercator_y - self.constants.pan_mercator_y) * half];
        let (mut world, mut alpha_scale) = (sphere, 1.0);
        if transition > 0.0 {
            world = unroll::world_position(sphere, flat, transition, radius);
            alpha_scale = map_geo::ease::smooth(unroll::cut_clearance(sphere, flat, transition, radius) / 0.05);
        }
        let alpha = unroll::horizon_alpha(world, self.eye, transition, radius) * alpha_scale;
        // The tangent frame on the sphere, turned as the globe is, then
        // leaned toward the plane's by the unroll.
        let east_raw = [unit[2], 0.0, -unit[0]];
        let sphere_east = if length(east_raw) > 1e-5 { normalized(east_raw) } else { [1.0, 0.0, 0.0] };
        let turned = |direction: Vec3| normalized(transform_direction(sphere_world, direction));
        let blend = |from: Vec3, to: Vec3| normalized(add(from, scaled(subtract(to, from), transition)));
        let up = blend(turned(unit), [0.0, 0.0, 1.0]);
        let east_reference = blend(turned(sphere_east), [1.0, 0.0, 0.0]);
        let north = normalized(cross(up, east_reference));
        let east = cross(north, up);
        let sphere_scale = 2.0 * std::f64::consts::PI * radius / circumference;
        let flat_scale = map_size / (circumference * cos_latitude);
        SurfaceFrame { world, east, north, up, units_per_meter: sphere_scale + (flat_scale - sphere_scale) * transition, is_visible: alpha.is_finite() && alpha > 0.0 }
    }
}

/// The box a mesh fills, in its own space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    pub minimum: [f32; 3],
    pub maximum: [f32; 3],
}

impl Bounds {
    pub fn center(&self) -> Vec3 {
        [0, 1, 2].map(|axis| f64::from(self.minimum[axis] + self.maximum[axis]) * 0.5)
    }

    /// The radius of the sphere round the box.
    pub fn radius(&self) -> f64 {
        (length([0, 1, 2].map(|axis| f64::from(self.maximum[axis] - self.minimum[axis]))) * 0.5).max(1e-6)
    }

    /// The box's longest edge.
    pub fn maximum_extent(&self) -> f64 {
        (0..3).map(|axis| f64::from(self.maximum[axis] - self.minimum[axis])).fold(1e-6, f64::max)
    }
}

/// A model in a frame (`SceneModelAnchor`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anchor {
    /// The mesh's space into the frame's world.
    pub model: Mat4,
    /// The map's surface under the anchor at altitude zero, and the up there.
    pub ground_surface: Vec3,
    pub ground_up: Vec3,
    pub center: Vec3,
    pub radius: f64,
    pub is_visible: bool,
}

/// What of a model its anchor is resolved from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed {
    pub orientation: Quaternion,
    pub scale: f64,
    pub altitude_meters: f64,
    pub fit_diameter_meters: Option<f64>,
}

/// The anchor of a model on `frame`: the mesh, y up and a unit a metre,
/// stood on the surface, turned, and scaled to the frame's world.
pub fn anchor(frame: &SurfaceFrame, placed: &Placed, bounds: &Bounds) -> Anchor {
    let fit = placed.fit_diameter_meters.filter(|diameter| *diameter > 0.0).map_or(1.0, |diameter| diameter / bounds.maximum_extent());
    let scale = frame.units_per_meter * placed.scale * fit;
    let world = add(frame.world, scaled(frame.up, placed.altitude_meters * frame.units_per_meter));
    let (east, north, up) = (frame.east, frame.north, frame.up);
    let basis = [east[0], east[1], east[2], 0.0, north[0], north[1], north[2], 0.0, up[0], up[1], up[2], 0.0, world[0], world[1], world[2], 1.0];
    // The mesh's up, y, is the frame's z.
    let stood = [scale, 0.0, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, -scale, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let model = matrix::multiply(&matrix::multiply(&basis, &rotation_matrix(placed.orientation)), &stood);
    Anchor { model, ground_surface: frame.world, ground_up: frame.up, center: transform_point(&model, bounds.center()), radius: bounds.radius() * scale.abs(), is_visible: frame.is_visible }
}

/// A ray from the eye through a pixel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

const EPSILON: f64 = 1e-6;

/// The ray through a pixel, from the bottom left of a picture of `size`
/// pixels, by the frame's projection-view and its eye.
pub fn ray(pixel: [f64; 2], size: [f64; 2], projection_view: &Mat4, eye: Vec3) -> Option<Ray> {
    if size[0] <= 0.0 || size[1] <= 0.0 {
        return None;
    }
    let inverse = matrix::inverted(projection_view)?;
    let (x, y) = (pixel[0] / size[0] * 2.0 - 1.0, pixel[1] / size[1] * 2.0 - 1.0);
    let far: [f64; 4] = std::array::from_fn(|row| inverse[row] * x + inverse[4 + row] * y + inverse[8 + row] + inverse[12 + row]);
    if !far[3].is_finite() || far[3].abs() <= EPSILON {
        return None;
    }
    let delta = subtract([far[0] / far[3], far[1] / far[3], far[2] / far[3]], eye);
    let distance = length(delta);
    (distance.is_finite() && distance > EPSILON).then(|| Ray { origin: eye, direction: scaled(delta, 1.0 / distance) })
}

/// How far along the ray it enters a model's box, `None` for a ray that misses it.
pub fn intersection_distance(ray: &Ray, bounds: &Bounds, inverse_model: &Mat4) -> Option<f64> {
    let origin = transform_point(inverse_model, ray.origin);
    let direction = transform_direction(inverse_model, ray.direction);
    let (mut entry, mut exit) = (0.0f64, f64::MAX);
    for axis in 0..3 {
        let (minimum, maximum) = (f64::from(bounds.minimum[axis]), f64::from(bounds.maximum[axis]));
        if direction[axis].abs() <= EPSILON * length(direction) {
            if origin[axis] < minimum || origin[axis] > maximum {
                return None;
            }
            continue;
        }
        let (mut near, mut far) = ((minimum - origin[axis]) / direction[axis], (maximum - origin[axis]) / direction[axis]);
        if !near.is_finite() || !far.is_finite() {
            return None;
        }
        if near > far {
            std::mem::swap(&mut near, &mut far);
        }
        entry = entry.max(near);
        exit = exit.min(far);
        if entry > exit {
            return None;
        }
    }
    Some(entry)
}

/// The rectangle a model's box takes on screen, its minimum and its
/// maximum in pixels from the bottom left: `None` with a corner behind the camera.
pub fn screen_bounds(bounds: &Bounds, model: &Mat4, projection_view: &Mat4, size: [f64; 2]) -> Option<([f64; 2], [f64; 2])> {
    let clip = matrix::multiply(projection_view, model);
    let (mut minimum, mut maximum) = ([f64::MAX; 2], [f64::MIN; 2]);
    for corner in 0..8 {
        let [x, y, z]: Vec3 = std::array::from_fn(|axis| f64::from(if corner >> axis & 1 == 0 { bounds.minimum[axis] } else { bounds.maximum[axis] }));
        let at = |row: usize| clip[row] * x + clip[4 + row] * y + clip[8 + row] * z + clip[12 + row];
        let w = at(3);
        if w.is_nan() || w <= EPSILON {
            return None;
        }
        for axis in 0..2 {
            let pixel = (at(axis) / w * 0.5 + 0.5) * size[axis];
            if !pixel.is_finite() {
                return None;
            }
            minimum[axis] = minimum[axis].min(pixel);
            maximum[axis] = maximum[axis].max(pixel);
        }
    }
    Some((minimum, maximum))
}

/// The sides of what a projection-view shows, and the plane the eye is
/// on: what a sphere is culled by, whatever the matrix does with depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Volume {
    planes: [[f64; 4]; 5],
}

impl Volume {
    pub fn new(pv: &Mat4) -> Volume {
        let row = |row: usize| [pv[row], pv[4 + row], pv[8 + row], pv[12 + row]];
        let (x, y, w) = (row(0), row(1), row(3));
        let plane = |a: [f64; 4], sign: f64| {
            let plane: [f64; 4] = std::array::from_fn(|at| w[at] + sign * a[at]);
            let length = (plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2]).sqrt();
            // A plane with no direction cuts nothing: the eye's, of a light that has none.
            if length > 1e-12 { plane.map(|value| value / length) } else { [0.0, 0.0, 0.0, 1.0] }
        };
        Volume { planes: [plane(x, 1.0), plane(x, -1.0), plane(y, 1.0), plane(y, -1.0), plane([0.0; 4], 0.0)] }
    }

    /// Whether a sphere is at least partly inside.
    pub fn holds_sphere(&self, center: Vec3, radius: f64) -> bool {
        self.planes.iter().all(|plane| plane[0] * center[0] + plane[1] * center[1] + plane[2] * center[2] + plane[3] >= -radius)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn the_angles_of_an_orientation_are_the_ones_it_was_made_of() {
        for angles in [[0.0, 0.0, 0.0], [30.0, 10.0, -20.0], [-120.0, -45.0, 60.0], [170.0, 80.0, 5.0]] {
            let back = orientation_angles(orientation_quaternion(angles[0], angles[1], angles[2]));
            assert!(angles.iter().zip(back).all(|(a, b)| (a - b).abs() < 1e-6), "{angles:?} came back {back:?}");
        }
        // Straight up the roll and the heading turn about one axis: the heading takes both.
        let [heading, pitch, roll] = orientation_angles(orientation_quaternion(40.0, 90.0, 0.0));
        assert!((pitch - 90.0).abs() < 1e-3 && roll == 0.0 && (heading - 40.0).abs() < 1e-3, "{heading} {pitch} {roll}");
    }

    #[test]
    fn a_heading_turns_the_nose_clockwise_from_north() {
        // The model's forward is the frame's north. East of north is to the right.
        let forward = transform_direction(&rotation_matrix(orientation_quaternion(90.0, 0.0, 0.0)), [0.0, 1.0, 0.0]);
        assert!(close(forward[0], 1.0) && close(forward[1], 0.0), "{forward:?}");
        let climbing = transform_direction(&rotation_matrix(orientation_quaternion(0.0, 30.0, 0.0)), [0.0, 1.0, 0.0]);
        assert!(climbing[2] > 0.49 && climbing[2] < 0.51, "a pitch lifts the nose: {climbing:?}");
    }

    #[test]
    fn a_turn_goes_the_short_way_and_ends_where_it_was_going() {
        let (start, target) = (orientation_quaternion(350.0, 0.0, 0.0), orientation_quaternion(10.0, 0.0, 0.0));
        let [heading, ..] = orientation_angles(slerp(start, target, 0.5));
        assert!(heading.abs() < 1e-6 || (heading.abs() - 360.0).abs() < 1e-6, "through north: {heading}");
        assert_eq!(slerp(start, target, 0.0), start);
        assert_eq!(slerp(start, target, 1.0), target);
    }

    fn flat_frame() -> SurfaceFrame {
        SurfaceFrame { world: [10.0, 20.0, 0.0], east: [1.0, 0.0, 0.0], north: [0.0, 1.0, 0.0], up: [0.0, 0.0, 1.0], units_per_meter: 0.5, is_visible: true }
    }

    #[test]
    fn a_model_stands_on_its_anchor_with_its_up_as_the_maps() {
        let bounds = Bounds { minimum: [-2.0, 0.0, -2.0], maximum: [2.0, 12.0, 2.0] };
        let placed = Placed { orientation: orientation_quaternion(0.0, 0.0, 0.0), scale: 1.0, altitude_meters: 4.0, fit_diameter_meters: None };
        let anchor = anchor(&flat_frame(), &placed, &bounds);
        // The top of the tower, 12 metres up the mesh's y, is 16 metres over the ground.
        let top = transform_point(&anchor.model, [0.0, 12.0, 0.0]);
        assert!(close(top[0], 10.0) && close(top[1], 20.0) && close(top[2], 8.0), "{top:?}");
        // The mesh's forward, -z, is the map's north.
        let nose = transform_point(&anchor.model, [0.0, 0.0, -2.0]);
        assert!(close(nose[1], 21.0), "{nose:?}");
        assert!(close(anchor.center[2], 5.0) && anchor.radius > 3.0);
        assert_eq!(anchor.ground_surface, [10.0, 20.0, 0.0]);

        // Fitted, the longest edge spans the metres asked for, before the scale.
        let fitted = super::anchor(&flat_frame(), &Placed { fit_diameter_meters: Some(24.0), scale: 2.0, altitude_meters: 0.0, ..placed }, &bounds);
        let top = transform_point(&fitted.model, [0.0, 12.0, 0.0]);
        assert!(close(top[2], 24.0 * 2.0 * 0.5), "{top:?}");
    }

    #[test]
    fn a_ray_enters_the_box_it_points_at_and_misses_the_one_beside_it() {
        let bounds = Bounds { minimum: [-1.0, -1.0, -1.0], maximum: [1.0, 1.0, 1.0] };
        let model = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -10.0, 1.0];
        let inverse = matrix::inverted(&model).expect("a translation");
        let toward = Ray { origin: [0.0, 0.0, 0.0], direction: [0.0, 0.0, -1.0] };
        assert!(close(intersection_distance(&toward, &bounds, &inverse).expect("it hits"), 9.0));
        let aside = Ray { origin: [3.0, 0.0, 0.0], direction: [0.0, 0.0, -1.0] };
        assert_eq!(intersection_distance(&aside, &bounds, &inverse), None);
        let away = Ray { origin: [0.0, 0.0, 0.0], direction: normalized([1.0, 0.0, -1.0]) };
        assert_eq!(intersection_distance(&away, &bounds, &inverse), None);
    }

    #[test]
    fn a_pixels_ray_runs_through_what_the_matrix_draws_there() {
        let projection = matrix::perspective(1.0, 1.0, 0.1, 100.0);
        let view = matrix::look_at([0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let projection_view = matrix::multiply(&projection, &view);
        let middle = ray([50.0, 50.0], [100.0, 100.0], &projection_view, [0.0, 0.0, 5.0]).expect("a ray");
        assert!(close(middle.direction[2], -1.0), "{middle:?}");
        let right = ray([100.0, 50.0], [100.0, 100.0], &projection_view, [0.0, 0.0, 5.0]).expect("a ray");
        assert!(right.direction[0] > 0.3 && right.direction[2] < 0.0, "{right:?}");
        assert_eq!(ray([1.0, 1.0], [0.0, 10.0], &projection_view, [0.0; 3]), None);
        // A unit box at the origin is drawn round the middle of the picture.
        let bounds = Bounds { minimum: [-0.5; 3], maximum: [0.5; 3] };
        let (minimum, maximum) = screen_bounds(&bounds, &matrix::IDENTITY, &projection_view, [100.0, 100.0]).expect("in front of the camera");
        assert!(minimum[0] < 50.0 && maximum[0] > 50.0 && close(minimum[0] + maximum[0], 100.0), "{minimum:?} {maximum:?}");
        let behind = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 20.0, 1.0];
        assert_eq!(screen_bounds(&bounds, &behind, &projection_view, [100.0, 100.0]), None);
        // A model's matrix, small as it is, has its inverse.
        let small = matrix::multiply(&behind, &[1e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 1e-3, 0.0, 0.0, -1e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        let back = matrix::multiply(&affine_inverted(&small).expect("an inverse"), &small);
        for (at, value) in back.iter().enumerate() {
            assert!((value - matrix::IDENTITY[at]).abs() < 1e-9, "{back:?}");
        }
        assert_eq!(affine_inverted(&[0.0; 16]), None);
        // What the matrix draws is in its volume, and what is beside or behind it is not.
        let volume = Volume::new(&projection_view);
        assert!(volume.holds_sphere([0.0, 0.0, 0.0], 0.5));
        assert!(volume.holds_sphere([4.0, 0.0, 0.0], 2.0), "partly in");
        assert!(!volume.holds_sphere([40.0, 0.0, 0.0], 1.0));
        assert!(!volume.holds_sphere([0.0, 0.0, 20.0], 1.0), "behind the eye");
        // A light's matrix has no eye: its sides alone cut.
        let light = Volume::new(&matrix::orthographic(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));
        assert!(light.holds_sphere([0.5, 0.5, 100.0], 0.1) && !light.holds_sphere([3.0, 0.0, -1.0], 0.5));
    }
}
