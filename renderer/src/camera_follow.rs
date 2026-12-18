// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The camera travelling along a path over the ground: the port of the
//! Swift `ImmersiveMapCameraPathFollowController` with its
//! `GeoPathMetrics`, `ImmersiveMapPathAnimationCurve` and
//! `CameraPathFollowMath`.
//!
//! A path is its waypoints joined by great circles. The camera's point of
//! it at a time is found by arc length and the curve, the way a model
//! animated along the same path finds its own, so the two started together
//! travel in step. The camera does not sit on the point: it closes a
//! share of the gap every frame, by a half life, which rounds the path's
//! corners.

use map_camera::CameraState;
use map_geo::projection::{clamp_normalized_world_y, world_mercator, wrap_normalized_world_x};

/// The ground a step of the path's tessellation covers, radians of arc (`GeoPathMetrics.angularStepRadians`).
const ANGULAR_STEP_RADIANS: f64 = 0.25 * std::f64::consts::PI / 180.0;
const MAXIMUM_SAMPLE_COUNT: usize = 2048;
/// The arm of the central difference the heading is read over, as a share
/// of the path's length: a camera turns round a corner over the same share
/// of the path whatever its length.
const DERIVATIVE_ARM_SHARE: f64 = 0.01;
/// The shortest arm, metres of ground: below it a path of a few hundred metres would read the noise of its waypoints.
const MINIMUM_DERIVATIVE_ARM_METERS: f64 = 50.0;
const DEGENERATE_ANGLE_RADIANS: f64 = 1e-9;
const ANTIPODAL_SINE_THRESHOLD: f64 = 1e-7;
/// The radius of the sphere the path's length is measured on, metres: the Mercator world's.
const GROUND_RADIUS_METERS: f64 = 6_378_137.0;

type Vector = [f64; 3];

fn unit_vector([latitude, longitude]: [f64; 2]) -> Vector {
    let (latitude, longitude) = (latitude.to_radians(), longitude.to_radians());
    [latitude.cos() * longitude.cos(), latitude.cos() * longitude.sin(), latitude.sin()]
}

fn length(v: Vector) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// The angle between two unit vectors, exact for near and for opposite ones alike.
fn central_angle(a: Vector, b: Vector) -> f64 {
    let chord = length([a[0] - b[0], a[1] - b[1], a[2] - b[2]]);
    let opposite = length([a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
    2.0 * chord.atan2(opposite)
}

fn normalized_longitude(longitude: f64) -> f64 {
    let normalized = longitude % 360.0;
    if normalized > 180.0 {
        normalized - 360.0
    } else if normalized < -180.0 {
        normalized + 360.0
    } else {
        normalized
    }
}

/// The point `progress` of the way along the great circle between two coordinates, degrees (`GeoGreatCircleMath.coordinate`).
fn great_circle_point(start: [f64; 2], target: [f64; 2], progress: f64) -> [f64; 2] {
    let progress = progress.clamp(0.0, 1.0);
    if progress <= 0.0 {
        return start;
    }
    if progress >= 1.0 {
        return target;
    }
    let (from, to) = (unit_vector(start), unit_vector(target));
    let angle = central_angle(from, to);
    if angle <= DEGENERATE_ANGLE_RADIANS {
        return start;
    }
    let sine = angle.sin();
    if sine <= ANTIPODAL_SINE_THRESHOLD {
        // Opposite points have no one great circle between them: the way is taken in degrees.
        let delta = normalized_longitude(normalized_longitude(target[1]) - normalized_longitude(start[1]));
        return [start[0] + (target[0] - start[0]) * progress, normalized_longitude(start[1] + delta * progress)];
    }
    let (start_weight, target_weight) = (((1.0 - progress) * angle).sin() / sine, (progress * angle).sin() / sine);
    let blended = [from[0] * start_weight + to[0] * target_weight, from[1] * start_weight + to[1] * target_weight, from[2] * start_weight + to[2] * target_weight];
    let size = length(blended);
    let [x, y, z] = blended.map(|component| component / size);
    [z.atan2((x * x + y * y).sqrt()).to_degrees(), y.atan2(x).to_degrees()]
}

/// The course from one coordinate to another, degrees clockwise from north (`GeoGreatCircleMath.bearingDegrees`).
fn bearing_degrees(start: [f64; 2], target: [f64; 2]) -> f64 {
    let (start_latitude, target_latitude) = (start[0].to_radians(), target[0].to_radians());
    let delta = (target[1] - start[1]).to_radians();
    let y = delta.sin() * target_latitude.cos();
    let x = start_latitude.cos() * target_latitude.sin() - start_latitude.sin() * target_latitude.cos() * delta.cos();
    if x == 0.0 && y == 0.0 {
        return 0.0;
    }
    (y.atan2(x).to_degrees() + 360.0) % 360.0
}

/// A path's geometry by arc length (`GeoPathMetrics`): its waypoints,
/// latitude and longitude in degrees, without the segments of no length,
/// and the angles of the rest summed.
#[derive(Debug, Clone, PartialEq)]
pub struct PathMetrics {
    waypoints: Vec<[f64; 2]>,
    segment_angles: Vec<f64>,
    cumulative_angles: Vec<f64>,
    total_angle: f64,
}

impl PathMetrics {
    /// None for a path that goes nowhere: fewer than two distinct waypoints.
    pub fn new(path: &[[f64; 2]]) -> Option<PathMetrics> {
        let mut metrics = PathMetrics { waypoints: Vec::with_capacity(path.len()), segment_angles: Vec::new(), cumulative_angles: Vec::new(), total_angle: 0.0 };
        for &waypoint in path {
            let Some(&previous) = metrics.waypoints.last() else {
                metrics.waypoints.push(waypoint);
                metrics.cumulative_angles.push(0.0);
                continue;
            };
            let angle = central_angle(unit_vector(previous), unit_vector(waypoint));
            // Also leaves out a waypoint that is not a number.
            if angle.is_nan() || angle <= DEGENERATE_ANGLE_RADIANS {
                continue;
            }
            metrics.total_angle += angle;
            metrics.waypoints.push(waypoint);
            metrics.segment_angles.push(angle);
            metrics.cumulative_angles.push(metrics.total_angle);
        }
        (metrics.waypoints.len() >= 2 && metrics.total_angle > 0.0).then_some(metrics)
    }

    fn sample_count(&self) -> usize {
        (((self.total_angle / ANGULAR_STEP_RADIANS).ceil() as usize) + 1).clamp(2, MAXIMUM_SAMPLE_COUNT)
    }

    /// The arm the heading is read over, as a share of the path: at least
    /// `MINIMUM_DERIVATIVE_ARM_METERS` of ground, at most half a step of the tessellation.
    fn derivative_fraction(&self) -> f64 {
        let half_step = 0.5 / (self.sample_count() - 1) as f64;
        let meters = self.total_angle * GROUND_RADIUS_METERS;
        half_step.min(DERIVATIVE_ARM_SHARE.max(MINIMUM_DERIVATIVE_ARM_METERS / meters))
    }

    /// The coordinate `fraction` of the way along the path, degrees.
    pub fn coordinate(&self, fraction: f64) -> [f64; 2] {
        let target = fraction.clamp(0.0, 1.0) * self.total_angle;
        let segment = self.cumulative_angles[1..].partition_point(|&end| end < target).min(self.segment_angles.len() - 1);
        let progress = (target - self.cumulative_angles[segment]) / self.segment_angles[segment];
        great_circle_point(self.waypoints[segment], self.waypoints[segment + 1], progress)
    }

    /// How steeply what flies along the path climbs `fraction` of the way
    /// along it, degrees up from level, by the altitudes `altitude` gives
    /// in metres for a share of the way (`GeoPathMetrics.sample`'s pitch).
    pub fn pitch_degrees(&self, fraction: f64, altitude: impl Fn(f64) -> f64) -> f64 {
        let (fraction, arm) = (fraction.clamp(0.0, 1.0), self.derivative_fraction());
        let (before, after) = ((fraction - arm).max(0.0), (fraction + arm).min(1.0));
        let ground = (after - before) * self.total_angle * GROUND_RADIUS_METERS;
        if ground > 0.0 { (altitude(after) - altitude(before)).atan2(ground).to_degrees() } else { 0.0 }
    }

    /// The course of the path `fraction` of the way along it, degrees clockwise from north.
    pub fn heading_degrees(&self, fraction: f64) -> f64 {
        let (fraction, arm) = (fraction.clamp(0.0, 1.0), self.derivative_fraction());
        bearing_degrees(self.coordinate((fraction - arm).max(0.0)), self.coordinate((fraction + arm).min(1.0)))
    }
}

/// How the way along a path runs with the time (`ImmersiveMapPathAnimationCurve`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathCurve {
    Linear,
    /// Fast at first and slowing into the end.
    EaseOut,
}

impl PathCurve {
    pub fn fraction(self, elapsed: f64, duration: f64) -> f64 {
        if duration <= 0.0 {
            return 1.0;
        }
        let raw = (elapsed / duration).clamp(0.0, 1.0);
        match self {
            PathCurve::Linear => raw,
            PathCurve::EaseOut => 1.0 - (1.0 - raw).powi(3),
        }
    }
}

/// Where the camera looks while it travels (`ImmersiveMapCameraFollowOptions.Bearing`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FollowBearing {
    /// Turned to the path, so the way it goes points up the screen, as far as the settings let the camera turn.
    Course,
    /// The bearing the camera has.
    Unchanged,
    /// A bearing of its own, radians.
    Fixed(f64),
}

/// How the camera follows a path (`ImmersiveMapCameraFollowOptions`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FollowOptions {
    /// The zoom and the pitch the camera eases to, and its own without one: a gesture may then change it on the way.
    pub zoom: Option<f64>,
    pub pitch: Option<f64>,
    pub bearing: FollowBearing,
    /// The half life the camera closes the gap to its point by, seconds. Zero keeps it on the point.
    pub smoothing_half_life: f64,
}

struct Traversal {
    metrics: PathMetrics,
    curve: PathCurve,
    options: FollowOptions,
    start: f64,
    duration: f64,
    last_tick: f64,
}

/// The camera's travel along a path, one at a time.
#[derive(Default)]
pub struct PathFollow {
    traversal: Option<Traversal>,
}

/// One frame of a travel: the camera's state after it, and whether the travel ran out with it.
pub struct FollowStep {
    pub state: CameraState,
    pub did_finish: bool,
}

/// The share of the gap closed in `delta_time` seconds at a half life (`CameraPathFollowMath.catchUpFraction`).
fn catch_up_fraction(delta_time: f64, half_life: f64, caps: bool) -> f64 {
    if !half_life.is_finite() || half_life <= 0.0 {
        return 1.0;
    }
    let step = if caps { map_camera::follow::clamped_delta_time(delta_time) } else if delta_time.is_finite() { delta_time.max(0.0) } else { 0.0 };
    1.0 - 0.5f64.powf(step / half_life)
}

/// The turn from one bearing to another, the short way around.
fn shortest_turn(current: f64, target: f64) -> f64 {
    let turn = (target - current) % std::f64::consts::TAU;
    if turn > std::f64::consts::PI {
        turn - std::f64::consts::TAU
    } else if turn < -std::f64::consts::PI {
        turn + std::f64::consts::TAU
    } else {
        turn
    }
}

impl PathFollow {
    pub fn is_active(&self) -> bool {
        self.traversal.is_some()
    }

    /// Starts a travel along `metrics` over `duration` seconds from `now`.
    pub fn start(&mut self, metrics: PathMetrics, duration: f64, curve: PathCurve, options: FollowOptions, now: f64) {
        self.traversal = Some(Traversal { metrics, curve, options, start: now, duration, last_tick: now });
    }

    pub fn cancel(&mut self) {
        self.traversal = None;
    }

    /// The camera of `state` after the frame at `now`, nearer its point of the path.
    pub fn advance(&mut self, state: CameraState, now: f64) -> Option<FollowStep> {
        let traversal = self.traversal.as_mut()?;
        let elapsed = now - traversal.start;
        let did_finish = elapsed >= traversal.duration;
        // The frame that ends the travel owes what a stalled one skipped: capped, it would
        // leave the camera wherever the stall dropped it.
        let share = catch_up_fraction(now - traversal.last_tick, traversal.options.smoothing_half_life, !did_finish);
        traversal.last_tick = now;
        let fraction = traversal.curve.fraction(elapsed, traversal.duration);
        let state = stepped(state, &traversal.metrics, fraction, share, &traversal.options);
        // No snap onto the end: the camera trails its point by design.
        if did_finish {
            self.traversal = None;
        }
        Some(FollowStep { state, did_finish })
    }
}

/// The camera a share of the way from `state` to the point `fraction` along the path.
pub fn stepped(state: CameraState, metrics: &PathMetrics, fraction: f64, share: f64, options: &FollowOptions) -> CameraState {
    let share = share.clamp(0.0, 1.0);
    let coordinate = metrics.coordinate(fraction);
    let target = world_mercator(coordinate[0].to_radians(), coordinate[1].to_radians());
    let [x, y] = state.center_world_mercator;
    // The short way across the seam of the world.
    let mut delta_x = (target[0] - x) % 1.0;
    if delta_x > 0.5 {
        delta_x -= 1.0;
    } else if delta_x < -0.5 {
        delta_x += 1.0;
    }
    let center = [wrap_normalized_world_x(x + delta_x * share), clamp_normalized_world_y(y + (target[1] - y) * share)];
    let eased = |current: f64, target: Option<f64>| target.map_or(current, |target| current + (target - current) * share);
    let turned = |target: f64| state.bearing + shortest_turn(state.bearing, target) * share;
    let bearing = match options.bearing {
        FollowBearing::Unchanged => state.bearing,
        FollowBearing::Fixed(bearing) => turned(bearing),
        // The camera's bearing is the negation of the compass course that points up the screen.
        FollowBearing::Course => turned(-metrics.heading_degrees(fraction).to_radians()),
    };
    CameraState { center_world_mercator: center, zoom: eased(state.zoom, options.zoom), bearing, pitch: eased(state.pitch, options.pitch) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPTIONS: FollowOptions = FollowOptions { zoom: None, pitch: None, bearing: FollowBearing::Course, smoothing_half_life: 0.0 };

    #[test]
    fn a_path_is_measured_by_its_arc() {
        // East along the equator, then north: two legs of ten degrees.
        let metrics = PathMetrics::new(&[[0.0, 0.0], [0.0, 0.0], [0.0, 10.0], [10.0, 10.0]]).expect("a path");
        let close = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9;
        assert!(close(metrics.coordinate(0.0), [0.0, 0.0]) && close(metrics.coordinate(1.0), [10.0, 10.0]));
        assert!(close(metrics.coordinate(0.25), [0.0, 5.0]), "{:?}", metrics.coordinate(0.25));
        assert!(close(metrics.coordinate(0.75), [5.0, 10.0]), "{:?}", metrics.coordinate(0.75));
        // The course is east on the first leg and north on the second.
        assert!((metrics.heading_degrees(0.25) - 90.0).abs() < 1e-6);
        assert!(metrics.heading_degrees(0.75).min(360.0 - metrics.heading_degrees(0.75)) < 1e-6);
        // A path that goes nowhere is none.
        assert!(PathMetrics::new(&[[1.0, 2.0], [1.0, 2.0]]).is_none());
        assert!(PathMetrics::new(&[[1.0, 2.0]]).is_none());
    }

    #[test]
    fn a_short_path_reads_its_own_legs() {
        // A street of about 220 metres: the arm is 50 metres, not half the path.
        let metrics = PathMetrics::new(&[[55.75, 37.62], [55.752, 37.62]]).expect("a street");
        let arm = metrics.derivative_fraction();
        assert!((arm * metrics.total_angle * GROUND_RADIUS_METERS - 50.0).abs() < 1e-6, "{arm}");
    }

    #[test]
    fn the_camera_travels_to_the_paths_end() {
        let metrics = PathMetrics::new(&[[0.0, 0.0], [0.0, 10.0]]).expect("a path");
        let mut follow = PathFollow::default();
        follow.start(metrics, 2.0, PathCurve::Linear, OPTIONS, 100.0);
        let start = CameraState { center_world_mercator: world_mercator(0.0, 0.0), zoom: 5.0, bearing: 0.0, pitch: 0.3 };
        let half = follow.advance(start, 101.0).expect("a step");
        assert!(!half.did_finish);
        let middle = world_mercator(0.0, 5f64.to_radians());
        assert!((half.state.center_world_mercator[0] - middle[0]).abs() < 1e-12);
        // East up the screen, the zoom and the pitch the camera's own.
        assert!((half.state.bearing + std::f64::consts::FRAC_PI_2).abs() < 1e-6, "{}", half.state.bearing);
        assert_eq!((half.state.zoom, half.state.pitch), (5.0, 0.3));
        let end = follow.advance(half.state, 102.5).expect("the last step");
        assert!(end.did_finish && !follow.is_active());
        assert!((end.state.center_world_mercator[0] - world_mercator(0.0, 10f64.to_radians())[0]).abs() < 1e-12);
        assert!(follow.advance(end.state, 103.0).is_none());
    }

    #[test]
    fn the_camera_trails_its_point_and_crosses_the_seam_the_short_way() {
        let metrics = PathMetrics::new(&[[0.0, 178.0], [0.0, -179.0]]).expect("across the antimeridian");
        let options = FollowOptions { zoom: Some(8.0), pitch: Some(0.0), bearing: FollowBearing::Unchanged, smoothing_half_life: 0.04 };
        let start = CameraState { center_world_mercator: world_mercator(0.0, 178f64.to_radians()), zoom: 4.0, bearing: 0.7, pitch: 0.4 };
        // One half life: half the gap, to the path's end.
        let state = stepped(start, &metrics, 1.0, catch_up_fraction(0.04, 0.04, true), &options);
        let x = state.center_world_mercator[0];
        assert!((x - world_mercator(0.0, 179.5f64.to_radians())[0]).abs() < 1e-12, "east towards the seam: {x}");
        assert!((state.zoom - 6.0).abs() < 1e-12 && (state.pitch - 0.2).abs() < 1e-12 && state.bearing == 0.7);
        // A stalled frame is capped on the way and owed at the end.
        assert!(catch_up_fraction(10.0, 0.04, true) < catch_up_fraction(10.0, 0.04, false));
        assert_eq!(catch_up_fraction(0.016, 0.0, true), 1.0);
    }
}
