// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What moves the camera between the gestures, beside the flight and the
//! fling's inertia: the follow that eases an angle to where a gesture or
//! the app set it, the pull that keeps a zoomed-out globe upright, and the
//! zoom the air is dressed by. The engine advances them once a frame
//! (`MapEngine::advance_animations`), as the web's
//! `ImmersiveMapCameraAnimationRuntime` does.
//!
//! Times are seconds on the clock the host gives the engine.

use std::f64::consts::PI;

use map_camera::follow;
use map_camera::{CameraSettings, CameraState};

/// The settings of the camera's motion the camera state does not read
/// itself: the style file's `camera`, the part beside `CameraSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraMotionSettings {
    /// The most the bearing leaves north by, either way, radians. `None` for a map that turns freely.
    pub maximum_absolute_bearing: Option<f64>,
    /// The bearing's limit on the globe, opening with the zoom.
    pub globe_bearing_limit: Option<GlobeBearingLimit>,
    /// The pull that straightens a zoomed-out globe.
    pub globe_upright_pull: Option<GlobeUprightPullSettings>,
    /// The share of a zoom's shift that keeps the map under the fingers: 1 holds it there, 0 zooms about the centre.
    pub zoom_anchor_factor: f64,
    /// Whether a tilt eases to where the gesture put it, and the half life of what is left, seconds.
    pub pitch_follow: Option<f64>,
    /// The same of a turn the app or a control asks for.
    pub bearing_follow: Option<f64>,
    /// The half life the animated zoom closes on the camera's by, seconds. Zero or less reads the camera's zoom as it is.
    pub animated_zoom_half_life: f64,
}

/// How far from north the globe turns by its zoom (the style file's `camera.globeBearingLimit`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobeBearingLimit {
    /// The limit at zoom 0, radians.
    pub minimum_absolute_bearing: f64,
    /// The zoom the limit has opened to the map's own at.
    pub unlock_zoom: f64,
}

/// The globe's upright pull (the style file's `camera.globeUprightPull`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobeUprightPullSettings {
    /// North up and no tilt at the lower zoom and under it, the camera's own limits from the upper one on.
    pub zoom_range: (f64, f64),
    /// The half life of what the camera is outside the window by, seconds.
    pub half_life: f64,
}

impl CameraMotionSettings {
    /// The most the bearing leaves north by at a camera state, on the surface drawn.
    pub fn maximum_absolute_bearing_at(&self, state: &CameraState, is_spherical: bool) -> Option<f64> {
        match self.globe_bearing_limit {
            Some(limit) if is_spherical => Some(follow::globe_maximum_absolute_bearing(state.zoom, limit.minimum_absolute_bearing, limit.unlock_zoom, self.maximum_absolute_bearing)),
            _ => self.maximum_absolute_bearing,
        }
    }

    /// The window the upright pull holds the camera to, `None` where it
    /// holds nothing: with the pull off, on the plane and from the upper
    /// zoom on. It closes evenly from the camera's own limits at the upper
    /// zoom to north up and the least pitch at the lower one.
    pub fn upright_window(&self, state: &CameraState, is_spherical: bool, camera: &CameraSettings) -> Option<UprightWindow> {
        let pull = self.globe_upright_pull.filter(|pull| is_spherical && state.zoom < pull.zoom_range.1)?;
        let span = pull.zoom_range.1 - pull.zoom_range.0;
        let progress = if span > f64::MIN_POSITIVE { ((state.zoom - pull.zoom_range.0) / span).clamp(0.0, 1.0) } else { 0.0 };
        let bearing_ceiling = self.maximum_absolute_bearing_at(state, is_spherical).unwrap_or(PI).clamp(0.0, PI);
        let pitch_ceiling = camera.maximum_reachable_pitch(state.zoom).max(0.0);
        let pitch_floor = camera.minimum_pitch.max(0.0).min(pitch_ceiling);
        Some(UprightWindow { maximum_absolute_bearing: bearing_ceiling * progress, maximum_pitch: pitch_floor + (pitch_ceiling - pitch_floor) * progress, half_life: pull.half_life })
    }
}

/// How far from upright the globe's camera rests at a zoom. Not a wall:
/// the camera may be outside it, and the pull draws it back.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UprightWindow {
    pub maximum_absolute_bearing: f64,
    pub maximum_pitch: f64,
    pub half_life: f64,
}

/// One frame of the upright pull.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UprightStep {
    pub bearing: f64,
    pub pitch: f64,
    /// Whether either angle is still outside the window.
    pub is_pulling: bool,
}

impl UprightWindow {
    /// One frame of the pull: what each angle is outside the window by
    /// halves every half life. An angle inside the window is returned as
    /// it came.
    pub fn step(&self, bearing: f64, pitch: f64, delta_time: f64) -> UprightStep {
        let remaining = if self.half_life > 0.0 && self.half_life.is_finite() { (-std::f64::consts::LN_2 * delta_time.max(0.0) / self.half_life).exp() } else { 0.0 };
        let normalized = follow::constrained_bearing(bearing, None);
        let bearing_edge = normalized.clamp(-self.maximum_absolute_bearing, self.maximum_absolute_bearing);
        let (bearing_value, bearing_outside) = pulled(normalized, bearing_edge, remaining);
        let (pitch_value, pitch_outside) = pulled(pitch, pitch.min(self.maximum_pitch), remaining);
        UprightStep { bearing: if normalized == bearing_edge { bearing } else { bearing_value }, pitch: pitch_value, is_pulling: bearing_outside || pitch_outside }
    }
}

fn pulled(value: f64, edge: f64, remaining: f64) -> (f64, bool) {
    let excess = (value - edge) * remaining;
    if excess.is_nan() || excess.abs() <= follow::SNAP_THRESHOLD {
        return (edge, false);
    }
    (edge + excess, true)
}

/// Which angle a follow eases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Angle {
    Pitch,
    /// Along the shorter way round.
    Bearing,
}

/// The follow of one angle: a target the angle closes on, half of what is
/// left every half life, until it is there or the camera refuses a step.
#[derive(Debug, Clone, Copy)]
pub struct AngleFollow {
    angle: Angle,
    /// The half life, `None` with the follow off: a target is then the angle at once.
    half_life: Option<f64>,
    target: Option<f64>,
    last_tick: Option<f64>,
    previous: Option<f64>,
    previous_step_asked_for_progress: bool,
}

impl AngleFollow {
    pub fn new(angle: Angle, half_life: Option<f64>) -> AngleFollow {
        AngleFollow { angle, half_life: clean(half_life), target: None, last_tick: None, previous: None, previous_step_asked_for_progress: false }
    }

    /// Takes the settings' half life. A follow turned off stops where it is.
    pub fn set_half_life(&mut self, half_life: Option<f64>) {
        self.half_life = clean(half_life);
        if self.half_life.is_none() {
            self.cancel();
        }
    }

    pub fn is_active(&self) -> bool {
        self.target.is_some()
    }

    /// The target the follow is still heading to.
    pub fn pending_target(&self) -> Option<f64> {
        self.target
    }

    /// Heads for a target from `now`. False with the follow off: the caller sets the angle itself.
    pub fn retarget(&mut self, target: f64, now: f64) -> bool {
        if self.half_life.is_none() {
            self.cancel();
            return false;
        }
        if self.target.is_none() {
            self.last_tick = Some(now);
            self.previous = None;
        }
        self.target = Some(target);
        true
    }

    /// The angle a frame at `now` has, from the one the camera has. The
    /// follow ends on its target, and where the camera did not make the
    /// step asked of it, a limit in its way.
    pub fn advance(&mut self, current: f64, now: f64, maximum_absolute_bearing: f64) -> f64 {
        let (Some(target), Some(half_life)) = (self.target, self.half_life) else { return current };
        let Some(last_tick) = self.last_tick.replace(now) else {
            self.previous = Some(current);
            self.previous_step_asked_for_progress = false;
            return current;
        };
        let delta_time = follow::clamped_delta_time(now - last_tick);
        if delta_time.is_nan() || delta_time <= 0.0 {
            return current;
        }
        let (is_stalled, should_snap) = match self.angle {
            Angle::Pitch => (self.previous.is_some_and(|previous| follow::pitch_is_stalled(current, previous, target)), follow::pitch_should_snap(current, target)),
            Angle::Bearing => (self.previous.is_some_and(|previous| follow::bearing_is_stalled(current, previous, target)), follow::bearing_should_snap(current, target)),
        };
        // A step that itself asked for less than the threshold is no
        // evidence of a stall: the first after a retarget spans only the
        // moment between a touch and its frame.
        if is_stalled && self.previous_step_asked_for_progress {
            self.cancel();
            return current;
        }
        if should_snap {
            self.cancel();
            return target;
        }
        let next = match self.angle {
            Angle::Pitch => follow::stepped_pitch(current, target, delta_time, half_life),
            Angle::Bearing => follow::stepped_bearing(current, target, delta_time, half_life, maximum_absolute_bearing),
        };
        self.previous = Some(current);
        self.previous_step_asked_for_progress = (next - current).abs() > follow::PROGRESS_THRESHOLD;
        next
    }

    pub fn cancel(&mut self) {
        self.target = None;
        self.last_tick = None;
        self.previous = None;
    }
}

fn clean(half_life: Option<f64>) -> Option<f64> {
    half_life.map(|half_life| if half_life.is_finite() { half_life.max(0.001) } else { 0.06 })
}

/// The camera's zoom followed over time rather than read, closing half of
/// what is left every half life. The camera's own zoom is the fact of the
/// frame, and the tiles and the camera's pose read it as it is. What
/// dresses the frame by the zoom, the air, reads this one, so a zoom that
/// jumps in a frame dresses it over a few. A camera set outright snaps it:
/// a jump across the world is not dressed as a flight.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnimatedZoom {
    value: Option<f64>,
    is_settling: bool,
    last_tick: Option<f64>,
}

impl AnimatedZoom {
    /// How close the zoom gets before it is the camera's: under anything a fade could show.
    const SETTLED_TOLERANCE: f64 = 0.001;

    /// Whether the zoom is still on its way to the camera's: the frames keep coming while it is.
    pub fn is_settling(&self) -> bool {
        self.is_settling
    }

    /// The next frame reads the camera's zoom as it is.
    pub fn snap(&mut self) {
        self.value = None;
        self.is_settling = false;
    }

    /// Moves the zoom toward the camera's to `now` and returns it.
    pub fn advance(&mut self, zoom: f64, now: f64, half_life: f64) -> f64 {
        let delta_time = self.last_tick.replace(now).map_or(0.0, |last| follow::clamped_delta_time(now - last));
        let remaining = zoom - self.value.unwrap_or(zoom);
        if half_life.is_nan() || half_life <= 0.0 || !zoom.is_finite() || remaining.abs() <= Self::SETTLED_TOLERANCE {
            self.value = Some(zoom);
            self.is_settling = false;
            return zoom;
        }
        let share = if delta_time > 0.0 { 1.0 - 0.5f64.powf(delta_time / half_life) } else { 0.0 };
        let next = zoom - remaining * (1.0 - share);
        self.is_settling = (zoom - next).abs() > Self::SETTLED_TOLERANCE;
        let value = if self.is_settling { next } else { zoom };
        self.value = Some(value);
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> CameraMotionSettings {
        CameraMotionSettings {
            maximum_absolute_bearing: None,
            globe_bearing_limit: None,
            globe_upright_pull: Some(GlobeUprightPullSettings { zoom_range: (3.0, 6.0), half_life: 0.2 }),
            zoom_anchor_factor: 1.0,
            pitch_follow: Some(0.06),
            bearing_follow: Some(0.06),
            animated_zoom_half_life: 0.15,
        }
    }

    fn state(zoom: f64) -> CameraState {
        CameraState { center_world_mercator: [0.5, 0.5], zoom, bearing: 0.0, pitch: 0.0 }
    }

    #[test]
    fn the_window_closes_as_the_globe_zooms_out() {
        let day = crate::settings::MapSettings::from_style_file(map_style_file::presets::DAY_FILE, "en").expect("the day file");
        let camera = CameraSettings { maximum_pitch: 1.0, minimum_pitch: 0.0, ..day.camera };
        let settings = settings();
        assert_eq!(settings.upright_window(&state(7.0), true, &camera), None);
        assert_eq!(settings.upright_window(&state(4.5), false, &camera), None);
        let half = settings.upright_window(&state(4.5), true, &camera).expect("a window");
        assert!((half.maximum_absolute_bearing - PI / 2.0).abs() < 1e-12);
        assert!((half.maximum_pitch - 0.5).abs() < 1e-12);
        let closed = settings.upright_window(&state(2.0), true, &camera).expect("a window");
        assert_eq!((closed.maximum_absolute_bearing, closed.maximum_pitch), (0.0, 0.0));
    }

    #[test]
    fn the_pull_halves_what_is_outside_the_window_and_lands_on_it() {
        let window = UprightWindow { maximum_absolute_bearing: 0.1, maximum_pitch: 0.2, half_life: 0.2 };
        let step = window.step(0.5, 0.6, 0.2);
        assert!((step.bearing - 0.3).abs() < 1e-12 && (step.pitch - 0.4).abs() < 1e-12 && step.is_pulling);
        let inside = window.step(-0.05, 0.1, 0.2);
        assert_eq!((inside.bearing, inside.pitch, inside.is_pulling), (-0.05, 0.1, false));
        let landed = window.step(0.1001, 0.2001, 0.2);
        assert_eq!((landed.bearing, landed.pitch, landed.is_pulling), (0.1, 0.2, false));
    }

    #[test]
    fn the_globes_bearing_opens_with_its_zoom() {
        let settings = CameraMotionSettings { globe_bearing_limit: Some(GlobeBearingLimit { minimum_absolute_bearing: 0.0, unlock_zoom: 4.0 }), maximum_absolute_bearing: Some(2.0), ..settings() };
        assert_eq!(settings.maximum_absolute_bearing_at(&state(2.0), true), Some(1.0));
        assert_eq!(settings.maximum_absolute_bearing_at(&state(2.0), false), Some(2.0));
    }

    #[test]
    fn a_follow_closes_on_its_target_and_ends_there() {
        let mut follow = AngleFollow::new(Angle::Pitch, Some(0.04));
        assert!(follow.retarget(1.0, 0.0));
        let mut pitch = 0.0;
        let first = follow.advance(pitch, 0.04, PI);
        assert!((first - 0.5).abs() < 1e-9);
        pitch = first;
        let mut now = 0.04;
        while follow.is_active() {
            now += 0.016;
            pitch = follow.advance(pitch, now, PI);
            assert!(now < 5.0, "the follow ends");
        }
        assert_eq!(pitch, 1.0);
    }

    #[test]
    fn a_follow_the_camera_refuses_ends() {
        let mut follow = AngleFollow::new(Angle::Pitch, Some(0.06));
        follow.retarget(1.0, 0.0);
        // The camera stays at 0.2 whatever is asked of it.
        follow.advance(0.2, 0.016, PI);
        follow.advance(0.2, 0.032, PI);
        assert!(!follow.is_active());
    }

    #[test]
    fn a_follow_that_is_off_takes_no_target() {
        let mut follow = AngleFollow::new(Angle::Bearing, None);
        assert!(!follow.retarget(1.0, 0.0));
        assert!(!follow.is_active());
    }

    #[test]
    fn the_animated_zoom_follows_and_snaps() {
        let mut zoom = AnimatedZoom::default();
        assert_eq!(zoom.advance(10.0, 0.0, 0.15), 10.0);
        // Steps of under the follow's longest frame.
        let mut now = 0.0;
        let mut value = 10.0;
        for _ in 0..5 {
            now += 0.03;
            value = zoom.advance(12.0, now, 0.15);
        }
        assert!((value - 11.0).abs() < 1e-9 && zoom.is_settling());
        zoom.snap();
        assert_eq!(zoom.advance(3.0, now + 0.016, 0.15), 3.0);
        assert!(!zoom.is_settling());
    }
}
