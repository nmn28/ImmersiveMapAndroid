// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The pins as a frame shows them (the web's
//! `pin-presentation-state-store.ts`, the Swift `PinPresentationStateStore`):
//! a pin whose coordinate changed glides to its new place along the great
//! circle, and a selected pin breathes.

use crate::screen::ProjectionBasis;
use std::collections::HashMap;
use std::f64::consts::PI;

use super::Pin;

/// A move's time by its length: a short hop is quick, and past
/// `SATURATION_DISTANCE_METERS` every move takes the longest time.
pub mod movement {
    pub const MINIMUM_DURATION: f64 = 0.14;
    pub const MAXIMUM_DURATION: f64 = 0.6;
    pub const SATURATION_DISTANCE_METERS: f64 = 250.0;
    pub const MINIMUM_ANIMATED_DISTANCE_METERS: f64 = 0.01;

    /// The seconds a move from `start` to `target` takes, zero for one too short to see.
    pub fn duration(start: [f64; 2], target: [f64; 2]) -> f64 {
        let distance = geodesic_distance_meters(start, target);
        if distance.is_nan() || distance <= MINIMUM_ANIMATED_DISTANCE_METERS {
            return 0.0;
        }
        let eased = (distance / SATURATION_DISTANCE_METERS).clamp(0.0, 1.0).powf(0.6);
        MINIMUM_DURATION + (MAXIMUM_DURATION - MINIMUM_DURATION) * eased
    }

    /// The coordinate `progress` of the way along the great circle.
    pub fn coordinate(start: [f64; 2], target: [f64; 2], progress: f64) -> [f64; 2] {
        let clamped = progress.clamp(0.0, 1.0);
        if clamped.is_nan() || clamped <= 0.0 {
            return start;
        }
        if clamped.is_nan() || clamped >= 1.0 {
            return target;
        }
        let (from, to) = (unit_vector(start), unit_vector(target));
        let dot = ((from[0] * to[0] + from[1] * to[1] + from[2] * to[2]) as f32 as f64).clamp(-1.0, 1.0);
        let mixed = |a: f64, b: f64| [0, 1, 2].map(|axis| from[axis] * a + to[axis] * b);
        // Nearly the same point: a straight blend, where the great circle's weights lose their precision.
        if dot > 0.9995 {
            return coordinate_of(mixed(1.0 - clamped, clamped));
        }
        // Opposite points have no one great circle between them.
        if dot < -0.9995 {
            return fallback_coordinate(start, target, clamped);
        }
        let angle = dot.acos();
        let sin_angle = angle.sin();
        if sin_angle.is_nan() || sin_angle <= f64::MIN_POSITIVE {
            return target;
        }
        coordinate_of(mixed(((1.0 - clamped) * angle).sin() / sin_angle, (clamped * angle).sin() / sin_angle))
    }

    /// Fast at first, slowing into its place.
    pub fn eased_progress(raw: f64) -> f64 {
        let inverse = 1.0 - raw.clamp(0.0, 1.0);
        1.0 - inverse * inverse * inverse
    }

    fn geodesic_distance_meters(start: [f64; 2], target: [f64; 2]) -> f64 {
        let (latitude1, latitude2) = (start[0].to_radians(), target[0].to_radians());
        let sin_latitude = ((latitude2 - latitude1) * 0.5).sin();
        let sin_longitude = ((target[1] - start[1]).to_radians() * 0.5).sin();
        let a = sin_latitude * sin_latitude + latitude1.cos() * latitude2.cos() * sin_longitude * sin_longitude;
        6_371_000.0 * 2.0 * a.sqrt().atan2((1.0 - a).max(0.0).sqrt())
    }

    fn unit_vector([latitude, longitude]: [f64; 2]) -> [f64; 3] {
        let (latitude, longitude) = (latitude.to_radians(), longitude.to_radians());
        [latitude.cos() * longitude.cos(), latitude.cos() * longitude.sin(), latitude.sin()]
    }

    fn coordinate_of(vector: [f64; 3]) -> [f64; 2] {
        let length = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
        let [x, y, z] = vector.map(|value| value / length);
        [z.atan2((x * x + y * y).sqrt()).to_degrees(), y.atan2(x).to_degrees()]
    }

    fn fallback_coordinate(start: [f64; 2], target: [f64; 2], progress: f64) -> [f64; 2] {
        let mut delta = normalized_longitude(target[1]) - normalized_longitude(start[1]);
        if delta > 180.0 {
            delta -= 360.0;
        } else if delta < -180.0 {
            delta += 360.0;
        }
        [start[0] + (target[0] - start[0]) * progress, normalized_longitude(start[1] + delta * progress)]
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
}

/// A selected pin's breath: it narrows and shortens in turn.
pub mod breath {
    use super::*;

    pub const CYCLE_DURATION: f64 = 0.9;
    pub const ENTRY_DURATION: f64 = 0.18;
    pub const MINIMUM_SCALE: f64 = 0.94;

    /// The pin's width and height, in its own, `elapsed` seconds after it was selected.
    pub fn squash_scale(elapsed: f64) -> [f32; 2] {
        let phase = elapsed.rem_euclid(CYCLE_DURATION) / CYCLE_DURATION * 2.0 * PI - PI / 2.0;
        let horizontal_share = 0.5 * (1.0 + phase.sin());
        // The breath comes in over its entry, so a tap does not jolt the pin.
        let entry = 0.5 - 0.5 * ((elapsed / ENTRY_DURATION).clamp(0.0, 1.0) * PI).cos();
        let amplitude = (1.0 - MINIMUM_SCALE) * entry;
        [(1.0 - amplitude * horizontal_share) as f32, (1.0 - amplitude * (1.0 - horizontal_share)) as f32]
    }
}

/// A pin as one frame shows it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PresentedPin {
    /// Its place in the store's pins.
    pub index: usize,
    pub squash_scale: [f32; 2],
    /// Its rank among the pins by priority, then id: a later one draws over an earlier.
    pub draw_order: u32,
    pub basis: ProjectionBasis,
}

struct Move {
    start: [f64; 2],
    target: [f64; 2],
    start_time: f64,
    duration: f64,
}

struct Entry {
    pin: Pin,
    displayed: [f64; 2],
    basis: ProjectionBasis,
    movement: Option<Move>,
    selected_at: Option<f64>,
    draw_order: u32,
}

impl Entry {
    fn new(pin: Pin, time: f64) -> Entry {
        let displayed = [pin.latitude, pin.longitude];
        Entry { selected_at: pin.is_selected.then_some(time), basis: ProjectionBasis::new(displayed), displayed, pin, movement: None, draw_order: 0 }
    }

    fn show_at(&mut self, coordinate: [f64; 2]) {
        if coordinate != self.displayed {
            self.displayed = coordinate;
            self.basis = ProjectionBasis::new(coordinate);
        }
    }

    /// Moves the pin along its way to `time`, and ends a move that has arrived.
    fn advance(&mut self, time: f64) {
        let Some(movement) = &self.movement else { return };
        if time >= movement.start_time + movement.duration {
            let target = movement.target;
            self.movement = None;
            self.show_at(target);
        } else {
            let progress = movement::eased_progress((time - movement.start_time) / movement.duration);
            let coordinate = movement::coordinate(movement.start, movement.target, progress);
            self.show_at(coordinate);
        }
    }

    fn update(&mut self, pin: Pin, time: f64) {
        let target = [pin.latitude, pin.longitude];
        if target != [self.pin.latitude, self.pin.longitude] {
            // From where the pin is shown now, which a move under way has not finished.
            self.advance(time);
            let duration = movement::duration(self.displayed, target);
            self.movement = (duration > 0.0).then_some(Move { start: self.displayed, target, start_time: time, duration });
            if duration == 0.0 {
                self.show_at(target);
            }
        }
        if self.pin.is_selected != pin.is_selected || (pin.is_selected && self.selected_at.is_none()) {
            self.selected_at = pin.is_selected.then_some(time);
        }
        self.pin = pin;
    }

    fn is_animating(&self) -> bool {
        self.movement.is_some() || self.pin.is_selected
    }
}

/// The map's pins and where each is shown.
#[derive(Default)]
pub struct PinPresentation {
    /// By id.
    entries: Vec<Entry>,
    is_animating: bool,
}

impl PinPresentation {
    /// Takes the app's pins as they are now. A pin kept from before glides to a new coordinate.
    pub fn apply(&mut self, pins: Vec<Pin>, time: f64) {
        let mut previous: HashMap<u64, Entry> = std::mem::take(&mut self.entries).into_iter().map(|entry| (entry.pin.id, entry)).collect();
        let mut pins = pins;
        pins.sort_by_key(|pin| pin.id);
        pins.dedup_by_key(|pin| pin.id);
        self.entries = pins
            .into_iter()
            .map(|pin| match previous.remove(&pin.id) {
                Some(mut entry) => {
                    entry.update(pin, time);
                    entry
                }
                None => Entry::new(pin, time),
            })
            .collect();
        let mut ranked: Vec<usize> = (0..self.entries.len()).collect();
        ranked.sort_by_key(|&index| (self.entries[index].pin.draw_priority, self.entries[index].pin.id));
        for (rank, index) in ranked.into_iter().enumerate() {
            self.entries[index].draw_order = rank as u32;
        }
        self.is_animating = self.entries.iter().any(Entry::is_animating);
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn pin(&self, index: usize) -> &Pin {
        &self.entries[index].pin
    }

    /// Whether a pin moves or breathes: the frames keep coming.
    pub fn is_animating(&self) -> bool {
        self.is_animating
    }

    /// The pins at `time`, by id.
    pub fn presented(&mut self, time: f64, out: &mut Vec<PresentedPin>) {
        out.clear();
        let mut animating = false;
        for (index, entry) in self.entries.iter_mut().enumerate() {
            entry.advance(time);
            let squash_scale = match entry.selected_at {
                Some(since) if entry.pin.is_selected => breath::squash_scale(time - since),
                _ => [1.0, 1.0],
            };
            animating |= entry.is_animating();
            out.push(PresentedPin { index, squash_scale, draw_order: entry.draw_order, basis: entry.basis });
        }
        self.is_animating = animating;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pin(id: u64, latitude: f64, longitude: f64) -> Pin {
        Pin { id, latitude, longitude, ..Pin::default() }
    }

    #[test]
    fn a_move_is_quick_when_short_and_never_longer_than_its_limit() {
        assert_eq!(movement::duration([55.0, 37.0], [55.0, 37.0]), 0.0);
        let hop = movement::duration([55.0, 37.0], [55.0001, 37.0]);
        assert!(hop > movement::MINIMUM_DURATION && hop < movement::MAXIMUM_DURATION, "{hop}");
        assert_eq!(movement::duration([55.0, 37.0], [56.0, 37.0]), movement::MAXIMUM_DURATION);
    }

    #[test]
    fn a_move_follows_the_great_circle() {
        let (start, target) = ([0.0, 0.0], [0.0, 90.0]);
        let middle = movement::coordinate(start, target, 0.5);
        assert!(middle[0].abs() < 1e-9 && (middle[1] - 45.0).abs() < 1e-9, "{middle:?}");
        assert_eq!(movement::coordinate(start, target, 0.0), start);
        assert_eq!(movement::coordinate(start, target, 1.0), target);
        // Over the pole, not along the parallel.
        let over = movement::coordinate([60.0, 0.0], [60.0, 180.0], 0.5);
        assert!((over[0] - 90.0).abs() < 1e-6, "{over:?}");
    }

    #[test]
    fn a_selected_pin_breathes_within_its_bounds() {
        assert_eq!(breath::squash_scale(0.0), [1.0, 1.0]);
        for step in 0..200 {
            let [x, y] = breath::squash_scale(step as f64 * 0.01);
            assert!((breath::MINIMUM_SCALE as f32..=1.0).contains(&x) && (breath::MINIMUM_SCALE as f32..=1.0).contains(&y), "{x} {y}");
        }
        // A quarter of a cycle in, past the entry: as narrow as it gets.
        let [x, _] = breath::squash_scale(breath::CYCLE_DURATION * 0.5);
        assert!((x - breath::MINIMUM_SCALE as f32).abs() < 1e-6, "{x}");
    }

    #[test]
    fn a_pin_glides_to_its_new_coordinate_and_stops() {
        let mut presentation = PinPresentation::default();
        let mut shown = Vec::new();
        presentation.apply(vec![pin(7, 55.0, 37.0)], 0.0);
        assert!(!presentation.is_animating());
        presentation.apply(vec![pin(7, 56.0, 37.0)], 1.0);
        assert!(presentation.is_animating());
        presentation.presented(1.0 + movement::MAXIMUM_DURATION * 0.5, &mut shown);
        let on_the_way = shown[0].basis.mercator_y;
        assert!(on_the_way > ProjectionBasis::new([55.0, 37.0]).mercator_y && on_the_way < ProjectionBasis::new([56.0, 37.0]).mercator_y);
        presentation.presented(1.0 + movement::MAXIMUM_DURATION, &mut shown);
        assert_eq!(shown[0].basis, ProjectionBasis::new([56.0, 37.0]));
        assert!(!presentation.is_animating());
    }

    #[test]
    fn the_pins_draw_by_priority_then_id() {
        let mut presentation = PinPresentation::default();
        presentation.apply(vec![Pin { draw_priority: 5, ..pin(1, 0.0, 0.0) }, pin(3, 0.0, 0.0), pin(2, 0.0, 0.0)], 0.0);
        let mut shown = Vec::new();
        presentation.presented(0.0, &mut shown);
        let order: Vec<(u64, u32)> = shown.iter().map(|shown| (presentation.pin(shown.index).id, shown.draw_order)).collect();
        assert_eq!(order, [(1, 2), (2, 0), (3, 1)]);
    }
}
