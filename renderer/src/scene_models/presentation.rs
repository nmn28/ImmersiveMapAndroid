// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where each scene model is shown at a frame's time (the Swift engine's
//! `SceneModelPresentationStateStore`). A model whose coordinate changes
//! glides to the new one along the great circle, for a time its distance
//! gives. Its heading, pitch, roll, scale and altitude ease together over
//! the seconds the app names, the orientation the short way round. A model
//! sent along a path is the path's for the flight: its coordinate, its
//! altitude and, when asked, its heading and pitch are sampled from the
//! path every frame, and how the flight ended is reported once.

use std::collections::HashMap;

use super::math::{self, Quaternion};
use crate::camera_follow::{PathCurve, PathMetrics};
use crate::pins::presentation::movement;
use crate::screen::ProjectionBasis;

/// A model of the app's (`ImmersiveMapSceneModel`).
#[derive(Debug, Clone, PartialEq)]
pub struct SceneModel {
    pub id: u64,
    /// The mesh it draws, as the engine's `ModelFiles` reads it: a path of a glTF, a GLB or an OBJ.
    pub source: String,
    pub latitude: f64,
    pub longitude: f64,
    /// The height of the model's origin over the map's surface, metres.
    pub altitude_meters: f64,
    /// Clockwise from north, degrees.
    pub heading_degrees: f64,
    /// About the model's east, nose up, degrees.
    pub pitch_degrees: f64,
    /// About the model's forward axis, degrees.
    pub roll_degrees: f64,
    pub scale: f64,
    /// The metres the mesh's longest edge spans, before `scale`: `None` draws a mesh unit as a metre.
    pub fit_diameter_meters: Option<f64>,
    /// Whether what of the model is below the ground shows in a pit of its outline.
    pub cuts_into_ground: bool,
}

impl SceneModel {
    fn coordinate(&self) -> [f64; 2] {
        [self.latitude, self.longitude]
    }

    fn orientation(&self) -> Quaternion {
        math::orientation_quaternion(self.heading_degrees, self.pitch_degrees, self.roll_degrees)
    }
}

/// A flight of a model along a path (`SceneModelPathAnimationRequest`).
#[derive(Debug, Clone, PartialEq)]
pub struct PathAnimation {
    /// The waypoints' latitudes and longitudes, degrees.
    pub waypoints: Vec<[f64; 2]>,
    /// The altitude all the way, and how much more at the middle of it, metres.
    pub base_altitude_meters: f64,
    pub peak_altitude_meters: f64,
    pub duration: f64,
    pub curve: PathCurve,
    /// Whether the model turns to the path's course, and noses up and down its climb.
    pub applies_heading: bool,
    pub applies_pitch: bool,
    /// What tells the flight from the ones asked for before it.
    pub generation: u64,
}

impl PathAnimation {
    /// Where a flight along the path leaves its model: the latitude,
    /// longitude, altitude, heading and pitch at the path's end. What the
    /// app's own description of the model takes when the flight is asked
    /// for, so the model settles into it. Nothing for a path with no way to go.
    pub fn end(waypoints: &[[f64; 2]], base_altitude_meters: f64, peak_altitude_meters: f64) -> Option<[f64; 5]> {
        let metrics = PathMetrics::new(waypoints)?;
        let path = PathAnimation { waypoints: Vec::new(), base_altitude_meters, peak_altitude_meters, duration: 0.0, curve: PathCurve::Linear, applies_heading: true, applies_pitch: true, generation: 0 };
        let [latitude, longitude] = metrics.coordinate(1.0);
        Some([latitude, longitude, path.altitude(1.0), metrics.heading_degrees(1.0), metrics.pitch_degrees(1.0, |fraction| path.altitude(fraction))])
    }

    fn altitude(&self, fraction: f64) -> f64 {
        if self.peak_altitude_meters == 0.0 { self.base_altitude_meters } else { self.base_altitude_meters + self.peak_altitude_meters * (std::f64::consts::PI * fraction.clamp(0.0, 1.0)).sin() }
    }
}

/// How a flight along a path ended, and where it left the model (`SceneModelPathAnimationResult`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathResult {
    pub id: u64,
    pub generation: u64,
    /// True for a flight that reached the path's end, false for one cancelled on the way.
    pub finished: bool,
    pub latitude: f64,
    pub longitude: f64,
    pub altitude_meters: f64,
    pub heading_degrees: f64,
    pub pitch_degrees: f64,
}

/// A model as a frame shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct Presented {
    pub id: u64,
    /// Its place among the store's sources (`ScenePresentation::source`).
    pub entry: usize,
    pub coordinate: [f64; 2],
    pub basis: ProjectionBasis,
    pub placed: math::Placed,
    pub cuts_into_ground: bool,
}

struct Move {
    start: [f64; 2],
    target: [f64; 2],
    start_time: f64,
    duration: f64,
}

struct Turn {
    start: (Quaternion, f64, f64),
    target: (Quaternion, f64, f64),
    start_time: f64,
    duration: f64,
}

struct Flight {
    request: PathAnimation,
    metrics: PathMetrics,
    start_time: f64,
}

struct Entry {
    model: SceneModel,
    coordinate: [f64; 2],
    basis: ProjectionBasis,
    orientation: Quaternion,
    scale: f64,
    altitude: f64,
    movement: Option<Move>,
    turn: Option<Turn>,
    flight: Option<Flight>,
    result: Option<PathResult>,
}

impl Entry {
    fn new(model: SceneModel) -> Entry {
        let coordinate = model.coordinate();
        Entry { coordinate, basis: ProjectionBasis::new(coordinate), orientation: model.orientation(), scale: model.scale, altitude: model.altitude_meters, model, movement: None, turn: None, flight: None, result: None }
    }

    fn show_at(&mut self, coordinate: [f64; 2]) {
        if coordinate != self.coordinate {
            self.coordinate = coordinate;
            self.basis = ProjectionBasis::new(coordinate);
        }
    }

    /// Moves what is shown to `time`.
    fn advance(&mut self, time: f64) {
        if let Some(movement) = &self.movement {
            let (target, finished) = (movement.target, time >= movement.start_time + movement.duration);
            let progress = movement::eased_progress((time - movement.start_time) / movement.duration);
            let coordinate = if finished { target } else { movement::coordinate(movement.start, target, progress) };
            self.show_at(coordinate);
            if finished {
                self.movement = None;
            }
        }
        if let Some(turn) = &self.turn {
            let finished = time >= turn.start_time + turn.duration;
            let progress = if finished { 1.0 } else { movement::eased_progress((time - turn.start_time) / turn.duration).clamp(0.0, 1.0) };
            self.orientation = math::slerp(turn.start.0, turn.target.0, progress);
            self.scale = turn.start.1 + (turn.target.1 - turn.start.1) * progress;
            self.altitude = turn.start.2 + (turn.target.2 - turn.start.2) * progress;
            if finished {
                self.turn = None;
            }
        }
        if let Some(flight) = &self.flight {
            let request = &flight.request;
            let fraction = request.curve.fraction(time - flight.start_time, request.duration);
            let heading = if request.applies_heading { flight.metrics.heading_degrees(fraction) } else { self.model.heading_degrees };
            let pitch = if request.applies_pitch { flight.metrics.pitch_degrees(fraction, |fraction| request.altitude(fraction)) } else { self.model.pitch_degrees };
            let (coordinate, generation, finished) = (flight.metrics.coordinate(fraction), request.generation, time >= flight.start_time + request.duration);
            self.altitude = request.altitude(fraction);
            self.orientation = math::orientation_quaternion(heading, pitch, self.model.roll_degrees);
            self.show_at(coordinate);
            if finished {
                self.flight = None;
                self.record(generation, true);
            }
        }
    }

    fn record(&mut self, generation: u64, finished: bool) {
        let [heading_degrees, pitch_degrees, _] = math::orientation_angles(self.orientation);
        self.result = Some(PathResult { id: self.model.id, generation, finished, latitude: self.coordinate[0], longitude: self.coordinate[1], altitude_meters: self.altitude, heading_degrees, pitch_degrees });
    }

    fn update(&mut self, mut model: SceneModel, turn_duration: f64, flight: Option<PathAnimation>, cancels_flight: bool, time: f64) {
        // What a path owns of the model is the path's until it ends: the app's values for it wait.
        let mut owned: Option<(bool, bool)> = None;
        if cancels_flight && self.flight.is_some() {
            // A flight that ends at this very time has finished.
            self.advance(time);
            if let Some(cancelled) = self.flight.take() {
                self.record(cancelled.request.generation, false);
                // The model stays where the flight left it.
                let [heading, pitch, roll] = math::orientation_angles(self.orientation);
                (self.model.latitude, self.model.longitude, self.model.altitude_meters) = (self.coordinate[0], self.coordinate[1], self.altitude);
                (self.model.heading_degrees, self.model.pitch_degrees, self.model.roll_degrees) = (heading, pitch, roll);
                owned = Some((cancelled.request.applies_heading, cancelled.request.applies_pitch));
            }
        }
        if let Some(active) = &self.flight {
            owned = Some((active.request.applies_heading, active.request.applies_pitch));
        }
        if let Some(request) = flight {
            self.advance(time);
            (self.movement, self.turn, self.result) = (None, None, None);
            // A path that goes nowhere flies nothing, and is reported as one that did not finish.
            match PathMetrics::new(&request.waypoints) {
                Some(metrics) => self.flight = Some(Flight { metrics, start_time: time, request: PathAnimation { duration: request.duration.max(0.0), ..request } }),
                None => self.record(request.generation, false),
            }
            owned = None;
        }
        if let Some((heading, pitch)) = owned {
            (model.latitude, model.longitude, model.altitude_meters) = (self.model.latitude, self.model.longitude, self.model.altitude_meters);
            if heading {
                model.heading_degrees = self.model.heading_degrees;
            }
            if pitch {
                model.pitch_degrees = self.model.pitch_degrees;
            }
        }
        let previous = &self.model;
        let moved = previous.coordinate() != model.coordinate();
        let turned = previous.heading_degrees != model.heading_degrees || previous.pitch_degrees != model.pitch_degrees || previous.roll_degrees != model.roll_degrees || previous.scale != model.scale || previous.altitude_meters != model.altitude_meters;
        if moved || turned {
            self.advance(time);
        }
        if moved && self.flight.is_none() {
            let duration = movement::duration(self.coordinate, model.coordinate());
            self.movement = (duration > 0.0).then_some(Move { start: self.coordinate, target: model.coordinate(), start_time: time, duration });
            if duration == 0.0 {
                self.show_at(model.coordinate());
            }
        }
        if turned {
            let target = (model.orientation(), model.scale, model.altitude_meters);
            if turn_duration > 0.0 {
                self.turn = Some(Turn { start: (self.orientation, self.scale, self.altitude), target, start_time: time, duration: turn_duration });
            } else {
                self.turn = None;
                (self.orientation, self.scale, self.altitude) = target;
            }
        }
        self.model = model;
    }

    fn is_animating(&self) -> bool {
        self.movement.is_some() || self.turn.is_some() || self.flight.is_some()
    }

    fn presented(&self, entry: usize) -> Presented {
        let placed = math::Placed { orientation: self.orientation, scale: self.scale, altitude_meters: self.altitude, fit_diameter_meters: self.model.fit_diameter_meters };
        Presented { id: self.model.id, entry, coordinate: self.coordinate, basis: self.basis, placed, cuts_into_ground: self.model.cuts_into_ground }
    }
}

/// The app's models and where each is shown.
#[derive(Default)]
pub struct ScenePresentation {
    /// By id.
    entries: Vec<Entry>,
    presented: Vec<Presented>,
    /// The entries that move.
    animating: Vec<usize>,
    results: Vec<PathResult>,
    /// Counts every set of models taken: what tells a frame the models are others.
    version: u64,
}

impl ScenePresentation {
    /// Takes the app's models as they are now, all of them. A model kept
    /// from before glides to a new coordinate and eases to a new transform
    /// over the seconds `turn_durations` names for it, a model with a
    /// flight in `flights` starts along its path, and the flights of
    /// `cancelled` end where they are.
    pub fn apply(&mut self, mut models: Vec<SceneModel>, turn_durations: &HashMap<u64, f64>, mut flights: HashMap<u64, PathAnimation>, cancelled: &[u64], time: f64) {
        let mut previous: HashMap<u64, Entry> = std::mem::take(&mut self.entries).into_iter().map(|entry| (entry.model.id, entry)).collect();
        models.sort_by_key(|model| model.id);
        models.dedup_by_key(|model| model.id);
        self.entries = models
            .into_iter()
            .map(|model| {
                let (id, flight) = (model.id, flights.remove(&model.id));
                match previous.remove(&id) {
                    Some(mut entry) => {
                        entry.update(model, turn_durations.get(&id).copied().unwrap_or(0.0), flight, cancelled.contains(&id), time);
                        entry
                    }
                    None => {
                        let mut entry = Entry::new(model.clone());
                        if flight.is_some() {
                            entry.update(model, 0.0, flight, false, time);
                        }
                        entry
                    }
                }
            })
            .collect();
        self.presented.clear();
        self.animating.clear();
        for index in 0..self.entries.len() {
            self.entries[index].advance(time);
            self.results.extend(self.entries[index].result.take());
            self.presented.push(self.entries[index].presented(index));
            if self.entries[index].is_animating() {
                self.animating.push(index);
            }
        }
        self.version += 1;
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    /// Whether a model moves: the frames keep coming.
    pub fn is_animating(&self) -> bool {
        !self.animating.is_empty()
    }

    /// The mesh a presented model draws.
    pub fn source(&self, entry: usize) -> &str {
        &self.entries[entry].model.source
    }

    /// Whether the map has a model of `id`.
    pub fn contains(&self, id: u64) -> bool {
        self.entries.binary_search_by_key(&id, |entry| entry.model.id).is_ok()
    }

    /// The models at `time`, by id.
    pub fn presented(&mut self, time: f64) -> &[Presented] {
        self.advance(time);
        &self.presented
    }

    /// The models as the last `advance` left them, by id.
    pub fn shown(&self) -> &[Presented] {
        &self.presented
    }

    /// Moves the models to `time`. Only the ones that move are worked out again.
    pub fn advance(&mut self, time: f64) {
        let mut still = 0;
        for at in 0..self.animating.len() {
            let index = self.animating[at];
            self.entries[index].advance(time);
            self.results.extend(self.entries[index].result.take());
            self.presented[index] = self.entries[index].presented(index);
            if self.entries[index].is_animating() {
                self.animating[still] = index;
                still += 1;
            }
        }
        self.animating.truncate(still);
    }

    /// The flights that ended since the last call, each told once.
    pub fn take_path_results(&mut self) -> Vec<PathResult> {
        std::mem::take(&mut self.results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(id: u64, latitude: f64, longitude: f64) -> SceneModel {
        SceneModel { id, source: "tower.gltf".to_owned(), latitude, longitude, altitude_meters: 0.0, heading_degrees: 0.0, pitch_degrees: 0.0, roll_degrees: 0.0, scale: 1.0, fit_diameter_meters: None, cuts_into_ground: false }
    }

    fn applied(store: &mut ScenePresentation, models: Vec<SceneModel>, time: f64) {
        store.apply(models, &HashMap::new(), HashMap::new(), &[], time);
    }

    #[test]
    fn a_new_model_stands_at_once_and_a_moved_one_glides() {
        let mut store = ScenePresentation::default();
        applied(&mut store, vec![model(2, 55.75, 37.62), model(1, 55.76, 37.6)], 0.0);
        assert!(!store.is_animating());
        assert_eq!(store.presented(0.0).iter().map(|model| model.id).collect::<Vec<_>>(), [1, 2], "by id");
        assert!(store.contains(2) && !store.contains(3));

        applied(&mut store, vec![model(1, 55.76, 37.6), model(2, 55.752, 37.62)], 1.0);
        assert!(store.is_animating());
        let on_the_way = store.presented(1.1)[1].coordinate[0];
        assert!(on_the_way > 55.75 && on_the_way < 55.752, "{on_the_way}");
        let arrived = store.presented(3.0)[1].coordinate;
        assert_eq!(arrived, [55.752, 37.62]);
        assert!(!store.is_animating());
        // A model that is not among the new ones is gone.
        applied(&mut store, vec![model(2, 55.752, 37.62)], 4.0);
        assert_eq!(store.presented(4.0).len(), 1);
    }

    #[test]
    fn a_transform_eases_over_the_seconds_named_and_snaps_with_none() {
        let mut store = ScenePresentation::default();
        applied(&mut store, vec![model(1, 55.75, 37.62)], 0.0);
        let turned = SceneModel { heading_degrees: 90.0, scale: 3.0, altitude_meters: 100.0, ..model(1, 55.75, 37.62) };
        store.apply(vec![turned.clone()], &HashMap::from([(1, 1.0)]), HashMap::new(), &[], 10.0);
        assert!(store.is_animating());
        let half = store.presented(10.5)[0].placed;
        let [heading, ..] = math::orientation_angles(half.orientation);
        assert!(heading > 0.0 && heading < 90.0 && half.scale > 1.0 && half.scale < 3.0 && half.altitude_meters > 0.0, "{half:?}");
        let done = store.presented(11.0)[0].placed;
        assert_eq!((done.scale, done.altitude_meters), (3.0, 100.0));
        assert!(!store.is_animating());
        // With no duration the change is taken as it is.
        applied(&mut store, vec![SceneModel { scale: 5.0, ..turned }], 12.0);
        assert_eq!(store.presented(12.0)[0].placed.scale, 5.0);
        assert!(!store.is_animating());
    }

    fn flight(generation: u64, duration: f64) -> PathAnimation {
        PathAnimation { waypoints: vec![[55.75, 37.6], [55.75, 37.7]], base_altitude_meters: 50.0, peak_altitude_meters: 200.0, duration, curve: PathCurve::Linear, applies_heading: true, applies_pitch: true, generation }
    }

    #[test]
    fn a_flight_owns_the_model_and_reports_its_end_once() {
        let mut store = ScenePresentation::default();
        // The descriptor is at the path's end already, as the controller leaves it.
        let landed = SceneModel { altitude_meters: 50.0, ..model(7, 55.75, 37.7) };
        store.apply(vec![landed.clone()], &HashMap::new(), HashMap::from([(7, flight(3, 10.0))]), &[], 0.0);
        assert!(store.is_animating());
        let start = store.presented(0.0)[0].clone();
        assert!((start.coordinate[1] - 37.6).abs() < 1e-9 && (start.placed.altitude_meters - 50.0).abs() < 1e-9, "at the path's start: {start:?}");
        let middle = store.presented(5.0)[0].clone();
        assert!((middle.coordinate[1] - 37.65).abs() < 1e-3 && (middle.placed.altitude_meters - 250.0).abs() < 1e-6);
        let [heading, pitch, _] = math::orientation_angles(store.presented(2.0)[0].placed.orientation);
        assert!((heading - 90.0).abs() < 1.0 && pitch > 0.0, "east and climbing: {heading} {pitch}");
        assert!(store.take_path_results().is_empty());
        // The app's own coordinate waits while the path has the model.
        applied(&mut store, vec![SceneModel { latitude: 10.0, ..landed.clone() }], 6.0);
        assert!((store.presented(6.0)[0].coordinate[0] - 55.75).abs() < 1e-3);
        store.presented(10.0);
        let results = store.take_path_results();
        assert_eq!(results.len(), 1);
        assert!(results[0].finished && results[0].generation == 3 && (results[0].longitude - 37.7).abs() < 1e-9, "{results:?}");
        assert!(store.take_path_results().is_empty() && !store.is_animating());
    }

    #[test]
    fn a_cancelled_flight_leaves_the_model_where_it_was() {
        let mut store = ScenePresentation::default();
        let landed = SceneModel { altitude_meters: 50.0, ..model(7, 55.75, 37.7) };
        store.apply(vec![landed.clone()], &HashMap::new(), HashMap::from([(7, flight(1, 10.0))]), &[], 0.0);
        store.apply(vec![landed.clone()], &HashMap::new(), HashMap::new(), &[7], 5.0);
        let results = store.take_path_results();
        assert_eq!(results.len(), 1);
        assert!(!results[0].finished && (results[0].longitude - 37.65).abs() < 1e-3, "{results:?}");
        assert!((store.presented(9.0)[0].coordinate[1] - 37.65).abs() < 1e-3, "it stays");
        // A path that goes nowhere is told as unfinished at once.
        let nowhere = PathAnimation { waypoints: vec![[1.0, 1.0]], ..flight(2, 1.0) };
        store.apply(vec![landed], &HashMap::new(), HashMap::from([(7, nowhere)]), &[], 10.0);
        assert_eq!(store.take_path_results().iter().map(|result| (result.generation, result.finished)).collect::<Vec<_>>(), [(2, false)]);
    }
}
