// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What the country around the point the camera looks at is like, read off
//! the frame's relief (the Swift `GroundReliefSurroundings` and
//! `ImmersiveMapTerrainSurroundings`): mountains or a plain, once a frame
//! while the frame is on the terrain.
//!
//! The heights are read on the CPU from the camera's own terrain map
//! (`GroundReliefFrame::camera_terrain_zoom`, bilinear and continuous in the
//! camera's place), at the centre and on two rings around it, a few dozen
//! lookups: nothing of the GPU, no readback, no latency. The sample is taken
//! again only when the point has moved a share of the radius, the terrain in
//! has changed or the radius was set, and the smoothing runs every frame
//! from the last sample.

use crate::relief::frame::GroundReliefFrame;
use crate::relief::settings::TerrainSurroundingsSettings;

/// Mountains or a plain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerrainSurroundingsKind {
    Plain,
    Mountains,
}

/// What the country around the point the camera looks at is like (the
/// Swift `ImmersiveMapTerrainSurroundings`), `None` while the map is off
/// the terrain. The reading is the span of the terrain's heights, its
/// highest less its lowest, over a disc of `sample_radius_metres` around
/// the point, smoothed over time (`smoothing_half_life`) so a pan does not
/// flicker it. `mountainousness` places the span between the settings' two
/// thresholds, and `kind` is a switch over the same thresholds with the
/// band between them as its hysteresis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainSurroundings {
    pub kind: TerrainSurroundingsKind,
    /// 0 on a plain and 1 in the mountains, linear between the two thresholds.
    pub mountainousness: f32,
    /// The span of the heights over the disc, in metres, as smoothed.
    pub height_span_metres: f32,
    /// The terrain under the point the camera looks at, in metres over the
    /// sea: the height the relief is drawn from (the frame's datum).
    pub ground_metres: f32,
}

/// Points on the outer ring, at the radius, and on the inner ring, at half
/// of it. Enough to meet a ridge or a valley that crosses the disc whichever
/// way it runs, cheap enough to take again on every move.
pub const OUTER_RING_COUNT: usize = 16;
pub const INNER_RING_COUNT: usize = 8;
/// How far the point moves, as a share of the radius, before the disc is sampled again.
pub const RESAMPLE_SHARE: f64 = 0.02;

/// The frame's own reading, kept by the map across frames for the
/// smoothing and the hysteresis.
#[derive(Debug, Default)]
pub struct GroundReliefSurroundings {
    smoothed_span_metres: Option<f32>,
    kind: Option<TerrainSurroundingsKind>,
    sampled_span_metres: Option<f32>,
    sampled_centre: Option<[f64; 2]>,
    sampled_version: Option<u64>,
    sampled_radius_metres: Option<f32>,
}

impl GroundReliefSurroundings {
    /// The reading for this frame, `None` off the terrain, and `None` while
    /// the terrain under the point is still on its way the first time. Off
    /// the terrain the smoothing and the kind are dropped, so a relief that
    /// rises again starts from what it finds, not from where it left off.
    pub fn update<X>(&mut self, relief: &GroundReliefFrame<'_, X>, center_world_mercator: [f64; 2], settings: &TerrainSurroundingsSettings, delta_time: f64) -> Option<TerrainSurroundings> {
        let terrain_zoom = relief.camera_terrain_zoom();
        let read = |point: [f64; 2]| relief.elevation(point, terrain_zoom).map(|metres| metres as f32);
        self.update_reading(relief.is_active, relief.version(), relief.datum_metres as f32, center_world_mercator, settings, delta_time, read)
    }

    /// `update` with the frame's values and its heights as `read` answers them.
    #[allow(clippy::too_many_arguments)]
    pub fn update_reading(&mut self, is_active: bool, version: u64, datum_metres: f32, center_world_mercator: [f64; 2], settings: &TerrainSurroundingsSettings, delta_time: f64, read: impl Fn([f64; 2]) -> Option<f32>) -> Option<TerrainSurroundings> {
        if !is_active {
            self.reset();
            return None;
        }
        self.sample(version, center_world_mercator, settings, read);
        let sampled = self.sampled_span_metres?;
        let smoothed = match self.smoothed_span_metres {
            Some(previous) => previous + (sampled - previous) * smoothing_share(delta_time, settings.smoothing_half_life),
            None => sampled,
        };
        self.smoothed_span_metres = Some(smoothed);
        let kind = kind(self.kind, smoothed, settings);
        self.kind = Some(kind);
        // Rounded so a reading that moves by less than the app can see
        // compares equal to the last one and is not reported again.
        Some(TerrainSurroundings { kind, mountainousness: (mountainousness(smoothed, settings) * 100.0).round() / 100.0, height_span_metres: smoothed.round(), ground_metres: datum_metres.round() })
    }

    pub fn reset(&mut self) {
        *self = GroundReliefSurroundings::default();
    }

    /// Takes the disc's span again when the point moved a share of the
    /// radius, the terrain in changed or the radius was set. A sample that
    /// finds no terrain keeps the last one.
    fn sample(&mut self, version: u64, center: [f64; 2], settings: &TerrainSurroundingsSettings, read: impl Fn([f64; 2]) -> Option<f32>) {
        let radius_metres = settings.sample_radius_metres.max(1.0);
        let latitude = map_geo::projection::latitude_from_normalized_world_y(center[1]);
        let metres_per_world = map_geo::projection::EARTH_CIRCUMFERENCE_METERS * latitude.cos().max(1e-6);
        let radius_world = f64::from(radius_metres) / metres_per_world;
        if let Some(sampled) = self.sampled_centre
            && self.sampled_version == Some(version)
            && self.sampled_radius_metres == Some(radius_metres)
            && (center[0] - sampled[0]).hypot(center[1] - sampled[1]) < radius_world * RESAMPLE_SHARE
        {
            return;
        }
        let Some(span) = span_metres(center, radius_world, read) else { return };
        self.sampled_span_metres = Some(span);
        self.sampled_centre = Some(center);
        self.sampled_version = Some(version);
        self.sampled_radius_metres = Some(radius_metres);
    }
}

/// The highest less the lowest of the heights `read` answers at the centre
/// and on the two rings, `None` when fewer than two points have terrain under them.
pub fn span_metres(center: [f64; 2], radius_world: f64, read: impl Fn([f64; 2]) -> Option<f32>) -> Option<f32> {
    let mut lowest = f32::MAX;
    let mut highest = -f32::MAX;
    let mut count = 0;
    let mut take = |point: [f64; 2]| {
        if let Some(metres) = read(point) {
            lowest = lowest.min(metres);
            highest = highest.max(metres);
            count += 1;
        }
    };
    take(center);
    for (ring_count, radius) in [(OUTER_RING_COUNT, radius_world), (INNER_RING_COUNT, radius_world * 0.5)] {
        for index in 0..ring_count {
            let angle = index as f64 / ring_count as f64 * std::f64::consts::TAU;
            take([center[0] + angle.cos() * radius, center[1] + angle.sin() * radius]);
        }
    }
    (count >= 2).then_some(highest - lowest)
}

/// The share of the way from the smoothed span to the sampled one a frame
/// of `delta_time` goes: half the way every `half_life` seconds, all of it
/// with no half-life (and on a frame that took no time).
pub fn smoothing_share(delta_time: f64, half_life: f64) -> f32 {
    if half_life <= 0.0 || delta_time <= 0.0 || half_life.is_nan() || delta_time.is_nan() {
        return 1.0;
    }
    (1.0 - 0.5f64.powf(delta_time / half_life)) as f32
}

/// Where the span lies between the two thresholds, 0 to 1. With the
/// thresholds crossed (the mountains' at or under the plain's) a step at
/// the mountains' threshold.
pub fn mountainousness(span_metres: f32, settings: &TerrainSurroundingsSettings) -> f32 {
    let width = settings.mountains_above_metres - settings.plain_below_metres;
    if width <= 0.0 || width.is_nan() {
        return if span_metres >= settings.mountains_above_metres { 1.0 } else { 0.0 };
    }
    ((span_metres - settings.plain_below_metres) / width).clamp(0.0, 1.0)
}

/// The kind after this frame's span: mountains from the mountains'
/// threshold up, a plain from the plain's down, and between them what it
/// was. The first reading takes the nearer threshold's side.
pub fn kind(previous: Option<TerrainSurroundingsKind>, span_metres: f32, settings: &TerrainSurroundingsSettings) -> TerrainSurroundingsKind {
    if span_metres >= settings.mountains_above_metres {
        return TerrainSurroundingsKind::Mountains;
    }
    if span_metres <= settings.plain_below_metres {
        return TerrainSurroundingsKind::Plain;
    }
    previous.unwrap_or(if mountainousness(span_metres, settings) >= 0.5 { TerrainSurroundingsKind::Mountains } else { TerrainSurroundingsKind::Plain })
}

#[cfg(test)]
mod tests {
    use super::*;
    use TerrainSurroundingsKind::{Mountains, Plain};

    fn settings(half_life: f64) -> TerrainSurroundingsSettings {
        TerrainSurroundingsSettings { sample_radius_metres: 4000.0, plain_below_metres: 150.0, mountains_above_metres: 600.0, smoothing_half_life: half_life }
    }

    /// A ridge running east and west at `ridge_y`, `top` metres over a floor of 100 m, two kilometres wide.
    fn ridge(ridge_y: f64, top: f32) -> impl Fn([f64; 2]) -> Option<f32> {
        move |point: [f64; 2]| {
            let metres_north = (ridge_y - point[1]) * map_geo::projection::EARTH_CIRCUMFERENCE_METERS * 0.75;
            Some(100.0 + top * (-(metres_north / 2000.0).powi(2)).exp() as f32)
        }
    }

    #[test]
    fn the_span_is_the_highest_less_the_lowest_over_the_disc() {
        assert_eq!(span_metres([0.5, 0.5], 1e-4, |_| Some(250.0)), Some(0.0));
        let up = span_metres([0.5, 0.5], 1e-4, |point| Some((point[0] - 0.5) as f32 * 1e6)).expect("a slope");
        assert!((up - 200.0).abs() < 1e-2, "the outer ring's east and west, a hundred each way: {up}");
        // One point with terrain under it is no span.
        assert_eq!(span_metres([0.5, 0.5], 1e-4, |point| (point == [0.5, 0.5]).then_some(1.0)), None);
    }

    #[test]
    fn the_surroundings_go_from_a_plain_to_the_mountains_by_the_half_life() {
        let settings = settings(0.5);
        let read = ridge(0.4, 900.0);
        let mut surroundings = GroundReliefSurroundings::default();
        // Far from the ridge: a plain, at once on the first reading.
        let plain = surroundings.update_reading(true, 1, 100.0, [0.5, 0.45], &settings, 0.016, &read).expect("a reading");
        assert_eq!((plain.kind, plain.mountainousness, plain.height_span_metres, plain.ground_metres), (Plain, 0.0, 0.0, 100.0));
        // Onto the ridge: half the way to its span in a half-life, the kind
        // held through the band between the thresholds.
        let on_ridge = [0.5, 0.4 + 2000.0 / (map_geo::projection::EARTH_CIRCUMFERENCE_METERS * 0.75)];
        let latitude = map_geo::projection::latitude_from_normalized_world_y(on_ridge[1]);
        let span = span_metres(on_ridge, 4000.0 / (map_geo::projection::EARTH_CIRCUMFERENCE_METERS * latitude.cos()), &read).expect("the ridge's span");
        assert!(span > 800.0, "{span}");
        let half = surroundings.update_reading(true, 1, 430.0, on_ridge, &settings, 0.5, &read).expect("a reading");
        assert!((half.height_span_metres - (span / 2.0).round()).abs() <= 1.0, "{half:?} against {span}");
        assert_eq!(half.kind, Plain, "between the thresholds the plain holds");
        assert_eq!(half.ground_metres, 430.0);
        let quarter = surroundings.update_reading(true, 1, 430.0, on_ridge, &settings, 0.5, &read).expect("a reading");
        assert!((quarter.height_span_metres - (span * 0.75).round()).abs() <= 1.0, "{quarter:?}");
        assert_eq!(quarter.kind, Mountains);
        assert_eq!(quarter.mountainousness, 1.0);
        // Back over the plain the mountains hold until the span is under the plain's threshold.
        let back = surroundings.update_reading(true, 1, 100.0, [0.5, 0.45], &settings, 0.5, &read).expect("a reading");
        assert_eq!(back.kind, Mountains);
        assert!(back.mountainousness > 0.0 && back.mountainousness < 1.0, "{back:?}");
        // Off the terrain nothing, and the smoothing starts afresh.
        assert_eq!(surroundings.update_reading(false, 1, 0.0, on_ridge, &settings, 0.5, &read), None);
        let again = surroundings.update_reading(true, 1, 430.0, on_ridge, &settings, 0.5, &read).expect("a reading");
        assert_eq!((again.kind, again.height_span_metres), (Mountains, span.round()));
    }

    #[test]
    fn the_disc_is_sampled_again_only_on_a_move_a_change_or_a_new_radius() {
        let settings = settings(0.0);
        let calls = std::cell::Cell::new(0);
        let read = |_: [f64; 2]| {
            calls.set(calls.get() + 1);
            Some(10.0)
        };
        let mut surroundings = GroundReliefSurroundings::default();
        surroundings.update_reading(true, 1, 0.0, [0.5, 0.5], &settings, 0.016, read);
        let once = calls.get();
        assert_eq!(once, 1 + OUTER_RING_COUNT + INNER_RING_COUNT);
        surroundings.update_reading(true, 1, 0.0, [0.5 + 1e-9, 0.5], &settings, 0.016, read);
        assert_eq!(calls.get(), once, "a small move reads nothing");
        surroundings.update_reading(true, 2, 0.0, [0.5, 0.5], &settings, 0.016, read);
        assert_eq!(calls.get(), once * 2, "new terrain in");
        // No terrain under the point keeps the last sample.
        let none = surroundings.update_reading(true, 3, 0.0, [0.5, 0.5], &settings, 0.016, |_| None).expect("the last sample");
        assert_eq!(none.height_span_metres, 0.0);
    }

    #[test]
    fn the_thresholds_place_the_span_and_switch_the_kind() {
        let settings = settings(0.5);
        assert_eq!(mountainousness(375.0, &settings), 0.5);
        assert_eq!(kind(None, 380.0, &settings), Mountains, "the first reading takes the nearer side");
        assert_eq!(kind(None, 370.0, &settings), Plain);
        let crossed = TerrainSurroundingsSettings { plain_below_metres: 700.0, mountains_above_metres: 600.0, ..settings };
        assert_eq!((mountainousness(599.0, &crossed), mountainousness(600.0, &crossed)), (0.0, 1.0));
        assert_eq!(smoothing_share(0.0, 0.5), 1.0);
        assert!((smoothing_share(0.5, 0.5) - 0.5).abs() < 1e-6);
    }
}
