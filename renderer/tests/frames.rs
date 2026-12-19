// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The engine drawing to a picture on the machine the tests run on: the
//! pipelines are built and frames are drawn with no validation error, the
//! gestures move the camera and the coverage with it, and the tiles of the
//! fixture archive load and draw. A machine with no GPU skips them.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use map_renderer::layers::{GeoJsonError, Layer, LayerSourceData, LayerSourceError, LayerStyles, NO_STYLE, PointStyle, PolygonStyle, PolylineStyle, ShapesBuilder, SourceShapes};
use map_renderer::tiles::trees::{TreeAssets, TreeKind};
use map_renderer::versioned_tiles::source::Location;
use map_renderer::vulkan::Turn;
use map_renderer::{EngineError, MapEngine, MapSettings, SceneSettings, StarfieldSettings, TileArchiveLocation, TileSettings};

/// The fixture archive, `fixtures.pmtiles` of the fixtures `FIXTURES`
/// names, else of ImmersiveMap Web's checkout beside this one.
fn fixture_archive() -> Option<PathBuf> {
    let root = std::env::var_os("FIXTURES").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ImmersiveMapWeb/fixtures"));
    let path = root.join("fixtures.pmtiles");
    path.is_file().then_some(path)
}

/// What the host brings: no cache, two threads, none of the assets.
fn tile_settings() -> TileSettings {
    TileSettings { loader_threads: Some(2), ..TileSettings::new(None) }
}

/// A style file the engines ship, the names in English, its tiles read
/// from the fixture archive when there is one, else from an archive that
/// is not there: the frames draw no tiles, and everything else is tested
/// the same.
fn settings_of(file: fn(&str) -> MapSettings) -> MapSettings {
    let archive = fixture_archive().unwrap_or_else(|| PathBuf::from("no-archive.pmtiles"));
    // With SMOOTH set every test draws its world in samples.
    let multisample_count = if std::env::var_os("SMOOTH").is_some() { 4 } else { 1 };
    let mut settings = MapSettings { tile_source: TileArchiveLocation::File(archive.into()), multisample_count, ..file("en") };
    // The shipped files name the hosted archive of models and the hosted buildings: the tests draw without the network.
    settings.model_archive.archive_url = None;
    settings.building_tiles.source = fixture_archive().map(building_archive);
    settings
}

/// An archive to read the buildings from. The fixtures' map tiles are
/// building tiles too: their layer of buildings has the name, the tags and
/// the ids of the building tiles', and the other layers are passed over.
fn building_archive(path: PathBuf) -> Location {
    Location::Archive(path.to_string_lossy().into_owned())
}

/// The day's file as it ships, but for the hosted models and buildings: the tests draw without the network.
fn shipped_day() -> MapSettings {
    let mut settings = MapSettings::day("en");
    settings.model_archive.archive_url = None;
    settings.building_tiles.source = None;
    settings
}

/// The day's file, which the tests draw by.
fn day() -> MapSettings {
    settings_of(MapSettings::day)
}

fn engine() -> Option<MapEngine> {
    engine_with(&tile_settings())
}

fn engine_with(tiles: &TileSettings) -> Option<MapEngine> {
    engine_drawing(tiles, &day())
}

fn engine_drawing(tiles: &TileSettings, settings: &MapSettings) -> Option<MapEngine> {
    match MapEngine::offscreen(1080, 1920, tiles, settings) {
        Ok(engine) => Some(engine),
        Err(EngineError::NoDevice(why)) => {
            eprintln!("no GPU, the frame tests are skipped: {why}");
            None
        }
        Err(error) => panic!("{error}"),
    }
}

/// A frame the validation layer, where it is installed, has nothing
/// against: a pipeline, a buffer or a pass that is wrong fails the test.
fn validated_frame(engine: &mut MapEngine) -> map_renderer::FrameStats {
    let stats = engine.render().expect("a frame");
    assert_eq!(engine.device().complaints(), 0, "the frame is not valid: the log says why");
    stats
}

#[test]
fn a_frame_draws_the_coverage_of_its_camera() {
    let Some(mut engine) = engine() else { return };
    let stats = validated_frame(&mut engine);
    assert_eq!(stats.target_zoom, 12);
    assert!(stats.tiles > 0, "the camera over Moscow sees tiles");
    // The same camera draws the same coverage.
    assert_eq!(validated_frame(&mut engine).coverage_version, stats.coverage_version);
}

#[test]
fn gestures_move_the_camera_and_the_coverage_follows() {
    let Some(mut engine) = engine() else { return };
    let first = validated_frame(&mut engine);
    let before = engine.camera_state();
    engine.pan(-400.0, 0.0);
    engine.end_pan();
    let panned = engine.camera_state();
    assert!(panned.center_world_mercator[0] > before.center_world_mercator[0], "dragging left brings the east into view");
    engine.zoom_about(4.0, 100.0, 100.0);
    let zoomed = engine.camera_state();
    assert!((zoomed.zoom - 14.0).abs() < 1e-9, "a pinch of four is two levels");
    assert!(zoomed.center_world_mercator[0] < panned.center_world_mercator[0] && zoomed.center_world_mercator[1] < panned.center_world_mercator[1], "toward the pinch's point, up and left of the centre");
    engine.tilt(1.0);
    engine.rotate(0.7);
    let stats = validated_frame(&mut engine);
    assert_eq!(stats.target_zoom, 14);
    assert_ne!(stats.coverage_version, first.coverage_version);
    assert!(stats.tiles > first.tiles, "a tilted camera sees the far bands too");
    engine.resize(1920, 1080);
    validated_frame(&mut engine);
    assert!(engine.set_camera_position(89.0, 0.0, 3.0, 0.0, 0.0).is_err(), "past the Mercator limit");
}

#[test]
fn a_two_finger_drag_down_tilts_and_up_levels() {
    use map_renderer::engine::tilt_drag_pitch_delta;
    // Twice the reachable pitch a view's height, as the day's file has it.
    let sensitivity = day().gestures.tilt_gesture_sensitivity;
    assert_eq!(sensitivity, 2.0);
    // The full height sweeps the reachable pitch twice, as on the web.
    assert!((tilt_drag_pitch_delta(960.0, 1920.0, 1.2, sensitivity) - 1.2).abs() < 1e-12);
    assert!((tilt_drag_pitch_delta(-480.0, 1920.0, 1.2, sensitivity) + 0.6).abs() < 1e-12);
    assert_eq!(tilt_drag_pitch_delta(100.0, 0.0, 1.2, sensitivity), 0.0, "no view, no tilt");

    let Some(mut engine) = engine() else { return };
    let level = engine.camera_state().pitch;
    // The camera eases to where a drag put it, by the pitch follow.
    engine.tilt_by_drag(200.0, 0.0);
    assert_eq!(engine.camera_state().pitch, level, "the tilt starts where the camera is");
    assert!(engine.advance_animations(0.016), "the follow goes on");
    let under_way = engine.camera_state().pitch;
    let mut now = settled(&mut engine, 0.016);
    let tilted = engine.camera_state().pitch;
    assert!(under_way > level && under_way < tilted, "down tilts further, over a few frames");
    assert!((tilted - level - tilt_drag_pitch_delta(200.0, 1920.0, 1.4835298641951802, sensitivity)).abs() < 1e-9, "the whole drag counts");
    // Two steps before a frame are both the drag's.
    engine.tilt_by_drag(-50.0, now);
    engine.tilt_by_drag(-50.0, now);
    now = settled(&mut engine, now);
    let back = engine.camera_state().pitch;
    assert!(back < tilted && back >= level, "up levels off");
    assert!((tilted - back - tilt_drag_pitch_delta(100.0, 1920.0, 1.4835298641951802, sensitivity)).abs() < 1e-9);
    engine.tilt_by_drag(1.0e6, now);
    now = settled(&mut engine, now);
    let most = engine.camera_state().pitch;
    engine.tilt_by_drag(10.0, now);
    settled(&mut engine, now);
    assert_eq!(engine.camera_state().pitch, most, "held at the reachable pitch");
    validated_frame(&mut engine);
}

#[test]
fn a_point_of_the_screen_and_its_coordinate_are_each_other() {
    let Some(mut engine) = engine() else { return };
    assert_eq!(engine.coordinate_at(10.0, 10.0), None, "nothing is answered before a frame");
    let (width, height) = (1080.0, 1920.0);
    // Looking down at the plane, tilted and turned over it, on the globe, and half way through the unroll.
    for (latitude, longitude, zoom, bearing, pitch) in [(55.75, 37.62, 12.0, 0.0, 0.0), (40.7128, -74.006, 14.0, 0.4, 1.0), (48.0, 10.0, 2.0, 0.0, 0.0), (48.0, 10.0, 6.5, 0.2, 0.3)] {
        engine.set_camera_position(latitude, longitude, zoom, bearing, pitch).expect("a camera");
        validated_frame(&mut engine);
        let [x, y] = engine.point_for(latitude, longitude).expect("the camera looks at it");
        assert!((x - width / 2.0).abs() < 0.5 && (y - height / 2.0).abs() < 0.5, "zoom {zoom}: {x} {y}");
        for (x, y) in [(width / 2.0, height / 2.0), (width * 0.2, height * 0.7), (width * 0.9, height * 0.55)] {
            let [at_latitude, at_longitude] = engine.coordinate_at(x, y).unwrap_or_else(|| panic!("zoom {zoom}: ({x}, {y}) is on the map"));
            let [back_x, back_y] = engine.point_for(at_latitude, at_longitude).expect("what is under a point is drawn");
            assert!((back_x - x).abs() < 0.5 && (back_y - y).abs() < 0.5, "zoom {zoom}: ({x}, {y}) came back as ({back_x}, {back_y})");
        }
    }
    // Off the globe's disc there is no place, nor above a tilted map's horizon, nor is the far side of the globe drawn.
    engine.set_camera_position(48.0, 10.0, 1.0, 0.0, 0.0).expect("the globe");
    validated_frame(&mut engine);
    assert_eq!(engine.coordinate_at(2.0, 2.0), None);
    assert_eq!(engine.point_for(-48.0, -170.0), None);
    engine.set_camera_position(40.7128, -74.006, 14.0, 0.0, 1.2).expect("tilted");
    validated_frame(&mut engine);
    assert_eq!(engine.coordinate_at(width / 2.0, 2.0), None);
}

/// Advances the camera's animations from `now` a frame at a time until none goes on, and returns the time.
fn settled(engine: &mut MapEngine, mut now: f64) -> f64 {
    let start = now;
    loop {
        now += 0.016;
        if !engine.advance_animations(now) {
            return now;
        }
        assert!(now - start < 30.0, "the camera comes to rest");
    }
}

#[test]
fn a_zoomed_out_globe_is_pulled_upright() {
    // The day's file has no pull: the test sets one over zooms 3 to 6.
    let pull = [("camera.globeUprightPull".to_owned(), r#"{"zoomRange":{"lowerBound":3,"upperBound":6},"halfLife":0.2}"#.to_owned())];
    let file = map_renderer::settings::style_file_with(map_renderer::settings::DAY_FILE, &pull).expect("a file");
    let pulled = MapSettings::from_style_file(&file, "en").expect("settings");
    let Some(mut engine) = engine_drawing(&tile_settings(), &MapSettings { tile_source: day().tile_source, multisample_count: day().multisample_count, ..pulled }) else { return };
    // Above the pull's zooms the camera rests as it was put.
    engine.set_camera_position(40.0, 10.0, 7.0, 1.0, 0.8).expect("a position");
    assert!(!engine.advance_animations(0.0));
    let state = engine.camera_state();
    assert_eq!((state.bearing, state.pitch), (1.0, 0.8));

    // Half way down the range the window is half open, and the camera is drawn to its edge.
    engine.set_camera_position(40.0, 10.0, 4.5, 3.0, 1.2).expect("a position");
    assert!(engine.advance_animations(10.0), "the pull starts");
    assert!(engine.advance_animations(10.016));
    let under_way = engine.camera_state();
    assert!(under_way.bearing < 3.0 && under_way.pitch < 1.2);
    validated_frame(&mut engine);
    settled(&mut engine, 10.016);
    let rested = engine.camera_state();
    assert!((rested.bearing - std::f64::consts::PI / 2.0).abs() < 1e-9, "the bearing rests at the window's edge: {}", rested.bearing);
    assert!((rested.pitch - 1.4835298641951802 / 2.0).abs() < 1e-9, "the pitch too: {}", rested.pitch);

    // Under the range the globe stands north up, looked at straight down.
    engine.set_camera_position(40.0, 10.0, 2.0, -0.4, 0.5).expect("a position");
    settled(&mut engine, 20.0);
    let upright = engine.camera_state();
    assert_eq!((upright.bearing, upright.pitch), (0.0, 0.0));

    // A tilt there has nowhere to go, and a flight is left alone until it lands.
    engine.tilt_by_drag(300.0, 30.0);
    settled(&mut engine, 30.0);
    assert_eq!(engine.camera_state().pitch, 0.0);
}

#[test]
fn a_thumb_in_a_corner_zooms_and_tilts() {
    use map_renderer::engine::drag_zoom_delta;
    // The day's file: two levels a zone's height, and up to 35% more a height a second of speed, five at the most.
    assert_eq!(drag_zoom_delta(-120.0, 0.0, 240.0, 2.0, 0.35, 5.0), 1.0, "up zooms in");
    assert_eq!(drag_zoom_delta(120.0, 0.0, 240.0, 2.0, 0.35, 5.0), -1.0);
    assert!((drag_zoom_delta(-120.0, -480.0, 240.0, 2.0, 0.35, 5.0) - 1.7).abs() < 1e-12, "a fast drag zooms further");
    assert!((drag_zoom_delta(-120.0, -48_000.0, 240.0, 2.0, 0.35, 5.0) - 2.75).abs() < 1e-12, "up to the limit");
    assert_eq!(drag_zoom_delta(-120.0, 480.0, 240.0, 2.0, 0.35, 5.0), 1.0, "a drag against its velocity gets no more");
    assert_eq!(drag_zoom_delta(-120.0, 0.0, 0.0, 2.0, 0.35, 5.0), 0.0, "no zone, no zoom");

    let Some(mut engine) = engine() else { return };
    let start = engine.camera_state();
    engine.zoom_by_zone_drag(-120.0, 0.0, 240.0);
    let zoomed = engine.camera_state();
    assert!((zoomed.zoom - start.zoom - 1.0).abs() < 1e-9);
    assert_eq!(zoomed.center_world_mercator, start.center_world_mercator, "about the centre");

    // The pitch zone's whole height is the whole range of the pitch.
    engine.tilt_by_zone_drag(94.0, 188.0, 0.0);
    settled(&mut engine, 0.0);
    assert!((engine.camera_state().pitch - 1.4835298641951802 / 2.0).abs() < 1e-9);
    engine.tilt_by_zone_drag(-500.0, 188.0, 10.0);
    settled(&mut engine, 10.0);
    assert_eq!(engine.camera_state().pitch, 0.0);
    validated_frame(&mut engine);
}

#[test]
fn the_bearing_is_held_within_the_settings_reach() {
    let change = |path: &str, value: &str| (path.to_owned(), value.to_owned());
    let changes = [change("camera.maximumAbsoluteBearing", "0.5"), change("camera.globeBearingLimit", r#"{"minimumAbsoluteBearing":0.1,"unlockZoom":4}"#), change("camera.globeUprightPull", "null"), change("camera.zoomAnchorFactor", "0")];
    let file = map_renderer::settings::style_file_with(map_renderer::settings::DAY_FILE, &changes).expect("a file");
    let limited = MapSettings::from_style_file(&file, "en").expect("settings");
    let Some(mut engine) = engine_drawing(&tile_settings(), &MapSettings { tile_source: day().tile_source, multisample_count: day().multisample_count, ..limited }) else { return };
    engine.set_camera_position(55.75, 37.62, 12.0, 2.0, 0.0).expect("a position");
    assert_eq!(engine.camera_state().bearing, 0.5);
    engine.rotate(-3.0);
    assert_eq!(engine.camera_state().bearing, -0.5);
    // On the globe the reach opens with the zoom.
    engine.set_camera_position(55.75, 37.62, 2.0, 2.0, 0.0).expect("a position");
    assert!((engine.camera_state().bearing - 0.3).abs() < 1e-12);
    // With no anchor a pinch zooms about the centre.
    let center = engine.camera_state().center_world_mercator;
    engine.zoom_about(2.0, 10.0, 10.0);
    assert_eq!(engine.camera_state().center_world_mercator, center);
    // A control's angles are eased to, within the reach.
    engine.set_camera_position(55.75, 37.62, 12.0, 0.0, 0.0).expect("a position");
    engine.set_angle_target(2.0, 0.7, 0.0);
    assert!(engine.advance_animations(0.016));
    settled(&mut engine, 0.016);
    let state = engine.camera_state();
    assert!((state.bearing - 0.5).abs() < 1e-9 && (state.pitch - 0.7).abs() < 1e-9, "{state:?}");
}

#[test]
fn the_camera_flies_to_a_position_the_app_names() {
    use map_renderer::{FlightAltitude, FlightRoute};
    let Some(mut engine) = engine() else { return };
    engine.set_camera_position(48.8584, 2.2945, 13.0, 0.3, 0.6).expect("Paris");
    let target = engine.camera_state();
    engine.set_camera_position(55.751244, 37.618423, 12.0, 0.0, 0.0).expect("the start");
    let start = engine.camera_state();

    assert!(engine.fly_to(48.8584, 2.2945, 13.0, 0.3, 0.6, 2.0, None, FlightAltitude::OverviewFirst, 0.0).expect("a flight"));
    assert!(engine.is_flying());
    assert_eq!(engine.camera_state(), start, "the flight starts where the camera is");
    assert!(engine.advance_animations(1.0), "half way it goes on");
    let half = engine.camera_state();
    assert!(half.zoom < start.zoom.min(target.zoom), "half way the camera is above both ends: {}", half.zoom);
    validated_frame(&mut engine);
    assert!(!engine.advance_animations(2.0), "it lands at its duration");
    assert!(!engine.is_flying());
    assert_eq!(engine.camera_state(), target);

    // To where the camera is nothing flies, and a position it cannot take is refused with the camera left alone.
    assert!(!engine.fly_to(48.8584, 2.2945, 13.0, 0.3, 0.6, 2.0, Some(FlightRoute::GreatCircle), FlightAltitude::Direct, 3.0).expect("no flight"));
    assert!(engine.fly_to(f64::NAN, 0.0, 3.0, 0.0, 0.0, 2.0, None, FlightAltitude::Direct, 3.0).is_err());
    assert_eq!(engine.camera_state(), target);
}

#[test]
fn a_double_tap_flies_one_level_in_toward_the_point() {
    use map_renderer::engine::{DOUBLE_TAP_FLIGHT_DURATION, DOUBLE_TAP_ZOOM_DELTA};
    let Some(mut engine) = engine() else { return };
    let start = engine.camera_state();
    // Where a pinch of the same zoom about the same point lands is where the flight lands.
    engine.zoom_about(DOUBLE_TAP_ZOOM_DELTA.exp2(), 200.0, 300.0);
    let expected = engine.camera_state();
    engine.set_camera_position(55.751244, 37.618423, 12.0, 0.0, 0.0).expect("the start");
    assert_eq!(engine.camera_state(), start);

    // From time 0, the duration is exact in floating point.
    assert!(engine.double_tap_zoom(200.0, 300.0, 0.0));
    assert_eq!(engine.camera_state(), start, "the flight starts where the camera is");
    assert!(engine.advance_animations(DOUBLE_TAP_FLIGHT_DURATION / 2.0), "half way it goes on");
    let half = engine.camera_state();
    assert!(half.zoom > start.zoom && half.zoom < expected.zoom);
    validated_frame(&mut engine);
    assert!(!engine.advance_animations(DOUBLE_TAP_FLIGHT_DURATION), "it lands at its duration");
    let landed = engine.camera_state();
    assert!((landed.zoom - start.zoom - DOUBLE_TAP_ZOOM_DELTA).abs() < 1e-9);
    for axis in 0..2 {
        assert!((landed.center_world_mercator[axis] - expected.center_world_mercator[axis]).abs() < 1e-12, "the point stays under the finger");
    }
    assert!(!engine.advance_animations(11.0), "nothing goes on after it");

    // A touch stops the flight where it is.
    assert!(engine.double_tap_zoom(200.0, 300.0, 20.0));
    engine.advance_animations(20.1);
    let stopped = engine.camera_state();
    engine.cancel_animations();
    assert!(!engine.advance_animations(20.3));
    assert_eq!(engine.camera_state(), stopped);
}

#[test]
fn a_fling_keeps_the_globe_turning_and_never_the_plane() {
    let Some(mut engine) = engine() else { return };
    engine.set_camera_position(30.0, 0.0, 2.0, 0.0, 0.0).expect("the globe");
    // A release at 2,000 points per second carries the globe on, slowing.
    let longitude = |engine: &MapEngine| engine.camera_state().center_world_mercator[0];
    assert!(engine.end_pan_with_velocity(-2000.0, 0.0, 10.0));
    let start = longitude(&engine);
    let mut steps = Vec::new();
    let mut now = 10.0;
    while engine.advance_animations(now + 0.016) {
        now += 0.016;
        steps.push(longitude(&engine));
        assert!(now < 13.0, "the inertia ends");
    }
    assert!(steps.len() > 20, "it carries on for a while: {} frames", steps.len());
    let moves: Vec<f64> = std::iter::once(start).chain(steps.iter().copied()).collect::<Vec<_>>().windows(2).map(|pair| pair[1] - pair[0]).collect();
    assert!(moves.iter().all(|step| *step > 0.0), "a finger moving left turns the globe east, frame after frame");
    assert!(moves.last().expect("moves") < &(moves[1] / 4.0), "it slows to a stop");
    // A release at 300 does not start, and a pan stops a running one.
    assert!(!engine.end_pan_with_velocity(300.0, 0.0, 20.0));
    assert!(engine.end_pan_with_velocity(3000.0, 0.0, 30.0));
    engine.pan(1.0, 0.0);
    assert!(!engine.advance_animations(30.016), "a pan takes the camera from the inertia");
    // On the plane the map stops where the finger left it.
    engine.set_camera_position(40.7, -74.0, 12.0, 0.0, 0.0).expect("the plane");
    assert!(!engine.end_pan_with_velocity(3000.0, 0.0, 40.0));
    assert!(!engine.advance_animations(40.016));
}

#[test]
fn a_two_finger_turn_turns_the_map_by_the_sensitivity() {
    let Some(mut engine) = engine() else { return };
    let before = engine.camera_state().bearing;
    engine.rotate_by_gesture(0.5);
    let turned = engine.camera_state().bearing - before;
    assert!(turned > 0.0, "clockwise fingers turn the map clockwise");
    assert!((turned - 0.5 * day().gestures.rotation_gesture_sensitivity).abs() < 1e-12);
}

/// Whether a pixel is space round the globe, the atmosphere's glow over it
/// included: dark, and with almost no red (the atmosphere's colour has
/// 0.008 of it, space 2 of 255), where every pixel of the planet has some.
fn is_background(pixel: &[u8]) -> bool {
    pixel[0] <= 6 && pixel[1] <= 40 && pixel[2] <= 64
}

/// Space with no stars in it, for the tests of the planet's own pixels.
fn starless(engine: &mut MapEngine) {
    engine.set_scene_settings(SceneSettings { starfield: StarfieldSettings { star_count: 0, ..engine.scene_settings().starfield }, ..engine.scene_settings() });
}

/// No atmosphere round the globe: its haze over the limbs left out of the planet's own light.
fn airless(engine: &mut MapEngine) {
    let mut scene = engine.scene_settings();
    scene.atmosphere.is_enabled = false;
    engine.set_scene_settings(scene);
}

/// The uncovered ground's debug colour in the coverage tests, as the target stores it.
const UNCOVERED: [u8; 3] = [255, 0, 255];

fn pixel_at(pixels: &[u8], x: usize, y: usize) -> [u8; 3] {
    let at = (y * 1080 + x) * 4;
    [pixels[at], pixels[at + 1], pixels[at + 2]]
}

fn near(pixel: [u8; 3], expected: [u8; 3], tolerance: u8) -> bool {
    pixel.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= tolerance)
}

/// Draws until the tiles have landed, or fails after a minute.
fn frame_with_tiles(engine: &mut MapEngine) -> map_renderer::FrameStats {
    let started = Instant::now();
    loop {
        let stats = validated_frame(engine);
        if !engine.is_loading() && !engine.is_fading() && stats.tile_stats.landed == 0 {
            return stats;
        }
        assert!(started.elapsed() < Duration::from_secs(60), "the tiles did not land in a minute: {stats:?}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Writes a frame as a PPM when FRAMES_OUT names a folder: to look at.
fn keep_frame(pixels: &[u8], width: usize, height: usize, name: &str) {
    let Some(folder) = std::env::var_os("FRAMES_OUT").map(PathBuf::from) else { return };
    let mut ppm = format!("P6 {width} {height} 255\n").into_bytes();
    for pixel in pixels.as_chunks::<4>().0 {
        ppm.extend_from_slice(&pixel[..3]);
    }
    std::fs::create_dir_all(&folder).expect("the frames' folder");
    std::fs::write(folder.join(format!("{name}.ppm")), ppm).expect("the frame written");
}

#[test]
fn the_fixture_tiles_of_moscow_load_and_draw_the_ground_and_the_roads() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the tile frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the checkout beside this one".to_owned()));
        return;
    }
    let Some(mut engine) = engine() else { return };
    engine.set_uncovered_color(Some([1.0, 0.0, 1.0, 1.0]));
    // The middle of the fixtures' 3 by 3 block of zoom 14 tiles over central Moscow.
    engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    let stats = frame_with_tiles(&mut engine);
    assert_eq!(stats.target_zoom, 14);
    let tiles = stats.tile_stats;
    assert!(tiles.resident >= stats.tiles, "every target is in, the ones the archive lacks as empty: {tiles:?}");
    assert!(tiles.placements >= stats.tiles && tiles.draws > tiles.placements, "the placements and the ground's and roads' draws: {tiles:?}");

    let pixels = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&pixels, 1080, 1920, "moscow-z14");
    // The middle of the view lies in the fixtures' block: the ground covers
    // it all, no pixel left to the uncovered colour (the test's magenta, a
    // colour no tile paints; the map's own colour would pass for land).
    let middle: Vec<&[u8]> = (700..1220).flat_map(|y| (300..780).map(move |x| (y * 1080 + x) * 4)).map(|at| &pixels[at..at + 4]).collect();
    let uncovered = middle.iter().filter(|pixel| near([pixel[0], pixel[1], pixel[2]], UNCOVERED, 2)).count();
    assert_eq!(uncovered, 0, "{uncovered} of {} pixels in the middle are uncovered", middle.len());
    // And it is a map, not one fill: many colours, the roads' among them.
    let mut colours: Vec<[u8; 3]> = middle.iter().map(|pixel| [pixel[0] & 0xf0, pixel[1] & 0xf0, pixel[2] & 0xf0]).collect();
    colours.sort_unstable();
    colours.dedup();
    assert!(colours.len() >= 6, "the ground, the water, the parks and the roads: {colours:?}");

    // Panned east, the tiles in stay in and stand in while the new ones load.
    engine.pan(-600.0, 0.0);
    engine.end_pan();
    let panned = validated_frame(&mut engine);
    assert!(panned.tile_stats.placements > 0);
}

/// The fixtures' terrain directory, `terrain/` beside the archive.
fn fixture_terrain() -> Option<PathBuf> {
    let path = fixture_archive()?.with_file_name("terrain");
    path.join("12-2135-1457.webp").is_file().then_some(path)
}

/// Draws until the tiles and the terrain have landed and a few frames more
/// have drawn nothing new: the terrain asked for by a frame lands for the next.
fn frame_with_terrain(engine: &mut MapEngine) {
    let started = Instant::now();
    let mut still = 0;
    while still < 4 {
        frame_with_tiles(engine);
        still = if engine.is_loading() { 0 } else { still + 1 };
        assert!(started.elapsed() < Duration::from_secs(120), "the terrain did not land in two minutes");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn the_relief_raises_the_mountains_round_zermatt_and_lies_flat_when_off() {
    let Some(terrain) = fixture_terrain() else {
        eprintln!("no terrain fixtures, the relief frame test is skipped");
        return;
    };
    let mut settings = day();
    settings.ground_relief.is_enabled = true;
    settings.ground_relief.source.tile_url_template = format!("{}/{{z}}-{{x}}-{{y}}.webp", terrain.display());
    settings.ground_relief.source.encoding = map_renderer::GroundReliefEncoding::Terrarium;
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else { return };
    engine.set_frame_time(Some(0.0));
    engine.set_uncovered_color(Some([1.0, 0.0, 1.0, 1.0]));
    // Over the valley above Zermatt, looking south west to the Matterhorn,
    // high enough to stay over the peaks: a camera set outright keeps its
    // pose over the terrain, as in the Swift engine, and only its moves
    // keep the clearance.
    engine.set_camera_position(46.0, 7.72, 10.6, 225.0, 25.0).expect("Zermatt");
    frame_with_terrain(&mut engine);
    let raised = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&raised, 1080, 1920, "zermatt-relief");

    settings.ground_relief.is_enabled = false;
    engine.set_settings(&settings);
    frame_with_terrain(&mut engine);
    let flat = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&flat, 1080, 1920, "zermatt-flat");

    // The middle of the view lies on the fixtures' tiles: raised or flat,
    // no pixel of it is left uncovered, no seam or hole between the tiles.
    let middle: Vec<usize> = (900..1500).flat_map(|y| (200..880).map(move |x| (y * 1080 + x) * 4)).collect();
    for (pixels, name) in [(&raised, "raised"), (&flat, "flat")] {
        let uncovered = middle.iter().filter(|&&at| near([pixels[at], pixels[at + 1], pixels[at + 2]], UNCOVERED, 2)).count();
        assert_eq!(uncovered, 0, "{uncovered} of {} pixels in the middle of the {name} frame are uncovered", middle.len());
    }
    // The mountains stand up out of the plane: much of the picture moves.
    let moved = middle.iter().filter(|&&at| !near([raised[at], raised[at + 1], raised[at + 2]], [flat[at], flat[at + 1], flat[at + 2]], 12)).count();
    assert!(moved * 4 > middle.len(), "the relief changes the frame: {moved} of {} pixels", middle.len());
}

/// A terrain of rolling hills under Manhattan, as Terrarium PNG tiles in a
/// folder of the test's own, the fixtures having no terrain under a town
/// with buildings: a few hundred metres up and down over a few kilometres.
fn rolling_terrain_under_manhattan(name: &str) -> PathBuf {
    let wave = std::f64::consts::TAU * 8192.0;
    terrain_under_manhattan(name, 3, move |x, y| 300.0 + 220.0 * ((x - MANHATTAN[0]) * wave).sin() * ((y - MANHATTAN[1]) * wave * 0.7).cos())
}

/// The middle of the Manhattan fixtures, in the world's 0 to 1.
const MANHATTAN: [f64; 2] = [9647.5 / 32768.0, 12319.5 / 32768.0];

/// A terrain of `metres` at each point of the world's 0 to 1 under
/// Manhattan, as Terrarium PNG tiles in a folder of the test's own, from
/// zoom 6 to 15, `radius` tiles round the middle at each.
fn terrain_under_manhattan(name: &str, radius: i64, metres: impl Fn(f64, f64) -> f64) -> PathBuf {
    const SIZE: usize = 64;
    let folder = std::env::temp_dir().join(format!("relief-terrain-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("the terrain's folder");
    for z in 6..=15 {
        let count = f64::from(1u32 << z);
        let (cx, cy) = ((MANHATTAN[0] * count) as i64, (MANHATTAN[1] * count) as i64);
        for ty in cy - radius..=cy + radius {
            for tx in cx - radius..=cx + radius {
                let mut rgb = Vec::with_capacity(SIZE * SIZE * 3);
                for j in 0..SIZE {
                    for i in 0..SIZE {
                        let x = (tx as f64 + (i as f64 + 0.5) / SIZE as f64) / count;
                        let y = (ty as f64 + (j as f64 + 0.5) / SIZE as f64) / count;
                        let value = metres(x, y) + 32768.0;
                        rgb.extend_from_slice(&[(value / 256.0).floor() as u8, (value.floor() as i64 % 256) as u8, (value.fract() * 256.0) as u8]);
                    }
                }
                let file = std::fs::File::create(folder.join(format!("{z}-{tx}-{ty}.png"))).expect("a terrain tile");
                let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), SIZE as u32, SIZE as u32);
                encoder.set_color(png::ColorType::Rgb);
                encoder.write_header().and_then(|mut writer| writer.write_image_data(&rgb)).expect("the terrain tile written");
            }
        }
    }
    folder
}

/// The day's map over a terrain of `folder`, standing to zoom 18.
fn relief_settings(folder: &std::path::Path, extension: &str) -> MapSettings {
    let mut settings = day();
    settings.ground_relief.is_enabled = true;
    settings.ground_relief.source.tile_url_template = format!("{}/{{z}}-{{x}}-{{y}}.{extension}", folder.display());
    settings.ground_relief.source.encoding = map_renderer::GroundReliefEncoding::Terrarium;
    settings
}

#[test]
fn the_buildings_stand_on_the_hills_of_the_relief() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the relief's buildings frame test is skipped");
        return;
    }
    let terrain = rolling_terrain_under_manhattan("buildings");
    let mut settings = relief_settings(&terrain, "png");
    // The buildings are looked at past the day's collapse of the relief.
    settings.ground_relief.collapse_zoom = 18.0;
    settings.ground_relief.collapses_where_terrain_is_missing = false;
    settings.scene.extrusion.rise_seconds = 0.0;
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else { return };
    engine.set_frame_time(Some(0.0));
    engine.set_camera_position(40.718, -74.009, 15.3, 0.4, 0.95).expect("Manhattan");
    frame_with_terrain(&mut engine);
    let raised = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&raised, 1080, 1920, "manhattan-relief");

    settings.ground_relief.is_enabled = false;
    engine.set_settings(&settings);
    frame_with_terrain(&mut engine);
    let flat = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&flat, 1080, 1920, "manhattan-flat");
    let _ = std::fs::remove_dir_all(&terrain);

    // The hills move the town on screen, buildings and all.
    let middle: Vec<usize> = (900..1500).flat_map(|y| (200..880).map(move |x| (y * 1080 + x) * 4)).collect();
    let moved = middle.iter().filter(|&&at| !near([raised[at], raised[at + 1], raised[at + 2]], [flat[at], flat[at + 1], flat[at + 2]], 12)).count();
    assert!(moved * 4 > middle.len(), "the relief moves the town: {moved} of {} pixels", middle.len());
}

/// An app's pin pictures: a red disc, white counters.
struct RedPins;

impl map_renderer::pins::PinImages for RedPins {
    fn picture(&self, _image: u64, size: u32) -> Option<Vec<u8>> {
        Some([230u8, 20, 20, 255].repeat((size * size) as usize))
    }

    fn count_badge(&self, _text: &str, size: u32) -> Option<Vec<u8>> {
        Some([255u8; 4].repeat((size * size) as usize))
    }

    fn shape_coverage(&self, _shape: &map_renderer::settings::PinShape, side: u32, margin: f64) -> Option<Vec<u8>> {
        let (middle, radius) = (f64::from(side) * 0.5, f64::from(side) * (0.5 - margin));
        Some((0..side * side).map(|index| if (f64::from(index % side) + 0.5 - middle).hypot(f64::from(index / side) + 0.5 - middle) < radius { 255 } else { 0 }).collect())
    }
}

/// How far apart two coordinates are, in metres along the ground, near enough.
fn metres_between(a: [f64; 2], b: [f64; 2]) -> f64 {
    let north = (a[0] - b[0]) * 111_320.0;
    let east = (a[1] - b[1]) * 111_320.0 * a[0].to_radians().cos();
    north.hypot(east)
}

#[test]
fn a_tap_and_a_pin_keep_to_the_base_plane_under_the_relief() {
    // The terrain is the test's own: this runs without the fixtures.
    let terrain = rolling_terrain_under_manhattan("taps");
    let mut settings = relief_settings(&terrain, "png");
    settings.ground_relief.collapse_zoom = 18.0;
    settings.ground_relief.collapses_where_terrain_is_missing = false;
    settings.scene.extrusion.rise_seconds = 0.0;
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else {
        let _ = std::fs::remove_dir_all(&terrain);
        return;
    };
    engine.set_frame_time(Some(0.0));
    engine.set_pin_images(Arc::new(RedPins));
    // Over the hills, tilted.
    engine.set_camera_position(40.718, -74.009, 14.5, 0.35, 0.87).expect("Manhattan");
    frame_with_terrain(&mut engine);
    // The place a tap below the middle of the view finds: a pin on it and an annotation.
    let drawn = [560.0, 1350.0];
    let place = engine.coordinate_at(drawn[0], drawn[1]).expect("on the map");
    engine.set_pins(vec![map_renderer::pins::Pin { id: 7, latitude: place[0], longitude: place[1], ..Default::default() }]);
    engine.set_annotations(&[place]);
    frame_with_terrain(&mut engine);
    keep_frame(&engine.read_pixels().expect("an offscreen frame"), 1080, 1920, "manhattan-hills-tap");
    // As the Swift engine has it, the place, the pin and the annotation are on the ground's base plane: the round trip holds there.
    let back = engine.point_for(place[0], place[1]).expect("in view");
    assert!((back[0] - drawn[0]).abs() < 0.5 && (back[1] - drawn[1]).abs() < 0.5, "{back:?} for {drawn:?}");
    assert_eq!(engine.pin_at(drawn[0], drawn[1] - 4.0), Some(7));
    let mut points = Vec::new();
    engine.annotation_points(&mut points);
    assert!((f64::from(points[0]) - drawn[0]).abs() < 0.5 && (f64::from(points[1]) - drawn[1]).abs() < 0.5, "{points:?} for {drawn:?}");

    // Without the relief the same pixel is the same place.
    settings.ground_relief.is_enabled = false;
    engine.set_settings(&settings);
    frame_with_terrain(&mut engine);
    keep_frame(&engine.read_pixels().expect("an offscreen frame"), 1080, 1920, "manhattan-plane-tap");
    let _ = std::fs::remove_dir_all(&terrain);
    let on_plane = engine.coordinate_at(drawn[0], drawn[1]).expect("on the map");
    assert!(metres_between(on_plane, place) < 0.5, "{on_plane:?} for {place:?}");
}

/// How far north of the middle of the Manhattan fixtures a point of the
/// world's 0 to 1 is, in metres along the ground.
fn metres_north_of_manhattan(y: f64) -> f64 {
    let latitude = map_geo::projection::latitude_from_normalized_world_y(MANHATTAN[1]);
    (MANHATTAN[1] - y) * map_geo::projection::EARTH_CIRCUMFERENCE_METERS * latitude.cos()
}

/// A valley under Manhattan running east and west, 100 m up, with a ridge
/// 800 m over its floor three kilometres north and three south, a second
/// valley beyond each. Its slopes are less steep than the view of a camera
/// tilted past 1.1 radians.
fn valley_metres(_x: f64, y: f64) -> f64 {
    let north = metres_north_of_manhattan(y);
    let ridge = |at: f64| (-((north - at) / 1500.0).powi(2)).exp();
    100.0 + 800.0 * (ridge(3000.0) + ridge(-3000.0))
}

/// The latitude and longitude in degrees `metres` north of the middle of the Manhattan fixtures.
fn manhattan_north_by(metres: f64) -> [f64; 2] {
    let latitude = map_geo::projection::latitude_from_normalized_world_y(MANHATTAN[1]);
    let y = MANHATTAN[1] - metres / (map_geo::projection::EARTH_CIRCUMFERENCE_METERS * latitude.cos());
    [map_geo::projection::latitude_from_normalized_world_y(y).to_degrees(), MANHATTAN[0] * 360.0 - 180.0]
}

/// The map over the valley of `folder`, standing to zoom 18 at the
/// terrain's own height, the camera keeping 30 m over a ridge under it and
/// reading the terrain of zoom 13.
fn valley_settings(folder: &std::path::Path) -> MapSettings {
    let mut settings = relief_settings(folder, "png");
    settings.ground_relief.collapse_zoom = 18.0;
    settings.ground_relief.collapses_where_terrain_is_missing = false;
    settings.ground_relief.exaggeration = 1.0;
    settings.ground_relief.camera_clearance_metres = 30.0;
    settings.ground_relief.camera_terrain_zoom = 13;
    settings.scene.extrusion.rise_seconds = 0.0;
    settings
}

/// The eye's altitude over the sea and the valley's height under the eye,
/// in metres, for a camera over the valley: the point the camera looks at
/// lies on the terrain, the eye the pose's height over it.
fn eye_over_the_valley(state: map_camera::CameraState, globe_radius_scale: f64) -> (f64, f64) {
    let heights = |point: [f64; 2]| Some(valley_metres(point[0], point[1]));
    let follow = map_camera::terrain::TerrainFollow { heights: &heights, clearance_metres: 0.0, globe_radius_scale, sample_step_world: 0.0 };
    let centre = state.center_world_mercator;
    let latitude = map_geo::projection::latitude_from_normalized_world_y(centre[1]);
    let eye_ground = follow.eye_ground(centre, state.zoom, state.pitch, state.bearing, latitude);
    (valley_metres(centre[0], centre[1]) + follow.eye_height_metres(state.zoom, state.pitch, latitude), valley_metres(eye_ground[0], eye_ground[1]))
}

#[test]
fn a_low_camera_backed_into_a_ridge_is_kept_over_it_by_the_clearance() {
    // The terrain is the test's own: this runs without the fixtures.
    let terrain = terrain_under_manhattan("clearance", 8, valley_metres);
    let settings = valley_settings(&terrain);
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else {
        let _ = std::fs::remove_dir_all(&terrain);
        return;
    };
    engine.set_frame_time(Some(0.0));
    let globe_radius_scale = settings.presentation.globe_radius_scale;
    // On the valley floor looking north, the eye low over the floor, under the ridge's top behind it.
    let [latitude, longitude] = manhattan_north_by(0.0);
    engine.set_camera_position(latitude, longitude, 15.0, 0.0, 1.1).expect("Manhattan");
    frame_with_terrain(&mut engine);
    let (start, _) = eye_over_the_valley(engine.camera_state(), globe_radius_scale);
    assert!(start < 700.0, "the eye starts under the ridge's top: {start}");
    // The view backs south, the eye with it, into the ridge behind. Over
    // the terrain the eye keeps its altitude, the zoom taking up the
    // ground's rise under the point, until the ridge under the eye comes
    // within the clearance: then the eye backs off up its view ray. Kept at
    // its altitude, the eye would go into the ridge.
    let mut highest = f64::MIN;
    for step in 0..40 {
        engine.pan(0.0, -60.0);
        frame_with_terrain(&mut engine);
        let state = engine.camera_state();
        let (eye, ground) = eye_over_the_valley(state, globe_radius_scale);
        highest = highest.max(ground);
        assert!(eye >= ground, "step {step}: the eye at {eye:.1} m is under the ground at {ground:.1} m, the camera {state:?}");
        // Past the ridge's top the eye stays up: the zoom never comes back on its own.
        if highest < start - 60.0 {
            assert!((eye - start).abs() < 5.0, "step {step}: clear of the ridge the eye keeps its altitude, {eye:.1} m against {start:.1} m");
        }
    }
    engine.end_pan();
    let _ = std::fs::remove_dir_all(&terrain);
    assert!(highest > start + 200.0, "the eye went over the ridge, higher than it started at: {highest:.1} m against {start:.1} m");
}

#[test]
fn a_flight_over_a_ridge_does_not_pass_through_it() {
    // The terrain is the test's own: this runs without the fixtures.
    let terrain = terrain_under_manhattan("flight", 8, valley_metres);
    let settings = valley_settings(&terrain);
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else {
        let _ = std::fs::remove_dir_all(&terrain);
        return;
    };
    engine.set_frame_time(Some(0.0));
    let globe_radius_scale = settings.presentation.globe_radius_scale;
    let [latitude, longitude] = manhattan_north_by(0.0);
    let [beyond, _] = manhattan_north_by(6000.0);
    for altitude in [map_renderer::FlightAltitude::OverviewFirst, map_renderer::FlightAltitude::Direct] {
        // From the valley floor over the ridge to the north into the valley beyond, low and tilted.
        engine.set_camera_position(latitude, longitude, 15.0, 0.0, 1.1).expect("Manhattan");
        frame_with_terrain(&mut engine);
        assert!(engine.fly_to(beyond, longitude, 15.0, 0.0, 1.1, 2.0, None, altitude, 0.0).expect("a flight"));
        let mut crossed = false;
        for step in 1..=50 {
            engine.advance_animations(f64::from(step) * 0.04);
            validated_frame(&mut engine);
            let state = engine.camera_state();
            let (eye, ground) = eye_over_the_valley(state, globe_radius_scale);
            crossed |= metres_north_of_manhattan(state.center_world_mercator[1]) > 3000.0;
            assert!(eye > ground, "{altitude:?} at step {step}: the eye at {eye:.1} m is under the ground at {ground:.1} m");
        }
        assert!(crossed && !engine.is_flying(), "{altitude:?}: the flight crossed the ridge and landed");
    }
    let _ = std::fs::remove_dir_all(&terrain);
}

/// A plain under Manhattan 100 m up, and a range running east and west
/// twenty kilometres north of it, its crest 900 m over the plain.
fn plain_and_range_metres(_x: f64, y: f64) -> f64 {
    let north = metres_north_of_manhattan(y);
    100.0 + 900.0 * (-((north - 20_000.0) / 2500.0).powi(2)).exp()
}

/// Renders one frame at `seconds` on the frames' clock.
fn frame_at(engine: &mut MapEngine, seconds: f64) -> Option<map_renderer::TerrainSurroundings> {
    engine.set_frame_time(Some(seconds));
    validated_frame(engine);
    engine.terrain_surroundings()
}

#[test]
fn the_surroundings_turn_from_a_plain_to_the_mountains_by_the_half_life() {
    use map_renderer::TerrainSurroundingsKind::{Mountains, Plain};
    // The terrain is the test's own: this runs without the fixtures.
    let terrain = terrain_under_manhattan("surroundings", 8, plain_and_range_metres);
    let settings = valley_settings(&terrain);
    // The day's measure: a disc of 4 km, a plain under 150 m, mountains over 600 m, half the way in half a second.
    let measure = settings.ground_relief.surroundings;
    assert_eq!((measure.sample_radius_metres, measure.plain_below_metres, measure.mountains_above_metres, measure.smoothing_half_life), (4000.0, 150.0, 600.0, 0.5));
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else {
        let _ = std::fs::remove_dir_all(&terrain);
        return;
    };
    engine.set_frame_time(Some(0.0));
    assert_eq!(engine.terrain_surroundings(), None, "nothing before a frame");
    // Over the plain, looking east.
    let [plain_latitude, longitude] = manhattan_north_by(0.0);
    engine.set_camera_position(plain_latitude, longitude, 13.0, std::f64::consts::FRAC_PI_2, 1.0).expect("the plain");
    frame_with_terrain(&mut engine);
    let plain = engine.terrain_surroundings().expect("on the terrain");
    assert_eq!((plain.kind, plain.mountainousness, plain.ground_metres), (Plain, 0.0, 100.0), "{plain:?}");
    assert!(plain.height_span_metres < 5.0, "{plain:?}");
    assert_eq!(engine.take_terrain_surroundings_change(), Some(Some(plain)), "the host hears the first reading");
    assert_eq!(engine.take_terrain_surroundings_change(), None, "and nothing again until it changes");

    // On the crest, on a clock that stands still: the reading is what it finds.
    let [crest_latitude, _] = manhattan_north_by(20_000.0);
    engine.set_camera_position(crest_latitude, longitude, 13.0, std::f64::consts::FRAC_PI_2, 1.0).expect("the crest");
    frame_with_terrain(&mut engine);
    let crest = engine.terrain_surroundings().expect("on the terrain");
    assert_eq!((crest.kind, crest.mountainousness), (Mountains, 1.0), "{crest:?}");
    assert!(crest.height_span_metres > 700.0 && (crest.ground_metres - 1000.0).abs() < 10.0, "{crest:?}");
    assert_eq!(engine.take_terrain_surroundings_change(), Some(Some(crest)));
    // Back over the plain, its terrain still in, the span falls by half
    // every half second, the mountains held until it is under the plain's
    // threshold.
    engine.set_camera_position(plain_latitude, longitude, 13.0, std::f64::consts::FRAC_PI_2, 1.0).expect("the plain");
    let mut span = crest.height_span_metres;
    let mut seconds = 0.0;
    let mut kinds = Vec::new();
    while span > 1.0 {
        seconds += 0.5;
        let reading = frame_at(&mut engine, seconds).expect("on the terrain");
        assert!((reading.height_span_metres - (span / 2.0).round()).abs() <= 1.0, "at {seconds} s: {reading:?} after {span}");
        span = reading.height_span_metres;
        kinds.push(reading.kind);
    }
    let plain_from = kinds.iter().position(|&kind| kind == Plain).expect("the plain again");
    assert!(plain_from >= 2 && kinds[..plain_from].iter().all(|&kind| kind == Mountains), "{kinds:?}");
    let _ = std::fs::remove_dir_all(&terrain);
}

#[test]
fn the_mountain_air_veils_the_town_in_the_valley() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the mountain air's frame test is skipped");
        return;
    }
    // Manhattan in the valley, the ridges three kilometres north and south:
    // mountains by the day's measure.
    let terrain = terrain_under_manhattan("mountain-air", 8, valley_metres);
    let mut settings = valley_settings(&terrain);
    // A warm haze over the mountains, to tell it from the plain's air.
    let mountain_fog = map_renderer::scene::GroundFogSettings { color: Some([0.93, 0.74, 0.6].into()), ..settings.scene.mountain_ground_fog.clone().expect("the day's mountain air") };
    settings.scene.mountain_ground_fog = Some(mountain_fog);
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else {
        let _ = std::fs::remove_dir_all(&terrain);
        return;
    };
    engine.set_frame_time(Some(0.0));
    let [latitude, longitude] = manhattan_north_by(0.0);
    engine.set_camera_position(latitude, longitude, 14.0, 0.3, 1.1).expect("Manhattan");
    frame_with_terrain(&mut engine);
    let surroundings = engine.terrain_surroundings().expect("on the terrain");
    assert_eq!((surroundings.kind, surroundings.mountainousness), (map_renderer::TerrainSurroundingsKind::Mountains, 1.0), "{surroundings:?}");
    let mountain_air = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&mountain_air, 1080, 1920, "valley-mountain-air");
    // The same view in the plain's air.
    settings.scene.mountain_ground_fog = None;
    engine.set_settings(&settings);
    frame_with_terrain(&mut engine);
    let plain_air = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&plain_air, 1080, 1920, "valley-plain-air");
    let _ = std::fs::remove_dir_all(&terrain);
    let changed = mountain_air.as_chunks::<4>().0.iter().zip(plain_air.as_chunks::<4>().0).filter(|(a, b)| (0..3).any(|channel| a[channel].abs_diff(b[channel]) > 8)).count();
    assert!(changed > 1080 * 1920 / 10, "the mountain air shows over a tenth of the view: {changed} pixels");
}

#[test]
fn a_low_tilted_camera_looks_along_a_valley() {
    let terrain = terrain_under_manhattan("valley", 8, valley_metres);
    let settings = valley_settings(&terrain);
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else {
        let _ = std::fs::remove_dir_all(&terrain);
        return;
    };
    engine.set_frame_time(Some(0.0));
    // Low on the valley floor, tilted to look north east across it at the ridge beyond.
    let [latitude, longitude] = manhattan_north_by(0.0);
    engine.set_camera_position(latitude, longitude, 14.0, 0.4, 1.25).expect("Manhattan");
    frame_with_terrain(&mut engine);
    // A pan up the valley and a pinch in keep the eye over the floor, under the ridges' tops.
    engine.pan(0.0, 120.0);
    engine.end_pan();
    engine.zoom_about(1.2, 540.0, 960.0);
    frame_with_terrain(&mut engine);
    let (eye, ground) = eye_over_the_valley(engine.camera_state(), settings.presentation.globe_radius_scale);
    keep_frame(&engine.read_pixels().expect("an offscreen frame"), 1080, 1920, "manhattan-valley-low");
    let _ = std::fs::remove_dir_all(&terrain);
    assert!(eye > ground && eye < 850.0, "the eye at {eye:.1} m is over the floor at {ground:.1} m, under the ridges' tops");
}

#[test]
fn the_names_stand_on_the_slopes_round_zermatt() {
    let Some(terrain) = fixture_terrain() else {
        eprintln!("no terrain fixtures, the relief's labels frame test is skipped");
        return;
    };
    let mut settings = relief_settings(&terrain, "webp");
    settings.ground_relief.collapses_where_terrain_is_missing = false;
    let Some(mut engine) = engine_drawing(&tile_settings().with_labels(label_images()), &settings) else { return };
    // Over the valley of Zermatt, looking up it to the south west.
    engine.set_camera_position(46.05, 7.76, 11.5, 200f64.to_radians(), 55f64.to_radians()).expect("Zermatt");
    frame_with_terrain(&mut engine);
    let raised_stats = frame_with_tiles(&mut engine);
    let raised = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&raised, 1080, 1920, "zermatt-names-relief");

    settings.ground_relief.is_enabled = false;
    engine.set_settings(&settings);
    frame_with_terrain(&mut engine);
    let flat_stats = frame_with_tiles(&mut engine);
    let flat = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&flat, 1080, 1920, "zermatt-names-flat");
    eprintln!("{} labels shown on the relief, {} on the plane", raised_stats.labels_shown, flat_stats.labels_shown);
    assert!(raised_stats.labels_shown > 0 && flat_stats.labels_shown > 0, "{raised_stats:?} {flat_stats:?}");
}

#[test]
fn the_ridges_round_zermatt_cast_shadows_under_a_low_sun() {
    let Some(terrain) = fixture_terrain() else {
        eprintln!("no terrain fixtures, the relief's shadows frame test is skipped");
        return;
    };
    let mut settings = relief_settings(&terrain, "webp");
    // A low sun from the north west, and shadows at the relief's zooms.
    settings.scene.light.direction = [-0.55, 0.45, 0.22];
    settings.scene.shadows.strength = map_style::support::ZoomCurve::constant(0.6);
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else { return };
    engine.set_frame_time(Some(0.0));
    engine.set_camera_position(46.0, 7.72, 10.6, 225.0, 25.0).expect("Zermatt");
    frame_with_terrain(&mut engine);
    let shaded = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&shaded, 1080, 1920, "zermatt-ridge-shadows");

    settings.ground_relief.casts_shadows = false;
    engine.set_settings(&settings);
    frame_with_terrain(&mut engine);
    let unshaded = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&unshaded, 1080, 1920, "zermatt-no-ridge-shadows");

    // The ridges darken the slopes behind them and nothing else changes.
    let middle: Vec<usize> = (700..1500).flat_map(|y| (100..980).map(move |x| (y * 1080 + x) * 4)).collect();
    let light = |pixels: &[u8], at: usize| pixels[at] as u32 + pixels[at + 1] as u32 + pixels[at + 2] as u32;
    let darker = middle.iter().filter(|&&at| light(&shaded, at) + 24 < light(&unshaded, at)).count();
    let lighter = middle.iter().filter(|&&at| light(&shaded, at) > light(&unshaded, at) + 24).count();
    assert!(darker * 50 > middle.len(), "the ridges cast: {darker} of {} pixels darker", middle.len());
    assert!(lighter * 200 < middle.len(), "the shadows only darken: {lighter} pixels lighter");
}

/// The mean light of a frame's pixels in the middle of the view, 0 to 255.
fn middle_light(pixels: &[u8]) -> f64 {
    let middle: Vec<usize> = (700..1220).flat_map(|y| (300..780).map(move |x| (y * 1080 + x) * 4)).collect();
    middle.iter().map(|&at| (pixels[at] as f64 + pixels[at + 1] as f64 + pixels[at + 2] as f64) / 3.0).sum::<f64>() / middle.len() as f64
}

/// Draws the map by the night's file, or by the day's again: the two
/// files the engines ship (`map_style_file::presets`), each whole.
fn set_night(engine: &mut MapEngine, night: bool) {
    engine.set_settings(&settings_of(if night { MapSettings::night } else { MapSettings::day }));
}

#[test]
fn night_and_day_switch_with_the_map_kept_on_screen() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the tile frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the checkout beside this one".to_owned()));
        return;
    }
    let Some(mut engine) = engine() else { return };
    engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    let day = frame_with_tiles(&mut engine);
    let day_pixels = engine.read_pixels().expect("an offscreen frame");

    // The first frame after the switch draws every tile it drew: the tiles
    // stay as stand-ins, and none is blank meanwhile. Their colours are the
    // frame's palette's, the night's from this frame on, so the stand-ins
    // are dark already: only what the tiles bake (the labels) waits for
    // the night's tiles.
    set_night(&mut engine, true);
    let switched = validated_frame(&mut engine);
    assert_eq!(switched.tile_stats.placements, day.tile_stats.placements, "{switched:?}");
    assert_eq!(switched.tile_stats.draws, day.tile_stats.draws, "{switched:?}");
    assert!(switched.tile_stats.stale > 0, "the tiles held are stand-ins now: {switched:?}");
    assert!(engine.is_loading(), "the tiles are asked for again in the night's palette");
    let switched_pixels = engine.read_pixels().expect("an offscreen frame");
    let switched_light = middle_light(&switched_pixels);
    assert!(switched_light < middle_light(&day_pixels) * 0.3, "the stand-ins wear the night's palette: {switched_light:.0}");

    // Once they land, no stand-in is left, and the map is the night's: dark.
    let night = frame_with_tiles(&mut engine);
    assert_eq!(night.tile_stats.stale, 0, "{night:?}");
    assert_eq!(night.tile_stats.draws, day.tile_stats.draws, "the same map in another palette: {night:?}");
    let night_pixels = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&night_pixels, 1080, 1920, "moscow-z14-night");
    let (day_light, night_light) = (middle_light(&day_pixels), middle_light(&night_pixels));
    // About 43 against 227 by day: the night palette's own values, written as they are.
    assert!(night_light < day_light * 0.3, "the night is dark: {night_light:.0} against {day_light:.0} by day");

    // And back to day: the very frame the day drew.
    set_night(&mut engine, false);
    frame_with_tiles(&mut engine);
    assert!(engine.read_pixels().expect("an offscreen frame") == day_pixels, "the day again is the day's frame");
}

/// The share of a frame's pixels, sampled on a grid, that are the background (the frame's clear colour).
fn background_share(pixels: &[u8], region: (usize, usize, usize, usize)) -> f64 {
    let (x0, y0, x1, y1) = region;
    let mut total = 0;
    let mut background = 0;
    for y in (y0..y1).step_by(8) {
        for x in (x0..x1).step_by(8) {
            let at = (y * 1080 + x) * 4;
            total += 1;
            if is_background(&pixels[at..at + 3]) {
                background += 1;
            }
        }
    }
    background as f64 / total as f64
}

#[test]
fn the_globe_draws_its_tiles_round_and_lit() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the globe frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the checkout beside this one".to_owned()));
        return;
    }
    let Some(mut engine) = engine() else { return };
    starless(&mut engine);
    airless(&mut engine);
    // The whole planet over Moscow, the fixtures' tiles of zooms 0 to 2.
    engine.set_camera_position(55.75, 37.62, 0.5, 0.0, 0.0).expect("the globe");
    let stats = frame_with_tiles(&mut engine);
    assert!(stats.spherical, "zoom 0.5 is the globe: {stats:?}");
    assert!(stats.tile_stats.placements > 0 && stats.tile_stats.draws > stats.tile_stats.placements, "the marks and the ground: {stats:?}");
    let pixels = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&pixels, 1080, 1920, "globe-z0.5");
    // Round: space in the corners, the planet in the middle.
    assert!(background_share(&pixels, (0, 0, 120, 120)) > 0.99, "a corner is off the planet");
    assert!(background_share(&pixels, (440, 860, 640, 1060)) < 0.01, "the middle is the planet");
    // The sun over the Atlantic leaves Asia, east of Moscow, toward the night: the east limb is darker than the west.
    let light = |x0: usize, x1: usize| {
        let (mut sum, mut count) = (0.0f64, 0.0f64);
        for y in (900..1020).step_by(4) {
            for x in (x0..x1).step_by(4) {
                let at = (y * 1080 + x) * 4;
                if !is_background(&pixels[at..at + 3]) {
                    sum += (pixels[at] as f64 + pixels[at + 1] as f64 + pixels[at + 2] as f64) / 3.0;
                    count += 1.0;
                }
            }
        }
        sum / count.max(1.0)
    };
    let (west, east) = (light(200, 380), light(700, 880));
    assert!(east < west - 10.0, "the night side is darker: east {east:.0}, west {west:.0}");

    // What a frame of the globe costs here, its tiles in: measured, not asserted.
    let started = Instant::now();
    for _ in 0..20 {
        engine.render().expect("a frame");
        let _ = engine.read_pixels();
    }
    eprintln!("globe frame: {:.1} ms, read back included", started.elapsed().as_secs_f64() * 1000.0 / 20.0);

    // Nearer, the globe still, and the planet fills the view.
    engine.set_camera_position(55.75, 37.62, 4.5, 0.0, 0.0).expect("nearer");
    let near = frame_with_tiles(&mut engine);
    assert!(near.spherical, "{near:?}");
    let pixels = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&pixels, 1080, 1920, "globe-z4.5");
    assert!(background_share(&pixels, (0, 0, 1080, 1920)) < 0.01, "the planet fills the view at zoom 4.5");
}

#[test]
fn the_unroll_draws_through_the_morph_and_lands_on_the_plane() {
    let Some(mut engine) = engine() else { return };
    // The unroll's pipelines, marks and ground (the fixtures have no tiles here: they draw what is resident), validated frame by frame.
    for zoom in [5.9, 6.2, 6.6, 6.95] {
        engine.set_camera_position(55.75, 37.62, zoom, 0.3, 0.4).expect("the unroll");
        let stats = validated_frame(&mut engine);
        assert!(stats.spherical, "zoom {zoom} is the globe's unroll: {stats:?}");
    }
    engine.set_camera_position(55.75, 37.62, 7.5, 0.0, 0.0).expect("past it");
    assert!(!validated_frame(&mut engine).spherical, "zoom 7.5 is the plane");
}

#[test]
fn the_polar_cap_closes_the_globe_past_the_last_tile_row() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the polar cap test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the checkout beside this one".to_owned()));
        return;
    }
    let Some(mut engine) = engine() else { return };
    starless(&mut engine);
    // Over the Mercator edge's last latitude the pole lies a few degrees north of the middle of the view.
    engine.set_camera_position(85.0, 37.62, 1.0, 0.0, 0.0).expect("the north");
    let stats = frame_with_tiles(&mut engine);
    assert!(stats.spherical, "{stats:?}");
    let pixels = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&pixels, 1080, 1920, "globe-north-cap");
    // Past the tiles' last row the planet goes on: no background shows through at the pole.
    assert!(background_share(&pixels, (440, 760, 640, 960)) < 0.01, "the pole is covered");
}

/// The colours of a region's pixels that are not the background, each
/// channel to its top four bits, with how many pixels wear each.
fn ground_colours(pixels: &[u8], (x0, y0, x1, y1): (usize, usize, usize, usize)) -> std::collections::HashMap<[u8; 3], usize> {
    let mut colours = std::collections::HashMap::new();
    for y in (y0..y1).step_by(2) {
        for x in (x0..x1).step_by(2) {
            let at = (y * 1080 + x) * 4;
            let pixel = &pixels[at..at + 3];
            if !is_background(pixel) {
                *colours.entry([pixel[0] & 0xf0, pixel[1] & 0xf0, pixel[2] & 0xf0]).or_insert(0) += 1;
            }
        }
    }
    colours
}

#[test]
fn the_overview_paints_the_biomes_on_the_globe_and_credits_them() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the overview frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the checkout beside this one".to_owned()));
        return;
    }
    let with = tile_settings().with_overview(std::sync::Arc::from(map_assets::OVERVIEW.bytes));
    let (Some(mut plain), Some(mut overview)) = (engine(), engine_with(&with)) else { return };
    starless(&mut plain);
    starless(&mut overview);
    // Africa from above, the Sahara to the rain forest, the fixtures' globe tiles.
    let frame = |engine: &mut MapEngine, name: &str| {
        engine.set_camera_position(8.0, 20.0, 2.5, 0.0, 0.0).expect("Africa");
        let stats = frame_with_tiles(engine);
        assert!(stats.spherical, "{stats:?}");
        let pixels = engine.read_pixels().expect("an offscreen frame");
        keep_frame(&pixels, 1080, 1920, name);
        pixels
    };
    let (plain_pixels, overview_pixels) = (frame(&mut plain, "africa-z2.5-plain"), frame(&mut overview, "africa-z2.5-overview"));
    // The middle of the view, all of it land.
    let region = (340, 760, 740, 1160);
    let (plain_colours, overview_colours) = (ground_colours(&plain_pixels, region), ground_colours(&overview_pixels, region));
    // Without the overview, the land the tiles' own cover leaves bare is
    // the plain land's near white; with it, the biomes paint it all.
    let bare_share = |colours: &std::collections::HashMap<[u8; 3], usize>| {
        let total: usize = colours.values().sum();
        let bare: usize = colours.iter().filter(|(colour, _)| colour.iter().all(|channel| *channel >= 0xe0) && colour.iter().max().unwrap() - colour.iter().min().unwrap() <= 0x10).map(|(_, count)| count).sum();
        bare as f64 / total.max(1) as f64
    };
    let (plain_bare, overview_bare) = (bare_share(&plain_colours), bare_share(&overview_colours));
    assert!(plain_bare > 0.3, "without the overview much land is bare: {plain_bare:.2} of it");
    assert!(overview_bare < 0.05, "the biomes cover the land: {overview_bare:.2} of it is bare");
    let differing = plain_pixels.as_chunks::<4>().0.iter().zip(overview_pixels.as_chunks::<4>().0).filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(a, b)| a.abs_diff(*b) > 8)).count();
    assert!(differing as f64 > 0.2 * (1080.0 * 1920.0), "the overview changes much of the planet: {differing} pixels");

    // The credit: below zoom 8 with the overview, never without, after the engine's own and the tiles'.
    const ENGINE: &str = "Powered by ImmersiveMap";
    assert_eq!(overview.visible_credits(), [ENGINE, "© OpenStreetMap", map_renderer::OVERVIEW_CREDIT]);
    assert_eq!(overview.visible_credits_mask(), 0b111);
    assert_eq!(plain.visible_credits(), [ENGINE, "© OpenStreetMap"]);
    overview.set_camera_position(8.0, 20.0, 8.5, 0.0, 0.0).expect("nearer");
    assert_eq!(overview.visible_credits(), [ENGINE, "© OpenStreetMap"]);
    assert_eq!(overview.visible_credits_mask(), 0b011);
}

#[test]
fn the_stars_shine_round_the_globe_and_never_on_it() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the starfield frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the checkout beside this one".to_owned()));
        return;
    }
    let (Some(mut stars), Some(mut plain)) = (engine(), engine()) else { return };
    starless(&mut plain);
    let frame = |engine: &mut MapEngine, zoom: f64, time: f64, name: &str| {
        engine.set_frame_time(Some(time));
        engine.set_camera_position(55.75, 37.62, zoom, 0.0, 0.0).expect("the globe");
        frame_with_tiles(engine);
        let pixels = engine.read_pixels().expect("an offscreen frame");
        keep_frame(&pixels, 1080, 1920, name);
        pixels
    };
    // The whole planet, with space above and below it.
    let before = stars.star_draws();
    let (starry, starless_pixels) = (frame(&mut stars, 1.0, 0.0, "stars-z1"), frame(&mut plain, 1.0, 0.0, "starless-z1"));
    assert!(stars.star_draws() > before, "the stars are drawn round the globe");
    assert_eq!(plain.star_draws(), 0, "no stars, no draw");
    let differs = |a: &[u8], b: &[u8], (x0, y0, x1, y1): (usize, usize, usize, usize)| {
        let mut count = 0;
        for y in y0..y1 {
            for x in x0..x1 {
                let at = (y * 1080 + x) * 4;
                count += usize::from(a[at..at + 3].iter().zip(&b[at..at + 3]).any(|(a, b)| a.abs_diff(*b) > 2));
            }
        }
        count
    };
    // Above the planet: stars on space, where the starless frame is space
    // alone. The sky is sparse there, a few dozen sprites (about 90 pixels
    // here, as on the web at this camera).
    let lit = differs(&starry, &starless_pixels, (0, 0, 1080, 300));
    assert!(lit > 40, "stars light the space above the planet: {lit} pixels");
    assert!(starless_pixels[..1080 * 300 * 4].as_chunks::<4>().0.iter().all(|pixel| is_background(pixel)), "space and the atmosphere's glow alone without stars");
    // On the planet the stars never show: the middle is the same with and
    // without them. The same engine drawn again without its stars, so the
    // planet is of the same tiles (two engines under load may settle on
    // different ones).
    let scene = stars.scene_settings();
    starless(&mut stars);
    let own_starless = frame(&mut stars, 1.0, 0.0, "stars-z1-off");
    stars.set_scene_settings(scene);
    assert_eq!(differs(&starry, &own_starless, (340, 760, 740, 1160)), 0, "no star on the planet");
    // They twinkle with the clock, off the planet only.
    let later = frame(&mut stars, 1.0, 1.5, "stars-z1-later");
    assert!(differs(&starry, &later, (0, 0, 1080, 300)) > 0, "the stars twinkle");
    assert_eq!(differs(&starry, &later, (340, 760, 740, 1160)), 0, "the planet does not");

    // What the stars cost, the same camera with and without them: measured, not asserted.
    let time = |engine: &mut MapEngine| {
        let started = Instant::now();
        for _ in 0..20 {
            engine.render().expect("a frame");
            let _ = engine.read_pixels();
        }
        started.elapsed().as_secs_f64() * 1000.0 / 20.0
    };
    let (with, without) = (time(&mut stars), time(&mut plain));
    eprintln!("star frame: {with:.1} ms with the stars, {without:.1} ms without, read back included");

    // Where the resting planet fills the view the stars are not drawn at all.
    let before = stars.star_draws();
    frame(&mut stars, 4.5, 0.0, "stars-z4.5");
    assert_eq!(stars.star_draws(), before, "no star draw where the planet fills the view");
    // Through the unroll they are, as space gives way to the map's colour, and on the plane they are not.
    stars.set_camera_position(55.75, 37.62, 6.6, 0.0, 0.0).expect("the unroll");
    validated_frame(&mut stars);
    assert!(stars.star_draws() > before, "the stars stay through the unroll");
    let before = stars.star_draws();
    stars.set_camera_position(55.75, 37.62, 7.5, 0.0, 0.0).expect("the plane");
    validated_frame(&mut stars);
    assert_eq!(stars.star_draws(), before, "no stars on the plane");
}

#[test]
fn the_air_wraps_the_globe_and_lies_over_the_tilted_plane() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the air frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the checkout beside this one".to_owned()));
        return;
    }
    let (Some(mut airy), Some(mut airless_engine)) = (engine(), engine()) else { return };
    starless(&mut airy);
    starless(&mut airless_engine);
    airless(&mut airless_engine);
    let frame = |engine: &mut MapEngine, zoom: f64, pitch: f64, name: &str| {
        engine.set_frame_time(Some(0.0));
        engine.set_camera_position(55.75, 37.62, zoom, 0.0, pitch).expect("a camera");
        frame_with_tiles(engine);
        let pixels = engine.read_pixels().expect("an offscreen frame");
        keep_frame(&pixels, 1080, 1920, name);
        pixels
    };
    // The globe: the halo lies over space above the limb, blue, and fades out into it.
    let (with_air, without) = (frame(&mut airy, 1.0, 0.0, "air-globe-z1"), frame(&mut airless_engine, 1.0, 0.0, "airless-globe-z1"));
    let limb = (0..1920).find(|&y| !is_background(&pixel_at(&without, 540, y))).expect("the planet is in the view");
    let halo = pixel_at(&with_air, 540, limb - 20);
    let bare = pixel_at(&without, 540, limb - 20);
    assert!(halo[2] > bare[2] + 30 && halo[2] > halo[0] + 30, "the halo is blue over space: {halo:?} against {bare:?}");
    assert!(near(pixel_at(&with_air, 540, 4), pixel_at(&without, 540, 4), 12), "far from the limb the glow is faint");
    assert!(near(pixel_at(&with_air, 540, 960), pixel_at(&without, 540, 960), 2), "the planet's middle is untouched");

    // The tilted plane: the sky above the line, its colour at the top whitening toward the line.
    let day = frame(&mut airy, 13.0, 80.0, "air-tilted-z13");
    let top = pixel_at(&day, 540, 4);
    assert!(near(top, [102, 168, 255], 3), "the day's sky at the top: {top:?}");
    let line = (0..1920).find(|&y| near(pixel_at(&day, 540, y), [247, 247, 250], 2)).expect("the line whitens to the horizon's colour");
    let brightness = |y: usize| pixel_at(&day, 540, y).iter().map(|&c| u32::from(c)).sum::<u32>();
    assert!((4..line).step_by(16).collect::<Vec<_>>().windows(2).all(|pair| brightness(pair[0]) <= brightness(pair[1])), "the sky whitens down to the line at {line}");
    // By night the air is navy.
    set_night(&mut airy, true);
    let night = frame(&mut airy, 13.0, 80.0, "air-tilted-night-z13");
    assert!(near(pixel_at(&night, 540, 4), [8, 13, 28], 3), "the night's sky at the top: {:?}", pixel_at(&night, 540, 4));
    assert!(near(pixel_at(&night, 540, line), [23, 31, 56], 3), "the night's horizon: {:?}", pixel_at(&night, 540, line));

    // What the air costs over the tilted city, the same camera with and
    // without it (sky, haze and ground fog off): measured, not asserted.
    set_night(&mut airy, false);
    let mut scene = airless_engine.scene_settings();
    scene.fog.is_enabled = false;
    scene.ground_fog.is_enabled = false;
    airless_engine.set_scene_settings(scene);
    frame(&mut airless_engine, 13.0, 80.0, "airless-tilted-z13");
    let time = |engine: &mut MapEngine| {
        let started = Instant::now();
        for _ in 0..20 {
            engine.render().expect("a frame");
            let _ = engine.read_pixels();
        }
        started.elapsed().as_secs_f64() * 1000.0 / 20.0
    };
    let with = time(&mut airy);
    let mut scene = airy.scene_settings();
    scene.ground_fog.is_enabled = false;
    airy.set_scene_settings(scene);
    frame(&mut airy, 13.0, 80.0, "air-tilted-fogless-z13");
    let (fogless, without) = (time(&mut airy), time(&mut airless_engine));
    eprintln!("air frame: {with:.1} ms with the air, {fogless:.1} ms without the ground fog, {without:.1} ms without, tilted at zoom 13, read back included");
}

/// The label images as a host ships them, from the core's assets.
fn label_images() -> map_renderer::labels::atlases::LabelImages {
    map_renderer::labels::atlases::LabelImages {
        text_atlas: Some(std::sync::Arc::from(map_assets::TEXT_ATLAS.bytes)),
        thin_text_atlas: Some(std::sync::Arc::from(map_assets::THIN_TEXT_ATLAS.bytes)),
        poi_sprites: std::sync::Arc::from(map_assets::POI_SPRITES.bytes),
    }
}

#[test]
fn the_tiles_lay_their_labels_out_when_the_host_ships_the_images() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut without) = engine() else { return };
    let Some(mut with) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    assert!(!without.has_labels() && with.has_labels());
    for engine in [&mut without, &mut with] {
        engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    }
    let (bare, labelled) = (frame_with_tiles(&mut without).tile_stats, frame_with_tiles(&mut with).tile_stats);
    assert_eq!(bare.labels, 0, "{bare:?}");
    assert!(labelled.labels > 0, "central Moscow has names: {labelled:?}");
    // The labels add to the tiles, and draw in a pass of their own: the same tile draws.
    assert!(labelled.resident_bytes > bare.resident_bytes, "{bare:?} {labelled:?}");
    assert_eq!(labelled.draws, bare.draws);
    eprintln!("labels: {} in {} tiles, {} bytes against {}", labelled.labels, labelled.resident, labelled.resident_bytes, bare.resident_bytes);
}

#[test]
fn the_names_of_moscow_draw_over_the_map() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut without) = engine() else { return };
    let Some(mut with) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    for engine in [&mut without, &mut with] {
        engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
        starless(engine);
    }
    let bare = frame_with_tiles(&mut without);
    // Settled: the tiles landed and the names faded in.
    let labelled = frame_with_tiles(&mut with);
    assert_eq!(bare.labels_shown, 0);
    assert!(labelled.labels_shown > 0, "{labelled:?}");
    assert!(labelled.labels_shown < labelled.tile_stats.labels, "the collisions keep some out: {labelled:?}");
    let (a, b) = (without.read_pixels().expect("offscreen"), with.read_pixels().expect("offscreen"));
    keep_frame(&a, 1080, 1920, "moscow-bare");
    keep_frame(&b, 1080, 1920, "moscow-labels");
    let changed = a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).filter(|(x, y)| x[..3] != y[..3]).count();
    let share = changed as f64 / (1080.0 * 1920.0);
    eprintln!("{} labels shown of {}, {:.2}% of the pixels changed", labelled.labels_shown, labelled.tile_stats.labels, share * 100.0);
    // Names over a city: more than a sprinkle, far less than the map.
    assert!(share > 0.002 && share < 0.25, "{share}");
    // A still camera keeps its decision: the same names the next frame.
    let again = validated_frame(&mut with);
    assert_eq!(again.labels_shown, labelled.labels_shown);
}

#[test]
fn the_road_names_lie_along_the_streets() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    starless(&mut engine);
    // Moscow's centre at street level, from above and tilted, then turned half round: the names read the same way up.
    for (zoom, bearing, pitch, name) in [(16.0, 0.0, 0.0, "roads-moscow"), (16.0, 0.0, 0.9, "roads-moscow-tilted"), (16.0, 3.0, 0.9, "roads-moscow-turned")] {
        engine.set_camera_position(55.7539, 37.6208, zoom, bearing, pitch).expect("Moscow");
        let stats = frame_with_tiles(&mut engine);
        keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, name);
        eprintln!("{name}: {} road names shown, {} labels in all", stats.road_names_shown, stats.labels_shown);
        assert!(stats.road_names_shown > 0, "{name} names its streets: {stats:?}");
        assert!(stats.road_names_shown < stats.labels_shown, "{name} keeps its other names: {stats:?}");
    }
    // On the globe the road names are not placed.
    engine.set_camera_position(55.75, 37.62, 3.0, 0.0, 0.0).expect("the globe");
    let globe = frame_with_tiles(&mut engine);
    assert_eq!(globe.road_names_shown, 0, "{globe:?}");
}

#[test]
fn the_names_stand_on_the_globe_and_through_the_unroll() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    starless(&mut engine);
    // Over Moscow on the globe; over Vienna through the unroll, where the fixtures hold the zoom 5 tiles.
    for (latitude, longitude, zoom, name) in [(55.75, 37.62, 2.5, "globe"), (55.75, 37.62, 4.5, "globe-near"), (48.2, 16.37, 5.5, "unroll"), (48.2, 16.37, 5.9, "unroll-late")] {
        engine.set_camera_position(latitude, longitude, zoom, 0.0, 0.0).expect("the globe");
        let stats = frame_with_tiles(&mut engine);
        assert!(stats.spherical, "zoom {zoom} is the globe or its unroll: {stats:?}");
        assert!(stats.labels_shown > 0, "zoom {zoom} names the countries and the cities: {stats:?}");
        keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, &format!("labels-{name}"));
        eprintln!("zoom {zoom}: {} labels shown", stats.labels_shown);
    }
}

#[test]
fn images_that_do_not_decode_leave_the_map_without_labels() {
    let junk: std::sync::Arc<[u8]> = std::sync::Arc::from(&b"not an image"[..]);
    let images = map_renderer::labels::atlases::LabelImages { text_atlas: Some(junk.clone()), ..label_images() };
    let Some(mut engine) = engine_with(&tile_settings().with_labels(images)) else { return };
    assert!(!engine.has_labels());
    validated_frame(&mut engine);
}

#[test]
fn the_water_names_lie_on_the_water() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    starless(&mut engine);
    // The letters of a box around the Black Sea's name, at the centre of the frame: darker than the water.
    let letters = |engine: &MapEngine| {
        let pixels = engine.read_pixels().expect("offscreen");
        let mut count = 0;
        for y in 930..990 {
            for x in 420..660 {
                let pixel = &pixels[(y * 1080 + x) * 4..][..3];
                if pixel[0] < 130 && pixel[2] > 150 {
                    count += 1;
                }
            }
        }
        count
    };
    // On the globe over the name's anchor, from the zoom it ships at (4): there, and not half a zoom before.
    engine.set_camera_position(43.95, 33.96, 4.5, 0.0, 0.0).expect("the Black Sea");
    let stats = frame_with_tiles(&mut engine);
    keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, "surface-black-sea");
    assert!(stats.spherical && stats.surface_names_shown > 0, "{stats:?}");
    let shown = letters(&engine);
    assert!(shown > 100, "the Black Sea's name is painted on it: {shown} pixels of letters");
    engine.set_camera_position(43.95, 33.96, 3.5, 0.0, 0.0).expect("the Black Sea");
    frame_with_tiles(&mut engine);
    assert_eq!(letters(&engine), 0, "no name before its zoom");
}

#[test]
fn the_labels_go_off_and_change_their_language() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    starless(&mut engine);
    engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    let english = frame_with_tiles(&mut engine);
    let english_pixels = engine.read_pixels().expect("offscreen");
    assert!(english.labels_shown > 0, "{english:?}");
    assert_eq!(engine.label_settings(), day().labels);

    // Not shown: nothing is placed, and nothing is parsed, so they are back in the next frame.
    engine.set_label_settings(map_renderer::LabelSettings { is_enabled: false, ..day().labels });
    let hidden = validated_frame(&mut engine);
    assert_eq!(hidden.labels_shown + hidden.surface_names_shown, 0, "{hidden:?}");
    assert!(!engine.is_loading(), "the tiles keep their text");
    let hidden_pixels = engine.read_pixels().expect("offscreen");
    engine.set_label_settings(day().labels);
    assert!(validated_frame(&mut engine).labels_shown > 0, "shown again with nothing loaded");

    // Not prepared: the tiles are parsed again without text, and nothing is placed meanwhile.
    engine.set_label_settings(map_renderer::LabelSettings { is_prepared: false, ..day().labels });
    let first = validated_frame(&mut engine);
    assert_eq!(first.labels_shown + first.surface_names_shown, 0, "{first:?}");
    assert!(engine.is_loading(), "the tiles are parsed again");
    let off = frame_with_tiles(&mut engine);
    assert_eq!(off.labels_shown, 0, "{off:?}");
    let off_pixels = engine.read_pixels().expect("offscreen");
    assert_eq!(hidden_pixels, off_pixels, "a map that hides its labels is the map without them");

    // On again, in Russian: the names are other words.
    engine.set_label_settings(map_renderer::LabelSettings { language: map_renderer::LabelLanguage::new("ru"), ..day().labels });
    let russian = frame_with_tiles(&mut engine);
    let russian_pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&russian_pixels, 1080, 1920, "labels-moscow-russian");
    assert!(russian.labels_shown > 0, "{russian:?}");

    engine.set_label_settings(day().labels);
    frame_with_tiles(&mut engine);
    let again = engine.read_pixels().expect("offscreen");
    let differing = |a: &[u8], b: &[u8]| a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count();
    let (off_diff, russian_diff, again_diff) = (differing(&english_pixels, &off_pixels), differing(&english_pixels, &russian_pixels), differing(&english_pixels, &again));
    eprintln!("pixels differing from English: off {off_diff}, Russian {russian_diff}, English again {again_diff}");
    assert!(off_diff > 1000, "the labels' pixels go: {off_diff}");
    assert!(russian_diff > 1000, "the Russian names are drawn: {russian_diff}");
    assert!(again_diff * 20 < russian_diff, "English again draws as before: {again_diff}");
}

/// Fonts that draw every character as a box of ink 24 texels wide and 36
/// tall above the baseline, and keep the texts they were asked to draw.
#[derive(Default)]
struct BoxFonts {
    drawn: std::sync::Mutex<Vec<(String, bool)>>,
}

impl map_renderer::GlyphHost for BoxFonts {
    fn measure(&self, text: &str, _bold: bool) -> [f32; 5] {
        let width = 24.0 * text.chars().count() as f32;
        let margin = map_renderer::labels::system_glyphs::MARGIN;
        if text.trim().is_empty() { [width, 0.0, 0.0, 0.0, 0.0] } else { [width, -margin, -margin, width + margin, 36.0 + margin] }
    }

    fn word_starts(&self, text: &str) -> Vec<u32> {
        (0..text.encode_utf16().count() as u32).collect()
    }

    fn line_height(&self, _bold: bool) -> f32 {
        1.2
    }

    fn identity(&self) -> String {
        "boxes".to_owned()
    }
}

impl map_renderer::SystemFonts for BoxFonts {
    fn draw(&self, text: &str, bold: bool, left: i32, top: i32, width: u32, height: u32) -> Vec<u8> {
        self.drawn.lock().unwrap().push((text.to_owned(), bold));
        let ink_width = 24 * text.chars().count() as i32;
        let mut coverage = vec![0u8; (width * height) as usize];
        for row in 0..height as i32 {
            for column in 0..width as i32 {
                // The pen's place is at (-left, top); the ink rises 36 above it.
                let (x, y) = (column + left, top - row);
                if (0..ink_width).contains(&x) && (1..=36).contains(&y) {
                    coverage[(row as u32 * width + column as u32) as usize] = 255;
                }
            }
        }
        coverage
    }
}

/// Where the glyphs come from is the style file's word: the host's fonts
/// are used when the file asks for the system's glyphs, and only then.
#[test]
fn the_style_file_says_where_the_glyphs_come_from() {
    use map_renderer::{GlyphChoice, LabelGlyphs};
    let fonts = std::sync::Arc::new(BoxFonts::default());
    let system = MapSettings { label_glyphs: LabelGlyphs::System, ..shipped_day() };
    let baked = MapSettings { label_glyphs: LabelGlyphs::Baked, ..shipped_day() };
    let with_fonts = tile_settings().with_system_fonts(fonts);
    assert!(matches!(with_fonts.glyph_choice(&system), GlyphChoice::System(_)));
    assert!(matches!(with_fonts.glyph_choice(&baked), GlyphChoice::Baked));
    assert!(matches!(tile_settings().glyph_choice(&system), GlyphChoice::Baked), "a host without fonts draws the baked glyphs");
}

#[test]
fn the_names_in_every_script_are_drawn_with_the_hosts_fonts() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the system glyph test is skipped");
        return;
    }
    let fonts = std::sync::Arc::new(BoxFonts::default());
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images()).with_system_fonts(fonts.clone())) else { return };
    assert!(engine.has_labels());
    starless(&mut engine);
    engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    engine.set_label_settings(map_renderer::LabelSettings { is_enabled: false, ..day().labels });
    frame_with_tiles(&mut engine);
    let off = engine.read_pixels().expect("offscreen");

    // In Arabic: the names the baked atlases cannot write are chosen, set and drawn.
    engine.set_label_settings(map_renderer::LabelSettings { language: map_renderer::LabelLanguage::new("ar"), ..day().labels });
    let arabic = frame_with_tiles(&mut engine);
    let arabic_pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&arabic_pixels, 1080, 1920, "system-glyphs-moscow-arabic");
    assert!(arabic.labels_shown > 0, "{arabic:?}");
    let drawn = fonts.drawn.lock().unwrap().clone();
    let joined: Vec<&String> = drawn.iter().map(|(text, _)| text).filter(|text| text.chars().count() > 1 && text.chars().all(|c| ('\u{600}'..='\u{6ff}').contains(&c))).collect();
    eprintln!("{} pictures drawn, {} of them whole Arabic words, e.g. {:?}", drawn.len(), joined.len(), joined.iter().take(3).collect::<Vec<_>>());
    assert!(!joined.is_empty(), "a word of Arabic is one picture: {drawn:?}");
    // Each picture is drawn once in each weight, however many tiles show it.
    let mut unique = drawn.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), drawn.len(), "a picture drawn twice");
    let changed = off.as_chunks::<4>().0.iter().zip(arabic_pixels.as_chunks::<4>().0).filter(|(a, b)| a[..3] != b[..3]).count();
    eprintln!("Arabic names: {} shown, {changed} pixels", arabic.labels_shown);
    assert!(changed > 1000, "the names are drawn: {changed}");

    // In Chinese, then back: the atlas takes the new pictures and keeps the ones it has.
    engine.set_label_settings(map_renderer::LabelSettings { language: map_renderer::LabelLanguage::new("zh"), ..day().labels });
    let chinese = frame_with_tiles(&mut engine);
    assert!(chinese.labels_shown > 0, "{chinese:?}");
    assert!(fonts.drawn.lock().unwrap().iter().any(|(text, _)| text.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))), "Chinese characters drawn");
    let before = fonts.drawn.lock().unwrap().len();
    engine.set_label_settings(map_renderer::LabelSettings { language: map_renderer::LabelLanguage::new("ar"), ..day().labels });
    frame_with_tiles(&mut engine);
    assert_eq!(fonts.drawn.lock().unwrap().len(), before, "the Arabic pictures were still in");
    let again = engine.read_pixels().expect("offscreen");
    let differing = again.as_chunks::<4>().0.iter().zip(arabic_pixels.as_chunks::<4>().0).filter(|(a, b)| a != b).count();
    assert!(differing * 20 < changed, "Arabic again draws as before: {differing}");
}

#[test]
fn the_buildings_stand_on_the_plane_from_their_zoom() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the building test is skipped");
        return;
    }
    let Some(mut engine) = engine() else { return };
    starless(&mut engine);
    // Red Square tilted, the Kremlin and Kitay-gorod in view.
    engine.set_camera_position(55.7539, 37.6208, 15.6, 0.5, 0.9).expect("Moscow");
    let standing = frame_with_tiles(&mut engine);
    let standing_pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&standing_pixels, 1080, 1920, "buildings-moscow");
    assert!(standing.tile_stats.buildings > 0, "{standing:?}");
    assert!(!engine.is_fading(), "risen");

    // Off: the same frame without them.
    let mut scene = engine.scene_settings();
    scene.extrusion.buildings_minimum_zoom = f64::INFINITY;
    engine.set_scene_settings(scene);
    let flat = frame_with_tiles(&mut engine);
    let flat_pixels = engine.read_pixels().expect("offscreen");
    assert_eq!(flat.tile_stats.buildings, 0, "{flat:?}");
    let differing = standing_pixels.chunks(4).zip(flat_pixels.chunks(4)).filter(|(a, b)| a != b).count();
    eprintln!("pixels the buildings change: {differing}");
    assert!(differing > 50_000, "the buildings stand: {differing}");

    // On again with a rise, they come up over its time and stand as before.
    let mut scene = engine.scene_settings();
    scene.extrusion = day().scene.extrusion;
    scene.extrusion.rise_seconds = 0.6;
    engine.set_scene_settings(scene);
    validated_frame(&mut engine);
    assert!(engine.is_fading(), "rising");
    frame_with_tiles(&mut engine);
    let again = engine.read_pixels().expect("offscreen");
    let again_differing = standing_pixels.chunks(4).zip(again.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(again_differing * 50 < differing, "they stand as before: {again_differing}");

    // Below the zoom of their tiles, none.
    engine.set_camera_position(55.7539, 37.6208, 12.9, 0.5, 0.9).expect("farther");
    let far = frame_with_tiles(&mut engine);
    assert_eq!((far.tile_stats.buildings, far.tile_stats.building_tiles), (0, 0), "{far:?}");
}

#[test]
fn the_buildings_cast_shadows_on_the_ground_from_their_zoom() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the shadow test is skipped");
        return;
    }
    let Some(mut engine) = engine() else { return };
    starless(&mut engine);
    // Red Square tilted, the Kremlin and Kitay-gorod in view.
    engine.set_camera_position(55.7539, 37.6208, 15.6, 0.5, 0.9).expect("Moscow");
    frame_with_tiles(&mut engine);
    let shaded = engine.read_pixels().expect("offscreen");
    keep_frame(&shaded, 1080, 1920, "shadows-moscow");
    // The next frame reads the windows' maps as they were drawn, to the same picture.
    validated_frame(&mut engine);
    assert!(shaded == engine.read_pixels().expect("offscreen"), "a kept map is the same map");

    // Off: the same frame, lighter where the shadows lay. The walls that
    // face the sun are lighter with the shadows, which is the shader's cue.
    let mut scene = engine.scene_settings();
    scene.shadows.is_enabled = false;
    engine.set_scene_settings(scene);
    validated_frame(&mut engine);
    let lit = engine.read_pixels().expect("offscreen");
    let light = |pixel: &[u8]| pixel[..3].iter().map(|&value| u32::from(value)).sum::<u32>();
    let darker = shaded.chunks(4).zip(lit.chunks(4)).filter(|(shaded, lit)| light(shaded) + 12 < light(lit)).count();
    eprintln!("pixels in shadow: {darker}");
    assert!(darker > 100_000, "the shadows lie: {darker}");
    // The open ground of the square is lit: its middle is the same either way.
    let middle = |pixels: &[u8]| pixel_at(pixels, 420, 760);
    assert_eq!(middle(&shaded), middle(&lit));

    // Below the shadows' zoom there are none.
    let mut scene = engine.scene_settings();
    scene.shadows.is_enabled = true;
    engine.set_scene_settings(scene.clone());
    engine.set_camera_position(55.7539, 37.6208, 12.5, 0.5, 0.9).expect("farther");
    frame_with_tiles(&mut engine);
    let far = engine.read_pixels().expect("offscreen");
    scene.shadows.is_enabled = false;
    engine.set_scene_settings(scene);
    validated_frame(&mut engine);
    assert!(far == engine.read_pixels().expect("offscreen"), "no shadows at zoom 12.5");
}

#[test]
fn the_far_rings_ground_is_drawn_from_pictures_kept_between_frames() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the raster ground's test is skipped");
        return;
    }
    let Some(mut engine) = engine() else { return };
    starless(&mut engine);
    // Over Europe toward the horizon: the rings past the first are the coarse tiles the fixtures hold.
    engine.set_camera_position(48.0, 10.0, 8.3, 0.35, 1.19).expect("Europe");
    frame_with_tiles(&mut engine);
    let stats = validated_frame(&mut engine).tile_stats;
    keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, "far-rings-europe");
    // The horizon backdrop and tiles of the rings.
    assert!(stats.raster_tiles >= 2, "{stats:?}");
    assert_eq!(stats.raster_bakes, 0, "a picture drawn is kept: {stats:?}");
    let kept = engine.read_pixels().expect("offscreen");
    validated_frame(&mut engine);
    assert!(kept == engine.read_pixels().expect("offscreen"), "a kept picture is the same ground");

    // Other colours are other pictures, each drawn once.
    set_night(&mut engine, true);
    let night = validated_frame(&mut engine).tile_stats;
    assert_eq!(night.raster_bakes, night.raster_tiles, "{night:?}");
    assert_eq!(validated_frame(&mut engine).tile_stats.raster_bakes, 0);

    // The globe draws no pictures, and those of the plane are let go.
    engine.set_camera_position(48.0, 10.0, 3.0, 0.0, 0.0).expect("the globe");
    frame_with_tiles(&mut engine);
    assert_eq!(validated_frame(&mut engine).tile_stats.raster_tiles, 0);
}

#[test]
fn a_globe_that_unrolls_late_draws_its_far_rings_from_pictures_too() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the sphere's raster test is skipped");
        return;
    }
    // The globe kept to zoom 14: at zoom 13 the rings take the plane's rules, which have
    // pictures, and over the Alps the fixtures hold the tiles of zooms 10 to 13.
    let mut settings = day();
    settings.presentation.automatic_transition_start_zoom = 14.0;
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else { return };
    starless(&mut engine);
    // The planet in full light: where the sun stands is not the test's matter.
    let mut scene = engine.scene_settings();
    scene.globe_light.is_enabled = false;
    engine.set_scene_settings(scene);
    engine.set_camera_position(45.98, 7.67, 13.4, 0.0, 1.0).expect("the Alps");
    frame_with_tiles(&mut engine);
    let frame = validated_frame(&mut engine);
    assert!(frame.spherical, "{frame:?}");
    assert!(frame.tile_stats.raster_tiles >= 1, "{frame:?}");
    assert_eq!(frame.tile_stats.raster_bakes, 0, "{frame:?}");
    let pictured = engine.read_pixels().expect("offscreen");
    keep_frame(&pictured, 1080, 1920, "far-rings-globe");

    // From their geometry the rings are the same ground: a few pixels differ at the edges of the fills.
    engine.set_far_rings_pictured(false);
    let frame = validated_frame(&mut engine);
    assert_eq!(frame.tile_stats.raster_tiles, 0, "{frame:?}");
    let drawn = engine.read_pixels().expect("offscreen");
    keep_frame(&drawn, 1080, 1920, "far-rings-globe-geometry");
    let apart = |limit: u8| pictured.chunks(4).zip(drawn.chunks(4)).filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(a, b)| a.abs_diff(*b) > limit)).count();
    let (touched, different) = (apart(2), apart(48));
    eprintln!("pixels the pictures touch: {touched}, far from the geometry's: {different}");
    assert!(touched > 10_000, "the pictures are on screen: {touched}");
    assert!(different < 1080 * 1920 / 50, "{different}");
}

/// Every kind's model and the table of where each grows, as a host ships them.
fn tree_assets() -> TreeAssets {
    let models = [(TreeKind::Broadleaf, map_assets::TREE_MODEL), (TreeKind::Palm, map_assets::PALM_TREE_MODEL), (TreeKind::Conifer, map_assets::CONIFER_TREE_MODEL), (TreeKind::UmbrellaPine, map_assets::UMBRELLA_PINE_TREE_MODEL), (TreeKind::Acacia, map_assets::ACACIA_TREE_MODEL)];
    TreeAssets::new(models.map(|(kind, model)| (kind, Arc::from(model.bytes))), Some(Arc::from(map_assets::TREE_ZONES.bytes)))
}

#[test]
fn the_trees_stand_in_the_parks_from_their_zoom() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the tree test is skipped");
        return;
    }
    let tiles = tile_settings().with_trees(tree_assets());
    let Some(mut engine) = engine_with(&tiles) else { return };
    starless(&mut engine);
    // The Alexander Garden under the Kremlin wall and Zaryadye park, tilted.
    engine.set_camera_position(55.7520, 37.6200, 16.0, 0.4, 0.9).expect("Moscow");
    let standing = frame_with_tiles(&mut engine);
    let standing_pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&standing_pixels, 1080, 1920, "trees-moscow");
    assert!(standing.tile_stats.trees > 100, "{standing:?}");
    assert!(!engine.is_fading(), "risen");

    // Off: parsed again without them, the same frame with none.
    let mut scene = engine.scene_settings();
    scene.trees.is_enabled = false;
    engine.set_scene_settings(scene);
    let bare = frame_with_tiles(&mut engine);
    let bare_pixels = engine.read_pixels().expect("offscreen");
    assert_eq!(bare.tile_stats.trees, 0, "{bare:?}");
    let differing = standing_pixels.chunks(4).zip(bare_pixels.chunks(4)).filter(|(a, b)| a != b).count();
    eprintln!("{} trees, pixels they change: {differing}", standing.tile_stats.trees);
    assert!(differing > 20_000, "the trees stand: {differing}");

    // On again, they stand as before.
    let mut scene = engine.scene_settings();
    scene.trees = day().scene.trees;
    engine.set_scene_settings(scene);
    let again = frame_with_tiles(&mut engine);
    assert_eq!(again.tile_stats.trees, standing.tile_stats.trees, "{again:?}");
    let again_pixels = engine.read_pixels().expect("offscreen");
    let again_differing = standing_pixels.chunks(4).zip(again_pixels.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(again_differing * 50 < differing, "they stand as before: {again_differing}");

    // A zoom below the full density draws fewer of them, and below their zoom none.
    engine.set_camera_position(55.7520, 37.6200, 14.5, 0.4, 0.9).expect("farther");
    let thinner = frame_with_tiles(&mut engine);
    assert!(thinner.tile_stats.trees > 0, "{thinner:?}");
    engine.set_camera_position(55.7520, 37.6200, 13.5, 0.4, 0.9).expect("farther still");
    let far = frame_with_tiles(&mut engine);
    assert_eq!(far.tile_stats.trees, 0, "{far:?}");
}

/// Buildings off: their zoom out of reach.
fn without_buildings(engine: &mut MapEngine) {
    let mut scene = engine.scene_settings();
    scene.extrusion.buildings_minimum_zoom = f64::INFINITY;
    engine.set_scene_settings(scene);
}

fn differing_pixels(a: &[u8], b: &[u8]) -> usize {
    a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).filter(|(x, y)| x[..3] != y[..3]).count()
}

#[test]
fn the_buildings_paint_over_the_road_names_behind_them_from_the_files_zoom() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the road names' depth test is skipped");
        return;
    }
    let hiding = day();
    assert_eq!(hiding.label_base.road_names_hide_behind_buildings_from_zoom, Some(16.0), "the day's file hides them from 16");
    let mut never = day();
    never.label_base.road_names_hide_behind_buildings_from_zoom = None;
    let tiles = tile_settings().with_labels(label_images());
    let (Some(mut hides), Some(mut shows)) = (engine_drawing(&tiles, &hiding), engine_drawing(&tiles, &never)) else { return };
    // Kitay-gorod tilted from the south-west: the lanes run behind the blocks.
    let frame = |engine: &mut MapEngine, zoom: f64| {
        starless(engine);
        engine.set_camera_position(55.7560, 37.6260, zoom, 0.6, 1.0).expect("Moscow");
        let stats = frame_with_tiles(engine);
        (stats, engine.read_pixels().expect("offscreen"))
    };
    let (hidden_stats, hidden) = frame(&mut hides, 16.5);
    let (shown_stats, shown) = frame(&mut shows, 16.5);
    keep_frame(&hidden, 1080, 1920, "road-names-hidden");
    keep_frame(&shown, 1080, 1920, "road-names-shown");
    let cut = differing_pixels(&hidden, &shown);
    eprintln!("road names {} shown, {} pixels of them behind the buildings", hidden_stats.road_names_shown, cut);
    // The same names keep their places: the walls cut some of their letters' pixels, a sliver of the frame.
    assert!(hidden_stats.road_names_shown > 0, "{hidden_stats:?}");
    assert_eq!(hidden_stats.road_names_shown, shown_stats.road_names_shown);
    assert!(cut > 100 && cut < 1080 * 1920 / 50, "{cut}");

    // Below the file's zoom, and with no buildings, nothing cuts them: the ground never does.
    let (_, hidden) = frame(&mut hides, 15.5);
    let (_, shown) = frame(&mut shows, 15.5);
    assert_eq!(differing_pixels(&hidden, &shown), 0, "below 16 the frames keep no depth");
    without_buildings(&mut hides);
    without_buildings(&mut shows);
    let (_, hidden) = frame(&mut hides, 16.5);
    let (_, shown) = frame(&mut shows, 16.5);
    assert_eq!(differing_pixels(&hidden, &shown), 0, "the ground hides no road name");
}

#[test]
fn the_names_of_buildings_stand_on_their_roofs() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the roof test is skipped");
        return;
    }
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    starless(&mut engine);
    // Red Square tilted: GUM, the cathedral and the Kremlin's towers name their buildings.
    engine.set_camera_position(55.7539, 37.6208, 16.0, 0.5, 0.9).expect("Moscow");
    let standing = frame_with_tiles(&mut engine);
    let standing_pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&standing_pixels, 1080, 1920, "labels-on-roofs");
    eprintln!("{} labels shown, {} on roofs", standing.labels_shown, standing.labels_on_roofs);
    assert!(standing.labels_on_roofs > 0, "{standing:?}");
    assert!(standing.labels_on_roofs < standing.labels_shown, "{standing:?}");
    // Without the buildings every label stands on the ground.
    without_buildings(&mut engine);
    let ground = frame_with_tiles(&mut engine);
    assert_eq!(ground.labels_on_roofs, 0, "{ground:?}");
    // On the globe none do either.
    engine.set_camera_position(55.75, 37.62, 3.0, 0.0, 0.0).expect("the globe");
    assert_eq!(frame_with_tiles(&mut engine).labels_on_roofs, 0);
}

/// Frames until nothing is loading and nothing landed: where a host that draws on demand stops.
fn frames_until_idle(engine: &mut MapEngine) {
    let started = Instant::now();
    loop {
        let stats = engine.render().expect("a frame");
        if !engine.is_loading() && stats.tile_stats.landed == 0 {
            return;
        }
        assert!(started.elapsed() < Duration::from_secs(60), "the loader did not come to rest in a minute: {stats:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_tile_that_failed_is_asked_for_again_when_its_pause_ends_or_the_network_returns() {
    // An archive that cannot be reached: every tile fails as it does offline.
    let settings = MapSettings { tile_source: TileArchiveLocation::File(PathBuf::from("no-archive.pmtiles").into()), ..shipped_day() };
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else {
        return;
    };
    engine.set_camera_position(55.7539, 37.6208, 12.0, 0.0, 0.0).expect("a camera");
    frames_until_idle(&mut engine);

    // Nothing is loading, so the host has stopped drawing: the engine says when to draw again.
    let pause = engine.retry_after().expect("a tile waits to be asked for again");
    assert!(pause <= Duration::from_secs(30), "{pause:?}");
    std::thread::sleep(pause + Duration::from_millis(20));
    engine.render().expect("a frame");
    assert!(engine.is_loading(), "the frame after the pause asks for the tile again");
    frames_until_idle(&mut engine);

    // The pauses have grown, and a frame drawn now asks for nothing.
    engine.render().expect("a frame");
    assert!(!engine.is_loading());
    // The network is back: the next frame asks at once.
    assert!(engine.network_returned());
    engine.render().expect("a frame");
    assert!(engine.is_loading(), "the frame after the network's return asks for the tiles again");
    assert!(!engine.network_returned(), "nothing waits on the network twice");
}

/// A phone held sideways: the map drawn turned in its picture is the map
/// drawn upright, in every part that knows where on the screen it is: the
/// ribbons of a tilted street, the names behind the buildings, the globe
/// with its air and stars.
#[test]
fn a_turned_picture_holds_the_same_map() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the turn is not tested");
        return;
    }
    let (width, height) = (1200usize, 700usize);
    let tiles = tile_settings().with_labels(label_images());
    let draw = |turn: Turn| -> Option<Vec<Vec<u8>>> {
        let mut engine = match MapEngine::offscreen_turned(width as u32, height as u32, turn, &tiles, &day()) {
            Ok(engine) => engine,
            Err(EngineError::NoDevice(_)) => return None,
            Err(error) => panic!("{error}"),
        };
        let cameras = [(55.7539, 37.6208, 16.5, 0.4, 0.9), (55.7539, 37.6208, 14.2, 0.0, 0.0), (30.0, 30.0, 2.0, 0.0, 0.0)];
        let pictures = cameras.map(|(latitude, longitude, zoom, bearing, pitch)| {
            engine.set_camera_position(latitude, longitude, zoom, bearing, pitch).expect("a camera");
            frame_with_tiles(&mut engine);
            engine.read_pixels().expect("offscreen")
        });
        Some(pictures.into())
    };
    let Some(upright) = draw(Turn::None) else { return };
    for (turn, name) in [(Turn::Quarter, "quarter"), (Turn::Half, "half"), (Turn::ThreeQuarters, "three-quarters")] {
        let (turned_width, turned_height) = turn.size((width as u32, height as u32));
        for (scene, (upright, turned)) in upright.iter().zip(draw(turn).expect("the device drew upright")).enumerate() {
            keep_frame(&turned, turned_width as usize, turned_height as usize, &format!("turn-{name}-{scene}"));
            let differing = (0..height).flat_map(|y| (0..width).map(move |x| (x, y))).filter(|&(x, y)| {
                let (turned_x, turned_y) = match turn {
                    Turn::None => (x, y),
                    Turn::Quarter => (height - 1 - y, x),
                    Turn::Half => (width - 1 - x, height - 1 - y),
                    Turn::ThreeQuarters => (y, width - 1 - x),
                };
                !near(pixel_at(&turned, turned_y * turned_width as usize + turned_x, 0), pixel_at(upright, y * width + x, 0), 8)
            });
            let share = differing.count() as f64 / (width * height) as f64;
            eprintln!("turned {name}, scene {scene}: {:.3}% of the pixels differ", share * 100.0);
            assert!(share < 0.01, "turned {name}, scene {scene}: {share}");
        }
    }
}

#[test]
fn a_globe_in_a_transparent_space_is_opaque_itself() {
    if fixture_archive().is_none() {
        return;
    }
    let Some(mut engine) = engine() else { return };
    engine.set_camera_position(48.0, 10.0, 2.0, 0.0, 0.0).expect("the globe");
    frame_with_tiles(&mut engine);
    let painted = engine.read_pixels().expect("offscreen");
    keep_frame(&painted, 1080, 1920, "globe-painted-space");
    let mut scene = engine.scene_settings();
    scene.space.is_transparent = true;
    engine.set_scene_settings(scene);
    frame_with_tiles(&mut engine);
    let pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&pixels, 1080, 1920, "globe-transparent-space");
    // The planet is shaded as with the space painted, the cap past the last tile row too.
    let (mut inside, mut differing, mut partial) = (0, 0, 0);
    for (painted, clear) in painted.as_chunks::<4>().0.iter().zip(pixels.as_chunks::<4>().0) {
        partial += usize::from(clear[3] != 0 && clear[3] != 255);
        if clear[3] == 255 {
            inside += 1;
            differing += usize::from((0..3).any(|i| painted[i].abs_diff(clear[i]) > 2));
        }
    }
    // The limb's own pixels have the halo of the painted space over them.
    assert!(inside > 1_000_000 && differing * 50 < inside, "{differing} of {inside} pixels of the planet differ");
    // The planet is opaque and the space round it is not there: only a smoothed limb is in between.
    assert!(partial * 200 < inside, "{partial} pixels are neither");
    assert_eq!(pixels[(4 * 1080 + 4) * 4 + 3], 0, "a corner of the frame is space");
}

#[test]
fn a_frame_is_smoothed_after_it_is_drawn() {
    // Tilted over the city, where the buildings' edges are.
    let position = |engine: &mut MapEngine| engine.set_camera_position(55.752, 37.618, 16.0, 0.4, 1.0).expect("the city");
    let Some(mut plain) = engine() else { return };
    position(&mut plain);
    frame_with_tiles(&mut plain);
    let drawn = plain.read_pixels().expect("offscreen");
    let Some(mut smoothed) = engine_drawing(&tile_settings(), &MapSettings { fxaa_enabled: true, ..day() }) else { return };
    position(&mut smoothed);
    frame_with_tiles(&mut smoothed);
    validated_frame(&mut smoothed);
    let after = smoothed.read_pixels().expect("offscreen");
    keep_frame(&after, 1080, 1920, "fxaa");
    // The same picture, upright as it was, with its edges softened: most pixels are as drawn, and some are not.
    let differing = |a: &[u8], b: &[u8], by: u8| a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).filter(|(a, b)| (0..3).any(|i| a[i].abs_diff(b[i]) > by)).count();
    let (changed, far_off) = (differing(&drawn, &after, 2), differing(&drawn, &after, 96));
    // Without the fixture's tiles the frame has no buildings, and so no edges to soften.
    if fixture_archive().is_some() {
        assert!(changed > 2_000, "the edges are smoothed: {changed} pixels changed");
    }
    assert!(changed < 1080 * 1920 / 4, "the picture is the same one: {changed} pixels changed");
    assert!(far_off < 1080 * 1920 / 200, "no pixel is far from where it was drawn: {far_off} are");
    // The switch is taken by a running engine, both ways.
    plain.set_settings(&MapSettings { fxaa_enabled: true, ..day() });
    validated_frame(&mut plain);
    assert_eq!(differing(&plain.read_pixels().expect("offscreen"), &after, 2), 0, "smoothed as the engine made so");
    plain.set_settings(&day());
    validated_frame(&mut plain);
    assert_eq!(differing(&plain.read_pixels().expect("offscreen"), &drawn, 2), 0, "and as drawn again");
}

#[test]
fn the_deepest_tiles_ground_is_one_layer() {
    // In the street, among the tileset's deepest tiles.
    let position = |engine: &mut MapEngine| engine.set_camera_position(55.752, 37.618, 17.0, 0.0, 0.6).expect("the street");
    let Some(mut engine) = engine() else { return };
    position(&mut engine);
    frame_with_tiles(&mut engine);
    validated_frame(&mut engine);
    let (flattened, layered) = engine.grounds();
    // Without the fixture's tiles there is no ground to flatten: the frames above are what is tested.
    if fixture_archive().is_none() {
        return;
    }
    assert!(flattened > 0, "the day's file flattens the deepest tiles: {flattened} flattened, {layered} in layers");
    let flat = engine.read_pixels().expect("offscreen");
    keep_frame(&flat, 1080, 1920, "ground-flattened");
    // Off, the same tiles are parsed again in their layers, and the ground looks the same.
    let mut layers = day();
    layers.ground_flattening.is_enabled = false;
    engine.set_settings(&layers);
    frame_with_tiles(&mut engine);
    validated_frame(&mut engine);
    assert_eq!(engine.grounds().0, 0, "no ground is flattened with the flattening off");
    let stacked = engine.read_pixels().expect("offscreen");
    let differing = flat.as_chunks::<4>().0.iter().zip(stacked.as_chunks::<4>().0).filter(|(a, b)| (0..3).any(|i| a[i].abs_diff(b[i]) > 24)).count();
    assert!(differing < 1080 * 1920 / 50, "the ground is the same either way: {differing} pixels differ");
}

#[test]
fn the_camera_travels_along_a_path() {
    use map_renderer::camera_follow::{FollowBearing, FollowOptions, PathCurve};
    let Some(mut engine) = engine() else { return };
    engine.set_camera_position(55.75, 37.60, 14.0, 0.0, 0.0).expect("the start");
    // East along a street of the city, the course up the screen, the zoom eased in.
    let path = [[55.75, 37.60], [55.75, 37.64]];
    let options = FollowOptions { zoom: Some(15.0), pitch: None, bearing: FollowBearing::Course, smoothing_half_life: 0.0 };
    assert!(!engine.follow_path(&[[55.75, 37.60]], 2.0, PathCurve::Linear, options, 10.0), "a path of one place goes nowhere");
    assert!(engine.follow_path(&path, 2.0, PathCurve::Linear, options, 10.0));
    assert!(engine.is_following_path());
    assert!(engine.advance_animations(11.0), "the travel goes on");
    let middle = engine.camera_position();
    assert!((middle[1] - 37.62).abs() < 1e-6 && (middle[0] - 55.75).abs() < 1e-3, "{middle:?}");
    assert!((middle[3] + std::f64::consts::FRAC_PI_2).abs() < 1e-2, "east is up the screen: {}", middle[3]);
    validated_frame(&mut engine);
    engine.advance_animations(12.5);
    assert!(!engine.is_following_path(), "the travel ran out");
    let end = engine.camera_position();
    assert!((end[1] - 37.64).abs() < 1e-6 && (end[2] - 15.0).abs() < 1e-9, "{end:?}");
    // A gesture takes the camera from the travel.
    assert!(engine.follow_path(&path, 2.0, PathCurve::EaseOut, options, 20.0));
    engine.cancel_animations();
    assert!(!engine.is_following_path());
    // A travel of no duration is at the path's end at once.
    engine.set_camera_position(55.75, 37.60, 14.0, 0.0, 0.0).expect("the start");
    assert!(engine.follow_path(&path, 0.0, PathCurve::Linear, options, 30.0));
    assert!(!engine.is_following_path() && (engine.camera_position()[1] - 37.64).abs() < 1e-6);
}

#[test]
fn annotations_stand_where_the_frame_draws_their_places() {
    let Some(mut engine) = engine() else { return };
    engine.set_camera_position(55.75, 37.62, 12.0, 0.0, 0.0).expect("the city");
    // The place the camera looks at, one beside it, and one on the far side of the planet.
    engine.set_annotations(&[[55.75, 37.62], [55.75, 37.70], [-55.75, -142.38]]);
    let mut points = vec![1.0];
    engine.annotation_points(&mut points);
    assert!(points.is_empty(), "no frame, no places");
    validated_frame(&mut engine);
    engine.annotation_points(&mut points);
    assert_eq!(points.len(), 9);
    // The view's middle, whole: the offscreen view has a pixel to a point.
    assert!((points[0] - 540.0).abs() < 0.5 && (points[1] - 960.0).abs() < 0.5 && points[2] == 1.0, "{points:?}");
    // East of it, on the same line.
    assert!(points[3] > points[0] + 10.0 && (points[4] - points[1]).abs() < 2.0, "{points:?}");
    assert_eq!(engine.point_for(55.75, 37.70).map(|[x, y]| [x as f32, y as f32]), Some([points[3], points[4]]));
    // On the globe the far side is not shown.
    engine.set_camera_position(55.75, 37.62, 2.0, 0.0, 0.0).expect("the globe");
    validated_frame(&mut engine);
    engine.annotation_points(&mut points);
    assert!(points[2] == 1.0 && points[8] == 0.0, "{points:?}");
    engine.set_annotations(&[]);
    engine.annotation_points(&mut points);
    assert!(points.is_empty());
}

/// The tile of a zoom a coordinate is in, worked out apart from the engine.
fn tile_of(latitude: f64, longitude: f64, zoom: i32) -> [i32; 3] {
    let side = f64::from(1 << zoom);
    let y = (1.0 - latitude.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0;
    [zoom, ((longitude + 180.0) / 360.0 * side).floor() as i32, (y * side).floor() as i32]
}

#[test]
fn the_tile_grid_draws_its_tiles_on_the_plane_the_globe_and_the_unroll() {
    let Some(mut engine) = engine() else { return };
    let (latitude, longitude) = (55.7539, 37.6208);
    engine.set_camera_position(latitude, longitude, 14.2, 0.0, 0.0).expect("Moscow");
    assert_eq!(frame_with_tiles(&mut engine).grid_tiles, 0, "a map without a grid draws none");
    let bare = engine.read_pixels().expect("an offscreen frame");
    assert_eq!(engine.tile_grid_tile_at(540.0, 960.0), None, "no grid, no tile under a tap");

    engine.set_tile_grid_enabled(true);
    let stats = validated_frame(&mut engine);
    assert!(stats.grid_tiles > 0, "the grid's tiles are in view: {stats:?}");
    assert_eq!(stats.grid_glyphs, 0, "a map without the labels' images writes no texts");
    let plain = engine.read_pixels().expect("an offscreen frame");
    assert!(differing_pixels(&bare, &plain) > 2000, "the borders are drawn over the map");
    // The same grid is drawn from what the buffers hold, both frames on their way.
    for _ in 0..2 {
        assert_eq!(validated_frame(&mut engine).grid_tiles, stats.grid_tiles);
        assert_eq!(differing_pixels(&plain, &engine.read_pixels().expect("an offscreen frame")), 0);
    }

    // The tile under the view's middle is the one the camera looks at.
    let (tile, coordinate) = engine.tile_grid_tile_at(540.0, 960.0).expect("the grid shows a zoom");
    assert_eq!(tile, tile_of(latitude, longitude, tile[0]));
    assert!((coordinate[0] - latitude).abs() < 1e-3 && (coordinate[1] - longitude).abs() < 1e-3, "{coordinate:?}");
    engine.set_tile_grid_selection(&tile);
    assert_eq!(validated_frame(&mut engine).grid_tiles, stats.grid_tiles);
    let selected = engine.read_pixels().expect("an offscreen frame");
    assert!(differing_pixels(&plain, &selected) > 2000, "the selected tile is filled");
    let (before, after) = (pixel_at(&plain, 540, 960), pixel_at(&selected, 540, 960));
    assert!(i32::from(after[2]) - i32::from(after[0]) > i32::from(before[2]) - i32::from(before[0]), "the fill is blue: {before:?} {after:?}");
    keep_frame(&selected, 1080, 1920, "grid-selected");
    // A tile of another zoom is filled under the grid, and counts among the drawn.
    engine.set_tile_grid_selection(&[tile, [tile[0] - 2, tile[1] / 4, tile[2] / 4]].concat());
    assert_eq!(validated_frame(&mut engine).grid_tiles, stats.grid_tiles + 1);
    // The settings apply to the grid that is there. Taps turned off find no tile.
    let mut settings = day();
    settings.tile_grid.is_tap_selection_enabled = false;
    engine.set_settings(&settings);
    assert_eq!(validated_frame(&mut engine).grid_tiles, stats.grid_tiles + 1);
    assert_eq!(engine.tile_grid_tile_at(540.0, 960.0), None);
    // Only the tiles of a zoom too deep to tell apart here: the grid hides, the selected tiles with it.
    settings = day();
    settings.tile_grid.zoom_range = (20, 20);
    engine.set_settings(&settings);
    assert_eq!(validated_frame(&mut engine).grid_tiles, 0);
    assert_eq!(engine.tile_grid_tile_at(540.0, 960.0), None, "the grid shows no zoom");
    engine.set_settings(&day());

    // On the globe and half way through the unroll, a tile selected in each.
    for (zoom, spherical) in [(1.0, true), (6.5, true), (12.0, false)] {
        engine.set_camera_position(48.0, 10.0, zoom, 0.2, 0.3).expect("a camera");
        engine.set_tile_grid_selection(&[]);
        let stats = validated_frame(&mut engine);
        assert_eq!(stats.spherical, spherical, "zoom {zoom}");
        assert!(stats.grid_tiles > 0, "zoom {zoom}: {stats:?}");
        let (tile, _) = engine.tile_grid_tile_at(540.0, 960.0).expect("the view's middle is on the map");
        assert_eq!(tile, tile_of(48.0, 10.0, tile[0]), "zoom {zoom}");
        engine.set_tile_grid_selection(&tile);
        assert_eq!(validated_frame(&mut engine).grid_tiles, stats.grid_tiles, "zoom {zoom}");
    }
    assert_eq!(engine.tile_grid_tile_at(2.0, 2.0).map(|(tile, _)| tile[0]), engine.tile_grid_tile_at(540.0, 960.0).map(|(tile, _)| tile[0]), "one zoom across the view");
    engine.set_camera_position(48.0, 10.0, 1.0, 0.0, 0.0).expect("the globe");
    validated_frame(&mut engine);
    assert_eq!(engine.tile_grid_tile_at(2.0, 2.0), None, "off the globe's disc there is no tile");

    engine.set_tile_grid_enabled(false);
    assert_eq!(validated_frame(&mut engine).grid_tiles, 0);
    assert_eq!(engine.tile_grid_tile_at(540.0, 960.0), None);
}

#[test]
fn the_tile_grid_writes_its_tiles_numbers_and_the_apps_texts() {
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    engine.set_tile_grid_enabled(true);
    let stats = validated_frame(&mut engine);
    // Each tile's zoom, x and y: no fewer than seven characters a tile that shows its text.
    assert!(stats.grid_tiles > 0 && stats.grid_glyphs >= 7, "{stats:?}");
    assert!(!engine.tile_grid_wants_font(), "the labels' bold atlas is the grid's font");
    assert!(engine.tile_grid_label_misses().is_empty(), "the app is asked nothing while the format writes the texts");
    let (tile, _) = engine.tile_grid_tile_at(540.0, 960.0).expect("the grid shows a zoom");
    engine.set_tile_grid_selection(&tile);
    frame_with_tiles(&mut engine);
    keep_frame(&engine.read_pixels().expect("an offscreen frame"), 1080, 1920, "grid-flat");

    // The app's own texts: asked for once a tile, and drawn when it answers.
    engine.set_tile_grid_host_labels(true);
    assert_eq!(validated_frame(&mut engine).grid_glyphs, 0, "no text until the app says one");
    let misses = engine.tile_grid_label_misses();
    assert!(misses.contains(&tile), "{misses:?}");
    assert!(engine.tile_grid_label_misses().is_empty(), "a tile is asked for once");
    validated_frame(&mut engine);
    assert!(engine.tile_grid_label_misses().is_empty());
    let texts: Vec<String> = misses.iter().map(|&asked| if asked == tile { "Home".to_owned() } else { String::new() }).collect();
    engine.set_tile_grid_labels(misses.as_flattened(), &texts);
    assert_eq!(validated_frame(&mut engine).grid_glyphs, 4, "one tile has a text of four letters");
    // The app's texts changed: every tile in view is asked for again.
    engine.clear_tile_grid_labels();
    assert_eq!(validated_frame(&mut engine).grid_glyphs, 0);
    assert_eq!(engine.tile_grid_label_misses().len(), misses.len());
    // Back to the format, another one.
    engine.set_tile_grid_host_labels(false);
    let mut settings = day();
    settings.tile_grid.label_format = map_renderer::settings::TileGridLabelFormat::Xyz;
    engine.set_settings(&settings);
    assert_eq!(validated_frame(&mut engine).grid_glyphs, stats.grid_glyphs, "the same characters in another order");
    settings.tile_grid.label_format = map_renderer::settings::TileGridLabelFormat::Hidden;
    engine.set_settings(&settings);
    assert_eq!(validated_frame(&mut engine).grid_glyphs, 0);
    engine.set_settings(&day());

    // The texts lie on the globe with their tiles.
    engine.set_camera_position(48.0, 10.0, 1.5, 0.0, 0.0).expect("the globe");
    engine.set_tile_grid_selection(&[]);
    validated_frame(&mut engine);
    let (tile, _) = engine.tile_grid_tile_at(540.0, 960.0).expect("the view's middle is on the globe");
    engine.set_tile_grid_selection(&tile);
    let stats = frame_with_tiles(&mut engine);
    assert!(stats.spherical && stats.grid_tiles > 0 && stats.grid_glyphs > 0, "{stats:?}");
    keep_frame(&engine.read_pixels().expect("an offscreen frame"), 1080, 1920, "grid-globe");
}

#[test]
fn the_tile_grid_takes_its_font_from_the_host_of_a_map_without_the_baked_atlases() {
    let Some(mut engine) = engine() else { return };
    engine.set_tile_grid_enabled(true);
    assert!(!engine.tile_grid_wants_font(), "nothing is asked for before a text is in view");
    assert_eq!(validated_frame(&mut engine).grid_glyphs, 0);
    assert!(engine.tile_grid_wants_font());
    engine.set_tile_grid_font(Some(std::sync::Arc::from(map_assets::TEXT_ATLAS.bytes)));
    assert!(!engine.tile_grid_wants_font(), "the file is asked for once");
    let started = Instant::now();
    let stats = loop {
        let stats = validated_frame(&mut engine);
        if stats.grid_glyphs > 0 {
            break stats;
        }
        assert!(engine.is_loading(), "the host draws again until the font is in");
        assert!(started.elapsed() < Duration::from_secs(30), "the font did not decode");
        std::thread::sleep(Duration::from_millis(5));
    };
    assert!(stats.grid_glyphs >= 7, "{stats:?}");
    validated_frame(&mut engine);
    // A host without the file: the borders are drawn, and it is not asked again.
    engine.set_tile_grid_enabled(false);
    engine.set_tile_grid_enabled(true);
    validated_frame(&mut engine);
    assert!(engine.tile_grid_wants_font());
    engine.set_tile_grid_font(None);
    let stats = validated_frame(&mut engine);
    // Not `is_loading`: the map's own tiles may still be on their way.
    assert!(stats.grid_tiles > 0 && stats.grid_glyphs == 0 && !engine.tile_grid_wants_font(), "{stats:?}");
}

#[test]
fn a_camera_padding_draws_the_centre_off_the_middle() {
    use map_renderer::settings::CameraPadding;
    let Some(mut engine) = engine() else { return };
    engine.set_camera_position(55.75, 37.62, 12.0, 0.3, 0.5).expect("the city");
    let centred = validated_frame(&mut engine).coverage_version;
    let middle = engine.point_for(55.75, 37.62).expect("the centre");
    assert!((middle[0] - 540.0).abs() < 0.5 && (middle[1] - 960.0).abs() < 0.5, "{middle:?}");
    // A sheet over the bottom 400 points: the centre rises 200.
    engine.set_camera_padding(CameraPadding::new(0.0, 0.0, 400.0, 0.0));
    // The camera stands where it stood, and the tiles are planned for what the shift brought into view.
    assert_ne!(validated_frame(&mut engine).coverage_version, centred);
    let raised = engine.point_for(55.75, 37.62).expect("the centre");
    assert!((raised[0] - 540.0).abs() < 0.5 && (raised[1] - 760.0).abs() < 0.5, "{raised:?}");
    assert_eq!(engine.camera_snapshot().padding, CameraPadding::new(0.0, 0.0, 400.0, 0.0));
    // The place under a point and the point of a place answer each other, off centre too.
    let place = engine.coordinate_at(300.0, 500.0).expect("a place");
    let back = engine.point_for(place[0], place[1]).expect("its point");
    assert!((back[0] - 300.0).abs() < 0.5 && (back[1] - 500.0).abs() < 0.5, "{back:?}");
    // A pinch about the padded centre leaves the camera over its place.
    let before = engine.camera_position();
    engine.zoom_about(2.0, 540.0, 760.0);
    let after = engine.camera_position();
    assert!((after[0] - before[0]).abs() < 1e-9 && (after[1] - before[1]).abs() < 1e-9 && after[2] > before[2]);
    // The padding flies on the flight's curve, and ends where it was sent.
    assert!(engine.fly_camera_padding(CameraPadding::default(), 2.0, 100.0));
    assert!(engine.is_flying() && engine.advance_animations(101.0));
    assert_eq!(engine.camera_padding(), CameraPadding::new(0.0, 0.0, 200.0, 0.0), "half the way at half the time");
    assert!(!engine.advance_animations(102.5) && !engine.is_flying());
    assert_eq!(engine.camera_padding(), CameraPadding::default());
    // A tilted map with its centre lowered shows more of its sky, the horizon where the ground ends.
    engine.set_camera_position(55.752, 37.618, 15.0, 0.4, 1.2).expect("the city");
    engine.set_camera_padding(CameraPadding::default());
    frame_with_tiles(&mut engine);
    keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, "padding-tilted-none");
    engine.set_camera_padding(CameraPadding::new(700.0, 0.0, 0.0, 0.0));
    frame_with_tiles(&mut engine);
    validated_frame(&mut engine);
    keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, "padding-tilted");
    // On the globe the planet's centre moves with it, and the frame is valid.
    engine.set_camera_position(20.0, 30.0, 2.0, 0.0, 0.0).expect("the globe");
    engine.set_camera_padding(CameraPadding::new(600.0, 0.0, 0.0, 0.0));
    frame_with_tiles(&mut engine);
    validated_frame(&mut engine);
    let lowered = engine.point_for(20.0, 30.0).expect("the centre");
    assert!((lowered[1] - 1260.0).abs() < 0.5, "{lowered:?}");
    keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, "padding-globe");
}

/// A zone over the middle of Moscow with a hole in it, a line across it and three points, one of them at the camera's place.
const LAYER_SHAPES: &str = r##"{"type":"FeatureCollection","features":[
    {"type":"Feature","id":1,"geometry":{"type":"Polygon","coordinates":[
        [[37.52,55.70],[37.72,55.70],[37.72,55.80],[37.52,55.80],[37.52,55.70]],
        [[37.66,55.77],[37.66,55.79],[37.70,55.79],[37.70,55.77],[37.66,55.77]]]}},
    {"type":"Feature","id":2,"geometry":{"type":"LineString","coordinates":[[37.45,55.72],[37.60,55.73],[37.80,55.79]]}},
    {"type":"Feature","id":7,"geometry":{"type":"Point","coordinates":[37.618423,55.751244]}},
    {"type":"Feature","id":8,"geometry":{"type":"Point","coordinates":[37.56,55.78]}},
    {"type":"Feature","id":9,"properties":{"marker-color":"#000000"},"geometry":{"type":"Point","coordinates":[37.76,55.72]}}]}"##;

const LAYER_FILL: [u8; 3] = [255, 128, 0];
const LAYER_LINE: [u8; 3] = [0, 200, 60];
const LAYER_POINT: [u8; 3] = [220, 0, 40];

fn layer_color(color: [u8; 3]) -> [f32; 4] {
    [f32::from(color[0]) / 255.0, f32::from(color[1]) / 255.0, f32::from(color[2]) / 255.0, 1.0]
}

/// Opaque styles in colours the map has none of, so a pixel says which shape it is of.
fn layer_styles() -> LayerStyles {
    LayerStyles {
        polygon: PolygonStyle { fill_color: layer_color(LAYER_FILL), stroke_color: [0.0, 0.0, 0.0, 1.0], stroke_width_points: 4.0 },
        polyline: PolylineStyle { color: layer_color(LAYER_LINE), width_points: 10.0 },
        point: PointStyle { color: layer_color(LAYER_POINT), radius_points: 14.0, stroke_color: [1.0, 1.0, 1.0, 1.0], stroke_width_points: 3.0 },
    }
}

/// A GeoJSON source that counts how many times it is read.
fn counted_source(identity: &str, text: &'static str, reads: &Arc<AtomicUsize>) -> LayerSourceData {
    let reads = reads.clone();
    LayerSourceData::GeoJson {
        identity: identity.to_owned(),
        bytes: Arc::new(move || {
            reads.fetch_add(1, Ordering::Relaxed);
            Some(text.as_bytes().to_vec())
        }),
    }
}

fn pixels_near(pixels: &[u8], color: [u8; 3], tolerance: u8) -> usize {
    pixels.as_chunks::<4>().0.iter().filter(|pixel| near([pixel[0], pixel[1], pixel[2]], color, tolerance)).count()
}

/// Draws until the tiles and the layers are in.
fn frame_with_layers(engine: &mut MapEngine) -> map_renderer::FrameStats {
    let stats = frame_with_tiles(engine);
    assert_eq!(stats.layers_pending, 0, "{stats:?}");
    assert_eq!(engine.pending_layer_meshes(), 0);
    stats
}

#[test]
fn the_app_layers_draw_their_zones_lines_and_points_on_the_flat_map() {
    let folder = std::env::temp_dir().join(format!("immersivemap-layer-frames-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    let tiles = TileSettings { loader_threads: Some(2), ..TileSettings::new(Some(folder.clone())) };
    let Some(mut engine) = engine_with(&tiles) else { return };
    engine.set_camera_position(55.751244, 37.618423, 9.0, 0.0, 0.0).expect("Moscow");
    let bare_stats = frame_with_tiles(&mut engine);
    assert_eq!((bare_stats.layers_drawn, bare_stats.layer_draws), (0, 0), "a map without layers draws none");
    let bare = engine.read_pixels().expect("an offscreen frame");
    for color in [LAYER_FILL, LAYER_LINE, LAYER_POINT] {
        assert_eq!(pixels_near(&bare, color, 12), 0, "the map has nothing of the layers' colours");
    }

    // A source costs nothing until a layer draws it.
    let reads = Arc::new(AtomicUsize::new(0));
    engine.register_layer_source("places", counted_source("v1", LAYER_SHAPES, &reads));
    frame_with_tiles(&mut engine);
    assert_eq!(reads.load(Ordering::Relaxed), 0);
    // A layer of a source that is not registered draws nothing, and waits for nothing.
    engine.set_layers(vec![Layer::new("missing")]);
    assert_eq!(frame_with_layers(&mut engine).layer_draws, 0);

    let layer = Layer { styles: layer_styles(), ..Layer::new("places") };
    engine.set_layers(vec![layer.clone()]);
    assert!(engine.is_loading(), "the layer is on its way");
    let stats = frame_with_layers(&mut engine);
    assert!(!stats.spherical && stats.layers_drawn == 1, "{stats:?}");
    assert!(stats.layer_draws >= 3, "a zone, a line and the points: {stats:?}");
    assert_eq!(reads.load(Ordering::Relaxed), 1, "read once, for the build");
    let drawn = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&drawn, 1080, 1920, "layers-flat");
    let (fill, line, point) = (pixels_near(&drawn, LAYER_FILL, 12), pixels_near(&drawn, LAYER_LINE, 12), pixels_near(&drawn, LAYER_POINT, 12));
    assert!(fill > 150_000 && line > 5000 && point > 1000, "{fill} of the zone, {line} of the line, {point} of the points");
    // The point at the camera's place is over the zone, and the hole shows the map.
    assert!(near(pixel_at(&drawn, 540, 960), LAYER_POINT, 12), "{:?}", pixel_at(&drawn, 540, 960));
    let hole = engine.point_for(55.78, 37.68).expect("in view");
    assert_eq!(pixel_at(&drawn, hole[0] as usize, hole[1] as usize), pixel_at(&bare, hole[0] as usize, hole[1] as usize), "the hole is not filled");
    // The point that carries a colour of its own draws in it.
    let own = engine.point_for(55.72, 37.76).expect("in view");
    assert!(near(pixel_at(&drawn, own[0] as usize, own[1] as usize), [0, 0, 0], 12), "{:?}", pixel_at(&drawn, own[0] as usize, own[1] as usize));
    // The same layers are drawn from what the buffers hold, both frames on their way.
    for _ in 0..2 {
        assert_eq!(validated_frame(&mut engine).layer_draws, stats.layer_draws);
        assert_eq!(differing_pixels(&drawn, &engine.read_pixels().expect("an offscreen frame")), 0);
    }

    // No tap lands on a shape until the app listens, and then the source is read for it.
    assert_eq!(engine.layer_shape_at(540.0, 960.0), None);
    engine.set_layer_picks_wanted(true);
    frame_with_layers(&mut engine);
    assert_eq!(reads.load(Ordering::Relaxed), 2, "the build let the shapes go, the taps read them again");
    let hit = engine.layer_shape_at(540.0, 960.0).expect("the point at the camera's place");
    assert_eq!((hit.layer_id.as_str(), hit.shape_id), ("places", 7));
    assert!((hit.coordinate[0] - 55.751244).abs() < 1e-3 && (hit.coordinate[1] - 37.618423).abs() < 1e-3, "{hit:?}");
    assert_eq!(engine.layer_shape_at(540.0 + 15.0, 960.0).map(|hit| hit.shape_id), Some(7), "within the point's touch target");
    let on_line = engine.point_for(55.73, 37.60).expect("in view");
    assert_eq!(engine.layer_shape_at(on_line[0], on_line[1] - 7.0).map(|hit| hit.shape_id), Some(2), "the line over the zone");
    assert_eq!(engine.layer_shape_at(540.0, 800.0).map(|hit| hit.shape_id), Some(1), "the zone");
    assert_eq!(engine.layer_shape_at(hole[0], hole[1]), None, "the zone's hole");
    assert_eq!(engine.layer_shape_at(30.0, 30.0), None, "the bare map");

    // A hidden layer and one outside its zooms draw nothing and take no tap. Neither is a new mesh.
    for hidden in [Layer { is_visible: false, ..layer.clone() }, Layer { zoom_range: (12.0, 30.0), ..layer.clone() }] {
        engine.set_layers(vec![hidden]);
        assert_eq!(frame_with_layers(&mut engine).layer_draws, 0);
        assert_eq!(differing_pixels(&bare, &engine.read_pixels().expect("an offscreen frame")), 0);
        assert_eq!(engine.layer_shape_at(540.0, 960.0), None);
    }
    engine.set_layers(vec![layer.clone()]);
    frame_with_layers(&mut engine);
    assert_eq!(differing_pixels(&drawn, &engine.read_pixels().expect("an offscreen frame")), 0);

    // Two layers of one source: the one set last draws over the other and takes the tap first.
    let mut over = Layer { id: "over".to_owned(), ..layer.clone() };
    over.styles.polygon.fill_color = [0.0, 0.0, 1.0, 1.0];
    over.styles.point.radius_points = 0.0;
    over.styles.point.stroke_width_points = 0.0;
    engine.set_layers(vec![layer.clone(), over.clone()]);
    let stats = frame_with_layers(&mut engine);
    assert_eq!(stats.layers_drawn, 2, "{stats:?}");
    let both = engine.read_pixels().expect("an offscreen frame");
    assert_eq!(pixels_near(&both, LAYER_FILL, 12), 0, "the first layer's zone is covered");
    assert!(pixels_near(&both, [0, 0, 255], 12) > 150_000);
    assert_eq!(pixels_near(&both, LAYER_POINT, 12), 0, "and so are its points");
    assert_eq!(engine.layer_shape_at(540.0, 960.0).map(|hit| (hit.layer_id, hit.shape_id)), Some(("over".to_owned(), 1)), "the upper layer's zone, its points drawing nothing");
    engine.set_layers(vec![over, layer.clone()]);
    frame_with_layers(&mut engine);
    assert_eq!(engine.layer_shape_at(540.0, 960.0).map(|hit| (hit.layer_id, hit.shape_id)), Some(("places".to_owned(), 7)));

    // Tilted and turned, with the layer behind the terrain: the frame is valid and the shapes are where the map is.
    engine.set_layers(vec![Layer { hides_behind_terrain: true, ..layer.clone() }]);
    engine.set_camera_position(55.751244, 37.618423, 9.5, 0.6, 0.9).expect("Moscow");
    let stats = frame_with_layers(&mut engine);
    assert_eq!(stats.layers_drawn, 1, "{stats:?}");
    let tilted = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&tilted, 1080, 1920, "layers-flat-tilted");
    assert!(pixels_near(&tilted, LAYER_FILL, 12) > 100_000);
    let place = engine.point_for(55.78, 37.56).expect("in view");
    assert_eq!(engine.layer_shape_at(place[0], place[1]).map(|hit| hit.shape_id), Some(8));
    // In the styles a layer starts with, over the city: the zone's fill lets the map through.
    engine.set_layers(vec![Layer::new("places")]);
    engine.set_camera_position(55.775, 37.67, 12.5, 0.0, 0.0).expect("Moscow");
    assert_eq!(frame_with_layers(&mut engine).layers_drawn, 1);
    keep_frame(&engine.read_pixels().expect("an offscreen frame"), 1080, 1920, "layers-flat-default");
    engine.set_layers(vec![Layer { hides_behind_terrain: true, ..layer.clone() }]);
    // Far from the shapes nothing of the layer is drawn: its chunks are outside the view.
    engine.set_camera_position(40.0, -100.0, 9.0, 0.0, 0.0).expect("elsewhere");
    assert_eq!(frame_with_layers(&mut engine).layer_draws, 0);

    // A source that is not GeoJSON is reported once, and its layer draws nothing.
    assert_eq!(engine.take_layer_source_failures(), None);
    engine.register_layer_source("broken", LayerSourceData::GeoJson { identity: "1".to_owned(), bytes: Arc::new(|| Some(b"{\"type\":".to_vec())) });
    engine.set_layers(vec![Layer::new("broken")]);
    assert_eq!(frame_with_layers(&mut engine).layer_draws, 0);
    let (current, reported) = engine.take_layer_source_failures().expect("a failure");
    assert_eq!(current, reported);
    assert_eq!(current, [("broken".to_owned(), LayerSourceError::InvalidGeoJson(GeoJsonError::InvalidJson))]);
    assert_eq!(engine.take_layer_source_failures(), None);
    engine.unregister_layer_source("broken");
    assert_eq!(engine.take_layer_source_failures(), Some((Vec::new(), Vec::new())), "the failure goes with its source");
    drop(engine);

    // Another launch loads the layer from the disk: the source is not read at all.
    assert!(std::fs::read_dir(folder.join("MapLayerMeshes")).expect("the cache").count() >= 2, "a mesh for each of the styles drawn");
    let Some(mut engine) = engine_with(&tiles) else { return };
    engine.set_camera_position(55.751244, 37.618423, 9.0, 0.0, 0.0).expect("Moscow");
    let reads = Arc::new(AtomicUsize::new(0));
    engine.register_layer_source("places", counted_source("v1", LAYER_SHAPES, &reads));
    engine.set_layers(vec![layer.clone()]);
    assert_eq!(frame_with_layers(&mut engine).layers_drawn, 1);
    assert_eq!(reads.load(Ordering::Relaxed), 0);
    assert_eq!(differing_pixels(&drawn, &engine.read_pixels().expect("an offscreen frame")), 0, "the same picture from the mesh on disk");
    // Other data under the name is another mesh, built from its shapes.
    engine.register_layer_source("places", counted_source("v2", r#"{"type":"Point","coordinates":[37.618423,55.751244]}"#, &reads));
    let stats = frame_with_layers(&mut engine);
    assert_eq!((stats.layers_drawn, stats.layer_draws, reads.load(Ordering::Relaxed)), (1, 1, 1));
    // Over the input limit the source is refused, and drawn again once there is room.
    engine.set_layer_limits(8, 0);
    engine.register_layer_source("places", counted_source("v3", LAYER_SHAPES, &reads));
    assert_eq!(frame_with_layers(&mut engine).layer_draws, 0);
    let (current, _) = engine.take_layer_source_failures().expect("refused");
    assert!(matches!(current[..], [(_, LayerSourceError::LimitExceeded { limit: 8, .. })]), "{current:?}");
    engine.set_layer_limits(1 << 20, 0);
    assert_eq!(frame_with_layers(&mut engine).layers_drawn, 1);
    assert_eq!(engine.take_layer_source_failures(), Some((Vec::new(), Vec::new())));
    // Short of memory with nothing hidden: the drawn layer stays.
    engine.release_undrawn_layers();
    assert_eq!(frame_with_layers(&mut engine).layers_drawn, 1);
    drop(engine);
    let _ = std::fs::remove_dir_all(&folder);
}

#[test]
fn the_app_layers_lie_on_the_globe_and_through_the_unroll() {
    let Some(mut engine) = engine() else { return };
    starless(&mut engine);
    airless(&mut engine);
    // A zone over the middle of Europe, a line from Lisbon to Moscow and beyond the limb, points on four cities.
    let shapes = || {
        let mut builder = ShapesBuilder::new();
        builder.push_polygon(&[&[[0.0, 40.0], [30.0, 40.0], [30.0, 58.0], [0.0, 58.0]]], None, NO_STYLE);
        builder.push_polyline(&[[-9.14, 38.72], [37.62, 55.75], [139.7, 35.7]], None, NO_STYLE);
        for position in [[2.35, 48.86], [13.4, 52.52], [37.62, 55.75], [-74.0, 40.7]] {
            builder.push_point(position, None, NO_STYLE);
        }
        Some(SourceShapes { shapes: builder.finish(), ids: vec![Some(100), Some(200), Some(1), Some(2), Some(3), None] })
    };
    engine.register_layer_source("europe", LayerSourceData::Shapes { identity: "1".to_owned(), shapes: Arc::new(shapes) });
    let layer = Layer { styles: layer_styles(), ..Layer::new("europe") };
    engine.set_camera_position(48.0, 15.0, 2.5, 0.0, 0.0).expect("the globe");
    let bare = {
        frame_with_tiles(&mut engine);
        engine.read_pixels().expect("an offscreen frame")
    };
    engine.set_layers(vec![layer.clone()]);
    engine.set_layer_picks_wanted(true);
    let stats = frame_with_layers(&mut engine);
    assert!(stats.spherical && stats.layers_drawn == 1 && stats.layer_draws >= 3, "{stats:?}");
    let globe = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&globe, 1080, 1920, "layers-globe");
    let (fill, line, point) = (pixels_near(&globe, LAYER_FILL, 40), pixels_near(&globe, LAYER_LINE, 40), pixels_near(&globe, LAYER_POINT, 40));
    assert!(fill > 20_000 && line > 2000 && point > 500, "{fill} of the zone, {line} of the line, {point} of the points");
    // Off the planet nothing is drawn: the space round it is as it was.
    for (x, y) in [(20, 20), (1060, 20), (20, 1900), (1060, 1900)] {
        assert_eq!(pixel_at(&globe, x, y), pixel_at(&bare, x, y));
    }
    // A tap finds the shapes where the globe shows them, and nothing on the far side.
    let berlin = engine.point_for(52.52, 13.4).expect("the near side");
    assert_eq!(engine.layer_shape_at(berlin[0], berlin[1]).map(|hit| hit.shape_id), Some(2));
    let zone = engine.point_for(45.0, 20.0).expect("the near side");
    assert_eq!(engine.layer_shape_at(zone[0], zone[1]).map(|hit| hit.shape_id), Some(100));
    assert_eq!(engine.layer_shape_at(5.0, 5.0), None, "off the planet");
    for _ in 0..2 {
        validated_frame(&mut engine);
        assert_eq!(differing_pixels(&globe, &engine.read_pixels().expect("an offscreen frame")), 0);
    }

    // From the other side of the planet the zone is not seen: the far side is cut.
    engine.set_camera_position(-40.0, -165.0, 2.5, 0.0, 0.0).expect("the far side");
    frame_with_layers(&mut engine);
    let far = engine.read_pixels().expect("an offscreen frame");
    assert_eq!(pixels_near(&far, LAYER_FILL, 40), 0, "the zone is behind the planet");

    // Half way through the unroll, tilted, the layer behind the terrain as well as over it.
    engine.set_camera_position(57.6, 29.4, 6.5, 0.2, 0.3).expect("the unroll");
    for hides_behind_terrain in [false, true] {
        engine.set_layers(vec![Layer { hides_behind_terrain, ..layer.clone() }]);
        let stats = frame_with_layers(&mut engine);
        assert!(stats.layers_drawn == 1, "{stats:?}");
        assert!(pixels_near(&engine.read_pixels().expect("an offscreen frame"), LAYER_FILL, 40) > 100_000);
    }
    keep_frame(&engine.read_pixels().expect("an offscreen frame"), 1080, 1920, "layers-unroll");
    let zone = engine.point_for(57.3, 29.0).expect("in view");
    assert_eq!(engine.layer_shape_at(zone[0], zone[1]).map(|hit| hit.shape_id), Some(100));
}

/// The tower the web's tests draw too: a box of 4 by 12 by 4 metres with a picture on its walls.
fn tower_file() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/test-tower.gltf").to_string_lossy().into_owned()
}

fn tower(id: u64, latitude: f64, longitude: f64) -> map_renderer::SceneModel {
    map_renderer::SceneModel { id, source: tower_file(), latitude, longitude, altitude_meters: 0.0, heading_degrees: 0.0, pitch_degrees: 0.0, roll_degrees: 0.0, scale: 1.0, fit_diameter_meters: None, cuts_into_ground: false }
}

/// Gives the engine the app's models, with no turn named and no flight.
fn set_models(engine: &mut MapEngine, models: Vec<map_renderer::SceneModel>) {
    engine.set_scene_models(models, &Default::default(), Default::default(), &[]);
}

/// Draws until the models' files are read and nothing moves, or fails after a minute.
fn frame_with_models(engine: &mut MapEngine) -> map_renderer::FrameStats {
    let started = Instant::now();
    loop {
        let stats = validated_frame(engine);
        if !engine.is_loading() && !engine.is_fading() && engine.pending_scene_models() == 0 && engine.pending_model_tiles() == 0 && stats.tile_stats.landed == 0 {
            return stats;
        }
        assert!(started.elapsed() < Duration::from_secs(60), "the models did not land in a minute: {stats:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn the_apps_models_stand_on_the_plane_cast_their_shadows_and_take_a_tap() {
    // The clock stands still, so what rises out of the ground stands at once.
    let mut settings = day();
    settings.scene.extrusion.rise_seconds = 0.0;
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else { return };
    starless(&mut engine);
    engine.set_frame_time(Some(10.0));
    // Red Square tilted, close enough for a tower of twelve metres.
    engine.set_camera_position(55.7539, 37.6208, 17.0, 0.5, 0.9).expect("Moscow");
    frame_with_models(&mut engine);
    let bare = engine.read_pixels().expect("offscreen");
    assert_eq!(engine.scene_model_at(270.0, 480.0), None, "no model yet");

    // Two towers: one as its file has it, one three times the size turned an eighth and sunk into a pit.
    let large = map_renderer::SceneModel { scale: 3.0, heading_degrees: 45.0, altitude_meters: -9.0, cuts_into_ground: true, ..tower(2, 55.7541, 37.6211) };
    set_models(&mut engine, vec![tower(1, 55.7539, 37.6208), large.clone()]);
    validated_frame(&mut engine);
    assert!(engine.is_loading(), "the file is read off the render thread");
    let stats = frame_with_models(&mut engine);
    assert_eq!(stats.scene_models_shown, 2, "{stats:?}");
    let standing = engine.read_pixels().expect("offscreen");
    keep_frame(&standing, 1080, 1920, "scene-models-plane");
    let changed = differing_pixels(&bare, &standing);
    eprintln!("pixels the models change: {changed}");
    assert!(changed > 20_000, "the towers stand: {changed}");
    // The same models draw the same frame, with nothing written again.
    validated_frame(&mut engine);
    assert!(standing == engine.read_pixels().expect("offscreen"), "a frame of the same models is the same frame");

    // A tap on a tower finds it, the larger one over its whole height, and a tap beside them nothing.
    let [x, y] = engine.point_for(55.7539, 37.6208).expect("on screen");
    assert_eq!(engine.scene_model_at(x, y - 4.0).map(|hit| hit.id), Some(1));
    let hit = engine.scene_model_at(x, y - 4.0).expect("the tower");
    assert!((hit.coordinate[0] - 55.7539).abs() < 1e-9 && (hit.coordinate[1] - 37.6208).abs() < 1e-9);
    let [x, y] = engine.point_for(55.7541, 37.6211).expect("on screen");
    assert_eq!(engine.scene_model_at(x, y - 30.0).map(|hit| hit.id), Some(2));
    assert_eq!(engine.scene_model_at(20.0, 900.0), None);

    // The towers cast shadows: without the light's windows the ground beside them is lighter.
    let mut scene = engine.scene_settings();
    scene.shadows.is_enabled = false;
    engine.set_scene_settings(scene.clone());
    validated_frame(&mut engine);
    let lit = engine.read_pixels().expect("offscreen");
    let light = |pixel: &[u8]| pixel[..3].iter().map(|&value| u32::from(value)).sum::<u32>();
    let darker = standing.chunks(4).zip(lit.chunks(4)).filter(|(shaded, lit)| light(shaded) + 12 < light(lit)).count();
    eprintln!("pixels in the models' shadow: {darker}");
    assert!(darker > 2_000, "the shadows lie: {darker}");
    scene.shadows.is_enabled = true;
    engine.set_scene_settings(scene);

    // A model moved glides to its new place, and the frames keep coming while it does.
    set_models(&mut engine, vec![tower(1, 55.7536, 37.6204), large.clone()]);
    validated_frame(&mut engine);
    assert!(engine.is_fading(), "gliding");
    engine.set_frame_time(Some(20.0));
    validated_frame(&mut engine);
    assert!(!engine.is_fading(), "arrived");
    let moved = engine.read_pixels().expect("offscreen");
    assert!(differing_pixels(&standing, &moved) > 1_000, "the tower stands elsewhere");
    let [x, y] = engine.point_for(55.7536, 37.6204).expect("on screen");
    assert_eq!(engine.scene_model_at(x, y - 4.0).map(|hit| hit.id), Some(1));

    // A flight along a path ends where the path does, and says so once.
    let flight = map_renderer::PathAnimation { waypoints: vec![[55.7536, 37.6204], [55.7540, 37.6204], [55.7540, 37.6212]], base_altitude_meters: 0.0, peak_altitude_meters: 30.0, duration: 4.0, curve: map_renderer::camera_follow::PathCurve::Linear, applies_heading: true, applies_pitch: true, generation: 7 };
    engine.set_scene_models(vec![tower(1, 55.7540, 37.6212), large.clone()], &Default::default(), [(1, flight)].into_iter().collect(), &[]);
    validated_frame(&mut engine);
    assert!(engine.is_fading(), "flying");
    assert!(engine.scene_model_path_results().is_empty());
    engine.set_frame_time(Some(22.0));
    validated_frame(&mut engine);
    keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, "scene-models-flight");
    engine.set_frame_time(Some(25.0));
    validated_frame(&mut engine);
    let results = engine.scene_model_path_results();
    assert_eq!(results.len(), 1, "{results:?}");
    assert!(results[0].finished && results[0].id == 1 && results[0].generation == 7);
    assert!((results[0].latitude - 55.7540).abs() < 1e-9 && (results[0].longitude - 37.6212).abs() < 1e-9, "{results:?}");
    assert!((results[0].heading_degrees - 90.0).abs() < 1.0, "it ends flying east: {results:?}");
    assert!(engine.scene_model_path_results().is_empty(), "said once");

    // Without its models the map is as it was.
    set_models(&mut engine, Vec::new());
    let stats = frame_with_models(&mut engine);
    assert_eq!(stats.scene_models_shown, 0);
    assert!(bare == engine.read_pixels().expect("offscreen"), "the models are gone, their shadows with them");
}

#[test]
fn the_apps_models_stand_on_the_globe_and_through_the_unroll() {
    let Some(mut engine) = engine() else { return };
    starless(&mut engine);
    engine.set_frame_time(Some(10.0));
    // The towers fitted to a size the globe shows: one under the camera, one on the far side.
    let fitted = |id: u64, latitude: f64, longitude: f64| map_renderer::SceneModel { fit_diameter_meters: Some(900_000.0), ..tower(id, latitude, longitude) };
    for (zoom, name) in [(2.5, "scene-models-globe"), (5.2, "scene-models-unroll"), (7.0, "scene-models-far-plane")] {
        engine.set_camera_position(50.0, 30.0, zoom, 0.3, 0.5).expect("Europe");
        set_models(&mut engine, Vec::new());
        frame_with_models(&mut engine);
        let bare = engine.read_pixels().expect("offscreen");
        let size = if zoom > 6.0 { 60_000.0 } else if zoom > 5.0 { 200_000.0 } else { 900_000.0 };
        let [latitude, longitude] = if zoom > 6.0 { [49.8, 30.5] } else if zoom > 5.0 { [49.0, 32.0] } else { [44.0, 38.0] };
        set_models(&mut engine, vec![map_renderer::SceneModel { fit_diameter_meters: Some(size), ..fitted(1, 50.0, 30.0) }, map_renderer::SceneModel { heading_degrees: 30.0, fit_diameter_meters: Some(size), ..fitted(2, latitude, longitude) }, fitted(3, -50.0, -150.0)]);
        let stats = frame_with_models(&mut engine);
        let standing = engine.read_pixels().expect("offscreen");
        keep_frame(&standing, 1080, 1920, name);
        let changed = differing_pixels(&bare, &standing);
        eprintln!("{name}: {} models, {changed} pixels", stats.scene_models_shown);
        assert_eq!(stats.scene_models_shown, 2, "the two in view, and not the one behind the planet: {stats:?}");
        assert!(changed > 1_500, "{name}: the towers stand: {changed}");
        // The one under the camera takes a tap, and the one behind the planet none.
        let [x, y] = engine.point_for(50.0, 30.0).expect("on screen");
        assert_eq!(engine.scene_model_at(x, y - 6.0).map(|hit| hit.id), Some(1), "{name}");
    }
}

/// A model tile of `zoom` holding boxes of the given footprints (in tile
/// units, x east and y north from the tile's south west) and heights, each
/// with a layer of the texture array of its own colour.
fn model_tile_of(zoom: u32, x: u32, y: u32, boxes: &[([f32; 4], f32, [u8; 3])]) -> Vec<u8> {
    use model_tile::writer::{Model, ModelTile, Texture};
    use model_tile::ModelTileVertex;
    let corners = |[x0, y0, x1, y1]: [f32; 4], height: f32| [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0], [x0, y0, height], [x1, y0, height], [x1, y1, height], [x0, y1, height]];
    let (mut minimum, mut maximum) = ([f32::MAX; 3], [f32::MIN; 3]);
    for (footprint, height, _) in boxes {
        for corner in corners(*footprint, *height) {
            for axis in 0..3 {
                minimum[axis] = minimum[axis].min(corner[axis]);
                maximum[axis] = maximum[axis].max(corner[axis]);
            }
        }
    }
    let (mut vertices, mut indices, mut models) = (Vec::new(), Vec::new(), Vec::new());
    for (layer, (footprint, height, _)) in boxes.iter().enumerate() {
        let corners = corners(*footprint, *height);
        // The four walls and the roof, each wound counter-clockwise seen from outside.
        let faces: [([usize; 4], [f32; 3]); 5] = [([0, 1, 5, 4], [0.0, -1.0, 0.0]), ([1, 2, 6, 5], [1.0, 0.0, 0.0]), ([2, 3, 7, 6], [0.0, 1.0, 0.0]), ([3, 0, 4, 7], [-1.0, 0.0, 0.0]), ([4, 5, 6, 7], [0.0, 0.0, 1.0])];
        let (first_index, first_vertex) = (indices.len() as u32, (vertices.len() / 16) as u32);
        for (face, normal) in faces {
            let base = (vertices.len() / 16) as u32;
            for (corner, coordinate) in face.into_iter().zip([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]) {
                let mut vertex = ModelTileVertex::new(normal, layer as u8, coordinate);
                vertex.place(corners[corner], minimum, maximum);
                vertex.append_to(&mut vertices);
            }
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        models.push(Model { id: format!("box {layer}"), latitude: 0.0, longitude: 0.0, altitude_meters: 0.0, replaced_buildings: Vec::new(), first_index, index_count: 30, first_vertex, vertex_count: 20, bounds_minimum: corners[0], bounds_maximum: corners[6] });
    }
    // A layer a box, every block of one colour (ASTC's void extent), in two levels.
    let block = |[red, green, blue]: [u8; 3]| {
        let mut block = vec![0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
        for channel in [red, green, blue, 255] {
            block.extend((u16::from(channel) * 257).to_le_bytes());
        }
        block
    };
    let level = |blocks: usize| boxes.iter().map(|(_, _, color)| block(*color).repeat(blocks)).collect::<Vec<_>>();
    let texture = Texture { width: 8, height: 8, block_edge: 4, layer_count: boxes.len(), levels: vec![level(4), level(1)] };
    ModelTile { zoom, x, y, models, bounds_minimum: minimum, bounds_maximum: maximum, vertices, indices, texture }.serialized()
}

/// The tile of `zoom` a coordinate lies in.
fn tile_at(zoom: u32, latitude: f64, longitude: f64) -> (u32, u32) {
    let side = f64::from(1u32 << zoom);
    let y = (1.0 - latitude.to_radians().tan().asinh() / std::f64::consts::PI) * 0.5 * side;
    (((longitude + 180.0) / 360.0 * side) as u32, y as u32)
}

/// An archive of model tiles written where the tests keep their files:
/// boxes of thirty metres round Red Square, at the zooms named.
fn model_archive(name: &str, zooms: &[u32]) -> PathBuf {
    let (latitude, longitude) = (55.7539f64, 37.6208f64);
    let mut tiles = Vec::new();
    for &zoom in zooms {
        let side = f64::from(1u32 << zoom);
        let (x, y) = tile_at(zoom, latitude, longitude);
        // Where the square lies in its tile, in the tile's units: x east and y north from its south west corner.
        let east = (((longitude + 180.0) / 360.0 * side).fract() * 4096.0) as f32;
        let north = ((1.0 - ((1.0 - latitude.to_radians().tan().asinh() / std::f64::consts::PI) * 0.5 * side).fract()) * 4096.0) as f32;
        // A unit of a finer tile is half the ground, and a finer level has more boxes, to tell the levels apart in a picture.
        let unit = 90.0 * (1u32 << (zoom - 14)) as f32;
        let count = 3 + (zoom - 14) as usize * 3;
        let boxes: Vec<([f32; 4], f32, [u8; 3])> = (0..count)
            .map(|at| {
                let (column, row) = ((at % 3) as f32 - 1.0, (at / 3) as f32 - 0.5);
                let (west, south) = (east + column * 2.0 * unit - unit * 0.5, north + row * 2.0 * unit - unit * 0.5);
                ([west, south, west + unit, south + unit], unit * (1.0 + at as f32 * 0.4), [[200, 60, 50], [60, 150, 210], [230, 190, 60], [90, 180, 90], [170, 90, 200], [230, 230, 230]][at % 6])
            })
            .collect();
        tiles.push(pmtiles::WriterTile { z: zoom as u8, x, y, data: model_tile_of(zoom, x, y, &boxes) });
    }
    let folder = std::env::temp_dir().join(format!("immersivemap-model-archives-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("a folder");
    let path = folder.join(format!("{name}.pmtiles"));
    std::fs::write(&path, pmtiles::write_archive(tiles, pmtiles::Compression::None, pmtiles::TileType::Unknown).expect("an archive")).expect("the archive written");
    path
}

#[test]
fn the_model_archives_tiles_draw_their_models_over_the_map() {
    let archive = model_archive("levels", &[14, 15]);
    let mut settings = day();
    settings.model_archive.archive_url = Some(archive.to_string_lossy().into_owned());
    settings.scene.extrusion.rise_seconds = 0.0;
    let mut without = settings.clone();
    without.model_archive.archive_url = None;
    let Some(mut engine) = engine_drawing(&tile_settings(), &without) else { return };
    starless(&mut engine);
    engine.set_frame_time(Some(10.0));
    // Red Square tilted, at the coarsest level's zoom.
    engine.set_camera_position(55.7539, 37.6208, 14.6, 0.4, 0.9).expect("Moscow");
    let stats = frame_with_models(&mut engine);
    assert_eq!(stats.model_tiles.wanted, 0, "no archive, no tiles: {stats:?}");
    let bare = engine.read_pixels().expect("offscreen");

    // The archive set on the open map: its tile loads and its boxes stand.
    engine.set_settings(&settings);
    validated_frame(&mut engine);
    assert!(engine.is_loading() || engine.pending_model_tiles() == 0, "the tiles load off the render thread");
    let stats = frame_with_models(&mut engine);
    assert_eq!((stats.model_tiles.drawn, stats.model_tiles.pending), (1, 0), "{stats:?}");
    assert!(stats.model_tiles.wanted >= 9 && stats.model_tiles.resident_bytes > 0, "{stats:?}");
    let coarse = engine.read_pixels().expect("offscreen");
    keep_frame(&coarse, 1080, 1920, "model-tiles-low");
    let changed = differing_pixels(&bare, &coarse);
    eprintln!("pixels the model tile changes: {changed}");
    assert!(changed > 20_000, "the boxes stand: {changed}");
    // The same camera draws the same frame.
    validated_frame(&mut engine);
    assert!(coarse == engine.read_pixels().expect("offscreen"), "a frame of the same tiles is the same frame");

    // The textures decoded as the tile loads, as on a GPU without ASTC, draw the same colours.
    engine.model_tiles_mut().expect("the tiles").set_decodes_textures(true);
    frame_with_models(&mut engine);
    let decoded = engine.read_pixels().expect("offscreen");
    let apart = coarse.chunks(4).zip(decoded.chunks(4)).filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 3)).count();
    assert!(apart < 500, "decoded or sampled, the same picture: {apart}");

    // Their shadows lie on the ground.
    let mut scene = engine.scene_settings();
    scene.shadows.is_enabled = false;
    engine.set_scene_settings(scene.clone());
    engine.set_camera_position(55.7539, 37.6208, 15.6, 0.4, 0.9).expect("closer");
    frame_with_models(&mut engine);
    let lit = engine.read_pixels().expect("offscreen");
    scene.shadows.is_enabled = true;
    engine.set_scene_settings(scene);
    let stats = frame_with_models(&mut engine);
    // Closer, the finer level's tile draws in the coarser one's place.
    assert_eq!((stats.model_tiles.drawn, stats.model_tiles.pending), (1, 0), "{stats:?}");
    let fine = engine.read_pixels().expect("offscreen");
    keep_frame(&fine, 1080, 1920, "model-tiles-medium");
    let light = |pixel: &[u8]| pixel[..3].iter().map(|&value| u32::from(value)).sum::<u32>();
    let darker = fine.chunks(4).zip(lit.chunks(4)).filter(|(shaded, lit)| light(shaded) + 12 < light(lit)).count();
    eprintln!("pixels in the model tile's shadow: {darker}");
    assert!(darker > 5_000, "the shadows lie: {darker}");

    // The finest level was not baked: the archive's finest stands in for it.
    engine.set_camera_position(55.7539, 37.6208, 16.4, 0.4, 0.9).expect("closer still");
    let stats = frame_with_models(&mut engine);
    assert_eq!(stats.model_tiles.drawn, 1, "{stats:?}");
    keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, "model-tiles-high-missing");

    // At camera 13 the coarsest level shows, of the tiles of zoom 14.
    engine.set_camera_position(55.7539, 37.6208, 13.2, 0.4, 0.9).expect("farther");
    let stats = frame_with_models(&mut engine);
    assert_eq!(stats.model_tiles.drawn, 1, "{stats:?}");

    // Below their zoom and on the globe they draw nothing, and ask for nothing.
    engine.set_camera_position(55.7539, 37.6208, 12.9, 0.4, 0.9).expect("farther still");
    let stats = frame_with_models(&mut engine);
    assert_eq!((stats.model_tiles.drawn, stats.model_tiles.wanted), (0, 0), "{stats:?}");

    // A tile comes up out of the ground over the rise's time.
    settings.scene.extrusion.rise_seconds = 2.0;
    engine.set_settings(&settings);
    let mut scene = engine.scene_settings();
    scene.extrusion.rise_seconds = 2.0;
    engine.set_scene_settings(scene);
    engine.set_camera_position(55.7539, 37.6208, 14.6, 0.4, 0.9).expect("back");
    // The tile may be read anew: its rise starts with the frame that first draws it.
    let started = Instant::now();
    while validated_frame(&mut engine).model_tiles.drawn == 0 {
        assert!(started.elapsed() < Duration::from_secs(60), "the tile did not land in a minute");
        std::thread::sleep(Duration::from_millis(10));
    }
    engine.set_frame_time(Some(11.0));
    validated_frame(&mut engine);
    assert!(engine.is_fading(), "rising");
    let rising = engine.read_pixels().expect("offscreen");
    keep_frame(&rising, 1080, 1920, "model-tiles-rising");
    engine.set_frame_time(Some(14.0));
    validated_frame(&mut engine);
    assert!(!engine.is_fading(), "risen");
    let risen = engine.read_pixels().expect("offscreen");
    let apart = differing_pixels(&rising, &risen);
    assert!(apart > 2_000, "halfway up is not all the way: {apart}");
    let apart = coarse.chunks(4).zip(risen.chunks(4)).filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 3)).count();
    assert!(apart < 500, "risen, they stand as before: {apart}");

    // The archive taken away, the map is as it was.
    engine.set_settings(&without);
    let stats = frame_with_models(&mut engine);
    assert_eq!(stats.model_tiles.drawn, 0);
    assert!(bare == engine.read_pixels().expect("offscreen"), "the models are gone, their shadows with them");
    let _ = std::fs::remove_file(archive);
}

fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// A protobuf field of bytes.
fn field(out: &mut Vec<u8>, number: u64, bytes: &[u8]) {
    varint(out, number << 3 | 2);
    varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

/// A building tile of two blocks of `height` metres, the first one a building of the model "box 0".
fn building_tile_of(height: u64) -> Vec<u8> {
    let zigzag = |value: i32| ((value << 1) ^ (value >> 31)) as u32 as u64;
    let packed = |values: &[u64]| values.iter().fold(Vec::new(), |mut out, value| { varint(&mut out, *value); out });
    let mut layer = Vec::new();
    field(&mut layer, 1, b"buildings");
    for (id, corner, tags) in [(1, 500, &[0, 0, 1, 1, 2, 2][..]), (2, 2500, &[0, 0, 1, 1][..])] {
        let mut feature = vec![1 << 3, id];
        field(&mut feature, 2, &packed(tags));
        feature.extend([3 << 3, 3]);
        // A square of 800 units: the move, three lines, the close.
        field(&mut feature, 4, &packed(&[9, zigzag(corner), zigzag(corner), 3 << 3 | 2, zigzag(800), 0, 0, zigzag(800), zigzag(-800), 0, 15]));
        field(&mut layer, 2, &feature);
    }
    for key in ["kind", "height", "model"] {
        field(&mut layer, 3, key.as_bytes());
    }
    let text = |value: &str| { let mut out = Vec::new(); field(&mut out, 1, value.as_bytes()); out };
    let mut number = vec![5 << 3];
    varint(&mut number, height);
    for value in [text("building"), number, text("box 0")] {
        field(&mut layer, 4, &value);
    }
    layer.extend([5 << 3, 0x80, 0x20, 15 << 3, 2]);
    let mut tile = Vec::new();
    field(&mut tile, 3, &layer);
    tile
}

/// A building names the model that stands in for it, and while that model is
/// drawn the building is not, whichever zoom its tile is of. Then back.
#[test]
fn a_drawn_model_hides_the_buildings_that_name_it_at_every_zoom() {
    let models = model_archive("hiding", &[14, 15, 16]);
    let at = |zoom: u32| tile_at(zoom, 55.7539, 37.6208);
    let tiles = (13..=15).map(|zoom| pmtiles::WriterTile { z: zoom as u8, x: at(zoom).0, y: at(zoom).1, data: building_tile_of(40) }).collect();
    let buildings = models.with_file_name("buildings.pmtiles");
    std::fs::write(&buildings, pmtiles::write_archive(tiles, pmtiles::Compression::None, pmtiles::TileType::Mvt).expect("an archive")).expect("the archive written");
    let mut without = day();
    without.building_tiles.source = Some(building_archive(buildings.clone()));
    without.scene.extrusion.rise_seconds = 0.0;
    let mut with = without.clone();
    with.model_archive.archive_url = Some(models.to_string_lossy().into_owned());
    let Some(mut engine) = engine_drawing(&tile_settings(), &without) else { return };
    for zoom in [13.2, 14.2, 15.2, 16.5] {
        engine.set_camera_position(55.7539, 37.6208, zoom, 0.0, 0.0).expect("Moscow");
        for (settings, hidden) in [(&without, 0), (&with, 1), (&without, 0)] {
            engine.set_settings(settings);
            let stats = frame_with_models(&mut engine);
            let tiles = stats.tile_stats;
            assert_eq!((stats.model_tiles.drawn, tiles.hidden_building_tiles), (hidden, hidden), "camera {zoom}: {stats:?}");
            assert_eq!((tiles.building_tiles, tiles.buildings), (1, 1), "camera {zoom}: {stats:?}");
        }
    }
    // With no source there are no buildings: the map's own are not drawn in their place.
    let mut none = without.clone();
    none.building_tiles.source = None;
    engine.set_settings(&none);
    let tiles = frame_with_models(&mut engine).tile_stats;
    assert_eq!((tiles.building_tiles, tiles.buildings, tiles.pending_building_tiles), (0, 0, 0));
    let _ = std::fs::remove_file(buildings);
    let _ = std::fs::remove_file(models);
}

#[test]
fn an_archive_that_is_not_there_leaves_the_map_drawing_and_is_asked_again() {
    let mut settings = day();
    settings.model_archive.archive_url = Some("/nonexistent/models.pmtiles".to_owned());
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else { return };
    engine.set_camera_position(55.7539, 37.6208, 15.0, 0.0, 0.0).expect("Moscow");
    let stats = frame_with_models(&mut engine);
    // Every tile failed: none is on its way, and the engine says when to draw again.
    assert!(stats.model_tiles.wanted > 0 && stats.model_tiles.pending == 0 && stats.model_tiles.drawn == 0, "{stats:?}");
    let pause = engine.retry_after().expect("a tile waits to be asked for again");
    // Five seconds after a first failure, and longer where the map's own tiles took so long that the pause passed once already.
    assert!(pause <= Duration::from_secs(60), "{pause:?}");
    assert!(engine.network_returned(), "the network's return asks at once");
    validated_frame(&mut engine);
    assert!(engine.pending_model_tiles() > 0);
    frame_with_models(&mut engine);
}

/// The model archive of the fixtures, beside the map's.
fn fixture_model_archive() -> Option<PathBuf> {
    let path = fixture_archive()?.with_file_name("models.pmtiles");
    path.is_file().then_some(path)
}

#[test]
fn the_fixture_models_of_moscow_stand_among_its_buildings() {
    let Some(archive) = fixture_model_archive() else {
        eprintln!("no fixture models, the test is skipped");
        return;
    };
    let mut settings = day();
    settings.model_archive.archive_url = Some(archive.to_string_lossy().into_owned());
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else { return };
    starless(&mut engine);
    // The largest model of the fixture's tile 14/9904/5120, tilted.
    use map_renderer::tiles::archive::{Archive, FileRanges};
    let tile = Archive::of_model_tiles(Box::new(FileRanges::new(&archive))).tile(14, 9904, 5120).expect("the archive reads").expect("the fixture's tile");
    let contents = model_tile::ModelTileContents::decode(&tile).expect("a model tile");
    let model = contents.models.iter().max_by_key(|model| model.index_count).expect("a model");
    eprintln!("the fixture's tile: {} models, {} vertices, textures {}x{} in {} layers of ASTC {}", contents.models.len(), contents.vertex_count, contents.texture.width, contents.texture.height, contents.texture.layer_count, contents.texture.block_edge);
    // The middle of its box, from the tile's units: x east and y north of the tile's south west corner.
    let side = f64::from(1u32 << 14);
    let middle = |axis: usize| f64::from(model.bounds_minimum[axis] + model.bounds_maximum[axis]) * 0.5 / 4096.0;
    let longitude = (9904.0 + middle(0)) / side * 360.0 - 180.0;
    let latitude = (std::f64::consts::PI * (1.0 - 2.0 * (5121.0 - middle(1)) / side)).sinh().atan().to_degrees();
    engine.set_camera_position(latitude, longitude, 16.2, 0.4, 0.9).expect("the fixture's model");
    let started = Instant::now();
    let stats = loop {
        let stats = frame_with_tiles(&mut engine);
        if engine.pending_model_tiles() == 0 {
            break stats;
        }
        assert!(started.elapsed() < Duration::from_secs(60), "{stats:?}");
    };
    keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, "model-tiles-fixture");
    eprintln!("the fixture's model tiles: {:?}", stats.model_tiles);
    assert!(stats.model_tiles.drawn > 0, "the fixture's models stand: {stats:?}");
}
