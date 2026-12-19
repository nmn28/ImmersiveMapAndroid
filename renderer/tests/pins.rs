// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The app's pins, drawn offscreen as an app's would be: on their
//! coordinates, found by a tap, pushed apart where they crowd, gliding to a
//! new coordinate, hidden behind the globe, in a shape of the app's own.

use std::path::PathBuf;
use std::sync::Arc;

use map_renderer::pins::{Pin, PinImages};
use map_renderer::settings::{PinShape, PinShapeKind};
use map_renderer::{EngineError, MapEngine, MapSettings, TileArchiveLocation, TileSettings};

const WIDTH: u32 = 720;
const HEIGHT: u32 = 1280;
/// The display the pins' sizes are given at: two pixels a point, where a
/// pin is the settings' pixels.
const PIXELS_PER_POINT: f64 = 2.0;

/// An app's pictures: each one colour all over, by its name, and white counters.
struct Pictures;

fn color(image: u64) -> [u8; 4] {
    match image {
        1 => [255, 0, 0, 255],
        2 => [0, 255, 0, 255],
        _ => [0, 0, 255, 255],
    }
}

impl PinImages for Pictures {
    fn picture(&self, image: u64, size: u32) -> Option<Vec<u8>> {
        // The app let go of picture 404.
        (image != 404).then(|| color(image).repeat((size * size) as usize))
    }

    fn count_badge(&self, _text: &str, size: u32) -> Option<Vec<u8>> {
        Some([255u8; 4].repeat((size * size) as usize))
    }

    /// A disc that fills the shape's square.
    fn shape_coverage(&self, _shape: &PinShape, side: u32, margin: f64) -> Option<Vec<u8>> {
        let (middle, radius) = (f64::from(side) * 0.5, f64::from(side) * (0.5 - margin));
        Some((0..side * side).map(|index| if (f64::from(index % side) + 0.5 - middle).hypot(f64::from(index / side) + 0.5 - middle) < radius { 255 } else { 0 }).collect())
    }
}

fn settings() -> MapSettings {
    let mut settings = MapSettings { tile_source: TileArchiveLocation::File(PathBuf::from("no-archive.pmtiles").into()), ..MapSettings::day("en") };
    // The shipped file names the hosted archive of models and the hosted buildings: the tests draw without the network.
    settings.model_archive.archive_url = None;
    settings.building_tiles.source = None;
    settings
}

/// An engine with no tiles, its clock held at zero, looking down at Moscow.
fn engine(settings: &MapSettings) -> Option<MapEngine> {
    engine_at(settings, PIXELS_PER_POINT)
}

/// The same, on a display of `pixels_per_point` pixels a point.
fn engine_at(settings: &MapSettings, pixels_per_point: f64) -> Option<MapEngine> {
    let mut engine = match MapEngine::offscreen_scaled(WIDTH, HEIGHT, pixels_per_point, &TileSettings { loader_threads: Some(1), ..TileSettings::new(None) }, settings) {
        Ok(engine) => engine,
        Err(EngineError::NoDevice(why)) => {
            eprintln!("no GPU, the pin tests are skipped: {why}");
            return None;
        }
        Err(error) => panic!("{error}"),
    };
    engine.set_pin_images(Arc::new(Pictures));
    engine.set_frame_time(Some(0.0));
    engine.set_camera_position(55.75, 37.62, 12.0, 0.0, 0.0).expect("Moscow");
    Some(engine)
}

fn frame(engine: &mut MapEngine) -> map_renderer::FrameStats {
    let stats = engine.render().expect("a frame");
    assert_eq!(engine.device().complaints(), 0, "the frame is not valid: the log says why");
    stats
}

fn pin(id: u64, latitude: f64, longitude: f64, image: u64) -> Pin {
    Pin { id, latitude, longitude, image, ..Pin::default() }
}

/// The pin a tap finds at a pixel of the picture: a tap is in points.
fn pin_at(engine: &MapEngine, x: f64, y: f64) -> Option<u64> {
    engine.pin_at(x / PIXELS_PER_POINT, y / PIXELS_PER_POINT)
}

fn pixel(pixels: &[u8], x: u32, y: u32) -> [u8; 3] {
    let at = ((y * WIDTH + x) * 4) as usize;
    [pixels[at], pixels[at + 1], pixels[at + 2]]
}

fn keep(pixels: &[u8], name: &str) {
    let Some(folder) = std::env::var_os("FRAMES_OUT").map(PathBuf::from) else { return };
    let mut ppm = format!("P6 {WIDTH} {HEIGHT} 255\n").into_bytes();
    ppm.extend(pixels.as_chunks::<4>().0.iter().flat_map(|pixel| &pixel[..3]));
    std::fs::create_dir_all(&folder).expect("the frames' folder");
    std::fs::write(folder.join(format!("{name}.ppm")), ppm).expect("the frame written");
}

/// How many pixels are nearly the colour of a picture.
fn count_of(pixels: &[u8], image: u64) -> usize {
    let wanted = color(image);
    pixels.as_chunks::<4>().0.iter().filter(|pixel| pixel.iter().zip(wanted).take(3).all(|(a, b)| a.abs_diff(b) < 24)).count()
}

#[test]
fn a_pin_stands_on_its_coordinate_and_a_tap_finds_it() {
    let Some(mut engine) = engine(&settings()) else { return };
    assert_eq!(frame(&mut engine).pins_shown, 0);
    engine.set_pins(vec![pin(7, 55.75, 37.62, 1)]);
    let stats = frame(&mut engine);
    assert_eq!(stats.pins_shown, 1, "{stats:?}");
    let pixels = engine.read_pixels().expect("offscreen");
    keep(&pixels, "pin");
    // The bubble stands on the middle of the screen: its picture is above the point, and nothing of it below.
    let (x, y) = (WIDTH / 2, HEIGHT / 2);
    assert_eq!(pixel(&pixels, x, y - 55), [255, 0, 0]);
    assert_ne!(pixel(&pixels, x, y + 20), [255, 0, 0]);
    // The day's pin is 109 pixels a side, its picture inside the frame's inset.
    let red = count_of(&pixels, 1);
    assert!((5000..109 * 109).contains(&red), "{red}");

    assert_eq!(pin_at(&engine, f64::from(x), f64::from(y - 55)), Some(7));
    assert_eq!(pin_at(&engine, f64::from(x), f64::from(y + 20)), None);
    assert_eq!(pin_at(&engine, 100.0, 100.0), None);
    assert!(!engine.is_fading(), "a pin that stands still asks for no frames");

    // Without its pins the map is as it was.
    engine.set_pins(Vec::new());
    assert_eq!(frame(&mut engine).pins_shown, 0);
    assert_eq!(count_of(&engine.read_pixels().expect("offscreen"), 1), 0);
    assert_eq!(pin_at(&engine, f64::from(x), f64::from(y - 55)), None);
}

#[test]
fn pins_of_one_place_make_room_for_each_other() {
    let Some(mut engine) = engine(&settings()) else { return };
    engine.set_pins(vec![pin(1, 55.75, 37.62, 1), pin(2, 55.7501, 37.6201, 2)]);
    // The layout settles over some frames.
    let mut time = 0.0;
    for _ in 0..240 {
        time += 1.0 / 60.0;
        engine.set_frame_time(Some(time));
        let stats = frame(&mut engine);
        assert_eq!(stats.pins_shown, 2, "{stats:?}");
        if !engine.is_fading() {
            break;
        }
    }
    assert!(!engine.is_fading(), "the pins came to rest");
    let pixels = engine.read_pixels().expect("offscreen");
    keep(&pixels, "pins-apart");
    // Each shows most of its picture: neither lies under the other.
    let (red, green) = (count_of(&pixels, 1), count_of(&pixels, 2));
    assert!(red > 1500 && green > 1500, "{red} {green}");

    // Where they stand as they are put, the later one covers the earlier.
    let mut anchored = settings();
    anchored.pins.spreads_apart = false;
    engine.set_settings(&anchored);
    frame(&mut engine);
    let pixels = engine.read_pixels().expect("offscreen");
    assert!(count_of(&pixels, 1) < 600, "{}", count_of(&pixels, 1));
    assert!(count_of(&pixels, 2) > 5000, "{}", count_of(&pixels, 2));
}

#[test]
fn a_pin_glides_to_a_new_coordinate() {
    let Some(mut engine) = engine(&settings()) else { return };
    engine.set_pins(vec![pin(1, 55.75, 37.62, 1)]);
    frame(&mut engine);
    let middle = (f64::from(WIDTH / 2), f64::from(HEIGHT / 2 - 55));
    assert_eq!(pin_at(&engine, middle.0, middle.1), Some(1));

    // East, by less than half the screen.
    engine.set_pins(vec![pin(1, 55.75, 37.63, 1)]);
    assert!(engine.is_fading(), "a move is an animation");
    engine.set_frame_time(Some(0.1));
    frame(&mut engine);
    assert!(engine.is_fading());
    engine.set_frame_time(Some(1.0));
    frame(&mut engine);
    assert!(!engine.is_fading());
    assert_eq!(pin_at(&engine, middle.0, middle.1), None);
    let east = (0..WIDTH).step_by(8).find(|&x| pin_at(&engine, f64::from(x), middle.1) == Some(1)).expect("the pin is on the row it was");
    assert!(east > WIDTH / 2 + 20, "{east}");
}

#[test]
fn the_globe_hides_the_pins_behind_it() {
    let Some(mut engine) = engine(&settings()) else { return };
    engine.set_camera_position(55.75, 37.62, 1.5, 0.0, 0.0).expect("the globe");
    engine.set_pins(vec![pin(1, 55.75, 37.62, 1), pin(2, -55.75, -142.38, 2)]);
    let stats = frame(&mut engine);
    assert!(stats.spherical);
    assert_eq!(stats.pins_shown, 1, "{stats:?}");
    let pixels = engine.read_pixels().expect("offscreen");
    keep(&pixels, "pins-globe");
    assert!(count_of(&pixels, 1) > 5000);
    assert_eq!(count_of(&pixels, 2), 0);
}

#[test]
fn a_merged_pin_wears_its_counter_and_a_lost_picture_draws_nothing() {
    let Some(mut engine) = engine(&settings()) else { return };
    engine.set_pins(vec![Pin { count: 12, ..pin(1, 55.75, 37.62, 1) }, pin(2, 55.80, 37.62, 404)]);
    let stats = frame(&mut engine);
    assert_eq!(stats.pins_shown, 1, "{stats:?}");
    let pixels = engine.read_pixels().expect("offscreen");
    keep(&pixels, "pin-counter");
    // The counter is white on the body's upper right corner, over the picture's red.
    let white = (0..WIDTH * HEIGHT).filter(|index| pixel(&pixels, index % WIDTH, index / WIDTH) == [255, 255, 255]).count();
    assert!(white > 1000, "{white}");
    let (x, y) = (WIDTH / 2 + 44, HEIGHT / 2 - 100);
    assert_eq!(pixel(&pixels, x, y), [255, 255, 255]);
}

#[test]
fn the_pins_take_the_shape_the_file_names() {
    // A disc the app draws, standing on its middle.
    let mut round = settings();
    round.pins.shape = PinShape { kind: PinShapeKind::Paths, paths: vec!["M0.5,0A0.5,0.5 0 1 1 0.5,1A0.5,0.5 0 1 1 0.5,0Z".to_owned()], anchor: map_renderer::settings::PinShapePoint { x: 0.5, y: 0.5 }, ..round.pins.shape };
    let Some(mut engine) = engine(&round) else { return };
    engine.set_pins(vec![pin(1, 55.75, 37.62, 1)]);
    assert_eq!(frame(&mut engine).pins_shown, 1);
    let pixels = engine.read_pixels().expect("offscreen");
    keep(&pixels, "pin-disc");
    let (x, y) = (WIDTH / 2, HEIGHT / 2);
    // Its picture about the point, round: the square's corners are the map's.
    assert_eq!(pixel(&pixels, x, y), [255, 0, 0]);
    assert_eq!(pixel(&pixels, x + 30, y), [255, 0, 0]);
    assert_ne!(pixel(&pixels, x + 48, y - 48), [255, 0, 0]);
    assert_eq!(pin_at(&engine, f64::from(x), f64::from(y + 30)), Some(1));

    // A bare picture is its whole square.
    let mut bare = settings();
    bare.pins.shape = PinShape { kind: PinShapeKind::Picture, ..round.pins.shape.clone() };
    engine.set_settings(&bare);
    frame(&mut engine);
    let pixels = engine.read_pixels().expect("offscreen");
    keep(&pixels, "pin-bare");
    assert_eq!(pixel(&pixels, x + 48, y - 48), [255, 0, 0]);
    let red = count_of(&pixels, 1);
    assert!((108 * 108..=110 * 110).contains(&red), "{red}");
}

#[test]
fn a_pin_keeps_its_points_on_a_coarser_display() {
    // At one pixel a point the bare picture is half the reference's side.
    let mut bare = settings();
    bare.pins.shape.kind = PinShapeKind::Picture;
    let Some(mut engine) = engine_at(&bare, 1.0) else { return };
    engine.set_pins(vec![pin(1, 55.75, 37.62, 1)]);
    assert_eq!(frame(&mut engine).pins_shown, 1);
    let pixels = engine.read_pixels().expect("offscreen");
    keep(&pixels, "pin-coarse");
    let red = count_of(&pixels, 1);
    assert!((53 * 53..=56 * 56).contains(&red), "{red}");
    // A tap finds it on its half, and not beyond.
    let (x, y) = (f64::from(WIDTH / 2), f64::from(HEIGHT / 2));
    assert_eq!(engine.pin_at(x, y - 27.0), Some(1));
    assert_eq!(engine.pin_at(x, y - 60.0), None);
}
