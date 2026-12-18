// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Draws one frame of a place into a PPM file, offscreen, once its tiles
//! have landed: to look at what the engine draws without a device.
//!
//!   cargo run --example frame -- ARCHIVE LATITUDE LONGITUDE ZOOM [BEARING PITCH] OUT.ppm
//!
//! ARCHIVE is a .pmtiles file or an http(s) URL; bearing and pitch are degrees.
//! The overview of the globe (`map_assets::OVERVIEW`) is laid in, as a host ships it.

use std::time::{Duration, Instant};

use map_renderer::{MapEngine, MapSettings, TileArchiveLocation, TileSettings};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 5 && args.len() != 7 {
        eprintln!("usage: frame ARCHIVE LATITUDE LONGITUDE ZOOM [BEARING PITCH] OUT.ppm");
        std::process::exit(2);
    }
    let number = |at: usize| args[at].parse::<f64>().unwrap_or_else(|_| panic!("{} is not a number", args[at]));
    let (bearing, pitch) = if args.len() == 7 { (number(4).to_radians(), number(5).to_radians()) } else { (0.0, 0.0) };
    let archive = if args[0].starts_with("http") { TileArchiveLocation::Url(args[0].clone()) } else { TileArchiveLocation::File(std::path::PathBuf::from(&args[0]).into()) };
    let (width, height) = (1080, 1920);
    // The day's file, its tiles read from the archive named.
    let settings = MapSettings { tile_source: archive, ..MapSettings::day("en") };
    let mut engine = MapEngine::offscreen(width, height, &TileSettings::new(None).with_overview(std::sync::Arc::from(map_assets::OVERVIEW.bytes)), &settings).expect("an engine");
    engine.set_camera_position(number(1), number(2), number(3), bearing, pitch).expect("a camera");
    let started = Instant::now();
    loop {
        let stats = engine.render().expect("a frame");
        if !engine.is_loading() && stats.tile_stats.landed == 0 {
            eprintln!("{:.2} s: {stats:?}", started.elapsed().as_secs_f64());
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let pixels = engine.read_pixels().expect("an offscreen frame");
    let mut ppm = format!("P6 {width} {height} 255\n").into_bytes();
    for pixel in pixels.as_chunks::<4>().0 {
        ppm.extend_from_slice(&pixel[..3]);
    }
    std::fs::write(args.last().expect("the output"), ppm).expect("the frame written");
}
