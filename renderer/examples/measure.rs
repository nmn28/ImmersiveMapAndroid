// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Measures frames at cameras, offscreen, once their tiles have landed:
//! the time of a frame with its read back, of a frame on a GPU kept busy
//! (the device's clock drops when it waits on each frame, and a frame
//! waited on alone reads up to twice as slow as in the running app), the
//! time `render` takes on the CPU, the tiles and draws, and the process's memory; then the same with
//! the far rings left out (`MapEngine::set_far_rings_drawn`), the most the
//! raster rings could save. For the raster rings' decision (step 3g).
//!
//!   cargo run --release --example measure -- ARCHIVE NAME:LAT,LON,ZOOM[,PITCH] ...
//!
//! ARCHIVE is a .pmtiles file or an http(s) URL; pitch is in degrees.
//! With BARE set in the environment there are no stars and no atmosphere.
//! WIDTH and HEIGHT set the frame's size in pixels (1080x1920 by default):
//! measure at the device's own screen.

use std::time::{Duration, Instant};

use map_renderer::{MapEngine, MapSettings, TileArchiveLocation, TileSettings};

const FRAMES: usize = 10;
/// Alternating rounds of `FRAMES` frames with and without the far rings.
const ROUNDS: usize = 7;

/// The process's proportional set size and resident size, MB (Linux and Android).
fn memory() -> (f64, f64) {
    let read = |path: &str, key: &str| {
        std::fs::read_to_string(path).ok().and_then(|text| text.lines().find(|line| line.starts_with(key)).and_then(|line| line.split_whitespace().nth(1)?.parse::<f64>().ok())).map_or(f64::NAN, |kb| kb / 1024.0)
    };
    (read("/proc/self/smaps_rollup", "Pss:"), read("/proc/self/status", "VmRSS:"))
}

fn settle(engine: &mut MapEngine) -> map_renderer::FrameStats {
    let started = Instant::now();
    loop {
        let stats = engine.render().expect("a frame");
        if (!engine.is_loading() && stats.tile_stats.landed == 0) || started.elapsed() > Duration::from_secs(90) {
            return stats;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The medians, ms: a frame with its read back; a frame on a busy GPU, no
/// read back (what a frame costs the device during a gesture); `render`
/// alone on the CPU; the GPU's own time for a frame, by its clock.
fn time(engine: &mut MapEngine) -> [f64; 4] {
    let mut whole = Vec::with_capacity(FRAMES);
    let mut gpu = Vec::with_capacity(FRAMES);
    let mut encode = Vec::with_capacity(FRAMES);
    let mut own = Vec::with_capacity(FRAMES);
    for _ in 0..FRAMES {
        let started = Instant::now();
        engine.render().expect("a frame");
        let _ = engine.read_pixels();
        whole.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    // The GPU's clock follows its load: a second of frames back to back
    // first, then the frames submitted in a row and waited for once, the
    // way a gesture keeps it busy; the frame is the average.
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_secs(1) {
        engine.render().expect("a frame");
        engine.device().wait_idle();
    }
    for _ in 0..3 {
        let started = Instant::now();
        for _ in 0..FRAMES {
            let encoding = Instant::now();
            engine.render().expect("a frame");
            encode.push(encoding.elapsed().as_secs_f64() * 1000.0);
            own.push(engine.last_gpu_seconds().unwrap_or(f64::NAN) * 1000.0);
        }
        engine.device().wait_idle();
        gpu.push(started.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64);
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    [median(&mut whole), median(&mut gpu), median(&mut encode), median(&mut own)]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: measure ARCHIVE NAME:LAT,LON,ZOOM[,PITCH] ...");
        std::process::exit(2);
    }
    let archive = if args[0].starts_with("http") { TileArchiveLocation::Url(args[0].clone()) } else { TileArchiveLocation::File(std::path::PathBuf::from(&args[0]).into()) };
    let size = |key: &str, fallback: u32| std::env::var(key).ok().and_then(|value| value.parse().ok()).unwrap_or(fallback);
    let (width, height) = (size("WIDTH", 1080), size("HEIGHT", 1920));
    println!("frame {width}x{height}");
    // The day's file, its tiles read from the archive named.
    let settings = MapSettings { tile_source: archive, ..MapSettings::day("en") };
    let mut engine = MapEngine::offscreen(width, height, &TileSettings::new(None).with_overview(std::sync::Arc::from(map_assets::OVERVIEW.bytes)), &settings).expect("an engine");
    // BARE=1: no stars and no atmosphere, to tell their cost from the map's.
    if std::env::var_os("BARE").is_some() {
        let mut scene = engine.scene_settings();
        scene.starfield.star_count = 0;
        scene.atmosphere.is_enabled = false;
        engine.set_scene_settings(scene);
    }
    println!("camera, rings, frame+readback ms, frame ms, render ms, GPU ms, targets, far targets, placements, draws, resident tiles, resident MB, PSS MB, RSS MB");
    for spec in &args[1..] {
        let (name, values) = spec.split_once(':').expect("NAME:LAT,LON,ZOOM[,PITCH]");
        let numbers: Vec<f64> = values.split(',').map(|value| value.parse().expect("a number")).collect();
        let pitch = numbers.get(3).copied().unwrap_or(0.0).to_radians();
        engine.set_camera_position(numbers[0], numbers[1], numbers[2], 0.0, pitch).expect("a camera");
        // Both settled first, then timed in alternating rounds, so the GPU's
        // clock, which moves on its own, weighs on both alike.
        let mut settled = Vec::new();
        for drawn in [true, false] {
            engine.set_far_rings_drawn(drawn);
            settled.push(settle(&mut engine));
        }
        let mut rounds: [Vec<[f64; 4]>; 2] = [Vec::new(), Vec::new()];
        for _ in 0..ROUNDS {
            for (index, drawn) in [true, false].into_iter().enumerate() {
                engine.set_far_rings_drawn(drawn);
                rounds[index].push(time(&mut engine));
            }
        }
        for (index, drawn) in [true, false].into_iter().enumerate() {
            engine.set_far_rings_drawn(drawn);
            let stats = settled[index];
            let median = |which: usize| {
                let mut values: Vec<f64> = rounds[index].iter().map(|times| times[which]).collect();
                values.sort_by(f64::total_cmp);
                values[values.len() / 2]
            };
            let [with_readback, frame, render, gpu] = [0, 1, 2, 3].map(median);
            let (pss, rss) = memory();
            let tiles = stats.tile_stats;
            println!("{name}, {}, {with_readback:.1}, {frame:.1}, {render:.1}, {gpu:.2}, {}, {}, {}, {}, {}, {:.0}, {pss:.0}, {rss:.0}", if drawn { "all" } else { "near" }, stats.tiles, tiles.far_targets, tiles.placements, tiles.draws, tiles.resident, tiles.resident_bytes as f64 / 1e6);
        }
        engine.set_far_rings_drawn(true);
    }
}
