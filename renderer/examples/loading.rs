// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Measures how long the tiles of a camera take to load, offscreen, with no
//! disk cache, and how long a map takes to fill in after the network comes
//! back, by what its host does about the tiles that failed.
//!
//!   cargo run --release --example loading -- load ROUNDS NAME:LAT,LON,ZOOM[,PITCH] ...
//!   cargo run --release --example loading -- recover TEMPLATE LAT,LON,ZOOM[,PITCH]
//!
//! `load` reads the hosted tiles: an engine of its own for every camera and
//! round, so nothing is resident, and the seconds from the camera set to
//! the frame after which nothing is on its way. TEMPLATE, when the
//! environment names one, is read in the hosted tiles' place.
//!
//! `recover` reads the tiles at TEMPLATE (`http://127.0.0.1:8080/{z}/{x}/{y}.mvt`),
//! a server that is not up yet when the map starts, as a network that is
//! away, and comes up a while later. The map is driven as a host that
//! draws on demand drives it, three ways: one that draws only while tiles
//! are on their way (`idle`), one that also draws when the engine's
//! `retry_after` is up (`retry_after`), and one that hears of the network's
//! return as well (`network_returned`). For each, the seconds from the
//! server answering to the map filled in, the wait capped at `CAP` seconds.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use map_renderer::{MapEngine, MapSettings, TileArchiveLocation, TileSettings};

/// The longest a host waits for the map to fill in, in seconds, when `CAP` in the environment names no other.
const CAP_SECONDS: u64 = 60;
/// The pause between the frames of a host with tiles on their way.
const LOADING_FRAME: Duration = Duration::from_millis(16);

/// The day's file, its tiles by the addresses of `template` when one is named.
fn settings(template: Option<String>) -> MapSettings {
    let mut settings = MapSettings::day("en");
    if let Some(template) = template {
        settings.tile_source = TileArchiveLocation::Addresses { template, max_zoom: 15 };
    }
    settings
}

fn engine(template: Option<String>, camera: &[f64]) -> MapEngine {
    let mut engine = MapEngine::offscreen(1080, 1920, &TileSettings::new(None), &settings(template)).expect("an engine");
    engine.set_camera_position(camera[0], camera[1], camera[2], 0.0, camera.get(3).copied().unwrap_or(0.0).to_radians()).expect("a camera");
    engine
}

fn numbers(values: &str) -> Vec<f64> {
    values.split(',').map(|value| value.parse().expect("a number")).collect()
}

/// Frames until nothing is on its way and nothing landed. The tiles resident then.
fn settle(engine: &mut MapEngine) -> usize {
    loop {
        let stats = engine.render().expect("a frame");
        if !engine.is_loading() && stats.tile_stats.landed == 0 {
            return stats.tile_stats.resident;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn load(args: &[String]) {
    let rounds: usize = args[0].parse().expect("ROUNDS");
    let template = std::env::var("TEMPLATE").ok();
    println!("camera, tiles, seconds of each round, median");
    for spec in &args[1..] {
        let (name, values) = spec.split_once(':').expect("NAME:LAT,LON,ZOOM[,PITCH]");
        let camera = numbers(values);
        let mut seconds = Vec::new();
        let mut resident = 0;
        for _ in 0..rounds {
            let mut engine = engine(template.clone(), &camera);
            let started = Instant::now();
            resident = settle(&mut engine);
            seconds.push(started.elapsed().as_secs_f64());
        }
        let each: Vec<String> = seconds.iter().map(|value| format!("{value:.3}")).collect();
        seconds.sort_by(f64::total_cmp);
        println!("{name}, {resident}, {}, {:.3}", each.join(" / "), seconds[seconds.len() / 2]);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Host {
    Idle,
    RetryAfter,
    NetworkReturned,
}

/// When the server at `address` first answered: the network's return.
fn watch(address: String) -> (Arc<Mutex<Option<Instant>>>, Arc<AtomicBool>) {
    let (up_at, is_up) = (Arc::new(Mutex::new(None)), Arc::new(AtomicBool::new(false)));
    let (at, flag) = (up_at.clone(), is_up.clone());
    std::thread::spawn(move || {
        loop {
            if std::net::TcpStream::connect(&address).is_ok() {
                *at.lock().expect("not poisoned") = Some(Instant::now());
                flag.store(true, Ordering::SeqCst);
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    });
    (up_at, is_up)
}

fn recover(args: &[String]) {
    let template = args[0].clone();
    let camera = numbers(&args[1]);
    let address = template.split("//").nth(1).and_then(|rest| rest.split('/').next()).expect("a host in TEMPLATE").to_owned();
    let host = match std::env::var("HOST").as_deref() {
        Ok("idle") => Host::Idle,
        Ok("retry_after") => Host::RetryAfter,
        Ok("network_returned") => Host::NetworkReturned,
        _ => panic!("HOST is idle, retry_after or network_returned"),
    };
    assert!(std::net::TcpStream::connect(&address).is_err(), "the server is up already: start it after the map");
    let cap = Duration::from_secs(std::env::var("CAP").ok().and_then(|value| value.parse().ok()).unwrap_or(CAP_SECONDS));
    let (up_at, is_up) = watch(address);
    let mut engine = engine(Some(template), &camera);
    let started = Instant::now();
    let mut told = false;
    let mut frames = 0;
    let filled = loop {
        let stats = engine.render().expect("a frame");
        frames += 1;
        if engine.is_loading() || stats.tile_stats.landed > 0 {
            std::thread::sleep(LOADING_FRAME);
            continue;
        }
        // Nothing on its way and no tile waiting: the map is filled in.
        let pause = engine.retry_after();
        if pause.is_none() && is_up.load(Ordering::SeqCst) {
            break Some(Instant::now());
        }
        // The host has nothing to draw for. What wakes it is the host's kind.
        let wake = match host {
            Host::Idle => None,
            Host::RetryAfter | Host::NetworkReturned => pause.map(|pause| Instant::now() + pause),
        };
        let woken = loop {
            if host == Host::NetworkReturned && !told && is_up.load(Ordering::SeqCst) {
                told = true;
                if engine.network_returned() {
                    break true;
                }
            }
            if wake.is_some_and(|wake| Instant::now() >= wake) {
                break true;
            }
            if started.elapsed() > cap {
                break false;
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        // Nothing woke the host before the cap: the map stays as it is until a gesture.
        if !woken {
            break None;
        }
    };
    let up = up_at.lock().expect("not poisoned").expect("the server came up");
    let name = match host {
        Host::Idle => "idle",
        Host::RetryAfter => "retry_after",
        Host::NetworkReturned => "network_returned",
    };
    let away = up.duration_since(started).as_secs_f64();
    match filled {
        Some(filled) => println!("{name}, away {away:.1} s, filled in {:.2} s after the network's return, {frames} frames", filled.duration_since(up).as_secs_f64()),
        None => println!("{name}, away {away:.1} s, not filled in {:.0} s after the network's return, {frames} frames", cap.as_secs_f64() - away),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("load") if args.len() >= 3 => load(&args[1..]),
        Some("recover") if args.len() == 3 => recover(&args[1..]),
        _ => {
            eprintln!("usage: loading load ROUNDS NAME:LAT,LON,ZOOM[,PITCH] ...\n       HOST=idle|retry_after|network_returned loading recover TEMPLATE LAT,LON,ZOOM[,PITCH]");
            std::process::exit(2);
        }
    }
}
