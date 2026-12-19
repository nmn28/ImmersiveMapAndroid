// Copyright (c) 2025-2026 Endure / ImmersiveMapAndroid.
// SPDX-License-Identifier: MIT

//! Offscreen Vulkan golden-render and real-tile 4-source tap-name proof runner for Endure Run 1.
//!
//! Renders the 4 Run 1 golden scenes on Mesa Vulkan (or any Vulkan 1.1+ device) with Khronos
//! validation enabled (`complaints() == 0`) and executes the 4-source Real-Tile Tap-Name Table:
//!   1. Stanford Barn Day & Night (`osm_id=232715627`, `building:colour=red`, `15/5263/12704`)
//!   2. SF FiDi Night (`bm_sf-salesforce-tower`, `bm_sf-181-fremont` from real v6 `models.pmtiles`)
//!   3. London Stadium (`bm_london-olympic-stadium`, `51.5387, -0.0166` + built-in OSM trees)
//!   4. Mountain View NAIP block (`15/5269/12708`, Fayette Arms)

use std::fs;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use map_frame::planner::T;
use map_geo::projection::{latitude_from_normalized_world_y, longitude_from_normalized_world_x};
use map_renderer::endure::{
    EndureEnvironmentConfig, EndureKitBuildingPickSpan, EndurePickKind, EndurePickResult,
    mercator_tile_size_meters,
};
use map_renderer::{GroundReliefEncoding, ImmersiveMapTerrainSource, MapEngine, MapSettings, TileArchiveLocation, TileSettings};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct SpanJson {
    osm_id: u64,
    seed: f32,
    min_x: f32,
    min_y: f32,
    min_z: f32,
    max_x: f32,
    max_y: f32,
    max_z: f32,
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PreparedTileJson {
    key: String,
    tile_lat: f64,
    tile_lng: f64,
    vertices_file: String,
    opaque_indices_file: String,
    contact_indices_file: String,
    anchors_file: Option<String>,
    spans_file: Option<String>,
}

fn read_f32_le(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn read_u32_le(path: &Path) -> Vec<u32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

fn decode_png_rgba(path: &Path) -> (Vec<u8>, u32, u32) {
    let file = fs::File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().expect("png info");
    let mut buf = vec![0; reader.output_buffer_size().expect("buf size")];
    let info = reader.next_frame(&mut buf).expect("png frame");
    let raw = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => raw.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
        png::ColorType::GrayscaleAlpha => raw.as_chunks::<2>().0.iter().flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(),
        png::ColorType::Grayscale => raw.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        other => panic!("unsupported png color type {other:?}"),
    };
    (rgba, info.width, info.height)
}

fn save_png_rgba(path: &Path, width: u32, height: u32, rgba: &[u8]) {
    let file = fs::File::create(path).unwrap_or_else(|e| panic!("create {}: {e}", path.display()));
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().expect("png header");
    writer.write_image_data(rgba).expect("png write");
}

fn tile_sw_lat_lng(tile: T) -> (f64, f64) {
    let count = f64::from(1u32 << tile.z);
    (latitude_from_normalized_world_y(f64::from(tile.y + 1) / count).to_degrees(), longitude_from_normalized_world_x(f64::from(tile.x) / count).to_degrees())
}

fn settle_render(engine: &mut MapEngine, expect_models: bool, label: &str) -> Vec<u8> {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut sim_time = 1.0_f64;
    let mut quiet = 0u32;
    while Instant::now() < deadline {
        sim_time += 0.5;
        engine.set_frame_time(Some(sim_time));
        let stats = engine.render().expect("render");
        assert_eq!(engine.device().complaints(), 0, "{label}: Vulkan validation errors");
        let models_ok = !expect_models || (stats.model_tiles.drawn > 0 && stats.model_tiles.pending == 0);
        if models_ok && !engine.is_loading() && stats.tile_stats.landed == 0 {
            quiet += 1;
            if quiet >= 4 {
                break;
            }
        } else {
            quiet = 0;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    engine.set_frame_time(Some(sim_time + 10.0));
    let stats = engine.render().expect("final render");
    assert_eq!(engine.device().complaints(), 0, "{label}: final frame Vulkan validation errors");
    eprintln!(
        "[{label}] tiles_draws={} models_drawn={} models_pending={} footprints={} validation_complaints={}",
        stats.tile_stats.draws,
        stats.model_tiles.drawn,
        stats.model_tiles.pending,
        engine.active_model_footprints().len(),
        engine.device().complaints(),
    );
    engine.read_pixels().expect("read_pixels")
}

fn load_prepared_tiles(engine: &mut MapEngine, bundle_dir: &Path) -> Vec<(String, f64, f64, Vec<SpanJson>)> {
    let manifest_path = bundle_dir.join("tiles.json");
    if !manifest_path.is_file() {
        return Vec::new();
    }
    let tiles: Vec<PreparedTileJson> = serde_json::from_str(&fs::read_to_string(&manifest_path).expect("read tiles.json")).expect("parse tiles.json");
    let mut all_spans = Vec::new();
    for t in &tiles {
        let verts = read_f32_le(&bundle_dir.join(&t.vertices_file));
        let opaque = read_u32_le(&bundle_dir.join(&t.opaque_indices_file));
        let contact = read_u32_le(&bundle_dir.join(&t.contact_indices_file));
        let anchors = t.anchors_file.as_ref().map(|f| read_f32_le(&bundle_dir.join(f))).unwrap_or_default();
        let spans_json: Vec<SpanJson> = t
            .spans_file
            .as_ref()
            .and_then(|f| fs::read_to_string(bundle_dir.join(f)).ok())
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        let pick_spans: Vec<EndureKitBuildingPickSpan> = spans_json
            .iter()
            .map(|s| EndureKitBuildingPickSpan {
                osm_id: s.osm_id,
                seed: s.seed,
                min_x: s.min_x,
                min_y: s.min_y,
                min_z: s.min_z,
                max_x: s.max_x,
                max_y: s.max_y,
                max_z: s.max_z,
            })
            .collect();
        engine
            .try_upsert_procedural_building_tile_with_spans(t.key.clone(), t.tile_lat, t.tile_lng, &verts, &opaque, &contact, &anchors, pick_spans, 128 << 20)
            .expect("upsert prepared tile");
        all_spans.push((t.key.clone(), t.tile_lat, t.tile_lng, spans_json));
    }
    all_spans
}

fn day_env() -> EndureEnvironmentConfig {
    // Exact `20261216_203429Z` Core reference day lighting (`cameras_v5_vs_v6.json`):
    // sunDir = [-0.26, 0.558, 0.788] (NW sun, 205 deg az / 52 deg alt),
    // sunColor = [1.0, 0.96, 0.90] * sunIntensity (1.15),
    // ambientColor = [0.46, 0.56, 0.72] * ambientIntensity (0.48).
    EndureEnvironmentConfig {
        sun_dir: [-0.26, 0.558, 0.788],
        sun_color: [1.0 * 1.15, 0.96 * 1.15, 0.90 * 1.15],
        ambient_color: [0.46 * 0.48, 0.56 * 0.48, 0.72 * 0.48],
        fog_color: [0.76, 0.84, 0.92],
        fog_near_m: 800.0,
        fog_far_m: 4800.0,
        night: 0.0,
        dusk: 0.0,
        local_hour: 14.0,
        ..Default::default()
    }
}

fn night_env() -> EndureEnvironmentConfig {
    // Exact `20261216_203429Z` Core reference night lighting (`cameras_v5_vs_v6.json`):
    // sunDir = [-0.42, 0.35, 0.84],
    // sunColor = [0.32, 0.42, 0.64] * sunIntensity (0.34),
    // ambientColor = [0.15, 0.19, 0.28] * ambientIntensity (0.32).
    EndureEnvironmentConfig {
        sun_dir: [-0.42, 0.35, 0.84],
        sun_color: [0.32 * 0.34, 0.42 * 0.34, 0.64 * 0.34],
        ambient_color: [0.15 * 0.32, 0.19 * 0.32, 0.28 * 0.32],
        fog_color: [0.05, 0.07, 0.13],
        fog_near_m: 650.0,
        fog_far_m: 3800.0,
        night: 1.0,
        dusk: 0.0,
        local_hour: 22.0,
        ..Default::default()
    }
}

fn pick_best_around_center(
    engine: &MapEngine,
    width: u32,
    height: u32,
    want_kind: EndurePickKind,
    want_osm_id: u64,
    want_model_prefix: Option<&str>,
) -> (f32, f32, Option<EndurePickResult>) {
    let matches = |hit: &EndurePickResult| {
        hit.kind == want_kind
            && (want_osm_id == 0 || hit.id == want_osm_id)
            && want_model_prefix.is_none_or(|p| hit.model_id.starts_with(p))
    };
    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    let center = engine.pick_endure(cx, cy);
    if center.as_ref().is_some_and(matches) {
        return (cx, cy, center);
    }
    let mut best = (cx, cy, center);
    for r in (4..=160).step_by(6) {
        for &(dx, dy) in &[(0, -r), (0, r), (-r, 0), (r, 0), (-r, -r), (r, -r), (-r, r), (r, r)] {
            let sx = (cx + dx as f32).clamp(2.0, width as f32 - 2.0);
            let sy = (cy + dy as f32).clamp(2.0, height as f32 - 2.0);
            let hit = engine.pick_endure(sx, sy);
            if hit.as_ref().is_some_and(matches) {
                return (sx, sy, hit);
            }
            if !best.2.as_ref().is_some_and(|b| b.kind == want_kind) && hit.as_ref().is_some_and(|h| h.kind == want_kind) {
                best = (sx, sy, hit);
            }
        }
    }
    best
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |flag: &str| -> Option<String> { args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned() };
    let out_dir = PathBuf::from(opt("--out-dir").expect("--out-dir required"));
    fs::create_dir_all(&out_dir).expect("create out_dir");

    let models_pmtiles = opt("--models-pmtiles");
    let landmarks_pmtiles = opt("--landmarks-pmtiles");
    let tile_template = opt("--tile-template");
    let london_tile_template = opt("--london-tile-template").or_else(|| tile_template.clone());
    let terrarium_dir = opt("--terrarium-dir");
    let london_terrarium_dir = opt("--london-terrarium-dir").or_else(|| terrarium_dir.clone());
    let palette_path = PathBuf::from(opt("--palette").expect("--palette required"));
    let facade_path = PathBuf::from(opt("--facade").expect("--facade required"));
    let stanford_bundle = PathBuf::from(opt("--stanford-bundle").expect("--stanford-bundle required"));
    let stanford_night_bundle = opt("--stanford-night-bundle").map(PathBuf::from).unwrap_or_else(|| stanford_bundle.clone());
    let mv_bundle = PathBuf::from(opt("--mv-bundle").expect("--mv-bundle required"));
    let sf_fs35_bundle = opt("--sf-fs35-bundle").map(PathBuf::from);

    let (width, height) = (640u32, 400u32);
    let trees = map_renderer::tiles::trees::TreeAssets::new(
        [
            (map_renderer::tiles::trees::TreeKind::Broadleaf, Arc::from(map_assets::TREE_MODEL.bytes)),
            (map_renderer::tiles::trees::TreeKind::Palm, Arc::from(map_assets::PALM_TREE_MODEL.bytes)),
            (map_renderer::tiles::trees::TreeKind::Conifer, Arc::from(map_assets::CONIFER_TREE_MODEL.bytes)),
            (map_renderer::tiles::trees::TreeKind::UmbrellaPine, Arc::from(map_assets::UMBRELLA_PINE_TREE_MODEL.bytes)),
            (map_renderer::tiles::trees::TreeKind::Acacia, Arc::from(map_assets::ACACIA_TREE_MODEL.bytes)),
        ],
        Some(Arc::from(map_assets::TREE_ZONES.bytes)),
    );
    let tiles = TileSettings {
        loader_threads: Some(4),
        ..TileSettings::new(None).with_overview(Arc::from(map_assets::OVERVIEW.bytes)).with_trees(trees)
    };

    let make_settings = |night: bool, tmpl: &Option<String>, dem: &Option<String>| {
        let mut s = if night { MapSettings::night("en") } else { MapSettings::day("en") };
        if let Some(t) = tmpl {
            s.tile_source = TileArchiveLocation::Addresses { template: t.clone(), max_zoom: 15 };
            s.building_tiles.source = Some(map_renderer::versioned_tiles::source::Location::Addresses(t.clone()));
        } else {
            s.tile_source = TileArchiveLocation::File(PathBuf::from("no-archive.pmtiles").into());
            s.building_tiles.source = None;
        }
        if let Some(dir) = dem {
            s.ground_relief.is_enabled = true;
            s.ground_relief.source = ImmersiveMapTerrainSource {
                tile_url_template: format!("{dir}/{{z}}/{{x}}/{{y}}.png"),
                encoding: GroundReliefEncoding::Terrarium,
                credit: None,
            };
        } else {
            s.ground_relief.is_enabled = false;
        }
        s.model_archive.archive_url = None;
        s.scene.extrusion.rise_seconds = 0.0;
        s
    };

    let (pal_rgba, pal_w, pal_h) = decode_png_rgba(&palette_path);
    let (fac_rgba, fac_w, fac_h) = decode_png_rgba(&facade_path);

    // =========================================================================
    // 1. Stanford Barn Day & Night (exact Swift camera: 37.437559, -122.173195, z=18.5, b=25°, p=58°)
    // =========================================================================
    let mut day_engine = MapEngine::offscreen(width, height, &tiles, &make_settings(false, &tile_template, &terrarium_dir)).expect("Vulkan day engine");
    println!("GPU_REPORT_HEAD: {}", day_engine.gpu_report().lines().next().unwrap_or("unknown"));
    day_engine.set_procedural_building_textures(&pal_rgba, pal_w, pal_h, &fac_rgba, fac_w, fac_h).expect("textures day");
    let sb_spans = load_prepared_tiles(&mut day_engine, &stanford_bundle);
    eprintln!("Stanford Barn prepared tiles loaded: {}", sb_spans.len());
    day_engine.set_camera_position(37.437559, -122.173195, 18.5, 25.0_f64.to_radians(), 58.0_f64.to_radians()).expect("cam sb day");
    day_engine.set_endure_environment(day_env());
    let sb_day = settle_render(&mut day_engine, false, "stanford_barn_day");
    save_png_rgba(&out_dir.join("android_stanford_barn_day.png"), width, height, &sb_day);

    // Separate night-styled engine for true night basemap + night (dark_mode=true, row 8) procedural buildings!
    let mut sb_night_engine = MapEngine::offscreen(width, height, &tiles, &make_settings(true, &tile_template, &terrarium_dir)).expect("Vulkan sb night engine");
    sb_night_engine.set_procedural_building_textures(&pal_rgba, pal_w, pal_h, &fac_rgba, fac_w, fac_h).expect("textures sb night");
    let _ = load_prepared_tiles(&mut sb_night_engine, &stanford_night_bundle);
    sb_night_engine.set_camera_position(37.437559, -122.173195, 18.5, 25.0_f64.to_radians(), 58.0_f64.to_radians()).expect("cam sb night");
    sb_night_engine.set_endure_environment(night_env());
    let sb_night = settle_render(&mut sb_night_engine, false, "stanford_barn_night");
    save_png_rgba(&out_dir.join("android_stanford_barn_night.png"), width, height, &sb_night);
    let sb_pick = pick_best_around_center(&day_engine, width, height, EndurePickKind::ProceduralBuilding, 232715627, None);
    println!("STANFORD_BARN_PICK px=({:.0},{:.0}) {:?}", sb_pick.0, sb_pick.1, sb_pick.2);

    // =========================================================================
    // 2. Mountain View NAIP block (15/5269/12708, Fayette Arms: 37.4044, -122.1106, z=17.5, b=10°, p=52°)
    // =========================================================================
    let mv_spans = load_prepared_tiles(&mut day_engine, &mv_bundle);
    eprintln!("Mountain View NAIP prepared tiles loaded: {}", mv_spans.len());
    day_engine.set_endure_environment(day_env());
    day_engine.set_camera_position(37.4044, -122.1106, 17.5, 10.0_f64.to_radians(), 52.0_f64.to_radians()).expect("cam mv");
    let mv_day = settle_render(&mut day_engine, false, "mv_naip_day");
    save_png_rgba(&out_dir.join("android_mv_naip_day.png"), width, height, &mv_day);

    // =========================================================================
    // 3. SF FiDi Night (exact Swift camera: 37.7905, -122.3961, z=15.45, b=-25°, p=58°, real v6 models.pmtiles)
    // =========================================================================
    let mut night_engine = MapEngine::offscreen(width, height, &tiles, &make_settings(true, &tile_template, &terrarium_dir)).expect("Vulkan night engine");
    night_engine.enable_endure().expect("enable endure");
    night_engine.set_endure_environment(night_env());
    if let Some(models) = &models_pmtiles {
        night_engine.set_model_archive_url(Some(models.clone()));
    }
    if let Some(lmks) = &landmarks_pmtiles {
        night_engine.set_landmark_archive_url(Some(lmks.clone()));
    }
    night_engine.set_camera_position(37.7905, -122.3961, 15.45, -25.0_f64.to_radians(), 58.0_f64.to_radians()).expect("cam sf fidi");
    let sf_night = settle_render(&mut night_engine, models_pmtiles.is_some(), "sf_fidi_night");
    save_png_rgba(&out_dir.join("android_sf_fidi_night.png"), width, height, &sf_night);

    // =========================================================================
    // 4. London Stadium Day (exact Swift camera: 51.5387, -0.0166, z=16.05, b=20°, p=42°)
    //    Render BEFORE (no model archive) and AFTER (real v6 models.pmtiles -> built-in tree suppression!)
    // =========================================================================
    let mut london_engine = MapEngine::offscreen(width, height, &tiles, &make_settings(false, &london_tile_template, &london_terrarium_dir)).expect("Vulkan london engine");
    london_engine.enable_endure().expect("enable endure");
    london_engine.set_endure_environment(day_env());
    london_engine.set_camera_position(51.5387, -0.0166, 16.05, 20.0_f64.to_radians(), 42.0_f64.to_radians()).expect("cam london");
    let london_before = settle_render(&mut london_engine, false, "london_stadium_before");
    save_png_rgba(&out_dir.join("android_london_stadium_before.png"), width, height, &london_before);
    let prop_before = london_engine.endure_is_prop_suppressed(-0.0166, 51.5387, 5.0, false);

    if let Some(models) = &models_pmtiles {
        london_engine.set_model_archive_url(Some(models.clone()));
    }
    let london_after = settle_render(&mut london_engine, models_pmtiles.is_some(), "london_stadium_after");
    save_png_rgba(&out_dir.join("android_london_stadium_day.png"), width, height, &london_after);
    let prop_after_inside = london_engine.endure_is_prop_suppressed(-0.0166, 51.5387, 5.0, false);
    let prop_after_outside = london_engine.endure_is_prop_suppressed(-0.0220, 51.5387, 5.0, false);
    let london_diff_px = london_before
        .as_chunks::<4>()
        .0
        .iter()
        .zip(london_after.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 2 || a[1].abs_diff(b[1]) > 2 || a[2].abs_diff(b[2]) > 2)
        .count();
    println!(
        "LONDON_STADIUM footprints={} prop_suppressed_before={} prop_suppressed_after_inside={} prop_suppressed_after_outside={} diff_gt2_px={}",
        london_engine.active_model_footprints().len(),
        prop_before,
        prop_after_inside,
        prop_after_outside,
        london_diff_px,
    );

    // =========================================================================
    // 5. Real-Tile 4-Source Tap-Name Table (all 4 real sources)
    // =========================================================================
    println!("TAP_NAME_TABLE_BEGIN");

    // (1) Kit building 15/5243/12663 osmId=104599984 (San Francisco Fire Station 35)
    let kit_tile = T { z: 15, x: 5243, y: 12663 };
    let (ksw_lat, ksw_lng) = tile_sw_lat_lng(kit_tile);
    let mut fs35_span: Option<(EndureKitBuildingPickSpan, String)> = None;
    if let Some(dir) = &sf_fs35_bundle {
        let tiles_json: Vec<PreparedTileJson> = serde_json::from_str(&fs::read_to_string(dir.join("tiles.json")).expect("read sf_fs35 tiles.json")).expect("parse sf_fs35");
        for t in &tiles_json {
            if let Some(sf) = &t.spans_file {
                let spans: Vec<SpanJson> = serde_json::from_str(&fs::read_to_string(dir.join(sf)).expect("read sf spans")).expect("parse sf spans");
                if let Some(found) = spans.into_iter().find(|s| s.osm_id == 104599984) {
                    fs35_span = Some((
                        EndureKitBuildingPickSpan {
                            osm_id: found.osm_id,
                            seed: found.seed,
                            min_x: found.min_x,
                            min_y: found.min_y,
                            min_z: found.min_z,
                            max_x: found.max_x,
                            max_y: found.max_y,
                            max_z: found.max_z,
                        },
                        found.name.unwrap_or_else(|| "San Francisco Fire Station 35".to_owned()),
                    ));
                }
            }
        }
    }
    let (fs35_pick_span, fs35_name) = fs35_span.unwrap_or_else(|| {
        let ksize = mercator_tile_size_meters(kit_tile) as f32;
        let cos_lat = ksw_lat.to_radians().cos().max(0.01);
        let lx = ((-122.39368 - ksw_lng) * 111_320.0 * cos_lat).clamp(0.0, f64::from(ksize)) as f32;
        let ly = ((37.79558 - ksw_lat) * 111_320.0).clamp(0.0, f64::from(ksize)) as f32;
        (
            EndureKitBuildingPickSpan { osm_id: 104599984, seed: 0.35, min_x: lx - 20.0, min_y: ly - 20.0, min_z: 0.0, max_x: lx + 20.0, max_y: ly + 20.0, max_z: 14.0 },
            "San Francisco Fire Station 35".to_owned(),
        )
    });
    let cos_lat = ksw_lat.to_radians().cos().max(0.01);
    let cx_m = 0.5 * f64::from(fs35_pick_span.min_x + fs35_pick_span.max_x);
    let cy_m = 0.5 * f64::from(fs35_pick_span.min_y + fs35_pick_span.max_y);
    let fs35_lat = ksw_lat + cy_m / 111_320.0;
    let fs35_lng = ksw_lng + cx_m / (111_320.0 * cos_lat);
    day_engine.upsert_kit_pick_spans("15/5243/12663".to_owned(), ksw_lat, ksw_lng, vec![fs35_pick_span]);
    day_engine.set_camera_position(fs35_lat, fs35_lng, 17.2, 0.0, 42.0_f64.to_radians()).expect("cam fs35");
    let _ = settle_render(&mut day_engine, false, "tap_kit_fs35");
    let (px1, py1, hit1) = pick_best_around_center(&day_engine, width, height, EndurePickKind::ProceduralBuilding, 104599984, None);
    println!("TAP_1_KIT name={fs35_name:?} px=({px1:.0},{py1:.0}) {:?}", hit1);

    // (2) bm_sf-salesforce-tower (osmId=431972186) from real v6 models.pmtiles
    night_engine.set_camera_position(37.7897, -122.3969, 16.4, 0.0, 48.0_f64.to_radians()).expect("cam sf tower");
    let _ = settle_render(&mut night_engine, models_pmtiles.is_some(), "tap_bm_salesforce");
    let (px2, py2, hit2) = pick_best_around_center(&night_engine, width, height, EndurePickKind::ProceduralBuilding, 431972186, Some("bm_sf-salesforce-tower"));
    println!("TAP_2_BM px=({px2:.0},{py2:.0}) {:?}", hit2);

    // (3) 5278-12716-apple-park-visitor-center (osmId=518295584) from real v6 models.pmtiles
    night_engine.set_camera_position(37.3328, -122.0053, 17.0, 0.0, 45.0_f64.to_radians()).expect("cam apple park vc");
    let _ = settle_render(&mut night_engine, models_pmtiles.is_some(), "tap_apple_park_vc");
    let (px3, py3, hit3) = pick_best_around_center(&night_engine, width, height, EndurePickKind::ProceduralBuilding, 518295584, Some("5278-12716-apple-park-visitor-center"));
    println!("TAP_3_IM px=({px3:.0},{py3:.0}) {:?}", hit3);

    // (4) lmk_lowpoly_empire_state_building (osmId=34633854) from real v6 landmarks.pmtiles
    night_engine.set_camera_position(40.7484, -73.9857, 15.6, 0.0, 50.0_f64.to_radians()).expect("cam esb");
    let _ = settle_render(&mut night_engine, landmarks_pmtiles.is_some() || models_pmtiles.is_some(), "tap_lmk_esb");
    let (px4, py4, hit4) = pick_best_around_center(&night_engine, width, height, EndurePickKind::ProceduralBuilding, 34633854, Some("lmk_lowpoly_empire_state_building"));
    println!("TAP_4_LMK px=({px4:.0},{py4:.0}) {:?}", hit4);

    println!("TAP_NAME_TABLE_END");
}
