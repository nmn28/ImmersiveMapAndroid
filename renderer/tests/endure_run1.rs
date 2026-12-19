// Copyright (c) 2025-2026 Endure / ImmersiveMapAndroid.
// SPDX-License-Identifier: MIT

//! Endure Run 1 Vulkan integration proofs:
//! 1. Strict v2 14-float procedural building validation & Stanford Barn Day/Night rendering
//!    (`endure/endure-buildings.wgsl` via `naga` WGSL -> SPIR-V 1.3).
//! 2. Model tiles IMMT bytes 14/15 (`model-tile.wgsl` 112-byte `ModelTileDraw`, vertical window
//!    mask, `bm_` excluded from blanket `landmarkUplight`), separate landmark horizon source,
//!    and `ArchiveModelFootprint` tree + prop suppression with restore on unload.
//! 3. Nearest-hit picking across all 4 real sources (kit building `15/5243/12663` `osmId=104599984`,
//!    `bm_sf-salesforce-tower` `431972186`, `5278-12716-apple-park-visitor-center` `518295584`,
//!    `lmk_lowpoly_empire_state_building` `34633854`).

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use flate2::Compression;
use flate2::write::GzEncoder;
use map_frame::planner::T;
use map_geo::projection::{latitude_from_normalized_world_y, longitude_from_normalized_world_x};
use map_renderer::endure::{
    ENDURE_BUILDING_VERTEX_FLOATS, EndureEnvironmentConfig, EndureKitBuildingPickSpan,
    EndurePickKind, mercator_tile_size_meters, validate_procedural_building_buffer,
};
use map_renderer::model_tiles::is_landmark_model_id;
use map_renderer::tiles::trees::{TreeAssets, TreeKind};
use map_renderer::{EngineError, MapEngine, MapSettings, TileArchiveLocation, TileSettings};
use model_tile::writer::{Model, ModelTile, Texture};
use model_tile::{ModelTileContents, ModelTileElement, ModelTileVertex, ReplacedBuilding};

const WALL_ASTC_BLOCK: [u8; 16] = [
    0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0xFF, 0xFF,
];

fn offscreen_engine(width: u32, height: u32, settings: &MapSettings) -> Option<MapEngine> {
    let trees = TreeAssets::new([(TreeKind::Broadleaf, Arc::from(map_assets::TREE_MODEL.bytes))], None);
    let tiles = TileSettings { loader_threads: Some(2), ..TileSettings::new(None).with_trees(trees) };
    match MapEngine::offscreen(width, height, &tiles, settings) {
        Ok(engine) => Some(engine),
        Err(EngineError::NoDevice(why)) => {
            eprintln!("no GPU, the Endure Run 1 Vulkan test is skipped: {why}");
            None
        }
        Err(error) => panic!("{error}"),
    }
}

fn day_settings() -> MapSettings {
    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(PathBuf::from("no-archive.pmtiles").into());
    settings.model_archive.archive_url = None;
    settings.building_tiles.source = None;
    settings.scene.extrusion.rise_seconds = 0.0;
    settings
}

fn validated_frame(engine: &mut MapEngine) -> map_renderer::FrameStats {
    let stats = engine.render().expect("render frame");
    assert_eq!(engine.device().complaints(), 0, "Vulkan validation layer reported complaints");
    stats
}

fn gzip_bytes(raw: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(raw).expect("gzip write");
    enc.finish().expect("gzip finish")
}

fn tile_sw_lat_lng(tile: T) -> (f64, f64) {
    let count = f64::from(1u32 << tile.z);
    let lat = latitude_from_normalized_world_y(f64::from(tile.y + 1) / count).to_degrees();
    let lng = longitude_from_normalized_world_x(f64::from(tile.x) / count).to_degrees();
    (lat, lng)
}

fn tile_space_to_lng_lat(z: u32, x: u32, y: u32, tx: f32, ty: f32) -> (f64, f64) {
    let count = f64::from(1u32 << z);
    let u = f64::from(tx) / f64::from(ModelTileContents::TILE_EXTENT);
    let v = 1.0 - f64::from(ty) / f64::from(ModelTileContents::TILE_EXTENT);
    let norm_x = (f64::from(x) + u) / count;
    let norm_y = (f64::from(y) + v) / count;
    (longitude_from_normalized_world_x(norm_x).to_degrees(), latitude_from_normalized_world_y(norm_y).to_degrees())
}

/// Builds a Palette v4-style 64×8 RGBA texture where row 7 (tag-colour wall row, v ≈ 0.9375)
/// holds vivid Stanford Barn red `[180, 36, 32, 255]` and row 0 holds neutral stone `[200, 195, 185, 255]`.
fn make_stanford_palette_v4() -> (Vec<u8>, u32, u32) {
    let (w, h) = (64u32, 8u32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        let color = if y >= 6 { [180u8, 36, 32, 255] } else { [200u8, 195, 185, 255] };
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            rgba[idx..idx + 4].copy_from_slice(&color);
        }
    }
    (rgba, w, h)
}

/// Builds a 16×16 facade atlas with `alpha = 0` (solid wall masonry, no glass) so wall tag colour renders cleanly.
fn make_solid_wall_facade_atlas() -> (Vec<u8>, u32, u32) {
    let (w, h) = (16u32, 16u32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for px in rgba.as_chunks_mut::<4>().0 {
        *px = [220, 220, 220, 0];
    }
    (rgba, w, h)
}

/// Builds a strict v2 14-float box building at tile-local `(cx, cy)` with half-size `half` and height `height`.
fn build_v2_box(cx: f32, cy: f32, half: f32, height: f32, uv: [f32; 2], seed: f32) -> (Vec<f32>, Vec<u32>, Vec<u32>, Vec<f32>) {
    let (x0, x1) = (cx - half, cx + half);
    let (y0, y1) = (cy - half, cy + half);
    let mut verts = Vec::new();
    let mut opaque = Vec::new();
    let mut contact = Vec::new();
    let sf = [seed, 0.0, 3.2, 0.0];
    let mut push_quad = |corners: [[f32; 3]; 4], normal: [f32; 3], wuvs: [[f32; 2]; 4], target: &mut Vec<u32>| {
        let base = (verts.len() / ENDURE_BUILDING_VERTEX_FLOATS) as u32;
        for (p, wuv) in corners.iter().zip(wuvs.iter()) {
            verts.extend_from_slice(&[p[0], p[1], p[2], normal[0], normal[1], normal[2], uv[0], uv[1], wuv[0], wuv[1], sf[0], sf[1], sf[2], sf[3]]);
        }
        target.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    // 4 vertical walls (CCW outward)
    push_quad([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y0, height], [x0, y0, height]], [0.0, -1.0, 0.0], [[0.0, 0.0], [2.0 * half, 0.0], [2.0 * half, height], [0.0, height]], &mut opaque);
    push_quad([[x1, y1, 0.0], [x0, y1, 0.0], [x0, y1, height], [x1, y1, height]], [0.0, 1.0, 0.0], [[0.0, 0.0], [2.0 * half, 0.0], [2.0 * half, height], [0.0, height]], &mut opaque);
    push_quad([[x1, y0, 0.0], [x1, y1, 0.0], [x1, y1, height], [x1, y0, height]], [1.0, 0.0, 0.0], [[0.0, 0.0], [2.0 * half, 0.0], [2.0 * half, height], [0.0, height]], &mut opaque);
    push_quad([[x0, y1, 0.0], [x0, y0, 0.0], [x0, y0, height], [x0, y1, height]], [-1.0, 0.0, 0.0], [[0.0, 0.0], [2.0 * half, 0.0], [2.0 * half, height], [0.0, height]], &mut opaque);
    // Roof
    push_quad([[x0, y0, height], [x1, y0, height], [x1, y1, height], [x0, y1, height]], [0.0, 0.0, 1.0], [[-1.0, 0.0]; 4], &mut opaque);
    // Contact shadow ring
    push_quad([[x0 - 2.0, y0 - 2.0, 0.05], [x1 + 2.0, y0 - 2.0, 0.05], [x1 + 2.0, y1 + 2.0, 0.05], [x0 - 2.0, y1 + 2.0, 0.05]], [0.0, 0.0, 1.0], [[-2.0, 0.35]; 4], &mut contact);
    let anchors = vec![cx, cy, x0, y0, x1, y1];
    (verts, opaque, contact, anchors)
}

#[test]
fn endure_run1_procedural_buildings_stanford_barn_day_night_and_strict_v2() {
    let settings = day_settings();
    let Some(mut engine) = offscreen_engine(320, 240, &settings) else { return };

    // 1. Strict v2 validation rejects legacy 12-float v1 buffer loudly.
    let v1_bad = vec![0.0f32; 3 * 12];
    let err = engine.try_upsert_procedural_building_tile_with_spans("15/5264/12705".to_owned(), 37.43, -122.17, &v1_bad, &[0, 1, 2], &[], &[], vec![], 16 << 20).unwrap_err();
    assert!(err.contains("legacy v1 12-float"), "expected loud v1 rejection, got: {err}");
    assert!(validate_procedural_building_buffer(&v1_bad, &[0, 1, 2], &[]).is_err());

    // 2. Upload Palette v4 + Facade Atlas v2 + Stanford Barn (osm_id = 232715627, row 7 tag-colour red!).
    let (pal, pw, ph) = make_stanford_palette_v4();
    let (fac, fw, fh) = make_solid_wall_facade_atlas();
    engine.set_procedural_building_textures(&pal, pw, ph, &fac, fw, fh).expect("upload textures");

    let tile = T { z: 15, x: 5264, y: 12705 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile);
    let tile_size_m = mercator_tile_size_meters(tile) as f32;
    let cx = tile_size_m * 0.5;
    let cy = tile_size_m * 0.5;
    // Palette v4 Row 7 (uv.y = 7.5 / 8.0 = 0.9375) triggers `isTagColour` red wall in endure-buildings.wgsl!
    let (verts, opaque, contact, anchors) = build_v2_box(cx, cy, 40.0, 24.0, [0.5, 0.9375], 0.42);
    let span = EndureKitBuildingPickSpan { osm_id: 232715627, seed: 0.42, min_x: cx - 40.0, min_y: cy - 40.0, min_z: 0.0, max_x: cx + 40.0, max_y: cy + 40.0, max_z: 24.0 };
    engine.try_upsert_procedural_building_tile_with_spans("15/5264/12705".to_owned(), sw_lat, sw_lng, &verts, &opaque, &contact, &anchors, vec![span], 32 << 20).expect("valid v2 upload");

    let (center_lng, center_lat) = tile_space_to_lng_lat(15, 5264, 12705, 2048.0, 2048.0);
    engine.set_camera_position(center_lat, center_lng, 17.5, 0.0, 52.0_f64.to_radians()).expect("camera");
    engine.set_frame_time(Some(1.0));

    // Day render: verify red wall pixels (R > G && R > B) and 0 validation errors.
    engine.set_endure_environment(EndureEnvironmentConfig { night: 0.0, local_hour: 14.0, sun_dir: [-0.26, 0.56, 0.79], ..Default::default() });
    validated_frame(&mut engine);
    assert_eq!(engine.endure_stats().drawn_tiles, 1);
    let day_px = engine.read_pixels().expect("day pixels");
    let day_red_pixels = day_px.as_chunks::<4>().0.iter().filter(|p| p[0] > p[1].saturating_add(25) && p[0] > p[2].saturating_add(25)).count();
    assert!(day_red_pixels > 200, "Stanford Barn day render should show vivid red wall pixels, found {day_red_pixels}");

    // Night render: verify darker red wall pixels (R still clearly > B, NOT cool blue-grey!) and 0 validation errors.
    engine.set_endure_environment(EndureEnvironmentConfig { night: 1.0, local_hour: 22.0, sun_dir: [-0.42, 0.35, 0.84], sun_color: [0.11, 0.14, 0.22], ambient_color: [0.05, 0.06, 0.09], ..Default::default() });
    validated_frame(&mut engine);
    let night_px = engine.read_pixels().expect("night pixels");
    let night_red_pixels = night_px.as_chunks::<4>().0.iter().filter(|p| p[0] > p[1].saturating_add(8) && p[0] > p[2].saturating_add(8)).count();
    assert!(night_red_pixels > 200, "Stanford Barn night render must keep dark red tag colour (Task 2 Option A), found {night_red_pixels}");

    // Pick center of screen -> must return osm_id = 232715627!
    let hit = engine.pick_endure(160.0, 120.0).expect("center pick hits Stanford Barn");
    assert_eq!(hit.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(hit.id, 232715627);
    assert_eq!(hit.tile_key, "15/5264/12705");
}

fn build_synthetic_model_pmtiles(z: u32, x: u32, y: u32, id: &str, osm_id: u64, emissive_class: u8, floodlight: u8) -> PathBuf {
    let min = [1500.0f32, 1500.0, 0.0];
    let max = [2600.0f32, 2600.0, 1400.0];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut push_quad = |corners: [[f32; 3]; 4], normal: [f32; 3]| {
        let base = (vertices.len() / 16) as u32;
        let uvs = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
        for (pos, uv) in corners.iter().zip(uvs.iter()) {
            let mut v = ModelTileVertex::new(normal, 0, *uv);
            v.place(*pos, min, max);
            v.append_to(&mut vertices);
            // Set IMMT bytes 14 (emissive class) and 15 (floodlight) on the 16-byte vertex.
            let end = vertices.len();
            vertices[end - 2] = emissive_class;
            vertices[end - 1] = floodlight;
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    let ([x0, y0, z0], [x1, y1, z1]) = (min, max);
    push_quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0]);
    push_quad([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0]);
    push_quad([[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]], [0.0, 1.0, 0.0]);
    push_quad([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [1.0, 0.0, 0.0]);
    push_quad([[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]], [-1.0, 0.0, 0.0]);

    let (lng, lat) = tile_space_to_lng_lat(z, x, y, 2050.0, 2050.0);
    let model = Model {
        id: id.to_owned(),
        latitude: lat,
        longitude: lng,
        altitude_meters: 0.0,
        replaced_buildings: vec![ReplacedBuilding { element: ModelTileElement::Way(osm_id), map_tile_zoom: z }],
        first_index: 0,
        index_count: indices.len() as u32,
        first_vertex: 0,
        vertex_count: (vertices.len() / 16) as u32,
        bounds_minimum: min,
        bounds_maximum: max,
    };
    let mip0: Vec<u8> = (0..4).flat_map(|_| WALL_ASTC_BLOCK).collect();
    let mip1: Vec<u8> = WALL_ASTC_BLOCK.to_vec();
    let immt = ModelTile {
        zoom: z,
        x,
        y,
        models: vec![model],
        bounds_minimum: min,
        bounds_maximum: max,
        vertices,
        indices,
        texture: Texture { width: 16, height: 16, block_edge: 8, layer_count: 1, levels: vec![vec![mip0], vec![mip1]] },
    }
    .serialized();

    let archive = pmtiles::write_archive(vec![pmtiles::WriterTile { z: z as u8, x, y, data: gzip_bytes(&immt) }], pmtiles::Compression::Gzip, pmtiles::TileType::Unknown).expect("pmtiles");
    let path = std::env::temp_dir().join(format!("endure-run1-{id}-{}-{z}-{x}-{y}.pmtiles", std::process::id()));
    std::fs::write(&path, archive).expect("write temp pmtiles");
    path
}

fn wait_for_model_tiles(engine: &mut MapEngine) {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut t = 1.0;
    while Instant::now() < deadline {
        t += 0.5;
        engine.set_frame_time(Some(t));
        let stats = validated_frame(engine);
        if stats.model_tiles.drawn > 0 && stats.model_tiles.pending == 0 {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("timed out waiting for model tiles to load");
}

#[test]
fn endure_run1_model_tile_bytes_14_15_footprint_suppression_and_four_source_picking() {
    let settings = day_settings();
    let Some(mut engine) = offscreen_engine(320, 240, &settings) else { return };
    engine.enable_endure().expect("enable endure");
    engine.set_endure_environment(EndureEnvironmentConfig { night: 1.0, local_hour: 22.0, ..Default::default() });

    // Source 1: Kit building 15/5243/12663 osmId=104599984 (San Francisco Fire Station 35)
    let kit_tile = T { z: 15, x: 5243, y: 12663 };
    let (kit_sw_lat, kit_sw_lng) = tile_sw_lat_lng(kit_tile);
    let tile_size_m = mercator_tile_size_meters(kit_tile) as f32;
    let cx = tile_size_m * 0.5;
    let cy = tile_size_m * 0.5;
    engine.upsert_kit_pick_spans(
        "15/5243/12663".to_owned(),
        kit_sw_lat,
        kit_sw_lng,
        vec![EndureKitBuildingPickSpan { osm_id: 104599984, seed: 0.35, min_x: cx - 35.0, min_y: cy - 35.0, min_z: 0.0, max_x: cx + 35.0, max_y: cy + 35.0, max_z: 18.0 }],
    );
    let (kit_lng, kit_lat) = tile_space_to_lng_lat(15, 5243, 12663, 2048.0, 2048.0);
    engine.set_camera_position(kit_lat, kit_lng, 16.5, 0.0, 45.0_f64.to_radians()).expect("cam kit");
    engine.set_frame_time(Some(1.0));
    validated_frame(&mut engine);
    let hit_kit = engine.pick_endure(160.0, 120.0).expect("kit pick hit");
    assert_eq!(hit_kit.id, 104599984);
    assert_eq!(hit_kit.tile_key, "15/5243/12663");

    // Source 2: bm_sf-salesforce-tower (osmId=431972186, emissive class 1 vertical windows, NOT landmark!)
    assert!(!is_landmark_model_id("bm_sf-salesforce-tower"));
    let p_bm = build_synthetic_model_pmtiles(15, 5243, 12664, "bm_sf-salesforce-tower", 431972186, 1, 0);
    engine.set_model_archive_url(Some(p_bm.to_string_lossy().into_owned()));
    let (bm_lng, bm_lat) = tile_space_to_lng_lat(15, 5243, 12664, 2050.0, 2050.0);
    engine.set_camera_position(bm_lat, bm_lng, 16.0, 0.0, 50.0_f64.to_radians()).expect("cam bm");
    wait_for_model_tiles(&mut engine);
    let hit_bm = engine.pick_endure(160.0, 120.0).expect("bm pick hit");
    assert_eq!(hit_bm.id, 431972186);
    assert_eq!(hit_bm.model_id, "bm_sf-salesforce-tower");
    assert!(hit_bm.landmark_slug.is_empty(), "bm_ must NOT be classified as landmark_slug");
    // Footprint suppression hook active inside drawn archive model!
    assert!(!engine.active_model_footprints().is_empty());
    assert!(engine.endure_is_prop_suppressed(bm_lng, bm_lat, 5.0, false));
    assert!(!engine.endure_is_prop_suppressed(bm_lng, bm_lat, 5.0, true));

    // Source 3: 5278-12716-apple-park-visitor-center (osmId=518295584)
    let p_ap = build_synthetic_model_pmtiles(15, 5278, 12716, "5278-12716-apple-park-visitor-center", 518295584, 1, 0);
    engine.set_model_archive_url(Some(p_ap.to_string_lossy().into_owned()));
    let (ap_lng, ap_lat) = tile_space_to_lng_lat(15, 5278, 12716, 2050.0, 2050.0);
    engine.set_camera_position(ap_lat, ap_lng, 16.0, 0.0, 50.0_f64.to_radians()).expect("cam ap");
    wait_for_model_tiles(&mut engine);
    let hit_ap = engine.pick_endure(160.0, 120.0).expect("apple park pick hit");
    assert_eq!(hit_ap.id, 518295584);
    assert_eq!(hit_ap.model_id, "5278-12716-apple-park-visitor-center");

    // Source 4: lmk_lowpoly_empire_state_building (osmId=34633854) via dedicated landmark horizon archive!
    assert!(is_landmark_model_id("lmk_lowpoly_empire_state_building"));
    let p_lmk = build_synthetic_model_pmtiles(14, 4824, 6157, "lmk_lowpoly_empire_state_building", 34633854, 2, 255);
    engine.set_model_archive_url(None);
    engine.set_landmark_archive_url(Some(p_lmk.to_string_lossy().into_owned()));
    let (esb_lng, esb_lat) = tile_space_to_lng_lat(14, 4824, 6157, 2050.0, 2050.0);
    engine.set_camera_position(esb_lat, esb_lng, 13.5, 0.0, 55.0_f64.to_radians()).expect("cam esb");
    wait_for_model_tiles(&mut engine);
    let hit_esb = engine.pick_endure(160.0, 120.0).expect("esb landmark pick hit");
    assert_eq!(hit_esb.id, 34633854);
    assert_eq!(hit_esb.model_id, "lmk_lowpoly_empire_state_building");
    assert_eq!(hit_esb.landmark_slug, "lmk_lowpoly_empire_state_building");

    // Clearing archives restores footprints to empty (trees/props restored!).
    engine.set_landmark_archive_url(None);
    validated_frame(&mut engine);
    assert!(engine.active_model_footprints().is_empty());

    let _ = std::fs::remove_file(p_bm);
    let _ = std::fs::remove_file(p_ap);
    let _ = std::fs::remove_file(p_lmk);
}
