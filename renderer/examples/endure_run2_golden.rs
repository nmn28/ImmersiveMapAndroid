// Copyright (c) 2025-2026 Endure / ImmersiveMapAndroid.
// SPDX-License-Identifier: MIT

//! Offscreen Vulkan golden-render runner for Endure Run 2 (all Run 1 scenes + 5 new Run 2 scenes).
//!
//! Renders on Mesa Vulkan (or any Vulkan 1.1+ device) with Khronos validation enabled (`complaints() == 0`):
//!   Run 1 parity scenes:
//!     - `android_stanford_barn_day.png` & `android_stanford_barn_night.png`
//!     - `android_mv_naip_day.png`
//!     - `android_sf_fidi_night.png` (now with `feature_id_ranges` Salesforce Tower basemap hiding!)
//!     - `android_london_stadium_before.png` & `android_london_stadium_day.png`
//!     - Real-Tile 4-Source Tap-Name Table
//!   Run 2 new golden scenes:
//!     1. `android_kits_day.png` & `android_kits_night.png` (real `.immkit` pack buildings, day & night window grid)
//!     2. `android_props_day.png` (instanced stylized park trees/props + footprint suppression)
//!     3. `android_water_pool_day.png` (water + matte pool coping tile at Fayette Arms / Mountain View)
//!     4. `android_route_line_day.png` (draped 3D GPS route line over terrain + basemap + location puck)
//!     5. `android_avatar_day.png` (skinned GLB avatar standing grounded, printing `scene_model_local_bounds` & `project_coordinate_at_altitude`)

use std::fs;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use map_frame::planner::T;
use map_geo::projection::{latitude_from_normalized_world_y, longitude_from_normalized_world_x};
use map_renderer::endure::{
    ENDURE_FLAG_WIND_ENABLED, EndureDrapedRoute, EndureEnvironmentConfig, EndureInstanceInput,
    EndureKitBuildingPickSpan, EndurePickKind, EndurePickResult, EndurePin2D, ImmKitContents,
    ImmKitModuleInput, ImmKitV2Directory, KitTileRange, mercator_tile_size_meters, write_immkit_v2,
};
use map_renderer::{
    EndureStylePreset, GroundReliefEncoding, ImmersiveMapTerrainSource, MapEngine, MapSettings,
    TileArchiveLocation, TileSettings,
};
use map_style_file::endure_style_bytes;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct GoldenLightingSpec {
    #[serde(rename = "localHour")]
    local_hour: f32,
    #[serde(rename = "sunDir")]
    sun_dir: [f32; 3],
    #[serde(rename = "sunColor")]
    sun_color: [f32; 3],
    #[serde(rename = "sunIntensity")]
    sun_intensity: f32,
    #[serde(rename = "ambientColor")]
    ambient_color: [f32; 3],
    #[serde(rename = "ambientIntensity")]
    ambient_intensity: f32,
    night: f32,
    dusk: f32,
    #[serde(rename = "fogColor")]
    fog_color: [f32; 3],
    #[serde(rename = "fogNearM")]
    fog_near_m: f32,
    #[serde(rename = "fogFarM")]
    fog_far_m: f32,
    #[serde(rename = "skyColor")]
    sky_color: [f32; 3],
    #[serde(rename = "horizonColor")]
    horizon_color: [f32; 3],
    #[serde(rename = "bloomStrength")]
    bloom_strength: f32,
}

#[derive(Debug, Deserialize)]
struct GoldenLightingPair {
    day: GoldenLightingSpec,
    night: GoldenLightingSpec,
}

#[derive(Debug, Deserialize)]
struct GoldenCameraSpec {
    id: String,
    lat: f64,
    lon: f64,
    zoom: f64,
    #[serde(rename = "bearingDeg")]
    bearing_deg: f64,
    #[serde(rename = "pitchDeg")]
    pitch_deg: f64,
}

#[derive(Debug, Deserialize)]
struct GoldenCamerasFile {
    width: u32,
    height: u32,
    lighting: GoldenLightingPair,
    cameras: Vec<GoldenCameraSpec>,
}

#[derive(Debug, Deserialize)]
struct GoldenKitModuleManifest {
    module_key: String,
    palette_id: String,
    vertex_count: u32,
    std_index_count: u32,
    night_index_count: u32,
    codec: u32,
    chunk_file: String,
}

#[derive(Debug, Deserialize)]
struct GoldenKitRangeManifest {
    module_key: String,
    first_instance: u32,
    instance_count: u32,
}

#[derive(Debug, Deserialize)]
struct GoldenBuildingTileManifest {
    key: String,
    tile_lat: f64,
    tile_lng: f64,
    vertices_file: String,
    opaque_indices_file: String,
    contact_indices_file: String,
    anchors_file: String,
}

#[derive(Debug, Deserialize)]
struct GoldenWaterTileManifest {
    key: String,
    tile_lat: f64,
    tile_lng: f64,
    vertices_file: String,
    indices_file: String,
}

#[derive(Debug, Deserialize)]
struct GoldenKitTileManifest {
    tile_key: String,
    tile_lat: f64,
    tile_lng: f64,
    instances_file: String,
    ranges: Vec<GoldenKitRangeManifest>,
}

#[derive(Debug, Deserialize)]
struct GoldenPreparedSceneManifest {
    tiles: Vec<(u8, u32, u32)>,
    kit_modules: Vec<GoldenKitModuleManifest>,
    building_tiles_day: Vec<GoldenBuildingTileManifest>,
    building_tiles_night: Vec<GoldenBuildingTileManifest>,
    water_tiles: Vec<GoldenWaterTileManifest>,
    kit_tiles: Vec<GoldenKitTileManifest>,
}

fn make_golden_env(spec: &GoldenLightingSpec) -> EndureEnvironmentConfig {
    EndureEnvironmentConfig {
        sun_dir: spec.sun_dir,
        night: spec.night,
        sun_color: [
            spec.sun_color[0] * spec.sun_intensity,
            spec.sun_color[1] * spec.sun_intensity,
            spec.sun_color[2] * spec.sun_intensity,
        ],
        dusk: spec.dusk,
        ambient_color: [
            spec.ambient_color[0] * spec.ambient_intensity,
            spec.ambient_color[1] * spec.ambient_intensity,
            spec.ambient_color[2] * spec.ambient_intensity,
        ],
        local_hour: spec.local_hour,
        fog_color: spec.fog_color,
        fog_near_m: spec.fog_near_m,
        fog_far_m: spec.fog_far_m,
        bloom_strength: spec.bloom_strength,
        ssao_strength: 0.35,
        sky_color: spec.sky_color,
        horizon_color: spec.horizon_color,
        ..Default::default()
    }
}

fn run_golden_cameras_mode(
    cameras_path: &Path,
    bundle_dir: &Path,
    base_url: &str,
    palette_path: &Path,
    pack_palette_path: &Path,
    facade_path: &Path,
    models_url_opt: Option<&str>,
    out_dir: &Path,
) {
    let cameras: GoldenCamerasFile =
        serde_json::from_str(&fs::read_to_string(cameras_path).expect("read cameras.json"))
            .expect("parse cameras.json");
    let scene: GoldenPreparedSceneManifest = serde_json::from_str(
        &fs::read_to_string(bundle_dir.join("scene_manifest.json")).expect("read scene_manifest.json"),
    )
    .expect("parse scene_manifest.json");

    let (pal_rgba, pal_w, pal_h) = decode_png_rgba(palette_path);
    let (pack_rgba, pack_w, pack_h) = decode_png_rgba(pack_palette_path);
    let (fac_rgba, fac_w, fac_h) = decode_png_rgba(facade_path);

    let tiles = TileSettings {
        loader_threads: Some(4),
        ..TileSettings::new(None).with_overview(Arc::from(map_assets::OVERVIEW.bytes))
    };

    let mut settings = MapSettings::from_style_file(&endure_style_bytes(EndureStylePreset::Light), "en")
        .expect("EndureStylePreset::Light");
    settings.tile_source = TileArchiveLocation::Addresses {
        template: format!("{base_url}/planet/{{z}}/{{x}}/{{y}}.mvt"),
        max_zoom: 15,
    };
    settings.building_tiles.source = None;
    settings.ground_relief.is_enabled = true;
    settings.ground_relief.source = ImmersiveMapTerrainSource {
        tile_url_template: format!("{base_url}/terrarium/{{z}}/{{x}}/{{y}}.png"),
        encoding: GroundReliefEncoding::Terrarium,
        credit: None,
    };
    settings.scene.trees.is_enabled = false;
    settings.scene.extrusion.rise_seconds = 0.0;
    let model_url = models_url_opt
        .map(|s| s.to_owned())
        .unwrap_or_else(|| format!("{base_url}/models.pmtiles"));
    settings.model_archive.archive_url = Some(model_url.clone());

    let mut engine = MapEngine::offscreen(cameras.width, cameras.height, &tiles, &settings)
        .expect("Vulkan offscreen MapEngine");
    println!("GPU_REPORT_HEAD: {}", engine.gpu_report().lines().next().unwrap_or("unknown"));
    engine.set_model_archive_url(Some(model_url));
    engine.set_shadows_enabled(true);
    engine.set_procedural_building_textures(&pal_rgba, pal_w, pal_h, &fac_rgba, fac_w, fac_h).expect("textures");
    engine.set_kit_palette_rgba("pack".to_owned(), &pack_rgba, pack_w, pack_h).expect("kit palette");

    let mut registered = 0usize;
    for m in &scene.kit_modules {
        let chunk = fs::read(bundle_dir.join(&m.chunk_file)).expect("read kit chunk");
        if engine
            .register_kit_module_immkit_v2_chunk(
                m.module_key.clone(),
                m.palette_id.clone(),
                m.vertex_count,
                m.std_index_count,
                m.night_index_count,
                m.codec,
                &chunk,
            )
            .is_ok()
        {
            registered += 1;
        }
    }
    eprintln!("[android-vulkan] registered {registered}/{} kit modules", scene.kit_modules.len());

    for w in &scene.water_tiles {
        let verts = read_f32_le(&bundle_dir.join(&w.vertices_file));
        let idxs = read_u32_le(&bundle_dir.join(&w.indices_file));
        engine.upsert_ground_water_tile(w.key.clone(), w.tile_lat, w.tile_lng, &verts, &idxs).expect("water tile");
    }
    for k in &scene.kit_tiles {
        let insts = read_f32_le(&bundle_dir.join(&k.instances_file));
        let ranges: Vec<KitTileRange> = k
            .ranges
            .iter()
            .map(|r| KitTileRange {
                module_key: r.module_key.clone(),
                first_instance: r.first_instance,
                instance_count: r.instance_count,
            })
            .collect();
        engine.upsert_kit_tile_instances(k.tile_key.clone(), k.tile_lat, k.tile_lng, &insts, ranges, Vec::new()).expect("kit tile");
    }
    let covered: Vec<(i32, i32, i32)> = scene.tiles.iter().map(|&(z, x, y)| (i32::from(z), x as i32, y as i32)).collect();
    engine.set_procedural_covered_tiles(covered);

    let budget = 256 * 1024 * 1024;
    let passes: [(&str, EndureStylePreset, &GoldenLightingSpec, &[GoldenBuildingTileManifest]); 2] = [
        ("day", EndureStylePreset::Light, &cameras.lighting.day, &scene.building_tiles_day),
        ("night", EndureStylePreset::Dark, &cameras.lighting.night, &scene.building_tiles_night),
    ];

    for (tod, preset, light, bldg_tiles) in passes {
        engine.set_endure_style_preset(preset);
        engine.set_endure_environment(make_golden_env(light));
        for b in bldg_tiles {
            let verts = read_f32_le(&bundle_dir.join(&b.vertices_file));
            let opaque = read_u32_le(&bundle_dir.join(&b.opaque_indices_file));
            let contact = read_u32_le(&bundle_dir.join(&b.contact_indices_file));
            let anchors = read_f32_le(&bundle_dir.join(&b.anchors_file));
            engine
                .try_upsert_procedural_building_tile_with_spans(
                    b.key.clone(),
                    b.tile_lat,
                    b.tile_lng,
                    &verts,
                    &opaque,
                    &contact,
                    &anchors,
                    Vec::new(),
                    budget,
                )
                .expect("bldg tile");
        }
        for cam in &cameras.cameras {
            let label = format!("{}_{}", cam.id, tod);
            let t0 = Instant::now();
            engine
                .set_camera_position(
                    cam.lat,
                    cam.lon,
                    cam.zoom,
                    cam.bearing_deg.to_radians(),
                    cam.pitch_deg.to_radians(),
                )
                .expect("set_camera_position");
            let px = settle_render(&mut engine, false, &label);
            save_png_rgba(&out_dir.join(format!("{label}.png")), cameras.width, cameras.height, &px);
            eprintln!(
                "[android-vulkan] rendered {} ({}x{}) in {:.2}s complaints={}",
                label,
                cameras.width,
                cameras.height,
                t0.elapsed().as_secs_f64(),
                engine.device().complaints(),
            );
        }
    }
}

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

fn mean_luma(rgba: &[u8]) -> f64 {
    let mut sum = 0.0f64;
    let px = rgba.as_chunks::<4>().0;
    for p in px {
        sum += 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
    }
    sum / px.len().max(1) as f64
}

fn tile_sw_lat_lng(tile: T) -> (f64, f64) {
    let count = f64::from(1u32 << tile.z);
    (
        latitude_from_normalized_world_y(f64::from(tile.y + 1) / count).to_degrees(),
        longitude_from_normalized_world_x(f64::from(tile.x) / count).to_degrees(),
    )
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
    let px = engine.read_pixels().expect("read_pixels");
    eprintln!(
        "[{label}] luma={:.1} tiles_draws={} models_drawn={} kits_drawn={} props_drawn={} scene_models={} complaints={}",
        mean_luma(&px),
        stats.tile_stats.draws,
        stats.model_tiles.drawn,
        engine.kit_drawn_instances_last_frame(),
        engine.endure_drawn_instanced_prop_count(),
        stats.scene_models_shown,
        engine.device().complaints(),
    );
    px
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
        bloom_strength: 0.0,
        ssao_strength: 0.0,
        ..Default::default()
    }
}

fn night_env() -> EndureEnvironmentConfig {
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
        bloom_strength: 0.0,
        ssao_strength: 0.0,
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

fn build_synthetic_kit_pack_v2() -> Vec<u8> {
    let make_building = |w: f32, d: f32, h: f32, wall_u: f32, roof_u: f32| -> (Vec<f32>, Vec<u32>, Vec<u32>) {
        let (hx, hy) = (w * 0.5, d * 0.5);
        let mut verts = Vec::new();
        let mut std_idx = Vec::new();
        let mut night_idx = Vec::new();
        let mut quad = |pts: [[f32; 3]; 4], n: [f32; 3], uv: [f32; 2], dst: &mut Vec<u32>| {
            let base = (verts.len() / 8) as u32;
            for p in pts {
                verts.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1]]);
            }
            dst.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        };
        quad([[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, -hy, h], [-hx, -hy, h]], [0.0, -1.0, 0.0], [wall_u, 0.25], &mut std_idx);
        quad([[hx, hy, 0.0], [-hx, hy, 0.0], [-hx, hy, h], [hx, hy, h]], [0.0, 1.0, 0.0], [wall_u, 0.25], &mut std_idx);
        quad([[hx, -hy, 0.0], [hx, hy, 0.0], [hx, hy, h], [hx, -hy, h]], [1.0, 0.0, 0.0], [wall_u, 0.25], &mut std_idx);
        quad([[-hx, hy, 0.0], [-hx, -hy, 0.0], [-hx, -hy, h], [-hx, hy, h]], [-1.0, 0.0, 0.0], [wall_u, 0.25], &mut std_idx);
        // Pitched / stepped roof
        quad([[-hx, -hy, h], [hx, -hy, h], [hx, hy, h], [-hx, hy, h]], [0.0, 0.0, 1.0], [roof_u, 0.25], &mut std_idx);
        // Multi-floor night-lit window grid on south & east facades
        let floors = ((h / 4.5).floor() as usize).clamp(1, 5);
        for f in 0..floors {
            let z0 = 2.0 + f as f32 * 4.0;
            let z1 = (z0 + 2.0).min(h - 1.0);
            if z1 <= z0 {
                continue;
            }
            for col in 0..3 {
                let t0 = -0.7 + col as f32 * 0.55;
                let t1 = t0 + 0.30;
                quad([[hx * t0, -hy - 0.12, z0], [hx * t1, -hy - 0.12, z0], [hx * t1, -hy - 0.12, z1], [hx * t0, -hy - 0.12, z1]], [0.0, -1.0, 0.0], [0.85, 0.75], &mut night_idx);
                quad([[hx + 0.12, hy * t0, z0], [hx + 0.12, hy * t1, z0], [hx + 0.12, hy * t1, z1], [hx + 0.12, hy * t0, z1]], [1.0, 0.0, 0.0], [0.85, 0.75], &mut night_idx);
            }
        }
        (verts, std_idx, night_idx)
    };
    let (v1, s1, n1) = make_building(24.0, 18.0, 22.0, 0.12, 0.62);
    let (v2, s2, n2) = make_building(18.0, 16.0, 14.0, 0.38, 0.62);
    write_immkit_v2(&[
        ImmKitModuleInput::from_geometry("kit_apartment", &v1, &s1, &n1),
        ImmKitModuleInput::from_geometry("kit_townhouse", &v2, &s2, &n2),
    ])
}

fn build_stylized_tree_prop() -> (Vec<f32>, Vec<u32>, Vec<u8>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let segs = 10usize;
    // Trunk cylinder (height 0..3.5m, radius 0.45m, uv.y in bottom half = brown)
    for i in 0..=segs {
        let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let (s, c) = a.sin_cos();
        verts.extend_from_slice(&[0.45 * c, 0.45 * s, 0.0, c, s, 0.0, 0.25, 0.75, 0.0]);
        verts.extend_from_slice(&[0.35 * c, 0.35 * s, 3.5, c, s, 0.0, 0.25, 0.75, 0.15]);
    }
    for i in 0..segs {
        let b = (i * 2) as u32;
        indices.extend_from_slice(&[b, b + 2, b + 1, b + 1, b + 2, b + 3]);
    }
    // 2 tiered foliage cones (height 3..11m, uv.y in top half = lush green)
    for &(z_base, z_top, rad, flex) in &[(3.0f32, 8.5f32, 3.4f32, 0.6f32), (6.5, 11.5, 2.4, 1.0)] {
        let base = (verts.len() / 9) as u32;
        verts.extend_from_slice(&[0.0, 0.0, z_top, 0.0, 0.0, 1.0, 0.75, 0.25, flex]);
        for i in 0..=segs {
            let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let (s, c) = a.sin_cos();
            verts.extend_from_slice(&[rad * c, rad * s, z_base, c * 0.8, s * 0.8, 0.6, 0.75, 0.25, flex * 0.5]);
        }
        for i in 0..segs {
            indices.extend_from_slice(&[base, base + 1 + i as u32, base + 2 + i as u32]);
        }
    }
    // 2x2 sRGB texture: top row green foliage, bottom row warm bark brown.
    let tex = vec![
        52, 138, 62, 255, 64, 156, 72, 255,
        118, 78, 52, 255, 102, 68, 44, 255,
    ];
    (verts, indices, tex)
}

fn build_procedural_runner_avatar_glb() -> Vec<u8> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut joints: Vec<[u16; 4]> = Vec::new();
    let mut weights: Vec<[f32; 4]> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();

    let mut add_box = |cx: f32, y0: f32, y1: f32, cz: f32, hx: f32, hz: f32, joint: u16| {
        let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
            ([[cx - hx, y0, cz + hz], [cx + hx, y0, cz + hz], [cx + hx, y1, cz + hz], [cx - hx, y1, cz + hz]], [0.0, 0.0, 1.0]),
            ([[cx + hx, y0, cz - hz], [cx - hx, y0, cz - hz], [cx - hx, y1, cz - hz], [cx + hx, y1, cz - hz]], [0.0, 0.0, -1.0]),
            ([[cx + hx, y0, cz + hz], [cx + hx, y0, cz - hz], [cx + hx, y1, cz - hz], [cx + hx, y1, cz + hz]], [1.0, 0.0, 0.0]),
            ([[cx - hx, y0, cz - hz], [cx - hx, y0, cz + hz], [cx - hx, y1, cz + hz], [cx - hx, y1, cz - hz]], [-1.0, 0.0, 0.0]),
            ([[cx - hx, y1, cz + hz], [cx + hx, y1, cz + hz], [cx + hx, y1, cz - hz], [cx - hx, y1, cz - hz]], [0.0, 1.0, 0.0]),
            ([[cx - hx, y0, cz - hz], [cx + hx, y0, cz - hz], [cx + hx, y0, cz + hz], [cx - hx, y0, cz + hz]], [0.0, -1.0, 0.0]),
        ];
        for (quad, n) in faces {
            let base = positions.len() as u16;
            for p in quad {
                positions.push(p);
                normals.push(n);
                uvs.push([0.5, 0.5]);
                joints.push([joint, 0, 0, 0]);
                weights.push([1.0, 0.0, 0.0, 0.0]);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    };
    // Legs, torso, arms, head (1.80 m tall human figure resting at y = 0.0)
    add_box(-0.14, 0.0, 0.86, 0.0, 0.10, 0.11, 0);
    add_box(0.14, 0.0, 0.86, 0.0, 0.10, 0.11, 0);
    add_box(0.0, 0.86, 1.48, 0.0, 0.24, 0.14, 1);
    add_box(-0.34, 0.90, 1.44, 0.0, 0.08, 0.08, 1);
    add_box(0.34, 0.90, 1.44, 0.0, 0.08, 0.08, 1);
    add_box(0.0, 1.50, 1.80, 0.0, 0.14, 0.14, 1);

    let mut bin = Vec::new();
    let pad4 = |b: &mut Vec<u8>| while !b.len().is_multiple_of(4) { b.push(0); };
    let pos_off = bin.len();
    for p in &positions { for f in p { bin.extend_from_slice(&f.to_le_bytes()); } }
    let pos_len = bin.len() - pos_off;
    pad4(&mut bin);
    let norm_off = bin.len();
    for n in &normals { for f in n { bin.extend_from_slice(&f.to_le_bytes()); } }
    let norm_len = bin.len() - norm_off;
    pad4(&mut bin);
    let uv_off = bin.len();
    for uv in &uvs { for f in uv { bin.extend_from_slice(&f.to_le_bytes()); } }
    let uv_len = bin.len() - uv_off;
    pad4(&mut bin);
    let j_off = bin.len();
    for j in &joints { for v in j { bin.extend_from_slice(&v.to_le_bytes()); } }
    let j_len = bin.len() - j_off;
    pad4(&mut bin);
    let w_off = bin.len();
    for w in &weights { for f in w { bin.extend_from_slice(&f.to_le_bytes()); } }
    let w_len = bin.len() - w_off;
    pad4(&mut bin);
    let idx_off = bin.len();
    for &i in &indices { bin.extend_from_slice(&i.to_le_bytes()); }
    let idx_len = bin.len() - idx_off;
    pad4(&mut bin);

    let vcount = positions.len();
    let icount = indices.len();
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0,1,2]}}],"nodes":[{{"mesh":0,"skin":0}},{{"name":"pelvis"}},{{"name":"chest"}}],"skins":[{{"joints":[1,2]}}],"materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[0.96,0.34,0.16,1.0]}},"doubleSided":true}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"JOINTS_0":3,"WEIGHTS_0":4}},"indices":5,"material":0}}]}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":{vcount},"type":"VEC3","min":[-0.42,0.0,-0.14],"max":[0.42,1.8,0.14]}},{{"bufferView":1,"componentType":5126,"count":{vcount},"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":{vcount},"type":"VEC2"}},{{"bufferView":3,"componentType":5123,"count":{vcount},"type":"VEC4"}},{{"bufferView":4,"componentType":5126,"count":{vcount},"type":"VEC4"}},{{"bufferView":5,"componentType":5123,"count":{icount},"type":"SCALAR"}}],"bufferViews":[{{"buffer":0,"byteOffset":{pos_off},"byteLength":{pos_len}}},{{"buffer":0,"byteOffset":{norm_off},"byteLength":{norm_len}}},{{"buffer":0,"byteOffset":{uv_off},"byteLength":{uv_len}}},{{"buffer":0,"byteOffset":{j_off},"byteLength":{j_len}}},{{"buffer":0,"byteOffset":{w_off},"byteLength":{w_len}}},{{"buffer":0,"byteOffset":{idx_off},"byteLength":{idx_len}}}],"buffers":[{{"byteLength":{}}}]}}"#,
        bin.len()
    );
    let mut json_bytes = json.into_bytes();
    while !json_bytes.len().is_multiple_of(4) { json_bytes.push(b' '); }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |flag: &str| -> Option<String> { args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned() };
    let out_dir = PathBuf::from(opt("--out-dir").expect("--out-dir required"));
    fs::create_dir_all(&out_dir).expect("create out_dir");

    if let Some(cameras_path) = opt("--cameras") {
        let bundle_dir = PathBuf::from(opt("--bundle-dir").expect("--bundle-dir required with --cameras"));
        let base_url = opt("--base-url").expect("--base-url required with --cameras");
        let palette_path = PathBuf::from(opt("--palette").expect("--palette required"));
        let pack_palette_path = PathBuf::from(opt("--pack-palette").expect("--pack-palette required"));
        let facade_path = PathBuf::from(opt("--facade-atlas").or_else(|| opt("--facade")).expect("--facade-atlas required"));
        let models_url = opt("--models-url");
        run_golden_cameras_mode(
            Path::new(&cameras_path),
            &bundle_dir,
            &base_url,
            &palette_path,
            &pack_palette_path,
            &facade_path,
            models_url.as_deref(),
            &out_dir,
        );
        return;
    }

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
    let immkit_path = opt("--immkit").map(PathBuf::from);
    let kit_palette_path = opt("--kit-palette").map(PathBuf::from);
    let avatar_glb_path = opt("--avatar-glb").map(PathBuf::from);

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
    // RUN 1 SCENES (Parity Regression Check)
    // =========================================================================
    let mut day_engine = MapEngine::offscreen(width, height, &tiles, &make_settings(false, &tile_template, &terrarium_dir)).expect("Vulkan day engine");
    println!("GPU_REPORT_HEAD: {}", day_engine.gpu_report().lines().next().unwrap_or("unknown"));
    day_engine.set_procedural_building_textures(&pal_rgba, pal_w, pal_h, &fac_rgba, fac_w, fac_h).expect("textures day");
    let _ = load_prepared_tiles(&mut day_engine, &stanford_bundle);
    day_engine.set_camera_position(37.437559, -122.173195, 18.5, 25.0_f64.to_radians(), 58.0_f64.to_radians()).expect("cam sb day");
    day_engine.set_endure_environment(day_env());
    let sb_day = settle_render(&mut day_engine, false, "stanford_barn_day");
    save_png_rgba(&out_dir.join("android_stanford_barn_day.png"), width, height, &sb_day);

    let mut sb_night_engine = MapEngine::offscreen(width, height, &tiles, &make_settings(true, &tile_template, &terrarium_dir)).expect("Vulkan sb night engine");
    sb_night_engine.set_procedural_building_textures(&pal_rgba, pal_w, pal_h, &fac_rgba, fac_w, fac_h).expect("textures sb night");
    let _ = load_prepared_tiles(&mut sb_night_engine, &stanford_night_bundle);
    sb_night_engine.set_camera_position(37.437559, -122.173195, 18.5, 25.0_f64.to_radians(), 58.0_f64.to_radians()).expect("cam sb night");
    sb_night_engine.set_endure_environment(night_env());
    let sb_night = settle_render(&mut sb_night_engine, false, "stanford_barn_night");
    save_png_rgba(&out_dir.join("android_stanford_barn_night.png"), width, height, &sb_night);

    let _ = load_prepared_tiles(&mut day_engine, &mv_bundle);
    day_engine.set_endure_environment(day_env());
    day_engine.set_camera_position(37.4044, -122.1106, 17.5, 10.0_f64.to_radians(), 52.0_f64.to_radians()).expect("cam mv");
    let mv_day = settle_render(&mut day_engine, false, "mv_naip_day");
    save_png_rgba(&out_dir.join("android_mv_naip_day.png"), width, height, &mv_day);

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
    println!("SF_FIDI_REPLACED_OSM_COUNT={}", night_engine.model_archive_replaced_osm_ids().len());

    let mut london_engine = MapEngine::offscreen(width, height, &tiles, &make_settings(false, &london_tile_template, &london_terrarium_dir)).expect("Vulkan london engine");
    london_engine.enable_endure().expect("enable endure");
    london_engine.set_endure_environment(day_env());
    london_engine.set_camera_position(51.5387, -0.0166, 16.05, 20.0_f64.to_radians(), 42.0_f64.to_radians()).expect("cam london");
    let london_before = settle_render(&mut london_engine, false, "london_stadium_before");
    save_png_rgba(&out_dir.join("android_london_stadium_before.png"), width, height, &london_before);
    if let Some(models) = &models_pmtiles {
        london_engine.set_model_archive_url(Some(models.clone()));
    }
    let london_after = settle_render(&mut london_engine, models_pmtiles.is_some(), "london_stadium_after");
    save_png_rgba(&out_dir.join("android_london_stadium_day.png"), width, height, &london_after);

    // 4-Source Tap-Name Table
    println!("TAP_NAME_TABLE_BEGIN");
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
    let fs35_lat = ksw_lat + 0.5 * f64::from(fs35_pick_span.min_y + fs35_pick_span.max_y) / 111_320.0;
    let fs35_lng = ksw_lng + 0.5 * f64::from(fs35_pick_span.min_x + fs35_pick_span.max_x) / (111_320.0 * cos_lat);
    day_engine.upsert_kit_pick_spans("15/5243/12663".to_owned(), ksw_lat, ksw_lng, vec![fs35_pick_span]);
    day_engine.set_camera_position(fs35_lat, fs35_lng, 17.2, 0.0, 42.0_f64.to_radians()).expect("cam fs35");
    let _ = settle_render(&mut day_engine, false, "tap_kit_fs35");
    let (px1, py1, hit1) = pick_best_around_center(&day_engine, width, height, EndurePickKind::ProceduralBuilding, 104599984, None);
    println!("TAP_1_KIT name={fs35_name:?} px=({px1:.0},{py1:.0}) {:?}", hit1);

    night_engine.set_camera_position(37.7897, -122.3969, 16.4, 0.0, 48.0_f64.to_radians()).expect("cam sf tower");
    let _ = settle_render(&mut night_engine, models_pmtiles.is_some(), "tap_bm_salesforce");
    let (px2, py2, hit2) = pick_best_around_center(&night_engine, width, height, EndurePickKind::ProceduralBuilding, 431972186, Some("bm_sf-salesforce-tower"));
    println!("TAP_2_BM px=({px2:.0},{py2:.0}) {:?}", hit2);

    night_engine.set_camera_position(37.3328, -122.0053, 17.0, 0.0, 45.0_f64.to_radians()).expect("cam apple park vc");
    let _ = settle_render(&mut night_engine, models_pmtiles.is_some(), "tap_apple_park_vc");
    let (px3, py3, hit3) = pick_best_around_center(&night_engine, width, height, EndurePickKind::ProceduralBuilding, 518295584, Some("5278-12716-apple-park-visitor-center"));
    println!("TAP_3_IM px=({px3:.0},{py3:.0}) {:?}", hit3);

    night_engine.set_camera_position(40.7484, -73.9857, 15.6, 0.0, 50.0_f64.to_radians()).expect("cam esb");
    let _ = settle_render(&mut night_engine, landmarks_pmtiles.is_some() || models_pmtiles.is_some(), "tap_lmk_esb");
    let (px4, py4, hit4) = pick_best_around_center(&night_engine, width, height, EndurePickKind::ProceduralBuilding, 34633854, Some("lmk_lowpoly_empire_state_building"));
    println!("TAP_4_LMK px=({px4:.0},{py4:.0}) {:?}", hit4);
    println!("TAP_NAME_TABLE_END");

    // =========================================================================
    // RUN 2 NEW GOLDEN SCENES (5 Scenes)
    // =========================================================================

    // 1. Pack-Building Kits Day & Night (`android_kits_day.png`, `android_kits_night.png`)
    let kit_bytes = immkit_path
        .as_ref()
        .and_then(|p| fs::read(p).ok())
        .unwrap_or_else(build_synthetic_kit_pack_v2);
    let (kpal_rgba, kpal_w, kpal_h) = kit_palette_path
        .as_ref()
        .filter(|p| p.is_file())
        .map(|p| decode_png_rgba(p))
        .unwrap_or_else(|| {
            let rgba: Vec<u8> = vec![
                214, 176, 138, 255, 196, 146, 118, 255, 128, 136, 148, 255, 255, 224, 150, 255,
                192, 162, 128, 255, 176, 132, 108, 255, 108, 118, 132, 255, 255, 210, 120, 255,
            ];
            (rgba, 4, 2)
        });
    let setup_kits = |eng: &mut MapEngine| {
        eng.set_kit_palette_rgba("pack_pal".to_owned(), &kpal_rgba, kpal_w, kpal_h).expect("kit pal");
        let mut mod_keys = Vec::new();
        if let Ok(dir) = ImmKitV2Directory::read(&kit_bytes) {
            for m in dir.modules.iter().take(6) {
                let chunk = dir.chunk_bytes(&kit_bytes, m).expect("chunk");
                let key = format!("pack:{}", m.id);
                eng.register_kit_module_immkit_v2_chunk(key.clone(), "pack_pal".to_owned(), m.vertex_count, m.std_index_count, m.night_index_count, m.module_codec, chunk)
                    .expect("reg v2");
                mod_keys.push(key);
            }
        } else if ImmKitContents::read(&kit_bytes).is_ok() {
            eng.load_kit_pack_immkit("pack".to_owned(), kit_bytes.clone()).expect("load v1");
            let contents = ImmKitContents::read(&kit_bytes).expect("v1 dir");
            for m in contents.modules.iter().take(6) {
                let key = format!("pack:{}", m.id);
                eng.register_kit_module_from_immkit("pack", &m.id, key.clone(), "pack_pal".to_owned()).expect("reg v1");
                mod_keys.push(key);
            }
        }
        let kt = T { z: 15, x: 5269, y: 12708 };
        let (sw_lat, sw_lng) = tile_sw_lat_lng(kt);
        let size_m = mercator_tile_size_meters(kt) as f32;
        let cx = size_m * 0.5;
        let cy = size_m * 0.5;
        let mut instances = Vec::new();
        let mut ranges = Vec::new();
        let mut spans = Vec::new();
        let offsets = [(-38.0f32, -20.0f32, 0.0f32), (0.0, -22.0, 0.2), (38.0, -18.0, -0.15), (-32.0, 26.0, 0.35), (8.0, 28.0, -0.1), (44.0, 24.0, 0.05)];
        for (i, &(dx, dy, yaw)) in offsets.iter().enumerate() {
            let mk = &mod_keys[i % mod_keys.len()];
            let (s, c) = yaw.sin_cos();
            let first = (instances.len() / 16) as u32;
            let seed = 0.1 * (i + 1) as f32;
            // `endure-kit-tiles.wgsl` row-major 3x4 affine (tx, ty, tz in row.w) + instMeta(flags, seed, 0, 0).
            instances.extend_from_slice(&[c, -s, 0.0, cx + dx, s, c, 0.0, cy + dy, 0.0, 0.0, 1.0, 0.0, 0.0, seed, 0.0, 0.0]);
            ranges.push(KitTileRange { module_key: mk.clone(), first_instance: first, instance_count: 1 });
            spans.push(EndureKitBuildingPickSpan { osm_id: 500_000 + i as u64, seed, min_x: cx + dx - 12.0, min_y: cy + dy - 12.0, min_z: 0.0, max_x: cx + dx + 12.0, max_y: cy + dy + 12.0, max_z: 22.0 });
        }
        eng.upsert_kit_tile_instances("15/5269/12708".to_owned(), sw_lat, sw_lng, &instances, ranges, spans).expect("upsert kit tile");
        let cos_l = sw_lat.to_radians().cos().max(0.01);
        (sw_lat + f64::from(cy) / 111_320.0, sw_lng + f64::from(cx) / (111_320.0 * cos_l))
    };

    let mut kits_day_eng = MapEngine::offscreen(width, height, &tiles, &make_settings(false, &tile_template, &terrarium_dir)).expect("kits day eng");
    let (klat, klng) = setup_kits(&mut kits_day_eng);
    kits_day_eng.set_endure_environment(day_env());
    kits_day_eng.set_camera_position(klat, klng, 17.6, 18.0_f64.to_radians(), 54.0_f64.to_radians()).expect("cam kits day");
    let kits_day = settle_render(&mut kits_day_eng, false, "kits_day");
    save_png_rgba(&out_dir.join("android_kits_day.png"), width, height, &kits_day);

    let mut kits_night_eng = MapEngine::offscreen(width, height, &tiles, &make_settings(true, &tile_template, &terrarium_dir)).expect("kits night eng");
    let _ = setup_kits(&mut kits_night_eng);
    kits_night_eng.set_endure_environment(EndureEnvironmentConfig { bloom_strength: 0.35, ..night_env() });
    kits_night_eng.set_camera_position(klat, klng, 17.6, 18.0_f64.to_radians(), 54.0_f64.to_radians()).expect("cam kits night");
    let kits_night = settle_render(&mut kits_night_eng, false, "kits_night");
    save_png_rgba(&out_dir.join("android_kits_night.png"), width, height, &kits_night);

    // 2. Instanced Park Trees / Props (`android_props_day.png`)
    let mut props_eng = MapEngine::offscreen(width, height, &tiles, &make_settings(false, &tile_template, &terrarium_dir)).expect("props eng");
    let (tree_v, tree_i, tree_tex) = build_stylized_tree_prop();
    props_eng.register_instanced_mesh("stylized_park_tree".to_owned(), &tree_v, &tree_i, Some((&tree_tex, 2, 2))).expect("reg prop");
    let mut prop_list = Vec::new();
    let (plat, plng) = (37.437559, -122.173195);
    for gx in -3..=3 {
        for gy in -2..=2 {
            let idx = ((gx + 3) * 5 + (gy + 2)) as u64;
            let scale = 1.0 + (idx % 3) as f32 * 0.25;
            prop_list.push(EndureInstanceInput {
                lng: plng + f64::from(gx) * 0.00018,
                lat: plat + f64::from(gy) * 0.00014,
                elev_m: 0.0,
                yaw_rad: idx as f32 * 0.7,
                scale_xyz: [scale, scale, scale],
                tint_rgb: [0.95, 1.0, 0.92],
                flags: ENDURE_FLAG_WIND_ENABLED,
                pick_id: 9000 + idx,
                relative_to_ground: true,
                clamp_sea_level: false,
                ..Default::default()
            });
        }
    }
    props_eng.set_instanced_batch("park_grove".to_owned(), "stylized_park_tree".to_owned(), prop_list).expect("prop batch");
    props_eng.set_endure_environment(day_env());
    props_eng.set_camera_position(plat, plng, 17.8, 12.0_f64.to_radians(), 50.0_f64.to_radians()).expect("cam props");
    let props_day = settle_render(&mut props_eng, false, "props_day");
    save_png_rgba(&out_dir.join("android_props_day.png"), width, height, &props_day);

    // 3. Water + Pool Coping at Fayette Arms / Mountain View (`android_water_pool_day.png`)
    let mut water_eng = MapEngine::offscreen(width, height, &tiles, &make_settings(false, &tile_template, &terrarium_dir)).expect("water eng");
    water_eng.set_procedural_building_textures(&pal_rgba, pal_w, pal_h, &fac_rgba, fac_w, fac_h).expect("tex water");
    let _ = load_prepared_tiles(&mut water_eng, &mv_bundle);
    let wt = T { z: 15, x: 5269, y: 12708 };
    let (wsw_lat, wsw_lng) = tile_sw_lat_lng(wt);
    let wcos = wsw_lat.to_radians().cos().max(0.01);
    let px_m = ((-122.1106 - wsw_lng) * 111_320.0 * wcos) as f32;
    let py_m = ((37.4044 - wsw_lat) * 111_320.0) as f32;
    #[rustfmt::skip]
    let pool_verts: Vec<f32> = vec![
        // Matte travertine coping deck (material_id = 43.0)
        px_m - 22.0, py_m - 14.0, 0.15,  0.0, 0.0, 1.0,  0.88, 0.85, 0.78, 43.0,
        px_m + 22.0, py_m - 14.0, 0.15,  0.0, 0.0, 1.0,  0.88, 0.85, 0.78, 43.0,
        px_m + 22.0, py_m + 14.0, 0.15,  0.0, 0.0, 1.0,  0.88, 0.85, 0.78, 43.0,
        px_m - 22.0, py_m + 14.0, 0.15,  0.0, 0.0, 1.0,  0.88, 0.85, 0.78, 43.0,
        // Turquoise swimming pool water (material_id = 17.0)
        px_m - 17.0, py_m - 9.5,  0.28,  0.0, 0.0, 1.0,  0.10, 0.68, 0.90, 17.0,
        px_m + 17.0, py_m - 9.5,  0.28,  0.0, 0.0, 1.0,  0.10, 0.68, 0.90, 17.0,
        px_m + 17.0, py_m + 9.5,  0.28,  0.0, 0.0, 1.0,  0.10, 0.68, 0.90, 17.0,
        px_m - 17.0, py_m + 9.5,  0.28,  0.0, 0.0, 1.0,  0.10, 0.68, 0.90, 17.0,
    ];
    let pool_idx = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    water_eng.upsert_ground_water_tile("15/5269/12708".to_owned(), wsw_lat, wsw_lng, &pool_verts, &pool_idx).expect("pool tile");
    water_eng.set_endure_environment(day_env());
    water_eng.set_camera_position(37.4044, -122.1106, 18.0, 15.0_f64.to_radians(), 48.0_f64.to_radians()).expect("cam water");
    let water_day = settle_render(&mut water_eng, false, "water_pool_day");
    save_png_rgba(&out_dir.join("android_water_pool_day.png"), width, height, &water_day);

    // 4. Draped 3D GPS Route Line + Location Puck (`android_route_line_day.png`)
    let mut route_eng = MapEngine::offscreen(width, height, &tiles, &make_settings(false, &tile_template, &terrarium_dir)).expect("route eng");
    let (rlat, rlng) = (37.437559, -122.173195);
    let route_pts: Vec<[f64; 3]> = (0..=16)
        .map(|i| {
            let t = i as f64 / 16.0;
            let lng = rlng - 0.0022 + t * 0.0044;
            let lat = rlat - 0.0006 + (t * std::f64::consts::PI * 2.0).sin() * 0.00065;
            [lng, lat, 0.0]
        })
        .collect();
    route_eng.set_draped_routes(vec![EndureDrapedRoute {
        id: "endure-run-route".to_owned(),
        points: route_pts.clone(),
        width_m: 10.0,
        color_rgba: [0.98, 0.34, 0.14, 0.96],
        active_progress: 0.72,
        elev_offset_m: 0.6,
    }]);
    route_eng.set_user_location(route_pts[11][0], route_pts[11][1], 18.0, Some(65.0), true);
    route_eng.set_pins_2d(vec![
        EndurePin2D { id: "start".to_owned(), lng: route_pts[0][0], lat: route_pts[0][1], color_rgba: [0.16, 0.74, 0.38, 1.0], radius_px: 9.0, ..Default::default() },
        EndurePin2D { id: "finish".to_owned(), lng: route_pts[16][0], lat: route_pts[16][1], color_rgba: [0.94, 0.22, 0.20, 1.0], radius_px: 9.0, selected: true, ..Default::default() },
    ]);
    route_eng.set_endure_environment(day_env());
    route_eng.set_camera_position(rlat, rlng, 16.4, 8.0_f64.to_radians(), 48.0_f64.to_radians()).expect("cam route");
    let route_day = settle_render(&mut route_eng, false, "route_line_day");
    save_png_rgba(&out_dir.join("android_route_line_day.png"), width, height, &route_day);

    // 5. Skinned GLB Avatar Standing Grounded (`android_avatar_day.png`) — placed on open plaza/road south of Stanford Barn so no building occludes it.
    let mut avatar_eng = MapEngine::offscreen(width, height, &tiles, &make_settings(false, &tile_template, &terrarium_dir)).expect("avatar eng");
    let glb_bytes = avatar_glb_path
        .as_ref()
        .and_then(|p| fs::read(p).ok())
        .unwrap_or_else(build_procedural_runner_avatar_glb);
    let (alat, alng) = (37.43708, -122.17298);
    let avatar_scale = 3.5f32;
    avatar_eng.set_scene_model_from_glb(1, &glb_bytes, alng, alat, 0.0, 25.0, 0.0, 0.0, avatar_scale, true).expect("load avatar");
    let bounds = avatar_eng.scene_model_local_bounds(1).expect("avatar local bounds");
    // Lift feet cleanly to ground plane using `foot_offset_meters * scale`.
    let foot_lift = bounds.foot_offset_meters * avatar_scale;
    avatar_eng.update_scene_model(1, alng, alat, foot_lift, 25.0, 0.0, 0.0, avatar_scale, true, None);
    avatar_eng.set_endure_environment(day_env());
    avatar_eng.set_camera_position(alat, alng, 19.2, 20.0_f64.to_radians(), 60.0_f64.to_radians()).expect("cam avatar");
    let avatar_day = settle_render(&mut avatar_eng, false, "avatar_day");
    save_png_rgba(&out_dir.join("android_avatar_day.png"), width, height, &avatar_day);

    let feet_px = avatar_eng.project_coordinate_at_altitude(alng, alat, 0.0);
    let head_px = avatar_eng.project_coordinate_at_altitude(alng, alat, f64::from(bounds.height_meters * avatar_scale));
    println!(
        "AVATAR_BOUNDS min=({:.3},{:.3},{:.3}) max=({:.3},{:.3},{:.3}) height_m={:.3} foot_offset_m={:.3} feet_px={:?} head_px={:?}",
        bounds.min_x, bounds.min_y, bounds.min_z,
        bounds.max_x, bounds.max_y, bounds.max_z,
        bounds.height_meters, bounds.foot_offset_meters,
        feet_px, head_px,
    );
    println!("ENDURE_GPU_STATS_JSON={}", avatar_eng.endure_gpu_stats_json());
}
