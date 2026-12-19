// Copyright (c) 2025-2026 Endure / ImmersiveMapAndroid.
// SPDX-License-Identifier: MIT

//! Endure Run 2 Vulkan integration tests (zero validation complaints across all subsystems):
//! 1. Pack-building kit instancing (IMKT v2 chunk decode, day & night window grid, zoom thinning, LRU, picking).
//! 2. Instanced environmental props + live `ReplacedBuildings::model_footprints` suppression + restore + picking.
//! 3. Ground water & matte pool coping + animated waves + `EndurePickKind::GroundWater`.
//! 4. Volumetric weather (rain/clouds/lightning) + `endure-post.wgsl` bloom post-processing.
//! 5. 3D draped routes & volumes + 2D GPU pins/clustering/location puck + 2D vectors + raster + MVT routes.
//! 6. Skinned GLB avatar (`set_scene_model_from_glb`, `scene_model_local_bounds`, joint matrix deformation,
//!    `project_coordinate_at_altitude`, `unproject_point`).
//! 7. `feature_id_ranges` Salesforce Tower basemap building hiding + camera/preset/stats helpers.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use flate2::Compression;
use flate2::write::GzEncoder;
use map_frame::buildings::hidden::index_runs_combined;
use map_frame::cluster::ClusterInputPoint;
use map_frame::planner::T;
use map_geo::projection::{latitude_from_normalized_world_y, longitude_from_normalized_world_x};
use map_renderer::endure::{
    ENDURE_FLAG_WIND_ENABLED, EndureCircle2D, EndureDrapedRoute, EndureEnvironmentConfig,
    EndureInstanceInput, EndureKitBuildingPickSpan, EndureLightningBolt, EndureLightningSegment,
    EndureOverlayVolume, EndureOverlayVolumeKind, EndurePickKind, EndurePin2D, EndurePolygon2D,
    EndurePolyline2D, EndurePrecipSpecies, EndureWeatherConfig, ImmKitModuleInput,
    ImmKitV2Directory, KitTileRange, mercator_tile_size_meters, parse_immkit_v2_directory_json,
    parse_immkit_v2_header_json, write_immkit_v2,
};
use map_renderer::tiles::trees::{TreeAssets, TreeKind};
use map_renderer::{
    EndureStylePreset, EngineError, MapEngine, MapSettings, TileArchiveLocation, TileSettings,
};
use model_tile::writer::{Model, ModelTile, Texture};
use model_tile::{ModelTileContents, ModelTileElement, ModelTileVertex, ReplacedBuilding};
use tile_parse::buildings::packing::IndexRun;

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
            eprintln!("no GPU, Endure Run 2 Vulkan test skipped: {why}");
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

fn tile_sw_lat_lng(tile: T) -> (f64, f64) {
    let count = f64::from(1u32 << tile.z);
    (
        latitude_from_normalized_world_y(f64::from(tile.y + 1) / count).to_degrees(),
        longitude_from_normalized_world_x(f64::from(tile.x) / count).to_degrees(),
    )
}

fn tile_space_to_lng_lat(z: u32, x: u32, y: u32, tx: f32, ty: f32) -> (f64, f64) {
    let count = f64::from(1u32 << z);
    let u = f64::from(tx) / f64::from(ModelTileContents::TILE_EXTENT);
    let v = 1.0 - f64::from(ty) / f64::from(ModelTileContents::TILE_EXTENT);
    let norm_x = (f64::from(x) + u) / count;
    let norm_y = (f64::from(y) + v) / count;
    (
        longitude_from_normalized_world_x(norm_x).to_degrees(),
        latitude_from_normalized_world_y(norm_y).to_degrees(),
    )
}

/// Builds a kit module box with standard masonry walls + roof and a night-lit window front quad.
fn build_kit_module_box(w: f32, d: f32, h: f32) -> (Vec<f32>, Vec<u32>, Vec<u32>) {
    let (hx, hy) = (w * 0.5, d * 0.5);
    let mut verts = Vec::new();
    let mut std_idx = Vec::new();
    let mut night_idx = Vec::new();
    let mut push_quad = |pts: [[f32; 3]; 4], n: [f32; 3], uv: [f32; 2], dst: &mut Vec<u32>| {
        let base = (verts.len() / 8) as u32;
        for p in pts {
            verts.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1]]);
        }
        dst.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    // Walls (standard)
    push_quad([[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, -hy, h], [-hx, -hy, h]], [0.0, -1.0, 0.0], [0.25, 0.25], &mut std_idx);
    push_quad([[hx, hy, 0.0], [-hx, hy, 0.0], [-hx, hy, h], [hx, hy, h]], [0.0, 1.0, 0.0], [0.25, 0.25], &mut std_idx);
    push_quad([[hx, -hy, 0.0], [hx, hy, 0.0], [hx, hy, h], [hx, -hy, h]], [1.0, 0.0, 0.0], [0.25, 0.25], &mut std_idx);
    push_quad([[-hx, hy, 0.0], [-hx, -hy, 0.0], [-hx, -hy, h], [-hx, hy, h]], [-1.0, 0.0, 0.0], [0.25, 0.25], &mut std_idx);
    // Roof (standard)
    push_quad([[-hx, -hy, h], [hx, -hy, h], [hx, hy, h], [-hx, hy, h]], [0.0, 0.0, 1.0], [0.75, 0.25], &mut std_idx);
    // Night-lit window pane slightly proud of the south & east walls
    let wy0 = h * 0.25;
    let wy1 = h * 0.75;
    push_quad([[-hx * 0.6, -hy - 0.15, wy0], [hx * 0.6, -hy - 0.15, wy0], [hx * 0.6, -hy - 0.15, wy1], [-hx * 0.6, -hy - 0.15, wy1]], [0.0, -1.0, 0.0], [0.75, 0.75], &mut night_idx);
    push_quad([[hx + 0.15, -hy * 0.6, wy0], [hx + 0.15, hy * 0.6, wy0], [hx + 0.15, hy * 0.6, wy1], [hx + 0.15, -hy * 0.6, wy1]], [1.0, 0.0, 0.0], [0.75, 0.75], &mut night_idx);
    (verts, std_idx, night_idx)
}

/// Builds a minimal valid binary glTF 2.0 (GLB) skinned character mesh (2 joints, Y-up `0..1.8m`).
fn build_skinned_avatar_glb() -> Vec<u8> {
    // 2 boxes (legs: joint 0, torso/head: joint 1) -> 16 vertices total, 24 triangles.
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut joints: Vec<[u16; 4]> = Vec::new();
    let mut weights: Vec<[f32; 4]> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();

    let mut add_box = |y0: f32, y1: f32, half_x: f32, half_z: f32, joint: u16| {
        let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
            ([[-half_x, y0, half_z], [half_x, y0, half_z], [half_x, y1, half_z], [-half_x, y1, half_z]], [0.0, 0.0, 1.0]),
            ([[half_x, y0, -half_z], [-half_x, y0, -half_z], [-half_x, y1, -half_z], [half_x, y1, -half_z]], [0.0, 0.0, -1.0]),
            ([[half_x, y0, half_z], [half_x, y0, -half_z], [half_x, y1, -half_z], [half_x, y1, half_z]], [1.0, 0.0, 0.0]),
            ([[-half_x, y0, -half_z], [-half_x, y0, half_z], [-half_x, y1, half_z], [-half_x, y1, -half_z]], [-1.0, 0.0, 0.0]),
            ([[-half_x, y1, half_z], [half_x, y1, half_z], [half_x, y1, -half_z], [-half_x, y1, -half_z]], [0.0, 1.0, 0.0]),
            ([[-half_x, y0, -half_z], [half_x, y0, -half_z], [half_x, y0, half_z], [-half_x, y0, half_z]], [0.0, -1.0, 0.0]),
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
    add_box(0.0, 0.9, 0.25, 0.2, 0);
    add_box(0.9, 1.8, 0.35, 0.25, 1);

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
        r#"{{
          "asset":{{"version":"2.0"}},
          "scene":0,
          "scenes":[{{"nodes":[0,1,2]}}],
          "nodes":[
            {{"mesh":0,"skin":0}},
            {{"name":"hip"}},
            {{"name":"torso"}}
          ],
          "skins":[{{"joints":[1,2]}}],
          "materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[0.95,0.32,0.18,1.0]}},"doubleSided":true}}],
          "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"JOINTS_0":3,"WEIGHTS_0":4}},"indices":5,"material":0}}]}}],
          "accessors":[
            {{"bufferView":0,"componentType":5126,"count":{vcount},"type":"VEC3","min":[-0.35,0.0,-0.25],"max":[0.35,1.8,0.25]}},
            {{"bufferView":1,"componentType":5126,"count":{vcount},"type":"VEC3"}},
            {{"bufferView":2,"componentType":5126,"count":{vcount},"type":"VEC2"}},
            {{"bufferView":3,"componentType":5123,"count":{vcount},"type":"VEC4"}},
            {{"bufferView":4,"componentType":5126,"count":{vcount},"type":"VEC4"}},
            {{"bufferView":5,"componentType":5123,"count":{icount},"type":"SCALAR"}}
          ],
          "bufferViews":[
            {{"buffer":0,"byteOffset":{pos_off},"byteLength":{pos_len}}},
            {{"buffer":0,"byteOffset":{norm_off},"byteLength":{norm_len}}},
            {{"buffer":0,"byteOffset":{uv_off},"byteLength":{uv_len}}},
            {{"buffer":0,"byteOffset":{j_off},"byteLength":{j_len}}},
            {{"buffer":0,"byteOffset":{w_off},"byteLength":{w_len}}},
            {{"buffer":0,"byteOffset":{idx_off},"byteLength":{idx_len}}}
          ],
          "buffers":[{{"byteLength":{}}}]
        }}"#,
        bin.len()
    );
    let mut json_bytes = json.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // glTF
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // JSON
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // BIN\0
    glb.extend_from_slice(&bin);
    glb
}

fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn encode_zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

/// Builds a minimal valid MVT protobuf tile with one LineString route feature (`id="route-42"`, `activity_type="run"`).
fn build_minimal_mvt_route_tile() -> Vec<u8> {
    let mut geom = Vec::new();
    // MoveTo(1) = (1 << 3) | 1 = 9, dx=1024, dy=2048
    encode_varint(9, &mut geom);
    encode_varint(u64::from(encode_zigzag(1024)), &mut geom);
    encode_varint(u64::from(encode_zigzag(2048)), &mut geom);
    // LineTo(1) = (1 << 3) | 2 = 10, dx=2048, dy=0
    encode_varint(10, &mut geom);
    encode_varint(u64::from(encode_zigzag(2048)), &mut geom);
    encode_varint(u64::from(encode_zigzag(0)), &mut geom);

    let mut feat = Vec::new();
    // id = 42 (tag 1, varint)
    feat.push(1 << 3);
    encode_varint(42, &mut feat);
    // tags = [0, 0, 1, 1] (tag 2, packed varint)
    let tags = [0u8, 0, 1, 1];
    feat.push((2 << 3) | 2);
    encode_varint(tags.len() as u64, &mut feat);
    feat.extend_from_slice(&tags);
    // type = LINESTRING (2) (tag 3, varint)
    feat.push(3 << 3);
    feat.push(2);
    // geometry (tag 4, packed)
    feat.push((4 << 3) | 2);
    encode_varint(geom.len() as u64, &mut feat);
    feat.extend_from_slice(&geom);

    let push_str_val = |s: &str, layer: &mut Vec<u8>| {
        let mut val = Vec::new();
        val.push((1 << 3) | 2);
        encode_varint(s.len() as u64, &mut val);
        val.extend_from_slice(s.as_bytes());
        layer.push((4 << 3) | 2);
        encode_varint(val.len() as u64, layer);
        layer.extend_from_slice(&val);
    };

    let mut layer = Vec::new();
    // version = 2 (tag 15)
    encode_varint(15 << 3, &mut layer);
    layer.push(2);
    // name = "routes" (tag 1)
    layer.push((1 << 3) | 2);
    encode_varint(6, &mut layer);
    layer.extend_from_slice(b"routes");
    // feature (tag 2)
    layer.push((2 << 3) | 2);
    encode_varint(feat.len() as u64, &mut layer);
    layer.extend_from_slice(&feat);
    // keys (tag 3): "id", "activity_type"
    for k in ["id", "activity_type"] {
        layer.push((3 << 3) | 2);
        encode_varint(k.len() as u64, &mut layer);
        layer.extend_from_slice(k.as_bytes());
    }
    // values (tag 4): "route-42", "run"
    push_str_val("route-42", &mut layer);
    push_str_val("run", &mut layer);
    // extent = 4096 (tag 5)
    layer.push(5 << 3);
    encode_varint(4096, &mut layer);

    let mut tile = Vec::new();
    tile.push((3 << 3) | 2);
    encode_varint(layer.len() as u64, &mut tile);
    tile.extend_from_slice(&layer);
    tile
}

#[test]
fn endure_run2_kits_immkit_v2_day_and_night_window_grid() {
    let Some(mut engine) = offscreen_engine(320, 240, &day_settings()) else { return };

    // Build IMKT v2 pack containing a building module with standard walls + night-lit windows.
    let (verts, std_idx, night_idx) = build_kit_module_box(36.0, 36.0, 28.0);
    let v2_bytes = write_immkit_v2(&[ImmKitModuleInput::from_geometry("tower_mod", &verts, &std_idx, &night_idx)]);
    let hdr_json = parse_immkit_v2_header_json(&v2_bytes).expect("v2 header");
    assert!(hdr_json.contains("\"version\":2"));
    let dir_json = parse_immkit_v2_directory_json(&v2_bytes).expect("v2 dir");
    assert!(dir_json.contains("tower_mod"));

    let dir = ImmKitV2Directory::read(&v2_bytes).expect("v2 directory");
    let entry = dir.get("tower_mod").expect("tower_mod entry");
    let chunk = dir.chunk_bytes(&v2_bytes, entry).expect("chunk slice");

    // 2x2 sRGB kit palette: warm terracotta walls + warm amber night windows.
    let pal: [u8; 16] = [
        205, 120, 90, 255, 160, 155, 150, 255,
        195, 140, 100, 255, 255, 225, 145, 255,
    ];
    engine.set_kit_palette_rgba("kit_pal".to_owned(), &pal, 2, 2).expect("kit palette");
    engine
        .register_kit_module_immkit_v2_chunk(
            "kit:tower_mod".to_owned(),
            "kit_pal".to_owned(),
            entry.vertex_count,
            entry.std_index_count,
            entry.night_index_count,
            entry.module_codec,
            chunk,
        )
        .expect("register v2 chunk");
    assert!(engine.has_kit_module("kit:tower_mod"));

    let tile = T { z: 15, x: 5264, y: 12705 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile);
    let tile_size_m = mercator_tile_size_meters(tile) as f32;
    let cx = tile_size_m * 0.5;
    let cy = tile_size_m * 0.5;
    // Row-major 3x4 tile-local affine (tx, ty, tz in row.w) + instMeta (flags, seed, 0, 0).
    let inst: [f32; 16] = [
        1.0, 0.0, 0.0, cx,
        0.0, 1.0, 0.0, cy,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.33, 0.0, 0.0,
    ];
    let range = KitTileRange { module_key: "kit:tower_mod".to_owned(), first_instance: 0, instance_count: 1 };
    let span = EndureKitBuildingPickSpan { osm_id: 987654321, seed: 0.33, min_x: cx - 18.0, min_y: cy - 18.0, min_z: 0.0, max_x: cx + 18.0, max_y: cy + 18.0, max_z: 28.0 };
    engine.upsert_kit_tile_instances("15/5264/12705".to_owned(), sw_lat, sw_lng, &inst, vec![range], vec![span]).expect("upsert kit tile");

    let (center_lng, center_lat) = tile_space_to_lng_lat(15, 5264, 12705, 2048.0, 2048.0);
    engine.set_camera_position(center_lat, center_lng, 17.5, 0.0, 50.0_f64.to_radians()).expect("cam");
    engine.set_frame_time(Some(1.0));
    engine.set_endure_environment(EndureEnvironmentConfig { night: 0.0, bloom_strength: 0.0, ssao_strength: 0.0, ..Default::default() });
    validated_frame(&mut engine);
    assert_eq!(engine.kit_drawn_instances_last_frame(), 1);
    let day_px = engine.read_pixels().expect("day px");

    // Pick kit span near center.
    let pick = engine.pick_endure(160.0, 120.0).expect("kit pick");
    assert_eq!(pick.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(pick.id, 987654321);

    // Night render with warm emissive window submesh (`kForceNightLit = 1.0`).
    engine.set_endure_environment(EndureEnvironmentConfig {
        night: 1.0,
        local_hour: 22.0,
        sun_color: [0.11, 0.14, 0.22],
        ambient_color: [0.05, 0.06, 0.09],
        bloom_strength: 0.35,
        ssao_strength: 0.0,
        ..Default::default()
    });
    validated_frame(&mut engine);
    let night_px = engine.read_pixels().expect("night px");
    assert_ne!(day_px, night_px, "day and night kit renders must differ");

    // Zoom below KIT_MINIMUM_ZOOM (14.5) must draw 0 kit instances.
    engine.set_camera_position(center_lat, center_lng, 13.0, 0.0, 0.0).expect("cam z13");
    validated_frame(&mut engine);
    assert_eq!(engine.kit_drawn_instances_last_frame(), 0);

    // Clearing tile unpins refcount so tight LRU budget can evict cached module.
    engine.clear_kit_tile_instances();
    engine.set_kit_mesh_budget_bytes(16);
    assert!(!engine.has_kit_module("kit:tower_mod"), "evicted once unreferenced and over budget");
}

#[test]
fn endure_run2_instanced_props_and_footprint_suppression() {
    let Some(mut engine) = offscreen_engine(320, 240, &day_settings()) else { return };

    // Stylized pine-tree pyramid prop (9 floats/vertex: pos3 + normal3 + uv2 + wind_flex1).
    #[rustfmt::skip]
    let verts: Vec<f32> = vec![
        -3.0, -3.0, 0.0,  0.0, -0.7, 0.7,  0.0, 0.0, 0.0,
         3.0, -3.0, 0.0,  0.0, -0.7, 0.7,  1.0, 0.0, 0.0,
         3.0,  3.0, 0.0,  0.0,  0.7, 0.7,  1.0, 1.0, 0.0,
        -3.0,  3.0, 0.0,  0.0,  0.7, 0.7,  0.0, 1.0, 0.0,
         0.0,  0.0, 14.0, 0.0,  0.0, 1.0,  0.5, 0.5, 1.0,
    ];
    let indices: Vec<u32> = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
    let green_tex: [u8; 16] = [48, 135, 58, 255, 56, 150, 64, 255, 42, 122, 52, 255, 50, 140, 60, 255];
    engine.register_instanced_mesh("pine_tree".to_owned(), &verts, &indices, Some((&green_tex, 2, 2))).expect("prop mesh");

    let (lng, lat) = tile_space_to_lng_lat(15, 16382, 10896, 2048.0, 2048.0);
    let (lng_out, lat_out) = tile_space_to_lng_lat(15, 16382, 10896, 400.0, 400.0);
    let instances = vec![
        EndureInstanceInput { lng, lat, elev_m: 0.0, scale_xyz: [2.0, 2.0, 2.0], flags: ENDURE_FLAG_WIND_ENABLED, pick_id: 777, ..Default::default() },
        EndureInstanceInput { lng: lng_out, lat: lat_out, elev_m: 0.0, scale_xyz: [2.0, 2.0, 2.0], flags: ENDURE_FLAG_WIND_ENABLED, pick_id: 888, ..Default::default() },
    ];
    engine.set_instanced_batch("park_trees".to_owned(), "pine_tree".to_owned(), instances).expect("batch");

    engine.set_camera_position(lat, lng, 17.5, 0.0, 45.0_f64.to_radians()).expect("cam");
    engine.set_frame_time(Some(1.0));
    engine.set_endure_environment(EndureEnvironmentConfig { bloom_strength: 0.0, ssao_strength: 0.0, ..Default::default() });
    validated_frame(&mut engine);
    assert_eq!(engine.endure_drawn_instanced_prop_count(), 2);
    assert!(engine.has_ambient_animation(), "wind-swaying props trigger ambient animation");

    // Pick prop 777 at center.
    let pick = engine.pick_endure(160.0, 120.0).expect("prop pick");
    assert_eq!(pick.kind, EndurePickKind::InstancedProp);
    assert_eq!(pick.id, 777);

    // Load a synthetic model tile covering center (1000..3000) -> prop 777 suppressed live, prop 888 survives!
    let min = [1000.0f32, 1000.0, 0.0];
    let max = [3000.0f32, 3000.0, 500.0];
    let mut mt_verts = Vec::new();
    let corners = [[min[0], min[1], max[2]], [max[0], min[1], max[2]], [max[0], max[1], max[2]], [min[0], max[1], max[2]]];
    for pos in corners {
        let mut v = ModelTileVertex::new([0.0, 0.0, 1.0], 0, [0.5, 0.5]);
        v.place(pos, min, max);
        v.append_to(&mut mt_verts);
    }
    let mt_indices = vec![0u32, 1, 2, 0, 2, 3];
    let model = Model {
        id: "bm_test_stadium".to_owned(),
        latitude: lat,
        longitude: lng,
        altitude_meters: 0.0,
        replaced_buildings: vec![ReplacedBuilding { element: ModelTileElement::Way(123456), map_tile_zoom: 15 }],
        first_index: 0,
        index_count: mt_indices.len() as u32,
        first_vertex: 0,
        vertex_count: 4,
        bounds_minimum: min,
        bounds_maximum: max,
    };
    let mip0: Vec<u8> = (0..4).flat_map(|_| WALL_ASTC_BLOCK).collect();
    let mip1: Vec<u8> = WALL_ASTC_BLOCK.to_vec();
    let immt = ModelTile {
        zoom: 15,
        x: 16382,
        y: 10896,
        models: vec![model],
        bounds_minimum: min,
        bounds_maximum: max,
        vertices: mt_verts,
        indices: mt_indices,
        texture: Texture { width: 16, height: 16, block_edge: 8, layer_count: 1, levels: vec![vec![mip0], vec![mip1]] },
    }
    .serialized();
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    gz.write_all(&immt).expect("gz");
    let archive = pmtiles::write_archive(
        vec![pmtiles::WriterTile { z: 15, x: 16382, y: 10896, data: gz.finish().expect("gz finish") }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("pmtiles");
    let pmtiles_path = std::env::temp_dir().join(format!("endure_run2_prop_suppress_{}.pmtiles", std::process::id()));
    std::fs::write(&pmtiles_path, archive).expect("write pmtiles");

    engine.set_model_archive_url(Some(pmtiles_path.to_string_lossy().into_owned()));
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        validated_frame(&mut engine);
        if engine.model_tile_drawn_count() > 0 && !engine.active_model_footprints().is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    validated_frame(&mut engine);
    assert!(engine.model_tile_drawn_count() > 0);
    assert_eq!(engine.endure_drawn_instanced_prop_count(), 1, "interior prop suppressed by model footprint");
    assert!(engine.model_archive_replaced_osm_ids().contains(&123456));

    // Unload model archive -> both props restored immediately!
    engine.set_model_archive_url(None);
    validated_frame(&mut engine);
    assert_eq!(engine.endure_drawn_instanced_prop_count(), 2, "prop restored on model unload");
    let _ = std::fs::remove_file(&pmtiles_path);
}

#[test]
fn endure_run2_water_weather_overlays_and_post_bloom() {
    let Some(mut engine) = offscreen_engine(320, 240, &day_settings()) else { return };
    let tile = T { z: 15, x: 5269, y: 12708 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile);
    let tile_size_m = mercator_tile_size_meters(tile) as f32;
    let cx = tile_size_m * 0.5;
    let cy = tile_size_m * 0.5;

    // 1. Ground water pool (material 17.0) + matte pool coping (material 43.0), 10 floats/vertex.
    #[rustfmt::skip]
    let water_verts: Vec<f32> = vec![
        // Pool water (material_id = 17.0)
        cx - 25.0, cy - 15.0, 0.2,  0.0, 0.0, 1.0,  0.10, 0.62, 0.88, 17.0,
        cx + 25.0, cy - 15.0, 0.2,  0.0, 0.0, 1.0,  0.10, 0.62, 0.88, 17.0,
        cx + 25.0, cy + 15.0, 0.2,  0.0, 0.0, 1.0,  0.10, 0.62, 0.88, 17.0,
        cx - 25.0, cy + 15.0, 0.2,  0.0, 0.0, 1.0,  0.10, 0.62, 0.88, 17.0,
        // Pool coping border (matte branch material_id = 43.0)
        cx - 30.0, cy - 20.0, 0.1,  0.0, 0.0, 1.0,  0.88, 0.85, 0.78, 43.0,
        cx + 30.0, cy - 20.0, 0.1,  0.0, 0.0, 1.0,  0.88, 0.85, 0.78, 43.0,
        cx + 30.0, cy + 20.0, 0.1,  0.0, 0.0, 1.0,  0.88, 0.85, 0.78, 43.0,
        cx - 30.0, cy + 20.0, 0.1,  0.0, 0.0, 1.0,  0.88, 0.85, 0.78, 43.0,
    ];
    let water_indices: Vec<u32> = vec![4, 5, 6, 4, 6, 7, 0, 1, 2, 0, 2, 3];
    engine.upsert_ground_water_tile("15/5269/12708".to_owned(), sw_lat, sw_lng, &water_verts, &water_indices).expect("water");
    assert!(engine.building_and_water_gpu_bytes() > 0);
    assert!(engine.has_ambient_animation());

    // 2. Draped route + overlay volume + weather (rain + clouds + lightning) + bloom post-pass.
    let (center_lng, center_lat) = tile_space_to_lng_lat(15, 5269, 12708, 2048.0, 2048.0);
    engine.set_draped_routes(vec![EndureDrapedRoute {
        id: "gps-1".to_owned(),
        points: vec![[center_lng - 0.001, center_lat, 0.0], [center_lng, center_lat, 0.0], [center_lng + 0.001, center_lat + 0.0005, 0.0]],
        width_m: 6.0,
        color_rgba: [0.98, 0.35, 0.14, 0.95],
        active_progress: 0.75,
        elev_offset_m: 0.5,
    }]);
    engine.set_overlay_volumes(vec![EndureOverlayVolume {
        id: "aqi-1".to_owned(),
        kind: EndureOverlayVolumeKind::AqiColumn,
        ring_lng_lat: Vec::new(),
        center_lng_lat: [center_lng + 0.0006, center_lat + 0.0004],
        base_elev_m: 0.0,
        height_m: 35.0,
        radius_m: 12.0,
        color_rgba: [0.95, 0.55, 0.12, 0.45],
    }]);
    engine.set_weather_state(EndureWeatherConfig {
        precip_species: EndurePrecipSpecies::Rain,
        precip_intensity: 0.7,
        particle_count: 1200,
        cloud_cover: 0.65,
        cloud_altitude_m: 1400.0,
        lightning_flash: 0.4,
        lightning_bolts: vec![EndureLightningBolt::from_segments([EndureLightningSegment {
            start: [center_lng, center_lat, 900.0],
            end: [center_lng + 0.0002, center_lat, 0.0],
            intensity: 1.0,
        }])],
    });
    engine.set_endure_environment(EndureEnvironmentConfig { bloom_strength: 0.45, ssao_strength: 0.25, ..Default::default() });

    // 3. 2D pins + cluster + user location + 2D vector layer + raster overlay + MVT route overlay.
    let clusters = engine.cluster_points_2d(
        &[
            ClusterInputPoint { id: 1, lng: center_lng, lat: center_lat },
            ClusterInputPoint { id: 2, lng: center_lng + 0.0001, lat: center_lat },
        ],
        12.0,
        50.0,
        14.0,
    );
    assert_eq!(clusters.len(), 1);
    assert!(clusters[0].is_cluster);
    engine.set_pins_2d(vec![EndurePin2D { id: "pin-center".to_owned(), lng: center_lng, lat: center_lat, selected: true, ..Default::default() }]);
    engine.set_user_location(center_lng - 0.0004, center_lat - 0.0002, 20.0, Some(45.0), true);
    engine.set_geojson_polygons_2d("zones".to_owned(), vec![EndurePolygon2D {
        id: "zone-1".to_owned(),
        exterior: vec![
            [center_lng - 0.0008, center_lat - 0.0008],
            [center_lng + 0.0008, center_lat - 0.0008],
            [center_lng + 0.0008, center_lat + 0.0008],
            [center_lng - 0.0008, center_lat + 0.0008],
        ],
        holes: Vec::new(),
        fill_rgba: [0.2, 0.6, 0.9, 0.25],
        stroke_rgba: [0.1, 0.4, 0.8, 0.8],
        stroke_width_px: 2.0,
        z_order: 1,
    }]);
    engine.set_polylines_2d("zones".to_owned(), vec![EndurePolyline2D {
        id: "line-1".to_owned(),
        points: vec![[center_lng - 0.0005, center_lat], [center_lng + 0.0005, center_lat]],
        color_rgba: [1.0, 0.2, 0.2, 0.9],
        width_px: 4.0,
        casing_rgba: [1.0, 1.0, 1.0, 0.8],
        casing_width_px: 1.5,
        z_order: 2,
    }]);
    engine.set_circles_2d("zones".to_owned(), vec![EndureCircle2D {
        id: "circ-1".to_owned(),
        lng: center_lng + 0.0003,
        lat: center_lat - 0.0003,
        radius_px: 10.0,
        radius_m: 0.0,
        fill_rgba: [0.9, 0.8, 0.1, 0.8],
        stroke_rgba: [1.0, 1.0, 1.0, 1.0],
        stroke_px: 2.0,
        z_order: 3,
    }]);
    engine.set_raster_overlay("radar".to_owned(), String::new(), 10, 15, 0.5, 18.0, 20.0, true);
    let tile_rgba = [0u8, 180, 255, 128].repeat(4);
    engine.upsert_raster_overlay_tile_rgba("radar", 15, 5269, 12708, 2, 2, &tile_rgba).expect("raster tile");

    engine.set_mvt_route_overlay("mvt-routes".to_owned(), String::new(), "routes".to_owned(), 10, 15, true, vec![], vec!["route-42".to_owned()]);
    let pbf = build_minimal_mvt_route_tile();
    assert_eq!(engine.upsert_mvt_route_tile_bytes("mvt-routes", 15, 5269, 12708, &pbf).expect("mvt tile"), 1);

    engine.set_camera_position(center_lat, center_lng, 17.2, 0.0, 42.0_f64.to_radians()).expect("cam");
    engine.set_frame_time(Some(2.5));
    validated_frame(&mut engine);

    // Pin pick at center hits `pin-center` first.
    let pin_hit = engine.pick_pin_2d(160.0, 120.0).expect("pin hit");
    assert_eq!(pin_hit.id, "pin-center");
    assert_eq!(engine.pick_endure(160.0, 120.0).expect("pick").kind, EndurePickKind::Pin2D);

    // MVT route hit at center.
    let mvt_hits = engine.pick_mvt_routes(160.0, 120.0, 24.0);
    assert_eq!(mvt_hits.len(), 1);
    assert_eq!(mvt_hits[0].id, "route-42");

    // Remove pins & MVT routes -> water pick works!
    engine.set_pins_2d(Vec::new());
    engine.remove_mvt_route_overlay("mvt-routes");
    validated_frame(&mut engine);
    let water_pick = engine.pick_endure(160.0, 120.0).expect("water pick");
    assert_eq!(water_pick.kind, EndurePickKind::GroundWater);

    // Stats JSON + clear.
    let stats_json = engine.endure_gpu_stats_json();
    assert!(stats_json.contains("gpuMemoryBytes") && stats_json.contains("buildingAndWaterBytes"));
    engine.clear_endure_resources();
    assert!(!engine.has_ambient_animation());
}

#[test]
fn endure_run2_skinned_glb_avatar_bounds_skinning_and_projection() {
    let Some(mut engine) = offscreen_engine(320, 240, &day_settings()) else { return };
    let glb = build_skinned_avatar_glb();
    let (lat, lng) = (37.437559, -122.173195);

    assert!(engine.scene_model_local_bounds(42).is_none());
    engine.set_scene_model_from_glb(42, &glb, lng, lat, 0.0, 0.0, 0.0, 0.0, 4.0, true).expect("load avatar glb");

    let bounds = engine.scene_model_local_bounds(42).expect("avatar bounds");
    assert!((bounds.height_meters - 1.8).abs() < 1e-3, "expected 1.8m avatar height, got {}", bounds.height_meters);
    assert!(bounds.foot_offset_meters.abs() < 1e-3, "feet at y=0, got {}", bounds.foot_offset_meters);

    engine.set_camera_position(lat, lng, 18.5, 0.0, 50.0_f64.to_radians()).expect("cam");
    engine.set_frame_time(Some(1.0));
    let stats = validated_frame(&mut engine);
    assert_eq!(stats.scene_models_shown, 1);
    let rest_px = engine.read_pixels().expect("rest pixels");

    // Verify project_coordinate, project_coordinate_at_altitude, and unproject_point round-trip.
    let ground_pt = engine.project_coordinate(lng, lat).expect("project ground");
    let head_pt = engine.project_coordinate_at_altitude(lng, lat, 1.8 * 4.0).expect("project head");
    assert!(head_pt[1] < ground_pt[1] - 10.0, "altitude +7.2m must project higher on screen (smaller y): head={head_pt:?} ground={ground_pt:?}");
    let [unp_lng, unp_lat] = engine.unproject_point(ground_pt[0], ground_pt[1]).expect("unproject");
    assert!((unp_lng - lng).abs() < 1e-4 && (unp_lat - lat).abs() < 1e-4, "unproject mismatch: ({unp_lng}, {unp_lat})");

    // Deform joint 1 (torso) by +2.0m along X -> rendered pixels must change visibly!
    #[rustfmt::skip]
    let bent_joints: [f32; 32] = [
        1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0, 1.0,
        1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  2.0, 0.0, 0.0, 1.0,
    ];
    assert!(engine.update_scene_model(42, lng, lat, 0.0, 0.0, 0.0, 0.0, 4.0, true, Some(&bent_joints)));
    validated_frame(&mut engine);
    let bent_px = engine.read_pixels().expect("bent pixels");
    assert_ne!(rest_px, bent_px, "skinned joint deformation must visibly update rendered pixels");

    assert!(engine.set_scene_model_visible(42, false));
    assert_eq!(validated_frame(&mut engine).scene_models_shown, 0);
    assert!(engine.remove_scene_model(42));
    assert!(engine.scene_model_local_bounds(42).is_none());
}

#[test]
fn endure_run2_feature_id_ranges_hiding_and_engine_helpers() {
    // 1. Direct proof of `index_runs_combined` hiding Salesforce Tower OSM ID (431972186).
    let mut feature_id_ranges: BTreeMap<u64, Vec<IndexRun>> = BTreeMap::new();
    feature_id_ranges.insert(431972186, vec![(12, 36)]);
    let empty_models = std::collections::BTreeSet::new();
    let hidden_ids = std::collections::BTreeSet::from([431972186u64]);
    let kept = index_runs_combined(&BTreeMap::new(), &feature_id_ranges, 60, &empty_models, &hidden_ids).expect("should cut range");
    assert_eq!(kept, vec![(0, 12), (36, 60)]);

    // 2. Engine helpers: fit_bounds, camera_state_snapshot, presets, shadows, globe, suppression.
    let Some(mut engine) = offscreen_engine(320, 240, &day_settings()) else { return };
    engine.set_suppressed_building_ids(&[431972186]);
    engine.set_shadows_enabled(false);
    engine.set_globe_enabled(false);
    engine.set_endure_style_preset(EndureStylePreset::Dark);
    engine.fit_bounds(37.78, -122.41, 37.80, -122.39, 10.0, 10.0, 10.0, 10.0, 16.0, 0.0);
    let snap = engine.camera_state_snapshot();
    assert!((snap.position[0] - 37.79).abs() < 0.02);
    assert!((snap.position[1] - (-122.40)).abs() < 0.02);
    validated_frame(&mut engine);
}
