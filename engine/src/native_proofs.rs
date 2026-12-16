// Copyright (c) 2025-2026 Endure / ImmersiveMapAndroid.
// SPDX-License-Identifier: MIT

//! Android Native UniFFI Wrapper Proofs:
//! (A) Mountain View Fayette Park Grounding Proof (near z16.0 + far z14.5, 20 buildings + 10 props)
//!     exercising `ImmersiveMapEngine` FFI structs (`FfiEndureInstance`, `upsert_procedural_building_tile`,
//!     `upsert_kit_tile_instances`, `upsert_ground_water_tile`).
//! (B) Mountain View z15 Scripted Pick Proof (5 kit buildings + 3 archive/landmark models)
//!     exercising `ImmersiveMapEngine` FFI pick/upload path (`FfiEndureKitBuildingPickSpan`,
//!     `FfiEndurePickResult`, `project_coordinate_at_altitude`, `pick`).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use flate2::Compression as GzCompression;
use flate2::write::GzEncoder;
use map_frame::planner::T;
use map_geo::projection::{latitude_from_normalized_world_y, longitude_from_normalized_world_x};
use map_render::endure::geometry::mercator_tile_size_meters;
use map_render::{
    ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_KIT_TILE_INSTANCE_FLOATS, ENDURE_KIT_TILE_VERTEX_FLOATS,
    ENDURE_KIT_VERTEX_FLOATS, ENDURE_WATER_VERTEX_FLOATS, MapEngine, MapSettings,
    TileArchiveLocation, TileSettings,
};
use map_style_file::EndureStylePreset;
use model_tile::writer::{Model, ModelTile, Texture};
use model_tile::{ModelTileContents, ModelTileElement, ModelTileVertex, ReplacedBuilding};

use super::{
    Drawing, FfiEndureInstance, FfiEndureKitBuildingPickSpan, FfiEndurePickKind,
    ImmersiveMapEngine, LabelModifiers,
};

const ORANGE_ASTC_BLOCK: [u8; 16] = [
    0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x00, 0xF0, 0x00, 0x50, 0x00, 0x20, 0xFF, 0xFF,
];

fn mountain_view_fixtures_dir() -> PathBuf {
    let sibling = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../ImmersiveMapCore/crates/map-render/tests/fixtures/mountain_view");
    if sibling.is_dir() {
        return sibling;
    }
    panic!(
        "Mountain View fixtures directory not found at {}",
        sibling.display()
    );
}

struct LocalTileServer {
    base_url: String,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl LocalTileServer {
    fn start() -> Self {
        let dir = mountain_view_fixtures_dir();
        let pm_14 = Arc::new(std::fs::read(dir.join("pm_14_2634_6354.mvt")).expect("pm_14"));
        let pm_15_w = Arc::new(std::fs::read(dir.join("pm_15_5268_12708.mvt")).expect("pm_15_w"));
        let pm_15_e = Arc::new(std::fs::read(dir.join("pm_15_5269_12708.mvt")).expect("pm_15_e"));
        let dem_south = Arc::new(
            std::fs::read(dir.join("terrarium_14_2634_6354.png")).expect("dem_south"),
        );
        let dem_north = Arc::new(
            std::fs::read(dir.join("terrarium_14_2634_6353.png")).expect("dem_north"),
        );

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost tile server");
        listener.set_nonblocking(true).expect("nonblocking");
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();

        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                        let mut buf = [0u8; 2048];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let path = req
                            .lines()
                            .next()
                            .and_then(|line| line.split_whitespace().nth(1))
                            .unwrap_or("");
                        let (status, content_type, body): (&str, &str, &[u8]) = match path {
                            "/tiles/14/2634/6354.mvt" => ("200 OK", "application/x-protobuf", &pm_14),
                            "/tiles/15/5268/12708.mvt" => {
                                ("200 OK", "application/x-protobuf", &pm_15_w)
                            }
                            "/tiles/15/5269/12708.mvt" => {
                                ("200 OK", "application/x-protobuf", &pm_15_e)
                            }
                            "/terrain/14/2634/6354.png" => ("200 OK", "image/png", &dem_south),
                            "/terrain/14/2634/6353.png" => ("200 OK", "image/png", &dem_north),
                            _ => ("404 Not Found", "text/plain", b"not found"),
                        };
                        let header = format!(
                            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(body);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url: format!("http://127.0.0.1:{port}"),
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for LocalTileServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn make_mv_wrapper(width: u32, height: u32, server: &LocalTileServer) -> Arc<ImmersiveMapEngine> {
    let tiles = TileSettings {
        loader_threads: Some(2),
        ..TileSettings::new(None)
    };
    let mut settings = MapSettings::from_style_file(
        &map_style_file::endure_style_bytes(EndureStylePreset::Dark),
        "en",
    )
    .expect("EndureStylePreset::Dark settings");
    settings.tile_source = TileArchiveLocation::Addresses {
        template: format!("{}/tiles/{{z}}/{{x}}/{{y}}.mvt", server.base_url),
        max_zoom: 15,
    };
    settings.scene.trees.is_enabled = false;
    let file_labels = settings.labels.clone();
    let engine = pollster::block_on(MapEngine::offscreen(width, height, &tiles, &settings))
        .expect("offscreen MapEngine");
    Arc::new(ImmersiveMapEngine {
        drawing: Mutex::new(Drawing {
            engine,
            file_labels,
            label_modifiers: LabelModifiers::default(),
            tile_addresses_override: None,
        }),
    })
}

fn tile_sw_lat_lng(tile: T) -> (f64, f64) {
    let count = f64::from(1u32 << tile.z);
    let lat = latitude_from_normalized_world_y(f64::from(tile.y + 1) / count).to_degrees();
    let lng = longitude_from_normalized_world_x(f64::from(tile.x) / count).to_degrees();
    (lat, lng)
}

fn tile_local_metres_to_lng_lat(tile: T, east_m: f64, north_m: f64) -> (f64, f64) {
    let count = f64::from(1u32 << tile.z);
    let tile_size_m = mercator_tile_size_meters(tile);
    let u = east_m / tile_size_m;
    let v = 1.0 - north_m / tile_size_m;
    let norm_x = (f64::from(tile.x) + u) / count;
    let norm_y = (f64::from(tile.y) + v) / count;
    (
        longitude_from_normalized_world_x(norm_x).to_degrees(),
        latitude_from_normalized_world_y(norm_y).to_degrees(),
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

fn gzip_bytes(raw: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), GzCompression::default());
    encoder.write_all(raw).expect("gzip write");
    encoder.finish().expect("gzip finish")
}

struct BoxModelSpec<'a> {
    id: &'a str,
    min: [f32; 3],
    max: [f32; 3],
    altitude_meters: f32,
    replaced_buildings: Vec<ReplacedBuilding>,
}

fn build_multi_model_tile(z: u32, x: u32, y: u32, specs: &[BoxModelSpec<'_>]) -> Vec<u8> {
    assert!(!specs.is_empty());
    let mut tile_min = [f32::INFINITY; 3];
    let mut tile_max = [f32::NEG_INFINITY; 3];
    for s in specs {
        for axis in 0..3 {
            tile_min[axis] = tile_min[axis].min(s.min[axis]);
            tile_max[axis] = tile_max[axis].max(s.max[axis]);
        }
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut models = Vec::with_capacity(specs.len());

    let push_quad = |vertices: &mut Vec<u8>,
                     indices: &mut Vec<u32>,
                     corners: [[f32; 3]; 4],
                     normal: [f32; 3]| {
        let base = (vertices.len() / 16) as u32;
        let uvs = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
        for (pos, uv) in corners.iter().zip(uvs.iter()) {
            let mut v = ModelTileVertex::new(normal, 0, *uv);
            v.place(*pos, tile_min, tile_max);
            v.append_to(vertices);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    for s in specs {
        let first_vertex = (vertices.len() / 16) as u32;
        let first_index = indices.len() as u32;
        let [x0, y0, z0] = s.min;
        let [x1, y1, z1] = s.max;
        push_quad(
            &mut vertices,
            &mut indices,
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 0.0, 1.0],
        );
        push_quad(
            &mut vertices,
            &mut indices,
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
        );
        push_quad(
            &mut vertices,
            &mut indices,
            [[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]],
            [0.0, 1.0, 0.0],
        );
        push_quad(
            &mut vertices,
            &mut indices,
            [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
            [1.0, 0.0, 0.0],
        );
        push_quad(
            &mut vertices,
            &mut indices,
            [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]],
            [-1.0, 0.0, 0.0],
        );
        let vertex_count = (vertices.len() / 16) as u32 - first_vertex;
        let index_count = indices.len() as u32 - first_index;
        let (lng, lat) = tile_space_to_lng_lat(
            z,
            x,
            y,
            0.5 * (s.min[0] + s.max[0]),
            0.5 * (s.min[1] + s.max[1]),
        );
        models.push(Model {
            id: s.id.to_owned(),
            latitude: lat,
            longitude: lng,
            altitude_meters: s.altitude_meters,
            replaced_buildings: s.replaced_buildings.clone(),
            first_index,
            index_count,
            first_vertex,
            vertex_count,
            bounds_minimum: s.min,
            bounds_maximum: s.max,
        });
    }

    let mip0: Vec<u8> = (0..4).flat_map(|_| ORANGE_ASTC_BLOCK).collect();
    let mip1: Vec<u8> = ORANGE_ASTC_BLOCK.to_vec();
    ModelTile {
        zoom: z,
        x,
        y,
        models,
        bounds_minimum: tile_min,
        bounds_maximum: tile_max,
        vertices,
        indices,
        texture: Texture {
            width: 16,
            height: 16,
            block_edge: 8,
            layer_count: 1,
            levels: vec![vec![mip0], vec![mip1]],
        },
    }
    .serialized()
}

fn make_model_archive(z: u32, x: u32, y: u32, immt_bytes: &[u8]) -> Arc<[u8]> {
    let bytes = pmtiles::write_archive(
        vec![pmtiles::WriterTile {
            z: z as u8,
            x,
            y,
            data: gzip_bytes(immt_bytes),
        }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("write model archive");
    Arc::from(bytes)
}

fn build_procedural_buildings(tile: T, count: usize) -> (Vec<f32>, Vec<u32>, Vec<u32>, Vec<f32>) {
    let tile_size_m = mercator_tile_size_meters(tile) as f32;
    let mut verts = Vec::new();
    let mut opaque_idx = Vec::new();
    let mut contact_idx = Vec::new();
    let mut anchors = Vec::with_capacity(count * 6);

    let push_v = |verts: &mut Vec<f32>,
                  pos: [f32; 3],
                  normal: [f32; 3],
                  uv: [f32; 2],
                  wall_uv: [f32; 2],
                  seed_facade: [f32; 4]|
     -> u32 {
        let idx = (verts.len() / ENDURE_BUILDING_VERTEX_FLOATS) as u32;
        verts.extend_from_slice(&[
            pos[0], pos[1], pos[2],
            normal[0], normal[1], normal[2],
            uv[0], uv[1],
            wall_uv[0], wall_uv[1],
            seed_facade[0], seed_facade[1], seed_facade[2], seed_facade[3],
        ]);
        idx
    };

    for i in 0..count {
        let col = (i % 5) as f32;
        let row = (i / 5) as f32;
        let cx = (0.14 + col * 0.18) * tile_size_m;
        let cy = (0.20 + row * 0.45) * tile_size_m;
        let half = 12.0 + (i % 3) as f32 * 4.0;
        let min_x = cx - half;
        let max_x = cx + half;
        let min_y = cy - half;
        let max_y = cy + half;
        let h = 14.0 + (i as f32) * 1.5;
        let seed = 0.1 + (i as f32) * 0.037;
        let ord = i as f32;

        anchors.extend_from_slice(&[cx, cy, min_x, min_y, max_x, max_y]);

        let sf = [seed, 1.0, 3.2, ord];
        let v0 = push_v(&mut verts, [min_x, min_y, 0.0], [0.0, -1.0, 0.0], [0.5, 0.5], [0.0, 0.0], sf);
        let v1 = push_v(&mut verts, [max_x, min_y, 0.0], [0.0, -1.0, 0.0], [0.5, 0.5], [2.0 * half, 0.0], sf);
        let v2 = push_v(&mut verts, [max_x, min_y, h], [0.0, -1.0, 0.0], [0.5, 0.5], [2.0 * half, h], sf);
        let v3 = push_v(&mut verts, [min_x, min_y, h], [0.0, -1.0, 0.0], [0.5, 0.5], [0.0, h], sf);
        opaque_idx.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);

        let r0 = push_v(&mut verts, [min_x, min_y, h], [0.0, 0.0, 1.0], [0.5, 0.5], [-1.0, 0.0], sf);
        let r1 = push_v(&mut verts, [max_x, min_y, h], [0.0, 0.0, 1.0], [0.5, 0.5], [-1.0, 0.0], sf);
        let r2 = push_v(&mut verts, [max_x, max_y, h], [0.0, 0.0, 1.0], [0.5, 0.5], [-1.0, 0.0], sf);
        let r3 = push_v(&mut verts, [min_x, max_y, h], [0.0, 0.0, 1.0], [0.5, 0.5], [-1.0, 0.0], sf);
        opaque_idx.extend_from_slice(&[r0, r1, r2, r0, r2, r3]);

        let c0 = push_v(&mut verts, [min_x - 2.0, min_y - 2.0, 0.06], [0.0, 0.0, 1.0], [0.5, 0.5], [-2.0, 0.35], sf);
        let c1 = push_v(&mut verts, [max_x + 2.0, min_y - 2.0, 0.06], [0.0, 0.0, 1.0], [0.5, 0.5], [-2.0, 0.35], sf);
        let c2 = push_v(&mut verts, [max_x + 2.0, max_y + 2.0, 0.06], [0.0, 0.0, 1.0], [0.5, 0.5], [-2.0, 0.35], sf);
        let c3 = push_v(&mut verts, [min_x - 2.0, max_y + 2.0, 0.06], [0.0, 0.0, 1.0], [0.5, 0.5], [-2.0, 0.35], sf);
        contact_idx.extend_from_slice(&[c0, c1, c2, c0, c2, c3]);
    }

    (verts, opaque_idx, contact_idx, anchors)
}

fn wait_for_relief_and_models(
    wrapper: &ImmersiveMapEngine,
    expect_relief: bool,
    expect_models: bool,
) {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut sim_time = 1.0_f64;
    while Instant::now() < deadline {
        sim_time += 0.5;
        wrapper.engine().set_frame_time(Some(sim_time));
        assert!(wrapper.render() >= 0);
        let relief_ok = !expect_relief || wrapper.relief_revision() >= 1;
        let models_ok = !expect_models || wrapper.model_tile_drawn_count() >= 1;
        if relief_ok && models_ok && !wrapper.is_loading() {
            wrapper.engine().set_frame_time(Some(sim_time + 10.0));
            assert!(wrapper.render() >= 0);
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!(
        "timed out waiting for relief={expect_relief} (rev={}) models={expect_models} (drawn={})",
        wrapper.relief_revision(),
        wrapper.model_tile_drawn_count(),
    );
}

/// (A) Android Native Grounding Proof Row:
/// Mountain View Fayette Park, near (`z16.0`) + far (`z14.5`), 20 procedural buildings + 10 props
/// uploaded through `ImmersiveMapAndroid`'s own `ImmersiveMapEngine` FFI methods, verifying
/// `max |objectBaseZ - drawnGroundZ| <= 0.05 m` and zero floating gaps.
#[test]
fn android_native_mountain_view_grounding_proof() {
    let server = LocalTileServer::start();
    let wrapper = make_mv_wrapper(384, 384, &server);
    let backend = wrapper.backend_name();

    let lat = 37.40458;
    let lon = -122.11191;
    let pitch = 55.0_f64.to_radians();
    let bearing_south = 180.0_f64.to_radians();

    assert!(wrapper.set_camera_position(lat, lon, 16.0, bearing_south, pitch));
    wrapper.set_terrain_source(format!("{}/terrain/{{z}}/{{x}}/{{y}}.png", server.base_url), 14);
    wrapper.set_ground_relief_enabled(true);
    wrapper.set_shadows_enabled(true);

    // 1. Upload 20 procedural buildings (10 per z15 tile) through ImmersiveMapEngine FFI.
    let tile_w = T { z: 15, x: 5268, y: 12708 };
    let tile_e = T { z: 15, x: 5269, y: 12708 };
    for tile in [tile_w, tile_e] {
        let (sw_lat, sw_lng) = tile_sw_lat_lng(tile);
        let (verts, opaque_idx, contact_idx, anchors) = build_procedural_buildings(tile, 10);
        wrapper
            .upsert_procedural_building_tile(
                format!("{}/{}/{}", tile.z, tile.x, tile.y),
                sw_lat,
                sw_lng,
                verts,
                opaque_idx,
                contact_idx,
                64 * 1024 * 1024,
                anchors,
                vec![],
            )
            .expect("v2 procedural building tile upload");
    }

    // 2. Upload 10 relative-to-ground props through ImmersiveMapEngine FfiEndureInstance FFI.
    let prop_verts: Vec<f32> = vec![
        -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
         1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
         0.0,  1.0, 4.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0,
    ];
    assert_eq!(prop_verts.len(), ENDURE_KIT_VERTEX_FLOATS * 3);
    wrapper.register_instanced_mesh("mv-tree".to_owned(), prop_verts, vec![0, 1, 2], None, 0, 0);
    let mut props = Vec::with_capacity(10);
    for i in 0..10usize {
        props.push(FfiEndureInstance {
            lng: -122.1145 + (i as f64) * 0.0006,
            lat: 37.4018 + ((i % 4) as f64) * 0.0011,
            elev_m: if i == 8 { 0.5 } else { 0.0 },
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            scale_z: 1.0,
            tint_r: 0.25,
            tint_g: 0.65,
            tint_b: 0.30,
            flags: 0,
            pick_id: 100 + i as u64,
            relative_to_ground: true,
            clamp_sea_level: i == 9,
        });
    }
    wrapper.set_instanced_batch("mv-props".to_owned(), "mv-tree".to_owned(), props);

    // 3. Also upload a pack-building kit tile + ground water tile via FFI.
    let (sw_lat_w, sw_lng_w) = tile_sw_lat_lng(tile_w);
    wrapper.set_kit_palette_rgba("default".to_owned(), vec![180, 170, 160, 255], 1, 1);
    let kit_v: Vec<f32> = vec![
        -4.0, -4.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5,
         4.0, -4.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5,
         0.0,  4.0, 8.0, 0.0, 0.0, 1.0, 0.5, 0.5,
    ];
    assert_eq!(kit_v.len(), ENDURE_KIT_TILE_VERTEX_FLOATS * 3);
    wrapper.register_kit_module("house-a".to_owned(), "default".to_owned(), kit_v, vec![0, 1, 2], vec![]);
    let kit_inst: Vec<f32> = vec![
        1.0, 0.0, 0.0, 150.0,
        0.0, 1.0, 0.0, 200.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.42, 0.0, 0.0,
    ];
    assert_eq!(kit_inst.len(), ENDURE_KIT_TILE_INSTANCE_FLOATS);
    wrapper.upsert_kit_tile_instances(
        format!("{}/{}/{}", tile_w.z, tile_w.x, tile_w.y),
        sw_lat_w,
        sw_lng_w,
        kit_inst,
        r#"[{"moduleKey":"house-a","firstInstance":0,"instanceCount":1}]"#.to_owned(),
        vec![FfiEndureKitBuildingPickSpan {
            osm_id: 245_000_001,
            seed: 0.42,
            min_x: 146.0,
            min_y: 196.0,
            min_z: 0.0,
            max_x: 154.0,
            max_y: 204.0,
            max_z: 8.0,
        }],
    );

    let water_v: Vec<f32> = vec![
        40.0,  40.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 16.0,
        90.0,  40.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 16.0,
        65.0,  90.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 16.0,
    ];
    assert_eq!(water_v.len(), ENDURE_WATER_VERTEX_FLOATS * 3);
    wrapper.upsert_ground_water_tile(
        format!("{}/{}/{}", tile_w.z, tile_w.x, tile_w.y),
        sw_lat_w,
        sw_lng_w,
        water_v,
        vec![0, 1, 2],
    );

    wait_for_relief_and_models(&wrapper, true, false);

    println!();
    println!("### Android Native Grounding Proof (Mountain View Fayette Park, ImmersiveMapEngine FFI)");
    println!("| Platform / Backend | Camera | Buildings | Props | Elev Range | max_building_error_m | max_building_floating_gap_m | max_prop_error_m | max_error_m | Verdict |");
    println!("|--------------------|--------|-----------|-------|------------|----------------------|-----------------------------|------------------|-------------|---------|");

    for (cam_label, zoom) in [("near_z16.0", 16.0_f64), ("far_z14.5", 14.5_f64)] {
        assert!(wrapper.set_camera_position(lat, lon, zoom, bearing_south, pitch));
        assert!(wrapper.render() >= 0);
        let report = wrapper.engine().endure_debug_ground_contact_error();

        let min_elev = report
            .samples
            .iter()
            .map(|s| s.drawn_ground_m)
            .fold(f32::INFINITY, f32::min);
        let max_elev = report
            .samples
            .iter()
            .map(|s| s.drawn_ground_m)
            .fold(f32::NEG_INFINITY, f32::max);

        println!(
            "| Android Native ({backend}) | {cam_label} | {} | {} | {min_elev:.2}m..{max_elev:.2}m | {:.6} m | {:.6} m | {:.6} m | {:.6} m | PASS (<= 0.05 m) |",
            report.building_count,
            report.prop_count,
            report.max_building_error_m,
            report.max_building_floating_gap_m,
            report.max_prop_error_m,
            report.max_error_m,
        );

        assert_eq!(report.building_count, 20, "Android Native {cam_label}: expected 20 buildings");
        assert_eq!(report.prop_count, 10, "Android Native {cam_label}: expected 10 props");
        assert!(
            min_elev > 5.0 && max_elev < 100.0,
            "Android Native {cam_label}: expected Mountain View elevations, got [{min_elev}, {max_elev}]"
        );
        assert!(
            report.max_error_m <= 0.05,
            "Android Native {cam_label}: max |objectBaseZ - drawnGroundZ| = {} m > 0.05 m",
            report.max_error_m
        );
        assert!(
            report.max_building_floating_gap_m <= 1e-5,
            "Android Native {cam_label}: building floating gap = {} m",
            report.max_building_floating_gap_m
        );
    }
    println!();
}

/// (B) Android Native Scripted Pick Proof Table:
/// Mountain View z15 terrain relief, 5 kit buildings (via `FfiEndureKitBuildingPickSpan`) +
/// 3 archive/landmark models (`lmk_polygonia_gherkin_tower`, `photo_osm_way_836474103`,
/// `cc0_mv_civic_pavilion`), projected and picked via `ImmersiveMapEngine` FFI (`FfiEndurePickResult`).
#[test]
fn android_native_mountain_view_z15_scripted_pick_proof() {
    let server = LocalTileServer::start();
    let wrapper = make_mv_wrapper(512, 512, &server);
    let backend = wrapper.backend_name();

    wrapper.engine().set_frame_time(Some(10.0));
    wrapper.set_terrain_source(format!("{}/terrain/{{z}}/{{x}}/{{y}}.png", server.base_url), 14);
    wrapper.set_ground_relief_enabled(true);
    wrapper.engine().set_model_tile_use_astc(false);

    // 1. Upload 5 kit buildings inside Mountain View z15 tile 15/5269/12708 through ImmersiveMapEngine FFI.
    let tile15 = T { z: 15, x: 5269, y: 12708 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile15);

    wrapper.set_kit_palette_rgba("pick-pal".to_owned(), vec![190, 170, 150, 255], 1, 1);
    let kit_verts: Vec<f32> = vec![
        -10.0, -10.0, 14.0, 0.0, 0.0, 1.0, 0.5, 0.5,
         10.0, -10.0, 14.0, 0.0, 0.0, 1.0, 0.5, 0.5,
         10.0,  10.0, 14.0, 0.0, 0.0, 1.0, 0.5, 0.5,
        -10.0,  10.0, 14.0, 0.0, 0.0, 1.0, 0.5, 0.5,
    ];
    wrapper.register_kit_module(
        "mv-pack:office".to_owned(),
        "pick-pal".to_owned(),
        kit_verts,
        vec![0, 1, 2, 0, 2, 3],
        vec![],
    );

    struct KitTarget {
        label: &'static str,
        osm_id: u64,
        seed: f32,
        cx: f32,
        cy: f32,
        height_m: f32,
    }
    let kit_targets = [
        KitTarget { label: "Kit #1", osm_id: 245_100_001, seed: 0.11, cx: 195.0, cy: 270.0, height_m: 16.0 },
        KitTarget { label: "Kit #2", osm_id: 245_100_002, seed: 0.22, cx: 255.0, cy: 270.0, height_m: 20.0 },
        KitTarget { label: "Kit #3", osm_id: 245_100_003, seed: 0.33, cx: 315.0, cy: 270.0, height_m: 18.0 },
        KitTarget { label: "Kit #4", osm_id: 245_100_004, seed: 0.44, cx: 220.0, cy: 335.0, height_m: 22.0 },
        KitTarget { label: "Kit #5", osm_id: 245_100_005, seed: 0.55, cx: 290.0, cy: 335.0, height_m: 15.0 },
    ];

    let mut kit_instances = Vec::with_capacity(kit_targets.len() * ENDURE_KIT_TILE_INSTANCE_FLOATS);
    let mut kit_spans = Vec::with_capacity(kit_targets.len());
    for kt in &kit_targets {
        kit_instances.extend_from_slice(&[
            1.0, 0.0, 0.0, kt.cx,
            0.0, 1.0, 0.0, kt.cy,
            0.0, 0.0, 1.0, 0.0,
            0.0, kt.seed, 0.0, 0.0,
        ]);
        kit_spans.push(FfiEndureKitBuildingPickSpan {
            osm_id: kt.osm_id,
            seed: kt.seed,
            min_x: kt.cx - 14.0,
            min_y: kt.cy - 14.0,
            min_z: 0.0,
            max_x: kt.cx + 14.0,
            max_y: kt.cy + 14.0,
            max_z: kt.height_m,
        });
    }
    let ranges_json = format!(
        r#"[{{"moduleKey":"mv-pack:office","firstInstance":0,"instanceCount":{}}}]"#,
        kit_targets.len()
    );
    wrapper.upsert_kit_tile_instances(
        format!("{}/{}/{}", tile15.z, tile15.x, tile15.y),
        sw_lat,
        sw_lng,
        kit_instances,
        ranges_json,
        kit_spans,
    );

    // 2. Load 3 archive/landmark models inside Mountain View z14 tile 14/2634/6354.
    let (z14, x14, y14) = (14u32, 2634u32, 6354u32);
    let tile14_size_m = mercator_tile_size_meters(T { z: 14, x: x14 as i32, y: y14 as i32 });
    let units_per_m_14 = f64::from(ModelTileContents::TILE_EXTENT) / tile14_size_m;
    let model_specs = [
        BoxModelSpec {
            id: "lmk_polygonia_gherkin_tower",
            min: [2420.0, 2880.0, 0.0],
            max: [2500.0, 2960.0, (42.0 * units_per_m_14) as f32],
            altitude_meters: 0.0,
            replaced_buildings: vec![ReplacedBuilding {
                element: ModelTileElement::Way(910_000_001),
                map_tile_zoom: 15,
            }],
        },
        BoxModelSpec {
            id: "photo_osm_way_836474103",
            min: [2570.0, 2880.0, 0.0],
            max: [2650.0, 2960.0, (28.0 * units_per_m_14) as f32],
            altitude_meters: 0.0,
            replaced_buildings: Vec::new(),
        },
        BoxModelSpec {
            id: "cc0_mv_civic_pavilion",
            min: [2720.0, 2880.0, 0.0],
            max: [2800.0, 2960.0, (24.0 * units_per_m_14) as f32],
            altitude_meters: 0.0,
            replaced_buildings: Vec::new(),
        },
    ];
    let immt = build_multi_model_tile(z14, x14, y14, &model_specs);
    wrapper
        .engine()
        .set_model_archive_memory("mv-models", make_model_archive(z14, x14, y14, &immt));

    // Frame all 5 kit buildings + 3 archive/landmark models inside 512x512 at z16.0, pitch 40°.
    let (cam_lng, cam_lat) = tile_local_metres_to_lng_lat(tile15, 255.0, 345.0);
    assert!(wrapper.set_camera_position(cam_lat, cam_lng, 16.0, 0.0, 40.0_f64.to_radians()));
    wait_for_relief_and_models(&wrapper, true, true);

    println!();
    println!("### Android Native Scripted Pick Proof (Mountain View z15, ImmersiveMapEngine FFI, backend={backend})");
    println!("| # | Source | Expected ID | Picked kind | Picked osmId | Picked modelId | Picked landmarkSlug |");
    println!("|---|--------|-------------|-------------|--------------|----------------|---------------------|");

    let mut row = 1usize;

    for kt in &kit_targets {
        let (lng, lat) = tile_local_metres_to_lng_lat(tile15, f64::from(kt.cx), f64::from(kt.cy));
        let pt = wrapper
            .project_coordinate_at_altitude(lng, lat, f64::from(kt.height_m) * 0.5)
            .unwrap_or_else(|| panic!("project {}", kt.label));
        let hit = wrapper
            .pick(pt.x, pt.y)
            .unwrap_or_else(|| panic!("pick {} at ({:.1}, {:.1})", kt.label, pt.x, pt.y));
        println!(
            "| {row} | Kit building ({}) | {} | {:?} | {} | {} | {} |",
            kt.label,
            kt.osm_id,
            hit.kind,
            hit.id,
            if hit.model_id.is_empty() { "-" } else { &hit.model_id },
            if hit.landmark_slug.is_empty() { "-" } else { &hit.landmark_slug },
        );
        assert_eq!(hit.kind, FfiEndurePickKind::ProceduralBuilding, "{}", kt.label);
        assert_eq!(hit.id, kt.osm_id, "{}", kt.label);
        assert!((hit.seed - kt.seed).abs() < 1e-5, "{}", kt.label);
        assert!(hit.model_id.is_empty(), "{}", kt.label);
        assert!(hit.landmark_slug.is_empty(), "{}", kt.label);
        row += 1;
    }

    let expected_models: [(&str, &str, u64, &str); 3] = [
        ("Archive landmark", "lmk_polygonia_gherkin_tower", 910_000_001, "lmk_polygonia_gherkin_tower"),
        ("Archive photo OSM", "photo_osm_way_836474103", 836_474_103, ""),
        ("Archive CC0 model", "cc0_mv_civic_pavilion", 0, ""),
    ];
    for (spec, &(source_label, expected_model_id, expected_osm_id, expected_slug)) in
        model_specs.iter().zip(expected_models.iter())
    {
        let tx = 0.5 * (spec.min[0] + spec.max[0]);
        let ty = 0.5 * (spec.min[1] + spec.max[1]);
        let mid_h_m = f64::from(0.5 * (spec.min[2] + spec.max[2])) / units_per_m_14;
        let (lng, lat) = tile_space_to_lng_lat(z14, x14, y14, tx, ty);
        let pt = wrapper
            .project_coordinate_at_altitude(lng, lat, mid_h_m)
            .unwrap_or_else(|| panic!("project {expected_model_id}"));
        let hit = wrapper
            .pick(pt.x, pt.y)
            .unwrap_or_else(|| panic!("pick {expected_model_id} at ({:.1}, {:.1})", pt.x, pt.y));
        println!(
            "| {row} | {source_label} | {expected_model_id} (osm={expected_osm_id}) | {:?} | {} | {} | {} |",
            hit.kind,
            hit.id,
            if hit.model_id.is_empty() { "-" } else { &hit.model_id },
            if hit.landmark_slug.is_empty() { "-" } else { &hit.landmark_slug },
        );
        assert_eq!(hit.kind, FfiEndurePickKind::ProceduralBuilding, "{expected_model_id}");
        assert_eq!(hit.id, expected_osm_id, "{expected_model_id}");
        assert_eq!(hit.seed, 0.0, "{expected_model_id}");
        assert_eq!(hit.model_id, expected_model_id, "{expected_model_id}");
        assert_eq!(hit.landmark_slug, expected_slug, "{expected_model_id}");
        row += 1;
    }
    println!();
}

/// (C) Android Native Nearest-Hit Tap Picking Proof (`ImmersiveMapCore` commit `e222c2f5`+):
/// Verifies through `ImmersiveMapEngine` FFI that 3D tap picking compares true ray distance `t`:
/// - Case 1: Prop BEHIND procedural building -> building wins!
/// - Case 2: Prop IN FRONT OF procedural building -> prop wins!
#[test]
fn android_native_nearest_hit_tap_picking_proof() {
    let tiles = TileSettings::new(None);
    let mut settings = MapSettings::from_style_file(
        &map_style_file::endure_style_bytes(EndureStylePreset::Dark),
        "en",
    )
    .expect("Dark settings");
    settings.tile_source = TileArchiveLocation::File(PathBuf::from("/nonexistent.pmtiles"));
    settings.scene.trees.is_enabled = false;
    let file_labels = settings.labels.clone();
    let engine = pollster::block_on(MapEngine::offscreen(384, 384, &tiles, &settings))
        .expect("offscreen MapEngine");
    let wrapper = Arc::new(ImmersiveMapEngine {
        drawing: Mutex::new(Drawing {
            engine,
            file_labels,
            label_modifiers: LabelModifiers::default(),
            tile_addresses_override: None,
        }),
    });

    // Camera pitched at 50° looking North (`bearing = 0`) at Fayette Arms (`37.40458, -122.11191`).
    // Camera eye is SOUTH of target, looking NORTH -> smaller lat = closer to camera (in front),
    // larger lat = farther from camera (behind).
    let lat = 37.40458;
    let lng = -122.11191;
    assert!(wrapper.set_camera_position(lat, lng, 17.5, 0.0, 50.0_f64.to_radians()));

    // Place a 20m x 20m x 30m procedural building centered at `(lng, lat)`.
    let push_b = |v: &mut Vec<f32>, x: f32, y: f32, z: f32, nx: f32, ny: f32, nz: f32| -> u32 {
        let idx = (v.len() / ENDURE_BUILDING_VERTEX_FLOATS) as u32;
        v.extend_from_slice(&[x, y, z, nx, ny, nz, 0.5, 0.5, 0.0, 0.0, 0.777, 1.0, 3.0, 0.0]);
        idx
    };
    let mut b_verts = Vec::new();
    let mut b_idx = Vec::new();
    // South wall (facing camera) + Roof
    let s0 = push_b(&mut b_verts, -10.0, -10.0, 0.0, 0.0, -1.0, 0.0);
    let s1 = push_b(&mut b_verts,  10.0, -10.0, 0.0, 0.0, -1.0, 0.0);
    let s2 = push_b(&mut b_verts,  10.0, -10.0, 30.0, 0.0, -1.0, 0.0);
    let s3 = push_b(&mut b_verts, -10.0, -10.0, 30.0, 0.0, -1.0, 0.0);
    b_idx.extend_from_slice(&[s0, s1, s2, s0, s2, s3]);
    let r0 = push_b(&mut b_verts, -10.0, -10.0, 30.0, 0.0, 0.0, 1.0);
    let r1 = push_b(&mut b_verts,  10.0, -10.0, 30.0, 0.0, 0.0, 1.0);
    let r2 = push_b(&mut b_verts,  10.0,  10.0, 30.0, 0.0, 0.0, 1.0);
    let r3 = push_b(&mut b_verts, -10.0,  10.0, 30.0, 0.0, 0.0, 1.0);
    b_idx.extend_from_slice(&[r0, r1, r2, r0, r2, r3]);
    wrapper
        .upsert_procedural_building_tile(
            "fayette-bldg".to_owned(),
            lat,
            lng,
            b_verts,
            b_idx,
            vec![],
            64 * 1024 * 1024,
            vec![],
            vec![FfiEndureKitBuildingPickSpan {
                osm_id: 777_000_001,
                seed: 0.777,
                min_x: -10.0,
                min_y: -10.0,
                min_z: 0.0,
                max_x: 10.0,
                max_y: 10.0,
                max_z: 30.0,
            }],
        )
        .expect("v2 procedural building tile upload");

    // Register a 6m x 6m x 22m prop mesh.
    let prop_verts: Vec<f32> = vec![
        -3.0, -3.0,  0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
         3.0, -3.0,  0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
         3.0,  3.0, 22.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0,
        -3.0,  3.0, 22.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
    ];
    wrapper.register_instanced_mesh(
        "kiosk".to_owned(),
        prop_verts,
        vec![0, 1, 2, 0, 2, 3],
        None,
        0,
        0,
    );

    // Helper: 1 degree latitude ≈ 111,320 m -> 18 m ≈ 0.0001617 deg.
    let dlat_18m = 18.0 / 111_320.0;

    // Case 1: Prop BEHIND building (north of building by 18 m, occluded along camera ray).
    wrapper.set_instanced_batch(
        "props-test".to_owned(),
        "kiosk".to_owned(),
        vec![FfiEndureInstance {
            lng,
            lat: lat + dlat_18m,
            elev_m: 0.0,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            scale_z: 1.0,
            tint_r: 1.0,
            tint_g: 1.0,
            tint_b: 1.0,
            flags: 0,
            pick_id: 9001,
            relative_to_ground: false,
            clamp_sea_level: false,
        }],
    );
    assert!(wrapper.render() >= 0);
    // Tap the building's south-face midpoint (projected at altitude 12 m on building center):
    // ray hits building south face FIRST, then continues into the prop behind it.
    let tap_behind = wrapper
        .project_coordinate_at_altitude(lng, lat + dlat_18m, 4.0)
        .expect("project behind prop");
    let hit_behind = wrapper
        .pick(tap_behind.x, tap_behind.y)
        .expect("pick hit for prop behind building");
    println!(
        "Android Nearest-Hit Case 1 (prop behind building): kind={:?}, seed={:.3}, id={}, dist={:.2} m",
        hit_behind.kind, hit_behind.seed, hit_behind.id, hit_behind.distance_m
    );
    assert_eq!(
        hit_behind.kind,
        FfiEndurePickKind::ProceduralBuilding,
        "prop behind building must lose to building"
    );

    // Case 2: Prop IN FRONT OF building (south of building by 18 m, closer to camera eye).
    wrapper.set_instanced_batch(
        "props-test".to_owned(),
        "kiosk".to_owned(),
        vec![FfiEndureInstance {
            lng,
            lat: lat - dlat_18m,
            elev_m: 0.0,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            scale_z: 1.0,
            tint_r: 1.0,
            tint_g: 1.0,
            tint_b: 1.0,
            flags: 0,
            pick_id: 9002,
            relative_to_ground: false,
            clamp_sea_level: false,
        }],
    );
    assert!(wrapper.render() >= 0);
    let tap_front = wrapper
        .project_coordinate_at_altitude(lng, lat - dlat_18m, 10.0)
        .expect("project front prop");
    let hit_front = wrapper
        .pick(tap_front.x, tap_front.y)
        .expect("pick hit for prop in front of building");
    println!(
        "Android Nearest-Hit Case 2 (prop in front of building): kind={:?}, id={}, dist={:.2} m",
        hit_front.kind, hit_front.id, hit_front.distance_m
    );
    assert_eq!(
        hit_front.kind,
        FfiEndurePickKind::InstancedProp,
        "prop in front of building must win"
    );
    assert_eq!(hit_front.id, 9002);
}

/// (D) Android Native Render-on-Demand (30 s idle at Fayette Arms) + Lifecycle Detach/Reattach
/// + 10x Create/Destroy GPU Memory Counter Proof through `ImmersiveMapEngine` FFI.
#[test]
fn android_native_render_on_demand_lifecycle_and_10x_memory_proof() {
    use map_render::{
        ENDURE_FLAG_WIND_ENABLED, RenderDemandInputs, RenderDemandPolicy, RenderDemandTier,
    };
    use super::{FfiEndurePrecipSpecies, FfiEndureWeather};

    let make_engine = || {
        let tiles = TileSettings::new(None);
        let mut settings = MapSettings::from_style_file(
            &map_style_file::endure_style_bytes(EndureStylePreset::Dark),
            "en",
        )
        .expect("Dark settings");
        settings.tile_source = TileArchiveLocation::File(PathBuf::from("/nonexistent.pmtiles"));
        settings.scene.trees.is_enabled = false;
        let file_labels = settings.labels.clone();
        let engine = pollster::block_on(MapEngine::offscreen(256, 256, &tiles, &settings))
            .expect("offscreen MapEngine");
        Arc::new(ImmersiveMapEngine {
            drawing: Mutex::new(Drawing {
                engine,
                file_labels,
                label_modifiers: LabelModifiers::default(),
                tile_addresses_override: None,
            }),
        })
    };

    let seed_fayette = |wrapper: &ImmersiveMapEngine| {
        let lat = 37.40458;
        let lng = -122.11191;
        assert!(wrapper.set_camera_position(lat, lng, 16.0, 180.0_f64.to_radians(), 55.0_f64.to_radians()));
        wrapper.set_procedural_building_textures(
            vec![190u8; 16 * 16 * 4],
            16,
            16,
            vec![210u8; 32 * 32 * 4],
            32,
            32,
        );
        let tile = T { z: 15, x: 5269, y: 12708 };
        let (sw_lat, sw_lng) = tile_sw_lat_lng(tile);
        let (verts, opaque_idx, contact_idx, anchors) = build_procedural_buildings(tile, 4);
        wrapper
            .upsert_procedural_building_tile(
                "15/5269/12708".to_owned(),
                sw_lat,
                sw_lng,
                verts,
                opaque_idx,
                contact_idx,
                64 * 1024 * 1024,
                anchors,
                vec![],
            )
            .expect("v2 procedural building tile upload");
        wrapper.set_kit_palette_rgba("mv-pack".to_owned(), vec![180u8; 16 * 16 * 4], 16, 16);
        wrapper.register_kit_module(
            "mv-pack:roof".to_owned(),
            "mv-pack".to_owned(),
            vec![
                -4.0, -4.0, 0.0, 0.0, 0.0, 1.0, 0.25, 0.25,
                 4.0, -4.0, 0.0, 0.0, 0.0, 1.0, 0.75, 0.25,
                 0.0,  4.0, 8.0, 0.0, 0.0, 1.0, 0.50, 0.75,
            ],
            vec![0, 1, 2],
            vec![],
        );
        wrapper.upsert_kit_tile_instances(
            "15/5269/12708".to_owned(),
            sw_lat,
            sw_lng,
            vec![
                1.0, 0.0, 0.0, 40.0,
                0.0, 1.0, 0.0, 30.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.33, 0.0, 0.0,
            ],
            r#"[{"moduleKey":"mv-pack:roof","firstInstance":0,"instanceCount":1}]"#.to_owned(),
            vec![],
        );
        wrapper.register_instanced_mesh(
            "mv-tree".to_owned(),
            vec![
                -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                 1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
                 0.0,  1.0, 4.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0,
            ],
            vec![0, 1, 2],
            Some(vec![80u8, 160, 80, 255].repeat(16)),
            4,
            4,
        );
        wrapper.set_instanced_batch(
            "mv-trees".to_owned(),
            "mv-tree".to_owned(),
            vec![FfiEndureInstance {
                lng,
                lat,
                elev_m: 0.0,
                yaw_rad: 0.0,
                pitch_rad: 0.0,
                roll_rad: 0.0,
                scale_x: 1.0,
                scale_y: 1.0,
                scale_z: 1.0,
                tint_r: 1.0,
                tint_g: 1.0,
                tint_b: 1.0,
                flags: ENDURE_FLAG_WIND_ENABLED,
                pick_id: 5001,
                relative_to_ground: false,
                clamp_sea_level: false,
            }],
        );
        wrapper.upsert_ground_water_tile(
            "15/5269/12708".to_owned(),
            sw_lat,
            sw_lng,
            vec![
                40.0, 40.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 44.0,
                90.0, 40.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 44.0,
                65.0, 90.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 44.0,
            ],
            vec![0, 1, 2],
        );
        wrapper.set_weather_state(FfiEndureWeather {
            precip_species: FfiEndurePrecipSpecies::None,
            precip_intensity: 0.0,
            particle_count: 0,
            cloud_cover: 0.25,
            cloud_altitude_m: 1800.0,
            lightning_flash: 0.0,
            lightning_bolts: vec![],
        });
    };

    // Part 1: 30 s idle at Fayette Arms (Before vs After) + Lifecycle surface detach/reattach
    let wrapper = make_engine();
    seed_fayette(&wrapper);
    wrapper.engine().set_frame_time(Some(0.0));
    assert!(wrapper.render() >= 0);
    let base_frames = wrapper.frame_count();
    assert!(wrapper.has_ambient_animation());
    assert!(wrapper.needs_continuous_redraw());

    let dt = 1.0 / 60.0;
    let before_total = (0..1800u32)
        .filter(|_| wrapper.needs_continuous_redraw())
        .count() as u32;
    assert_eq!(before_total, 1800);

    let mut policy = RenderDemandPolicy::new(0.0);
    let ambient = RenderDemandInputs {
        has_ambient_effects: wrapper.has_ambient_animation(),
        ..Default::default()
    };
    let _ = policy.schedule_after_render(-0.05, ambient);
    let mut after_0_10 = 0u32;
    let mut after_10_30 = 0u32;
    for tick in 0..1800u32 {
        let t = f64::from(tick) * dt;
        let decision = policy.evaluate(t, ambient);
        if decision.should_render_now {
            wrapper.engine().set_frame_time(Some(t));
            assert!(wrapper.render() >= 0);
            if t < 10.0 - 1e-6 {
                after_0_10 += 1;
            } else {
                after_10_30 += 1;
            }
        }
    }
    let after_total = after_0_10 + after_10_30;
    assert_eq!(wrapper.frame_count() - base_frames, u64::from(after_total));
    assert_eq!(after_0_10, 200);
    assert_eq!(after_10_30, 0);
    assert_eq!(policy.tier(), RenderDemandTier::Paused);

    // Lifecycle check: detach_surface() (onPause / surfaceDestroyed) -> ZERO GPU frames!
    let pre_detach = wrapper.frame_count();
    assert!(wrapper.detach_surface());
    assert!(!wrapper.is_surface_attached());
    for _ in 0..30 {
        assert_eq!(wrapper.render(), 0);
    }
    assert_eq!(wrapper.frame_count(), pre_detach, "0 GPU frames while surface detached");

    // Re-attach (surfaceCreated / onResume) -> rendering resumes cleanly!
    wrapper.engine().attach_offscreen_texture(256, 256);
    assert!(wrapper.is_surface_attached());
    assert!(wrapper.render() >= 0);
    assert_eq!(wrapper.frame_count(), pre_detach + 1);

    println!();
    println!("### Android Native 30 s Idle Render-on-Demand & Lifecycle Proof (Fayette Arms)");
    println!(
        "Before: {} frames ({:.2} fps avg, 60.00 fps post-10 s) | After: {} frames in 0..10 s + {} frames in 10..30 s = {} total ({:.2} fps avg, {:.2} fps post-10 s) | Detached GPU frames: 0",
        before_total,
        f64::from(before_total) / 30.0,
        after_0_10,
        after_10_30,
        after_total,
        f64::from(after_total) / 30.0,
        f64::from(after_10_30) / 20.0,
    );
    drop(wrapper);

    // Part 2: 10x Create/Destroy Cycle through Android ImmersiveMapEngine wrapper
    println!("### Android Native 10x Create/Destroy GPU Memory Counter Check");
    println!("| Cycle | gpuMemoryBytes | bufferCount | textureCount | tileCount | frameCount | After Destroy Bytes | After Destroy Buffers | After Destroy Textures |");
    println!("|-------|----------------|-------------|--------------|-----------|------------|---------------------|-----------------------|------------------------|");
    for cycle in 1..=10u32 {
        let eng = make_engine();
        let counters = eng.engine().endure_alloc_counters();
        seed_fayette(&eng);
        assert!(eng.render() >= 0);
        let stats_json: serde_json::Value =
            serde_json::from_str(&eng.get_endure_gpu_stats_json()).expect("valid stats json");
        let gpu_bytes = stats_json["gpuMemoryBytes"].as_u64().unwrap();
        let buf_count = stats_json["bufferCount"].as_u64().unwrap();
        let tex_count = stats_json["textureCount"].as_u64().unwrap();
        let tile_count = stats_json["tileCount"].as_u64().unwrap();
        let frame_count = stats_json["frameCount"].as_u64().unwrap();
        assert!(gpu_bytes > 0 && buf_count > 0 && tex_count > 0 && tile_count >= 3);
        assert_eq!(frame_count, 1);

        drop(eng);
        let after = counters.snapshot();
        println!(
            "| {cycle}/10 | {gpu_bytes} | {buf_count} | {tex_count} | {tile_count} | {frame_count} | {} | {} | {} |",
            after.bytes, after.buffer_count, after.texture_count
        );
        assert_eq!(after.bytes, 0, "cycle {cycle}: leaked GPU bytes");
        assert_eq!(after.buffer_count, 0, "cycle {cycle}: leaked GPU buffers");
        assert_eq!(after.texture_count, 0, "cycle {cycle}: leaked GPU textures");
    }
    println!();
}

/// (E) Android Native Task 6a & 6b Proof:
/// - Rejects legacy v1 (12-float) procedural building buffers loudly via `MapEngineError::BuildingTile`
///   (both non-multiple-of-14 lengths and adversarial `lcm(12, 14) = 84` float lengths with out-of-bounds indices).
/// - Verifies non-zero `osmId` picking parity across ALL building sources via `ImmersiveMapEngine::pick`:
///   procedural building (with spans), kit building (with spans), `bm_` archive model (geo-span fallback),
///   ImmersiveMap (`osm_way_*`) archive model, `lmk_` landmark archive model, and `photo_` archive model.
#[test]
fn android_native_v1_rejection_and_osmid_parity_proof() {
    use super::MapEngineError;

    let tiles = TileSettings::new(None);
    let mut settings = MapSettings::from_style_file(
        &map_style_file::endure_style_bytes(EndureStylePreset::Dark),
        "en",
    )
    .expect("Dark settings");
    settings.tile_source = TileArchiveLocation::File(PathBuf::from("/nonexistent.pmtiles"));
    settings.scene.trees.is_enabled = false;
    let file_labels = settings.labels.clone();
    let engine = pollster::block_on(MapEngine::offscreen(512, 512, &tiles, &settings))
        .expect("offscreen MapEngine");
    let wrapper = Arc::new(ImmersiveMapEngine {
        drawing: Mutex::new(Drawing {
            engine,
            file_labels,
            label_modifiers: LabelModifiers::default(),
            tile_addresses_override: None,
        }),
    });

    let tile15 = T { z: 15, x: 5269, y: 12708 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile15);
    let tile15_size_m = mercator_tile_size_meters(tile15);

    // 1a. Legacy v1 12-float buffer (4 verts = 48 floats) must fail loudly with MapEngineError::BuildingTile.
    let v1_4_err = wrapper
        .upsert_procedural_building_tile(
            "15/5269/12708".to_owned(),
            sw_lat,
            sw_lng,
            vec![0.0f32; 4 * 12],
            vec![0, 1, 2, 0, 2, 3],
            vec![],
            32 * 1024 * 1024,
            vec![],
            vec![],
        )
        .expect_err("legacy v1 12-float buffer must fail loudly");
    match &v1_4_err {
        MapEngineError::BuildingTile { reason } => {
            assert!(
                reason.contains("v1") && reason.contains("14"),
                "unexpected v1 rejection message: {reason}"
            );
        }
        other => panic!("expected MapEngineError::BuildingTile, got {other:?}"),
    }

    // 1b. Adversarial v1 12-float buffer (7 verts = 84 floats = lcm(12, 14), index 6 out of bounds for 6 v2 verts).
    let v1_lcm_err = wrapper
        .upsert_procedural_building_tile(
            "15/5269/12708".to_owned(),
            sw_lat,
            sw_lng,
            vec![0.0f32; 7 * 12],
            vec![0, 1, 6],
            vec![],
            32 * 1024 * 1024,
            vec![],
            vec![],
        )
        .expect_err("adversarial lcm(12, 14) v1 buffer must fail loudly");
    match &v1_lcm_err {
        MapEngineError::BuildingTile { reason } => {
            assert!(
                reason.contains("out of bounds") && reason.contains("v1"),
                "unexpected adversarial v1 rejection message: {reason}"
            );
        }
        other => panic!("expected MapEngineError::BuildingTile, got {other:?}"),
    }

    // 2. Valid v2 14-float procedural building tile with 2 buildings:
    //    - Procedural building #1 at (180, 240): picked directly -> osmId 601_000_001
    //    - Procedural building #2 at (260, 240): covered by a slug `bm_mv_brick_depot` archive model
    //      with empty replaced_buildings -> archive model resolves osmId 601_000_002 via geo-span fallback!
    let pv = |x: f32, y: f32, z: f32, seed: f32, ord: f32| -> [f32; ENDURE_BUILDING_VERTEX_FLOATS] {
        [x, y, z, 0.0, 0.0, 1.0, 0.5, 0.5, -1.0, 0.0, seed, 1.0, 4.0, ord]
    };
    let mut p_verts = Vec::new();
    let mut p_idx = Vec::new();
    let mut push_proc_roof = |cx: f32, cy: f32, h: f32, seed: f32, ord: f32| {
        let base = (p_verts.len() / ENDURE_BUILDING_VERTEX_FLOATS) as u32;
        p_verts.extend_from_slice(&pv(cx - 18.0, cy - 18.0, h, seed, ord));
        p_verts.extend_from_slice(&pv(cx + 18.0, cy - 18.0, h, seed, ord));
        p_verts.extend_from_slice(&pv(cx + 18.0, cy + 18.0, h, seed, ord));
        p_verts.extend_from_slice(&pv(cx - 18.0, cy + 18.0, h, seed, ord));
        p_idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    push_proc_roof(180.0, 240.0, 18.0, 0.3131, 0.0);
    push_proc_roof(260.0, 240.0, 14.0, 0.4242, 1.0);
    let proc_spans = vec![
        FfiEndureKitBuildingPickSpan {
            osm_id: 601_000_001,
            seed: 0.3131,
            min_x: 162.0,
            min_y: 222.0,
            min_z: 0.0,
            max_x: 198.0,
            max_y: 258.0,
            max_z: 18.0,
        },
        FfiEndureKitBuildingPickSpan {
            osm_id: 601_000_002,
            seed: 0.4242,
            min_x: 242.0,
            min_y: 222.0,
            min_z: 0.0,
            max_x: 278.0,
            max_y: 258.0,
            max_z: 14.0,
        },
    ];
    wrapper
        .upsert_procedural_building_tile(
            "15/5269/12708".to_owned(),
            sw_lat,
            sw_lng,
            p_verts,
            p_idx,
            vec![],
            32 * 1024 * 1024,
            vec![],
            proc_spans,
        )
        .expect("valid v2 procedural building tile with spans uploads");

    // 3. Kit building at (340, 240) -> osmId 602_000_001
    wrapper.set_kit_palette_rgba("parity-pal".to_owned(), vec![180, 160, 140, 255], 1, 1);
    let kit_v: Vec<f32> = vec![
        -12.0, -12.0, 16.0, 0.0, 0.0, 1.0, 0.5, 0.5,
         12.0, -12.0, 16.0, 0.0, 0.0, 1.0, 0.5, 0.5,
         12.0,  12.0, 16.0, 0.0, 0.0, 1.0, 0.5, 0.5,
        -12.0,  12.0, 16.0, 0.0, 0.0, 1.0, 0.5, 0.5,
    ];
    wrapper.register_kit_module("parity:kit".to_owned(), "parity-pal".to_owned(), kit_v, vec![0, 1, 2, 0, 2, 3], vec![]);
    wrapper.upsert_kit_tile_instances(
        "15/5269/12708".to_owned(),
        sw_lat,
        sw_lng,
        vec![
            1.0, 0.0, 0.0, 340.0,
            0.0, 1.0, 0.0, 240.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.5353, 0.0, 0.0,
        ],
        r#"[{"moduleKey":"parity:kit","firstInstance":0,"instanceCount":1}]"#.to_owned(),
        vec![FfiEndureKitBuildingPickSpan {
            osm_id: 602_000_001,
            seed: 0.5353,
            min_x: 324.0,
            min_y: 224.0,
            min_z: 0.0,
            max_x: 356.0,
            max_y: 256.0,
            max_z: 16.0,
        }],
    );

    // 4. Archive models inside z14 tile 14/2634/6354 (tile 15/5269/12708 is the NE quadrant: tx, ty in [2048, 4096]):
    //    - `bm_mv_brick_depot` (empty replaced_buildings, sits over procedural span #2 -> resolves 601_000_002)
    //    - `osm_way_603000001` (ImmersiveMap model ID -> resolves 603_000_001)
    //    - `lmk_mv_clocktower` (replaced_buildings Way 604_000_001 -> resolves 604_000_001 + landmark_slug)
    //    - `photo_osm_way_605000001` (photo_ model ID -> resolves 605_000_001)
    let (z14, x14, y14) = (14u32, 2634u32, 6354u32);
    let tile14_size_m = mercator_tile_size_meters(T { z: 14, x: x14 as i32, y: y14 as i32 });
    let units_per_m_14 = f64::from(ModelTileContents::TILE_EXTENT) / tile14_size_m;
    let to_z14_xy = |east_m: f64, north_m: f64| -> (f32, f32) {
        let tx = 2048.0 + (east_m / tile15_size_m) * 2048.0;
        let ty = 2048.0 + (north_m / tile15_size_m) * 2048.0;
        (tx as f32, ty as f32)
    };
    let make_box = |id: &'static str, cx_m: f64, cy_m: f64, h_m: f64, rb: Vec<ReplacedBuilding>| {
        let (tx, ty) = to_z14_xy(cx_m, cy_m);
        let half = (16.0 * units_per_m_14) as f32;
        BoxModelSpec {
            id,
            min: [tx - half, ty - half, 0.0],
            max: [tx + half, ty + half, (h_m * units_per_m_14) as f32],
            altitude_meters: 0.0,
            replaced_buildings: rb,
        }
    };
    let archive_specs = [
        make_box("bm_mv_brick_depot", 260.0, 240.0, 32.0, Vec::new()),
        make_box("osm_way_603000001", 180.0, 340.0, 30.0, Vec::new()),
        make_box(
            "lmk_mv_clocktower",
            260.0,
            340.0,
            40.0,
            vec![ReplacedBuilding {
                element: ModelTileElement::Way(604_000_001),
                map_tile_zoom: 15,
            }],
        ),
        make_box("photo_osm_way_605000001", 340.0, 340.0, 28.0, Vec::new()),
    ];
    let immt = build_multi_model_tile(z14, x14, y14, &archive_specs);
    wrapper.engine().set_model_tile_use_astc(false);
    wrapper
        .engine()
        .set_model_archive_memory("parity-models", make_model_archive(z14, x14, y14, &immt));

    let (cam_lng, cam_lat) = tile_local_metres_to_lng_lat(tile15, 260.0, 290.0);
    assert!(wrapper.set_camera_position(cam_lat, cam_lng, 16.0, 0.0, 0.0));
    wait_for_relief_and_models(&wrapper, false, true);

    let targets: [(&str, f64, f64, f64, u64, &str, &str); 6] = [
        ("Procedural", 180.0, 240.0, 18.0, 601_000_001, "", ""),
        ("Kit", 340.0, 240.0, 8.0, 602_000_001, "", ""),
        ("bm_ (geo-span fallback)", 260.0, 240.0, 16.0, 601_000_002, "bm_mv_brick_depot", ""),
        ("ImmersiveMap (osm_way_*)", 180.0, 340.0, 15.0, 603_000_001, "osm_way_603000001", ""),
        ("lmk_ landmark", 260.0, 340.0, 20.0, 604_000_001, "lmk_mv_clocktower", "lmk_mv_clocktower"),
        ("photo_ OSM", 340.0, 340.0, 14.0, 605_000_001, "photo_osm_way_605000001", ""),
    ];

    for (label, cx_m, cy_m, alt_m, expected_osm_id, expected_model_id, expected_slug) in targets {
        let (lng, lat) = tile_local_metres_to_lng_lat(tile15, cx_m, cy_m);
        let pt = wrapper
            .project_coordinate_at_altitude(lng, lat, alt_m)
            .unwrap_or_else(|| panic!("project {label}"));
        let hit = wrapper
            .pick(pt.x, pt.y)
            .unwrap_or_else(|| panic!("pick {label} at ({:.1}, {:.1})", pt.x, pt.y));
        assert_eq!(hit.kind, FfiEndurePickKind::ProceduralBuilding, "{label}");
        assert_eq!(hit.id, expected_osm_id, "{label}: expected non-zero osm_id {expected_osm_id}, got {}", hit.id);
        assert_eq!(hit.model_id, expected_model_id, "{label}");
        assert_eq!(hit.landmark_slug, expected_slug, "{label}");
    }
}
