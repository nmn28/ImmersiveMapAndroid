// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Unified Endure 3D & 2D overlays renderer:
//! - 3D terrain-draped routes & extruded volumes (`endure/endure-overlays.wgsl`, `RenderLayer::AppLayers`)
//! - 2D GPU pins, clusters & user location puck (`endure/endure-pins-2d.wgsl`, `Subpass::Overlay`, `RenderLayer::Pins`)
//! - 2D app vector layers: GeoJSON polygons (earcut), polylines, circles (`endure/endure-2d-overlays.wgsl`, `RenderLayer::AppLayers`)
//! - External `{z}/{x}/{y}` raster tile overlays with zoom fade (`endure/endure-raster-overlay.wgsl`, `RenderLayer::AppLayers`)
//! - Secondary MVT route tile overlays with decoding & tap hit-testing (`endure/endure-2d-overlays.wgsl`, `RenderLayer::AppLayers`)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;
use std::io::{Cursor, Read};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use ash::vk;
use flate2::read::GzDecoder;
use map_camera::SurfaceMode;
use map_frame::cluster::{ClusterInputPoint, ClusterOutput, cluster_points};
use map_geo::FlatRenderState;
use mvt::{GeometryType, Tile as MvtTile, Value as MvtValue};

use crate::frame::FrameContext;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

use super::geometry::{
    EndureReliefFrame, SurfaceProjection, build_draped_route_mesh, build_overlay_volume_mesh,
    point_in_ring, point_to_segment_distance_2d, tile_uv_to_geo,
};
use super::types::{
    ENDURE_OVERLAY_CAMERA_BYTES, EndureCircle2D, EndureDrapedRoute, EndureMvtRouteHit,
    EndureMvtRouteOverlayConfig, EndureOverlayVolume, EndurePin2D, EndurePolygon2D,
    EndurePolyline2D, EndureRasterOverlayConfig, EndureUserLocation2D, EndureVector2DHit,
    EndureVector2DKind,
};

const OVERLAYS_3D_SHADER: &str = "endure/endure-overlays.wgsl";
const PINS_2D_SHADER: &str = "endure/endure-pins-2d.wgsl";
const OVERLAYS_2D_SHADER: &str = "endure/endure-2d-overlays.wgsl";
const RASTER_OVERLAY_SHADER: &str = "endure/endure-raster-overlay.wgsl";

const PINS_2D_UNIFORM_BYTES: u64 = 32;
const PIN_2D_INSTANCE_BYTES: u64 = 64;
const OVERLAY_2D_UNIFORM_BYTES: u64 = 80;
const OVERLAY_2D_VERTEX_FLOATS: usize = 9;
const OVERLAY_2D_VERTEX_STRIDE: u32 = (OVERLAY_2D_VERTEX_FLOATS * 4) as u32;
const RASTER_UNIFORM_BYTES: u64 = 80;
const RASTER_VERTEX_STRIDE: u32 = 20;
const MAX_RASTER_LRU_TILES: usize = 64;
const MAX_MVT_LRU_TILES: usize = 128;
const FAILED_RETRY_COOLDOWN: Duration = Duration::from_secs(15);

fn f32_bytes(slice: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_bytes(slice: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn format_tile_url(template: &str, z: u8, x: u32, y: u32) -> String {
    template
        .replace("{z}", &z.to_string())
        .replace("{x}", &x.to_string())
        .replace("{y}", &y.to_string())
}

/// Computes zoom-interpolated opacity for a raster overlay.
pub fn compute_raster_zoom_opacity(base_opacity: f32, zoom: f32, fade_start_zoom: f32, fade_end_zoom: f32) -> f32 {
    let base = base_opacity.clamp(0.0, 1.0);
    if base <= 0.0 {
        return 0.0;
    }
    let span = fade_end_zoom - fade_start_zoom;
    if span.abs() <= 1e-4 {
        return base;
    }
    let t = ((zoom - fade_start_zoom) / span).clamp(0.0, 1.0);
    base * (1.0 - t)
}

/// Maps `activity_type` to Endure's crisp route palette RGBA.
pub fn route_activity_color(activity_type: &str) -> [f32; 4] {
    match activity_type.to_ascii_lowercase().as_str() {
        "run" | "running" | "trail_run" => [0.98, 0.34, 0.14, 0.92],
        "hike" | "hiking" | "trek" => [0.22, 0.72, 0.36, 0.92],
        "bike" | "ride" | "cycling" | "mtb" | "gravel" => [0.14, 0.56, 0.96, 0.92],
        "ski" | "skiing" | "backcountry_ski" | "nordic_ski" => [0.05, 0.76, 0.88, 0.92],
        "walk" | "walking" => [0.64, 0.32, 0.88, 0.92],
        "swim" | "paddle" | "kayak" => [0.08, 0.62, 0.82, 0.92],
        _ => [0.96, 0.45, 0.22, 0.90],
    }
}

/// Clusters geographic points using `map_frame::cluster::cluster_points`.
pub fn cluster_points_2d(points: &[ClusterInputPoint], zoom: f64, radius_px: f64, max_zoom: f64) -> Vec<ClusterOutput> {
    cluster_points(points, zoom, radius_px, max_zoom)
}

// ---- Dynamic mesh helper ----

struct DynamicMesh {
    vb: Buffer,
    ib: Buffer,
    index_count: u32,
    byte_size: u64,
}

// ---- 2D vector mesh builder ----

#[derive(Default)]
struct VectorLayer2D {
    polygons: Vec<EndurePolygon2D>,
    polylines: Vec<EndurePolyline2D>,
    circles: Vec<EndureCircle2D>,
}

#[derive(Default)]
struct Overlay2DMeshBuilder {
    verts: Vec<f32>,
    indices: Vec<u32>,
    earcut: earcut::Earcut<f64>,
    ring_coords: Vec<[f64; 2]>,
    hole_indices: Vec<u32>,
    tri_scratch: Vec<u32>,
}

impl Overlay2DMeshBuilder {
    fn clear(&mut self) {
        self.verts.clear();
        self.indices.clear();
    }

    fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    fn push_polyline(&mut self, points: &[[f64; 2]], width_world: f64, color: [f32; 4], feather: f32, proj: &SurfaceProjection) {
        if points.len() < 2 || color[3] <= 0.002 || width_world <= 1e-12 {
            return;
        }
        let hw = width_world * 0.5;
        let mut world_pts: Vec<[f64; 3]> = Vec::with_capacity(points.len());
        for &[lng, lat] in points {
            let Some(p) = proj.geo_to_world(lng, lat, 0.0) else {
                if world_pts.len() >= 2 {
                    self.emit_world_strip(&world_pts, hw, color, feather);
                }
                world_pts.clear();
                continue;
            };
            world_pts.push(p);
        }
        if world_pts.len() >= 2 {
            self.emit_world_strip(&world_pts, hw, color, feather);
        }
    }

    fn emit_world_strip(&mut self, world_pts: &[[f64; 3]], hw: f64, color: [f32; 4], feather: f32) {
        let n = world_pts.len();
        if n < 2 {
            return;
        }
        let base_vertex = (self.verts.len() / OVERLAY_2D_VERTEX_FLOATS) as u32;
        for i in 0..n {
            let p = world_pts[i];
            let dir_prev = if i > 0 {
                let dx = p[0] - world_pts[i - 1][0];
                let dy = p[1] - world_pts[i - 1][1];
                let l = dx.hypot(dy);
                (l > 1e-12).then(|| [dx / l, dy / l])
            } else {
                None
            };
            let dir_next = if i + 1 < n {
                let dx = world_pts[i + 1][0] - p[0];
                let dy = world_pts[i + 1][1] - p[1];
                let l = dx.hypot(dy);
                (l > 1e-12).then(|| [dx / l, dy / l])
            } else {
                None
            };
            let (mx, my) = match (dir_prev, dir_next) {
                (Some(a), Some(b)) => {
                    let n0 = [-a[1], a[0]];
                    let n1 = [-b[1], b[0]];
                    let bx = n0[0] + n1[0];
                    let by = n0[1] + n1[1];
                    let bl = bx.hypot(by);
                    if bl > 1e-6 {
                        let ux = bx / bl;
                        let uy = by / bl;
                        let dot = (ux * n0[0] + uy * n0[1]).max(0.35);
                        let scale = (1.0 / dot).min(2.2);
                        (ux * hw * scale, uy * hw * scale)
                    } else {
                        (n0[0] * hw, n0[1] * hw)
                    }
                }
                (Some(a), None) => (-a[1] * hw, a[0] * hw),
                (None, Some(b)) => (-b[1] * hw, b[0] * hw),
                (None, None) => (hw, 0.0),
            };
            self.verts.extend_from_slice(&[(p[0] + mx) as f32, (p[1] + my) as f32, p[2] as f32, color[0], color[1], color[2], color[3], -1.0, feather]);
            self.verts.extend_from_slice(&[(p[0] - mx) as f32, (p[1] - my) as f32, p[2] as f32, color[0], color[1], color[2], color[3], 1.0, feather]);
            if i + 1 < n {
                let v0 = base_vertex + (i * 2) as u32;
                self.indices.extend_from_slice(&[v0, v0 + 1, v0 + 2, v0 + 1, v0 + 3, v0 + 2]);
            }
        }
    }

    fn push_polygon(&mut self, poly: &EndurePolygon2D, world_units_per_point: f64, proj: &SurfaceProjection) {
        if poly.exterior.len() < 3 {
            return;
        }
        if poly.fill_rgba[3] > 0.002 {
            self.ring_coords.clear();
            self.hole_indices.clear();
            self.tri_scratch.clear();
            let mut world_pts: Vec<[f64; 3]> = Vec::new();
            let mut any_visible = false;
            for &[lng, lat] in &poly.exterior {
                if proj.geo_to_world(lng, lat, 0.0).is_some() {
                    any_visible = true;
                }
                let w = proj.geo_to_world_unchecked(lng, lat, 0.0);
                self.ring_coords.push([w[0], w[1]]);
                world_pts.push(w);
            }
            for hole in &poly.holes {
                if hole.len() < 3 {
                    continue;
                }
                self.hole_indices.push(self.ring_coords.len() as u32);
                for &[lng, lat] in hole {
                    let w = proj.geo_to_world_unchecked(lng, lat, 0.0);
                    self.ring_coords.push([w[0], w[1]]);
                    world_pts.push(w);
                }
            }
            if any_visible && self.ring_coords.len() >= 3 {
                self.earcut.earcut(self.ring_coords.iter().copied(), &self.hole_indices, &mut self.tri_scratch);
                if !self.tri_scratch.is_empty() {
                    let base = (self.verts.len() / OVERLAY_2D_VERTEX_FLOATS) as u32;
                    for w in &world_pts {
                        self.verts.extend_from_slice(&[
                            w[0] as f32,
                            w[1] as f32,
                            w[2] as f32,
                            poly.fill_rgba[0],
                            poly.fill_rgba[1],
                            poly.fill_rgba[2],
                            poly.fill_rgba[3],
                            0.0,
                            0.0,
                        ]);
                    }
                    for &idx in &self.tri_scratch {
                        self.indices.push(base + idx);
                    }
                }
            }
        }
        if poly.stroke_rgba[3] > 0.002 && poly.stroke_width_px > 0.1 {
            let mut closed = poly.exterior.clone();
            if closed.first() != closed.last()
                && let Some(&first) = closed.first()
            {
                closed.push(first);
            }
            let width_world = f64::from(poly.stroke_width_px) * world_units_per_point;
            self.push_polyline(&closed, width_world, poly.stroke_rgba, 0.25, proj);
        }
    }

    fn push_circle(&mut self, circle: &EndureCircle2D, world_units_per_point: f64, proj: &SurfaceProjection) {
        let Some(center) = proj.geo_to_world(circle.lng, circle.lat, 0.0) else { return };
        let radius_world = if circle.radius_m > 0.0 {
            f64::from(circle.radius_m) * proj.world_units_per_meter_at(circle.lat)
        } else {
            f64::from(circle.radius_px.max(1.0)) * world_units_per_point
        };
        if radius_world <= 1e-12 {
            return;
        }
        let segs = 24usize;
        if circle.fill_rgba[3] > 0.002 {
            let base = (self.verts.len() / OVERLAY_2D_VERTEX_FLOATS) as u32;
            self.verts.extend_from_slice(&[
                center[0] as f32,
                center[1] as f32,
                center[2] as f32,
                circle.fill_rgba[0],
                circle.fill_rgba[1],
                circle.fill_rgba[2],
                circle.fill_rgba[3],
                0.0,
                0.15,
            ]);
            for i in 0..segs {
                let a = (i as f64 / segs as f64) * 2.0 * PI;
                self.verts.extend_from_slice(&[
                    (center[0] + radius_world * a.cos()) as f32,
                    (center[1] + radius_world * a.sin()) as f32,
                    center[2] as f32,
                    circle.fill_rgba[0],
                    circle.fill_rgba[1],
                    circle.fill_rgba[2],
                    circle.fill_rgba[3],
                    1.0,
                    0.15,
                ]);
            }
            for i in 0..segs {
                let a = base + 1 + i as u32;
                let b = base + 1 + ((i + 1) % segs) as u32;
                self.indices.extend_from_slice(&[base, a, b]);
            }
        }
        if circle.stroke_rgba[3] > 0.002 && circle.stroke_px > 0.1 {
            let sw = f64::from(circle.stroke_px) * world_units_per_point;
            let r_in = (radius_world - sw * 0.5).max(0.0);
            let r_out = radius_world + sw * 0.5;
            let base = (self.verts.len() / OVERLAY_2D_VERTEX_FLOATS) as u32;
            for i in 0..=segs {
                let a = (i as f64 / segs as f64) * 2.0 * PI;
                let (s, c) = a.sin_cos();
                self.verts.extend_from_slice(&[
                    (center[0] + r_in * c) as f32,
                    (center[1] + r_in * s) as f32,
                    center[2] as f32,
                    circle.stroke_rgba[0],
                    circle.stroke_rgba[1],
                    circle.stroke_rgba[2],
                    circle.stroke_rgba[3],
                    -1.0,
                    0.25,
                ]);
                self.verts.extend_from_slice(&[
                    (center[0] + r_out * c) as f32,
                    (center[1] + r_out * s) as f32,
                    center[2] as f32,
                    circle.stroke_rgba[0],
                    circle.stroke_rgba[1],
                    circle.stroke_rgba[2],
                    circle.stroke_rgba[3],
                    1.0,
                    0.25,
                ]);
                if i < segs {
                    let v0 = base + (i * 2) as u32;
                    self.indices.extend_from_slice(&[v0, v0 + 1, v0 + 2, v0 + 1, v0 + 3, v0 + 2]);
                }
            }
        }
    }
}

// ---- Raster tile overlay support ----

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RasterTileKey {
    overlay_id: String,
    url_generation: u64,
    z: u8,
    x: u32,
    y: u32,
}

struct RasterFetchJob {
    key: RasterTileKey,
    url: String,
}

struct RasterFetchOutcome {
    key: RasterTileKey,
    result: Result<(u32, u32, Vec<u8>), String>,
}

struct CachedRasterTile {
    _image: Image,
    group: Group,
    byte_size: u64,
    last_used: u64,
}

struct RasterOverlayEntry {
    config: EndureRasterOverlayConfig,
    url_generation: u64,
}

struct PreparedRasterDraw {
    uniform_buf: Buffer,
    uniform_group: Group,
    tile_key: RasterTileKey,
    vb: Buffer,
    ib: Buffer,
    index_count: u32,
}

fn decode_raster_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let mut decoder = png::Decoder::new(Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
        let size = reader.output_buffer_size().ok_or_else(|| "PNG too large".to_owned())?;
        let mut raw = vec![0u8; size];
        let info = reader.next_frame(&mut raw).map_err(|e| e.to_string())?;
        raw.truncate(info.buffer_size());
        let rgba = match info.color_type {
            png::ColorType::Rgba => raw,
            png::ColorType::Rgb => raw.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
            png::ColorType::Grayscale => raw.into_iter().flat_map(|g| [g, g, g, 255]).collect(),
            png::ColorType::GrayscaleAlpha => raw.as_chunks::<2>().0.iter().flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(),
            png::ColorType::Indexed => return Err("unexpanded PNG palette".to_owned()),
        };
        return Ok((info.width, info.height, rgba));
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes)).map_err(|e| e.to_string())?;
        let (width, height) = decoder.dimensions();
        let has_alpha = decoder.has_alpha();
        let size = decoder.output_buffer_size().ok_or_else(|| "WebP too large".to_owned())?;
        let mut raw = vec![0u8; size];
        decoder.read_image(&mut raw).map_err(|e| e.to_string())?;
        let rgba = if has_alpha { raw } else { raw.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect() };
        return Ok((width, height, rgba));
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        let mut decoder = zune_jpeg::JpegDecoder::new(Cursor::new(bytes));
        decoder.decode_headers().map_err(|e| format!("{e:?}"))?;
        let info = decoder.info().ok_or_else(|| "missing JPEG header".to_owned())?;
        let pixels = decoder.decode().map_err(|e| format!("{e:?}"))?;
        let (width, height) = (u32::from(info.width), u32::from(info.height));
        let count = (width * height) as usize;
        let rgba = if pixels.len() == count * 3 {
            pixels.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect()
        } else if pixels.len() == count * 4 {
            pixels
        } else if pixels.len() == count {
            pixels.into_iter().flat_map(|g| [g, g, g, 255]).collect()
        } else {
            return Err("unexpected JPEG channels".to_owned());
        };
        return Ok((width, height, rgba));
    }
    Err("unsupported raster tile image format".to_owned())
}

fn build_raster_tile_mesh(z: u8, x: u32, y: u32, wrap: i32, proj: &SurfaceProjection) -> (Vec<f32>, Vec<u32>) {
    match proj.presentation.surface_mode {
        SurfaceMode::Flat => {
            let [ox, oy, size] = proj.presentation.flat.tile_origin_and_size(x as i32, y as i32, i32::from(z), wrap);
            let (x0, y0, x1, y1) = (ox as f32, oy as f32, (ox + size) as f32, (oy + size) as f32);
            let verts = vec![
                x0, y0, 0.0, 0.0, 1.0,
                x1, y0, 0.0, 1.0, 1.0,
                x1, y1, 0.0, 1.0, 0.0,
                x0, y1, 0.0, 0.0, 0.0,
            ];
            (verts, vec![0, 1, 2, 0, 2, 3])
        }
        SurfaceMode::Spherical => {
            const SUBDIV: u32 = 8;
            let stride = SUBDIV + 1;
            let mut verts = Vec::with_capacity((stride * stride * 5) as usize);
            let mut indices = Vec::with_capacity((SUBDIV * SUBDIV * 6) as usize);
            for iy in 0..=SUBDIV {
                let v = f64::from(iy) / f64::from(SUBDIV);
                for ix in 0..=SUBDIV {
                    let u = f64::from(ix) / f64::from(SUBDIV);
                    let (lng, lat) = tile_uv_to_geo(z, x, y, u, v);
                    let w = proj.geo_to_world_unchecked(lng, lat, 0.0);
                    verts.extend_from_slice(&[w[0] as f32, w[1] as f32, w[2] as f32, u as f32, v as f32]);
                }
            }
            for iy in 0..SUBDIV {
                for ix in 0..SUBDIV {
                    let i0 = iy * stride + ix;
                    let i1 = i0 + 1;
                    let i2 = i0 + stride;
                    let i3 = i2 + 1;
                    indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                }
            }
            (verts, indices)
        }
    }
}

// ---- MVT route overlay support ----

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MvtTileKey {
    overlay_id: String,
    generation: u64,
    z: u8,
    x: u32,
    y: u32,
}

#[derive(Debug, Clone)]
pub struct DecodedRouteFeature {
    hit: EndureMvtRouteHit,
    lines: Vec<Vec<[f64; 2]>>,
}

struct CachedMvtTile {
    features: Vec<DecodedRouteFeature>,
    last_used: u64,
}

struct MvtFetchJob {
    key: MvtTileKey,
    url: String,
    source_layer: String,
}

struct MvtFetchOutcome {
    key: MvtTileKey,
    result: Result<Vec<DecodedRouteFeature>, String>,
}

struct MvtOverlayEntry {
    config: EndureMvtRouteOverlayConfig,
    generation: u64,
}

fn mvt_value_to_string(v: &MvtValue<'_>) -> String {
    match *v {
        MvtValue::String(s) => s.to_owned(),
        MvtValue::Int(i) => i.to_string(),
        MvtValue::UInt(u) => u.to_string(),
        MvtValue::Float(f) => f.to_string(),
        MvtValue::Double(d) => d.to_string(),
        MvtValue::Bool(b) => b.to_string(),
        MvtValue::Null => String::new(),
    }
}

fn activity_matches(filter: &[String], activity_type: &str) -> bool {
    filter.is_empty() || filter.iter().any(|f| f.eq_ignore_ascii_case(activity_type))
}

pub fn decode_mvt_route_tile(raw_bytes: &[u8], source_layer: &str, z: u8, x: u32, y: u32) -> Result<Vec<DecodedRouteFeature>, String> {
    let decompressed;
    let bytes = if raw_bytes.len() >= 2 && raw_bytes[0] == 0x1f && raw_bytes[1] == 0x8b {
        let mut decoder = GzDecoder::new(raw_bytes);
        let mut out = Vec::new();
        decoder.read_to_end(&mut out).map_err(|e| e.to_string())?;
        decompressed = out;
        decompressed.as_slice()
    } else {
        raw_bytes
    };

    let tile = MvtTile::decode(bytes).map_err(|e| e.to_string())?;
    let layer = if source_layer.is_empty() {
        tile.layers.first()
    } else {
        tile.layer(source_layer).or_else(|| tile.layers.first())
    };
    let Some(layer) = layer else { return Ok(Vec::new()) };

    let extent = f64::from(layer.extent.max(1));
    let mut points = Vec::new();
    let mut part_ends = Vec::new();
    let mut features = Vec::new();

    for feature_res in layer.features() {
        let Ok(feature) = feature_res else { continue };
        if feature.geometry_type != GeometryType::LineString {
            continue;
        }
        if feature.decode_geometry(&mut points, &mut part_ends).is_err() || points.is_empty() {
            continue;
        }
        let id = layer
            .property(&feature, "id")
            .or_else(|| layer.property(&feature, "route_id"))
            .map(|v| mvt_value_to_string(&v))
            .filter(|s| !s.is_empty())
            .or_else(|| feature.id.map(|i| i.to_string()))
            .unwrap_or_default();
        let activity_type = layer.property(&feature, "activity_type").map(|v| mvt_value_to_string(&v)).unwrap_or_default();
        let username = layer.property(&feature, "username").map(|v| mvt_value_to_string(&v)).unwrap_or_default();
        let display_name = layer.property(&feature, "display_name").map(|v| mvt_value_to_string(&v)).unwrap_or_default();
        let distance_m = layer.property(&feature, "distance_m").or_else(|| layer.property(&feature, "distance")).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let created_at = layer.property(&feature, "created_at").map(|v| mvt_value_to_string(&v)).unwrap_or_default();

        let mut lines = Vec::new();
        let mut start = 0usize;
        for &end in &part_ends {
            let end = (end as usize).min(points.len());
            if end > start + 1 {
                let mut line = Vec::with_capacity(end - start);
                for &[tx, ty] in &points[start..end] {
                    let (lng, lat) = tile_uv_to_geo(z, x, y, f64::from(tx) / extent, f64::from(ty) / extent);
                    line.push([lng, lat]);
                }
                lines.push(line);
            }
            start = end;
        }
        if !lines.is_empty() {
            features.push(DecodedRouteFeature {
                hit: EndureMvtRouteHit { id, activity_type, username, display_name, distance_m, created_at },
                lines,
            });
        }
    }
    Ok(features)
}

#[derive(Debug, Clone)]
struct ProjectedPinHit {
    pin_index: usize,
    screen_x: f32,
    screen_y: f32,
    hit_radius_px: f32,
    draw_priority: i32,
    selected: bool,
}

// ---- Unified EndureOverlaysRenderer ----

pub(crate) struct EndureOverlaysRenderer {
    device: Arc<Device>,

    // 3D draped routes & volumes (`endure-overlays.wgsl`)
    route_pipeline: Pipeline,
    volume_pipeline: Pipeline,
    overlay3d_camera_buffer: Buffer,
    overlay3d_camera_group: Group,
    routes: Vec<EndureDrapedRoute>,
    route_mesh: Option<DynamicMesh>,
    volumes: Vec<EndureOverlayVolume>,
    volume_mesh: Option<DynamicMesh>,

    // 2D pins & user location puck (`endure-pins-2d.wgsl`, Subpass::Overlay)
    pins_pipeline: Pipeline,
    pins_layout: GroupLayout,
    pins_uniform_buffer: Buffer,
    pins_instance_buffer: Buffer,
    pins_group: Group,
    pins_capacity: usize,
    pins_active_count: u32,
    pins: Vec<EndurePin2D>,
    user_location: EndureUserLocation2D,
    projected_pin_hits: Vec<ProjectedPinHit>,
    pins_scratch: Vec<u8>,

    // 2D vector layers (`endure-2d-overlays.wgsl`, RenderLayer::AppLayers)
    overlay2d_pipeline: Pipeline,
    vector_uniform_buffer: Buffer,
    vector_uniform_group: Group,
    vector_layers: BTreeMap<String, VectorLayer2D>,
    vector_builder: Overlay2DMeshBuilder,
    vector_mesh: Option<DynamicMesh>,

    // Raster tile overlays (`endure-raster-overlay.wgsl`, RenderLayer::AppLayers)
    raster_pipeline: Pipeline,
    raster_uniform_layout: GroupLayout,
    raster_texture_layout: GroupLayout,
    raster_sampler: Sampler,
    raster_overlays: BTreeMap<String, RasterOverlayEntry>,
    raster_next_gen: u64,
    raster_lru_clock: u64,
    raster_tiles: HashMap<RasterTileKey, CachedRasterTile>,
    raster_in_flight: HashSet<RasterTileKey>,
    raster_failed_at: HashMap<RasterTileKey, Instant>,
    raster_job_tx: Option<mpsc::Sender<RasterFetchJob>>,
    raster_done_rx: Option<mpsc::Receiver<RasterFetchOutcome>>,
    raster_draws: Vec<PreparedRasterDraw>,

    // MVT route overlays (`endure-2d-overlays.wgsl`, RenderLayer::AppLayers)
    mvt_uniform_buffer: Buffer,
    mvt_uniform_group: Group,
    mvt_overlays: BTreeMap<String, MvtOverlayEntry>,
    mvt_next_gen: u64,
    mvt_lru_clock: u64,
    mvt_tiles: HashMap<MvtTileKey, CachedMvtTile>,
    mvt_in_flight: HashSet<MvtTileKey>,
    mvt_failed_at: HashMap<MvtTileKey, Instant>,
    mvt_visible_keys: Vec<(String, MvtTileKey)>,
    mvt_job_tx: Option<mpsc::Sender<MvtFetchJob>>,
    mvt_done_rx: Option<mpsc::Receiver<MvtFetchOutcome>>,
    mvt_builder: Overlay2DMeshBuilder,
    mvt_mesh: Option<DynamicMesh>,

    // Last surface projection for 2D vector / MVT picking
    last_projection: Option<SurfaceProjection>,
}

impl EndureOverlaysRenderer {
    pub fn new(device: &Arc<Device>, pass: &FramePass, env_buffer: &Buffer) -> Result<Self, VulkanError> {
        // 1. 3D draped routes & volumes (`endure-overlays.wgsl`)
        let ov3d_wgsl = map_shaders::module(OVERLAYS_3D_SHADER).map_err(|e| VulkanError::new(format!("missing shader {OVERLAYS_3D_SHADER}: {e}")))?;
        let ov3d_shader = Shader::new("endure overlays 3d", &ov3d_wgsl)?;
        let ov3d_layout = GroupLayout::new(device, "endure overlays 3d cam", &[Binding::Uniform, Binding::Uniform])?;
        let route_vb = VertexBuffer {
            stride: 36,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, vk::Format::R32G32_SFLOAT, 12),
                (2, vk::Format::R32G32B32A32_SFLOAT, 20),
            ],
        };
        let vol_vb = VertexBuffer {
            stride: 44,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, vk::Format::R32G32B32_SFLOAT, 12),
                (2, vk::Format::R32G32B32A32_SFLOAT, 24),
                (3, vk::Format::R32_SFLOAT, 40),
            ],
        };
        let route_desc = PipelineDescription {
            name: "endure draped routes",
            shader: &ov3d_shader,
            constants: &[],
            vertex: "vs_route",
            fragment: "fs_route",
            groups: &[&ov3d_layout],
            buffers: &[route_vb],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::None,
            depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: false, bias: -1 },
            stencil: None,
            color: Color::Blended(Blend::OVER),
            subpass: Subpass::World,
        };
        let vol_desc = PipelineDescription {
            name: "endure overlay volumes",
            vertex: "vs_volume",
            fragment: "fs_volume",
            buffers: &[vol_vb],
            depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: false, bias: 0 },
            ..route_desc
        };
        let mut ov3d_pipes = Pipeline::all(device, pass, &[route_desc, vol_desc])?.into_iter();
        let route_pipeline = ov3d_pipes.next().expect("route pipeline");
        let volume_pipeline = ov3d_pipes.next().expect("volume pipeline");
        let overlay3d_camera_buffer = Buffer::per_frame(device, "endure ov3d cam", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_OVERLAY_CAMERA_BYTES)?;
        let overlay3d_camera_group = Group::new(&ov3d_layout, "endure ov3d cam", &[Resource::Buffer(&overlay3d_camera_buffer), Resource::Buffer(env_buffer)])?;

        // 2. 2D GPU pins (`endure-pins-2d.wgsl`, Subpass::Overlay)
        let pins_wgsl = map_shaders::module(PINS_2D_SHADER).map_err(|e| VulkanError::new(format!("missing shader {PINS_2D_SHADER}: {e}")))?;
        let pins_shader = Shader::new("endure pins 2d", &pins_wgsl)?;
        let pins_layout = GroupLayout::new(device, "endure pins 2d", &[Binding::Uniform, Binding::Storage])?;
        let pins_pipeline = Pipeline::new(
            device,
            pass,
            &PipelineDescription {
                name: "endure pins 2d",
                shader: &pins_shader,
                constants: &[],
                vertex: "vs_pins_2d",
                fragment: "fs_pins_2d",
                groups: &[&pins_layout],
                buffers: &[],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                stencil: None,
                color: Color::Blended(Blend::OVER),
                subpass: Subpass::Overlay,
            },
        )?;
        let pins_uniform_buffer = Buffer::per_frame(device, "endure pins 2d ubo", vk::BufferUsageFlags::UNIFORM_BUFFER, PINS_2D_UNIFORM_BYTES)?;
        let pins_capacity = 64usize;
        let pins_instance_buffer = Buffer::per_frame(device, "endure pins 2d inst", vk::BufferUsageFlags::STORAGE_BUFFER, pins_capacity as u64 * PIN_2D_INSTANCE_BYTES)?;
        let pins_group = Group::new(&pins_layout, "endure pins 2d", &[Resource::Buffer(&pins_uniform_buffer), Resource::Buffer(&pins_instance_buffer)])?;

        // 3. 2D vector & MVT route pipeline (`endure-2d-overlays.wgsl`, Subpass::World)
        let ov2d_wgsl = map_shaders::module(OVERLAYS_2D_SHADER).map_err(|e| VulkanError::new(format!("missing shader {OVERLAYS_2D_SHADER}: {e}")))?;
        let ov2d_shader = Shader::new("endure overlays 2d", &ov2d_wgsl)?;
        let ov2d_layout = GroupLayout::new(device, "endure overlays 2d", &[Binding::Uniform])?;
        let ov2d_vb = VertexBuffer {
            stride: OVERLAY_2D_VERTEX_STRIDE,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, vk::Format::R32G32B32A32_SFLOAT, 12),
                (2, vk::Format::R32G32_SFLOAT, 28),
            ],
        };
        let overlay2d_pipeline = Pipeline::new(
            device,
            pass,
            &PipelineDescription {
                name: "endure overlays 2d",
                shader: &ov2d_shader,
                constants: &[],
                vertex: "vs_overlay_2d",
                fragment: "fs_overlay_2d",
                groups: &[&ov2d_layout],
                buffers: &[ov2d_vb],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                stencil: None,
                color: Color::Blended(Blend::OVER),
                subpass: Subpass::World,
            },
        )?;
        let vector_uniform_buffer = Buffer::per_frame(device, "endure vec2d ubo", vk::BufferUsageFlags::UNIFORM_BUFFER, OVERLAY_2D_UNIFORM_BYTES)?;
        let vector_uniform_group = Group::new(&ov2d_layout, "endure vec2d ubo", &[Resource::Buffer(&vector_uniform_buffer)])?;
        let mvt_uniform_buffer = Buffer::per_frame(device, "endure mvt ubo", vk::BufferUsageFlags::UNIFORM_BUFFER, OVERLAY_2D_UNIFORM_BYTES)?;
        let mvt_uniform_group = Group::new(&ov2d_layout, "endure mvt ubo", &[Resource::Buffer(&mvt_uniform_buffer)])?;

        // 4. Raster tile overlays (`endure-raster-overlay.wgsl`, Subpass::World)
        let raster_wgsl = map_shaders::module(RASTER_OVERLAY_SHADER).map_err(|e| VulkanError::new(format!("missing shader {RASTER_OVERLAY_SHADER}: {e}")))?;
        let raster_shader = Shader::new("endure raster overlay", &raster_wgsl)?;
        let raster_uniform_layout = GroupLayout::new(device, "endure raster ubo", &[Binding::Uniform])?;
        let raster_texture_layout = GroupLayout::new(device, "endure raster tex", &[Binding::Image, Binding::Sampler])?;
        let raster_vb = VertexBuffer {
            stride: RASTER_VERTEX_STRIDE,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, vk::Format::R32G32_SFLOAT, 12),
            ],
        };
        let raster_pipeline = Pipeline::new(
            device,
            pass,
            &PipelineDescription {
                name: "endure raster overlay",
                shader: &raster_shader,
                constants: &[],
                vertex: "vs_raster",
                fragment: "fs_raster",
                groups: &[&raster_uniform_layout, &raster_texture_layout],
                buffers: &[raster_vb],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                stencil: None,
                color: Color::Blended(Blend::OVER),
                subpass: Subpass::World,
            },
        )?;
        let raster_sampler = Sampler::linear(device)?;

        Ok(Self {
            device: device.clone(),
            route_pipeline,
            volume_pipeline,
            overlay3d_camera_buffer,
            overlay3d_camera_group,
            routes: Vec::new(),
            route_mesh: None,
            volumes: Vec::new(),
            volume_mesh: None,
            pins_pipeline,
            pins_layout,
            pins_uniform_buffer,
            pins_instance_buffer,
            pins_group,
            pins_capacity,
            pins_active_count: 0,
            pins: Vec::new(),
            user_location: EndureUserLocation2D::default(),
            projected_pin_hits: Vec::new(),
            pins_scratch: Vec::new(),
            overlay2d_pipeline,
            vector_uniform_buffer,
            vector_uniform_group,
            vector_layers: BTreeMap::new(),
            vector_builder: Overlay2DMeshBuilder::default(),
            vector_mesh: None,
            raster_pipeline,
            raster_uniform_layout,
            raster_texture_layout,
            raster_sampler,
            raster_overlays: BTreeMap::new(),
            raster_next_gen: 1,
            raster_lru_clock: 0,
            raster_tiles: HashMap::new(),
            raster_in_flight: HashSet::new(),
            raster_failed_at: HashMap::new(),
            raster_job_tx: None,
            raster_done_rx: None,
            raster_draws: Vec::new(),
            mvt_uniform_buffer,
            mvt_uniform_group,
            mvt_overlays: BTreeMap::new(),
            mvt_next_gen: 1,
            mvt_lru_clock: 0,
            mvt_tiles: HashMap::new(),
            mvt_in_flight: HashSet::new(),
            mvt_failed_at: HashMap::new(),
            mvt_visible_keys: Vec::new(),
            mvt_job_tx: None,
            mvt_done_rx: None,
            mvt_builder: Overlay2DMeshBuilder::default(),
            mvt_mesh: None,
            last_projection: None,
        })
    }

    // ---- 3D draped routes & volumes API ----

    pub fn set_draped_routes(&mut self, routes: Vec<EndureDrapedRoute>) {
        self.routes = routes;
        if self.routes.is_empty() {
            self.route_mesh = None;
        }
    }

    pub fn set_overlay_volumes(&mut self, volumes: Vec<EndureOverlayVolume>) {
        self.volumes = volumes;
        if self.volumes.is_empty() {
            self.volume_mesh = None;
        }
    }

    // ---- 2D GPU pins & user location API ----

    pub fn set_pins_2d(&mut self, pins: Vec<EndurePin2D>) {
        self.pins = pins;
    }

    pub fn set_user_location(&mut self, lng: f64, lat: f64, accuracy_m: f32, heading_deg: Option<f32>, visible: bool) {
        self.user_location = EndureUserLocation2D { lng, lat, accuracy_m: accuracy_m.max(0.0), heading_deg, visible };
    }

    pub fn pick_pin_2d(&self, screen_x: f32, screen_y: f32) -> Option<EndurePin2D> {
        let mut best: Option<(i32, bool, f32, usize)> = None;
        for hit in &self.projected_pin_hits {
            let dist = (screen_x - hit.screen_x).hypot(screen_y - hit.screen_y);
            if dist <= hit.hit_radius_px {
                let better = match best {
                    None => true,
                    Some((bp, bs, bd, _)) => (hit.selected && !bs) || (hit.selected == bs && (hit.draw_priority > bp || (hit.draw_priority == bp && dist < bd))),
                };
                if better {
                    best = Some((hit.draw_priority, hit.selected, dist, hit.pin_index));
                }
            }
        }
        best.and_then(|(_, _, _, idx)| self.pins.get(idx).cloned())
    }

    // ---- 2D vector layers API ----

    pub fn set_geojson_polygons_2d(&mut self, layer_id: String, polygons: Vec<EndurePolygon2D>) {
        self.vector_layers.entry(layer_id).or_default().polygons = polygons;
    }

    pub fn set_polylines_2d(&mut self, layer_id: String, polylines: Vec<EndurePolyline2D>) {
        self.vector_layers.entry(layer_id).or_default().polylines = polylines;
    }

    pub fn set_circles_2d(&mut self, layer_id: String, circles: Vec<EndureCircle2D>) {
        self.vector_layers.entry(layer_id).or_default().circles = circles;
    }

    pub fn remove_vector_layer_2d(&mut self, layer_id: &str) -> bool {
        self.vector_layers.remove(layer_id).is_some()
    }

    pub fn pick_vector_layer_2d(&self, screen_x: f32, screen_y: f32, radius_px: f32) -> Option<EndureVector2DHit> {
        let proj = self.last_projection?;
        let tap = [screen_x, screen_y];
        let mut best_circle: Option<(i32, f32, EndureVector2DHit)> = None;
        let mut best_line: Option<(i32, f32, EndureVector2DHit)> = None;
        let mut best_poly: Option<(i32, EndureVector2DHit)> = None;

        for (layer_id, layer) in &self.vector_layers {
            for c in &layer.circles {
                let Some(w) = proj.geo_to_world(c.lng, c.lat, 0.0) else { continue };
                let Some(s) = proj.world_to_screen(w) else { continue };
                let r_px = if c.radius_m > 0.0 {
                    let wupm = proj.world_units_per_meter_at(c.lat);
                    let wupp = proj.world_units_per_point().max(1e-12);
                    ((f64::from(c.radius_m) * wupm / wupp) * proj.pixels_per_point) as f32
                } else {
                    c.radius_px * proj.pixels_per_point as f32
                };
                let d = (tap[0] - s[0]).hypot(tap[1] - s[1]);
                if d <= r_px.max(radius_px) {
                    let better = best_circle.as_ref().is_none_or(|(bz, bd, _)| c.z_order > *bz || (c.z_order == *bz && d < *bd));
                    if better {
                        best_circle = Some((c.z_order, d, EndureVector2DHit { layer_id: layer_id.clone(), feature_id: c.id.clone(), kind: EndureVector2DKind::Circle }));
                    }
                }
            }
            for pl in &layer.polylines {
                if pl.points.len() < 2 {
                    continue;
                }
                let tol = (pl.width_px * 0.5 * proj.pixels_per_point as f32).max(radius_px);
                let mut min_d = f32::INFINITY;
                let mut prev: Option<[f32; 2]> = None;
                for &[lng, lat] in &pl.points {
                    let cur = proj.geo_to_world(lng, lat, 0.0).and_then(|w| proj.world_to_screen(w));
                    if let (Some(a), Some(b)) = (prev, cur) {
                        min_d = min_d.min(point_to_segment_distance_2d(tap, a, b));
                    }
                    prev = cur;
                }
                if min_d <= tol {
                    let better = best_line.as_ref().is_none_or(|(bz, bd, _)| pl.z_order > *bz || (pl.z_order == *bz && min_d < *bd));
                    if better {
                        best_line = Some((pl.z_order, min_d, EndureVector2DHit { layer_id: layer_id.clone(), feature_id: pl.id.clone(), kind: EndureVector2DKind::Polyline }));
                    }
                }
            }
            if let Some([lng, lat]) = proj.unproject_point(screen_x, screen_y) {
                for poly in &layer.polygons {
                    if point_in_ring([lng, lat], &poly.exterior)
                        && !poly.holes.iter().any(|h| point_in_ring([lng, lat], h))
                        && best_poly.as_ref().is_none_or(|(bz, _)| poly.z_order >= *bz)
                    {
                        best_poly = Some((poly.z_order, EndureVector2DHit { layer_id: layer_id.clone(), feature_id: poly.id.clone(), kind: EndureVector2DKind::Polygon }));
                    }
                }
            }
        }
        best_circle.map(|(_, _, h)| h).or_else(|| best_line.map(|(_, _, h)| h)).or_else(|| best_poly.map(|(_, h)| h))
    }

    // ---- Raster overlays API ----

    #[allow(clippy::too_many_arguments)]
    pub fn set_raster_overlay(
        &mut self,
        id: String,
        url_template: String,
        min_zoom: u8,
        max_zoom: u8,
        opacity: f32,
        fade_start_zoom: f32,
        fade_end_zoom: f32,
        visible: bool,
    ) {
        let generation = match self.raster_overlays.get(&id) {
            Some(existing) if existing.config.url_template == url_template => existing.url_generation,
            _ => {
                let g = self.raster_next_gen;
                self.raster_next_gen += 1;
                self.raster_tiles.retain(|k, _| k.overlay_id != id);
                self.raster_in_flight.retain(|k| k.overlay_id != id);
                self.raster_failed_at.retain(|k, _| k.overlay_id != id);
                g
            }
        };
        let config = EndureRasterOverlayConfig {
            id: id.clone(),
            url_template,
            min_zoom,
            max_zoom: max_zoom.max(min_zoom),
            opacity: opacity.clamp(0.0, 1.0),
            fade_start_zoom,
            fade_end_zoom,
            visible,
        };
        self.raster_overlays.insert(id, RasterOverlayEntry { config, url_generation: generation });
    }

    pub fn remove_raster_overlay(&mut self, id: &str) -> bool {
        let removed = self.raster_overlays.remove(id).is_some();
        if removed {
            self.raster_tiles.retain(|k, _| k.overlay_id != id);
            self.raster_in_flight.retain(|k| k.overlay_id != id);
            self.raster_failed_at.retain(|k, _| k.overlay_id != id);
        }
        removed
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_raster_overlay_tile_rgba(&mut self, overlay_id: &str, z: u8, x: u32, y: u32, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
        let Some(entry) = self.raster_overlays.get(overlay_id) else {
            return Err(format!("unknown raster overlay '{overlay_id}'"));
        };
        let expected = (width as usize) * (height as usize) * 4;
        if width == 0 || height == 0 || rgba.len() < expected {
            return Err(format!("invalid raster tile dimensions {width}x{height}"));
        }
        let key = RasterTileKey { overlay_id: overlay_id.to_owned(), url_generation: entry.url_generation, z, x, y };
        self.upload_raster_tile(key, width, height, &rgba[..expected]).map_err(|e| e.to_string())
    }

    fn upload_raster_tile(&mut self, key: RasterTileKey, width: u32, height: u32, rgba: &[u8]) -> Result<(), VulkanError> {
        // Non-sRGB R8G8B8A8_UNORM for raster overlays (`endure-raster-overlay.wgsl` outputs directly).
        let image = Image::sampled(&self.device, "endure raster tile", vk::Format::R8G8B8A8_UNORM, width, height, Some(rgba))?;
        let group = Group::new(&self.raster_texture_layout, "endure raster tile", &[Resource::Image(&image), Resource::Sampler(&self.raster_sampler)])?;
        let byte_size = u64::from(width) * u64::from(height) * 4;
        self.raster_lru_clock += 1;
        self.raster_tiles.insert(key, CachedRasterTile { _image: image, group, byte_size, last_used: self.raster_lru_clock });
        while self.raster_tiles.len() > MAX_RASTER_LRU_TILES {
            let oldest = self.raster_tiles.iter().min_by_key(|(_, t)| t.last_used).map(|(k, _)| k.clone());
            if let Some(k) = oldest {
                self.raster_tiles.remove(&k);
            } else {
                break;
            }
        }
        Ok(())
    }

    fn ensure_raster_workers(&mut self) {
        if self.raster_job_tx.is_some() {
            return;
        }
        let (job_tx, job_rx) = mpsc::channel::<RasterFetchJob>();
        let (done_tx, done_rx) = mpsc::channel::<RasterFetchOutcome>();
        let shared_rx = Arc::new(Mutex::new(job_rx));
        for idx in 0..2 {
            let rx = Arc::clone(&shared_rx);
            let tx = done_tx.clone();
            let _ = thread::Builder::new().name(format!("endure-raster-{idx}")).spawn(move || {
                let agent: ureq::Agent = ureq::Agent::config_builder()
                    .timeout_global(Some(Duration::from_secs(12)))
                    .max_idle_connections_per_host(4)
                    .user_agent("Endure-ImmersiveMapAndroid")
                    .build()
                    .into();
                loop {
                    let Ok(job) = rx.lock().expect("raster worker").recv() else { break };
                    let result = (|| -> Result<(u32, u32, Vec<u8>), String> {
                        let mut resp = agent.get(&job.url).call().map_err(|e| e.to_string())?;
                        let mut buf = Vec::new();
                        resp.body_mut().as_reader().take(8 * 1024 * 1024).read_to_end(&mut buf).map_err(|e| e.to_string())?;
                        decode_raster_rgba(&buf)
                    })();
                    if tx.send(RasterFetchOutcome { key: job.key, result }).is_err() {
                        break;
                    }
                }
            });
        }
        self.raster_job_tx = Some(job_tx);
        self.raster_done_rx = Some(done_rx);
    }

    // ---- MVT route overlays API ----

    #[allow(clippy::too_many_arguments)]
    pub fn set_mvt_route_overlay(
        &mut self,
        id: String,
        url_template: String,
        source_layer: String,
        min_zoom: u8,
        max_zoom: u8,
        visible: bool,
        filter_activity_types: Vec<String>,
        selected_route_ids: Vec<String>,
    ) {
        let generation = match self.mvt_overlays.get(&id) {
            Some(existing) if existing.config.url_template == url_template && existing.config.source_layer == source_layer => existing.generation,
            _ => {
                let g = self.mvt_next_gen;
                self.mvt_next_gen += 1;
                self.mvt_tiles.retain(|k, _| k.overlay_id != id);
                self.mvt_in_flight.retain(|k| k.overlay_id != id);
                self.mvt_failed_at.retain(|k, _| k.overlay_id != id);
                g
            }
        };
        let config = EndureMvtRouteOverlayConfig {
            id: id.clone(),
            url_template,
            source_layer,
            min_zoom,
            max_zoom: max_zoom.max(min_zoom),
            visible,
            filter_activity_types,
            selected_route_ids,
        };
        self.mvt_overlays.insert(id, MvtOverlayEntry { config, generation });
    }

    pub fn refresh_mvt_route_overlay(&mut self, id: &str) -> bool {
        let Some(entry) = self.mvt_overlays.get_mut(id) else { return false };
        let g = self.mvt_next_gen;
        self.mvt_next_gen += 1;
        entry.generation = g;
        self.mvt_tiles.retain(|k, _| k.overlay_id != id);
        self.mvt_in_flight.retain(|k| k.overlay_id != id);
        self.mvt_failed_at.retain(|k, _| k.overlay_id != id);
        true
    }

    pub fn remove_mvt_route_overlay(&mut self, id: &str) -> bool {
        let removed = self.mvt_overlays.remove(id).is_some();
        if removed {
            self.mvt_tiles.retain(|k, _| k.overlay_id != id);
            self.mvt_in_flight.retain(|k| k.overlay_id != id);
            self.mvt_failed_at.retain(|k, _| k.overlay_id != id);
        }
        removed
    }

    pub fn upsert_mvt_route_tile_bytes(&mut self, overlay_id: &str, z: u8, x: u32, y: u32, pbf_bytes: &[u8]) -> Result<usize, String> {
        let Some(entry) = self.mvt_overlays.get(overlay_id) else {
            return Err(format!("unknown MVT route overlay '{overlay_id}'"));
        };
        let features = decode_mvt_route_tile(pbf_bytes, &entry.config.source_layer, z, x, y)?;
        let count = features.len();
        let key = MvtTileKey { overlay_id: overlay_id.to_owned(), generation: entry.generation, z, x, y };
        self.mvt_lru_clock += 1;
        self.mvt_tiles.insert(key, CachedMvtTile { features, last_used: self.mvt_lru_clock });
        while self.mvt_tiles.len() > MAX_MVT_LRU_TILES {
            let oldest = self.mvt_tiles.iter().min_by_key(|(_, t)| t.last_used).map(|(k, _)| k.clone());
            if let Some(k) = oldest {
                self.mvt_tiles.remove(&k);
            } else {
                break;
            }
        }
        Ok(count)
    }

    fn ensure_mvt_workers(&mut self) {
        if self.mvt_job_tx.is_some() {
            return;
        }
        let (job_tx, job_rx) = mpsc::channel::<MvtFetchJob>();
        let (done_tx, done_rx) = mpsc::channel::<MvtFetchOutcome>();
        let shared_rx = Arc::new(Mutex::new(job_rx));
        for idx in 0..2 {
            let rx = Arc::clone(&shared_rx);
            let tx = done_tx.clone();
            let _ = thread::Builder::new().name(format!("endure-mvt-{idx}")).spawn(move || {
                let agent: ureq::Agent = ureq::Agent::config_builder()
                    .timeout_global(Some(Duration::from_secs(12)))
                    .max_idle_connections_per_host(4)
                    .user_agent("Endure-ImmersiveMapAndroid")
                    .build()
                    .into();
                loop {
                    let Ok(job) = rx.lock().expect("mvt worker").recv() else { break };
                    let result = (|| -> Result<Vec<DecodedRouteFeature>, String> {
                        let mut resp = agent.get(&job.url).call().map_err(|e| e.to_string())?;
                        let mut buf = Vec::new();
                        resp.body_mut().as_reader().take(8 * 1024 * 1024).read_to_end(&mut buf).map_err(|e| e.to_string())?;
                        decode_mvt_route_tile(&buf, &job.source_layer, job.key.z, job.key.x, job.key.y)
                    })();
                    if tx.send(MvtFetchOutcome { key: job.key, result }).is_err() {
                        break;
                    }
                }
            });
        }
        self.mvt_job_tx = Some(job_tx);
        self.mvt_done_rx = Some(done_rx);
    }

    pub fn pick_mvt_routes(&self, screen_x: f32, screen_y: f32, radius_px: f32) -> Vec<EndureMvtRouteHit> {
        let Some(proj) = self.last_projection else { return Vec::new() };
        let tap = [screen_x, screen_y];
        let mut hits: Vec<(f32, EndureMvtRouteHit)> = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        for (overlay_id, tile_key) in &self.mvt_visible_keys {
            let Some(entry) = self.mvt_overlays.get(overlay_id) else { continue };
            if !entry.config.visible {
                continue;
            }
            let Some(tile) = self.mvt_tiles.get(tile_key) else { continue };
            for feat in &tile.features {
                if !activity_matches(&entry.config.filter_activity_types, &feat.hit.activity_type) {
                    continue;
                }
                let mut best_d = f32::INFINITY;
                for line in &feat.lines {
                    let mut prev: Option<[f32; 2]> = None;
                    for &[lng, lat] in line {
                        let cur = proj.geo_to_world(lng, lat, 0.0).and_then(|w| proj.world_to_screen(w));
                        if let (Some(a), Some(b)) = (prev, cur) {
                            best_d = best_d.min(point_to_segment_distance_2d(tap, a, b));
                        }
                        prev = cur;
                    }
                }
                if best_d <= radius_px && (feat.hit.id.is_empty() || seen_ids.insert(feat.hit.id.clone())) {
                    hits.push((best_d, feat.hit.clone()));
                }
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        hits.into_iter().map(|(_, h)| h).collect()
    }

    // ---- Queries & teardown ----

    pub fn has_app_layers(&self) -> bool {
        self.route_mesh.is_some()
            || self.volume_mesh.is_some()
            || self.vector_mesh.is_some()
            || !self.raster_draws.is_empty()
            || self.mvt_mesh.is_some()
    }

    pub fn has_pins(&self) -> bool {
        self.pins_active_count > 0
    }

    pub fn is_loading(&self) -> bool {
        !self.raster_in_flight.is_empty() || !self.mvt_in_flight.is_empty()
    }

    pub fn has_ambient_animation(&self) -> bool {
        !self.routes.is_empty() || (self.user_location.visible && self.user_location.accuracy_m > 0.0)
    }

    pub fn gpu_bytes(&self) -> u64 {
        let route_b = self.route_mesh.as_ref().map_or(0, |m| m.byte_size);
        let vol_b = self.volume_mesh.as_ref().map_or(0, |m| m.byte_size);
        let vec_b = self.vector_mesh.as_ref().map_or(0, |m| m.byte_size);
        let mvt_b = self.mvt_mesh.as_ref().map_or(0, |m| m.byte_size);
        let pins_b = PINS_2D_UNIFORM_BYTES + self.pins_capacity as u64 * PIN_2D_INSTANCE_BYTES;
        let raster_b: u64 = self.raster_tiles.values().map(|t| t.byte_size).sum();
        route_b + vol_b + vec_b + mvt_b + pins_b + raster_b
    }

    pub fn clear(&mut self) {
        self.routes.clear();
        self.route_mesh = None;
        self.volumes.clear();
        self.volume_mesh = None;
        self.pins.clear();
        self.user_location = EndureUserLocation2D::default();
        self.pins_active_count = 0;
        self.projected_pin_hits.clear();
        self.vector_layers.clear();
        self.vector_mesh = None;
        self.raster_overlays.clear();
        self.raster_tiles.clear();
        self.raster_draws.clear();
        self.mvt_overlays.clear();
        self.mvt_tiles.clear();
        self.mvt_mesh = None;
    }

    // ---- Frame update & encode ----

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        context: &FrameContext,
        frame: &Frame,
        flat: &FlatRenderState,
        meters_per_unit: f32,
        relief: EndureReliefFrame,
        proj: SurfaceProjection,
    ) -> Result<(), VulkanError> {
        self.last_projection = Some(proj);
        let is_flat = context.view.presentation.surface_mode == SurfaceMode::Flat;

        // 1. 3D draped routes & volumes (Flat mode)
        if is_flat && (!self.routes.is_empty() || !self.volumes.is_empty()) {
            let eye = context.view.camera.eye;
            let active_progress = self.routes.first().map_or(1.0, |r| r.active_progress);
            let mut floats = [0.0f32; 24];
            floats[0..16].copy_from_slice(&context.projection_view);
            floats[16..20].copy_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
            floats[20..24].copy_from_slice(&[active_progress, 1.0, 1.0, 1.0]);
            let mut bytes = [0u8; ENDURE_OVERLAY_CAMERA_BYTES as usize];
            for (chunk, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
                *chunk = v.to_le_bytes();
            }
            frame.write(&self.overlay3d_camera_buffer, 0, &bytes);

            let ground_guard = context.ground.and_then(|g| g.lock().ok());
            let elev_sampler = |lng: f64, lat: f64| -> Option<f32> {
                ground_guard.as_ref().and_then(|g| if g.is_active() { g.elevation(lng, lat).map(|h| h as f32) } else { None })
            };

            if !self.routes.is_empty() {
                let mut all_v = Vec::new();
                let mut all_i = Vec::new();
                for route in &self.routes {
                    let base = (all_v.len() / 9) as u32;
                    let (v, i) = build_draped_route_mesh(route, flat, relief, &elev_sampler);
                    all_v.extend_from_slice(&v);
                    all_i.extend(i.into_iter().map(|idx| idx + base));
                }
                if all_i.is_empty() {
                    self.route_mesh = None;
                } else {
                    let vb_raw = f32_bytes(&all_v);
                    let ib_raw = u32_bytes(&all_i);
                    let byte_size = (vb_raw.len() + ib_raw.len()) as u64;
                    let vb = Buffer::with_contents(&self.device, "endure routes vb", vk::BufferUsageFlags::VERTEX_BUFFER, &vb_raw)?;
                    let ib = Buffer::with_contents(&self.device, "endure routes ib", vk::BufferUsageFlags::INDEX_BUFFER, &ib_raw)?;
                    self.route_mesh = Some(DynamicMesh { vb, ib, index_count: all_i.len() as u32, byte_size });
                }
            } else {
                self.route_mesh = None;
            }

            if !self.volumes.is_empty() {
                let mut all_v = Vec::new();
                let mut all_i = Vec::new();
                for vol in &self.volumes {
                    let base = (all_v.len() / 11) as u32;
                    let (v, i) = build_overlay_volume_mesh(vol, flat, relief, &elev_sampler);
                    all_v.extend_from_slice(&v);
                    all_i.extend(i.into_iter().map(|idx| idx + base));
                }
                if all_i.is_empty() {
                    self.volume_mesh = None;
                } else {
                    let vb_raw = f32_bytes(&all_v);
                    let ib_raw = u32_bytes(&all_i);
                    let byte_size = (vb_raw.len() + ib_raw.len()) as u64;
                    let vb = Buffer::with_contents(&self.device, "endure volumes vb", vk::BufferUsageFlags::VERTEX_BUFFER, &vb_raw)?;
                    let ib = Buffer::with_contents(&self.device, "endure volumes ib", vk::BufferUsageFlags::INDEX_BUFFER, &ib_raw)?;
                    self.volume_mesh = Some(DynamicMesh { vb, ib, index_count: all_i.len() as u32, byte_size });
                }
            } else {
                self.volume_mesh = None;
            }
        } else {
            self.route_mesh = None;
            self.volume_mesh = None;
        }

        // 2. 2D GPU pins + user location puck (Flat & Globe)
        self.update_pins_2d(context, frame, &proj)?;

        // 3. 2D vector layers (Flat & Globe)
        self.update_vector_layers_2d(context, frame, &proj)?;

        // 4. Raster tile overlays (Flat & Globe)
        self.update_raster_overlays(context, frame, &proj)?;

        // 5. MVT route overlays (Flat & Globe)
        self.update_mvt_routes(context, frame, &proj)?;

        Ok(())
    }

    fn update_pins_2d(&mut self, context: &FrameContext, frame: &Frame, proj: &SurfaceProjection) -> Result<(), VulkanError> {
        self.pins_scratch.clear();
        self.projected_pin_hits.clear();
        self.pins_active_count = 0;

        let ppp = context.pixels_per_point as f32;
        let w = context.draw_width.max(1) as f32;
        let h = context.draw_height.max(1) as f32;

        let push_inst = |buf: &mut Vec<u8>, screen: [f32; 2], radius: f32, stroke: f32, fill: [f32; 4], stroke_c: [f32; 4], kind: f32, heading_or_phase: f32, extra: f32, opacity: f32| {
            let floats = [
                screen[0], screen[1], radius, stroke,
                fill[0], fill[1], fill[2], fill[3],
                stroke_c[0], stroke_c[1], stroke_c[2], stroke_c[3],
                kind, heading_or_phase, extra, opacity,
            ];
            for v in floats {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };

        // User location: accuracy ring (kind 4), heading cone (kind 5), blue dot (kind 3).
        if self.user_location.visible
            && let Some(world) = proj.geo_to_world(self.user_location.lng, self.user_location.lat, 0.0)
            && let Some(screen) = proj.world_to_screen(world)
        {
            let pulse = (context.time_seconds as f32 * 1.4).fract();
            if self.user_location.accuracy_m > 0.0 {
                let acc_px = ((f64::from(self.user_location.accuracy_m) * proj.world_units_per_meter_at(self.user_location.lat) / proj.world_units_per_point().max(1e-12)) * context.pixels_per_point)
                    .clamp(14.0 * f64::from(ppp), 180.0 * f64::from(ppp)) as f32;
                push_inst(&mut self.pins_scratch, screen, acc_px, 2.0 * ppp, [0.16, 0.52, 0.98, 0.25], [0.16, 0.52, 0.98, 0.55], 4.0, pulse, acc_px, 1.0);
                self.pins_active_count += 1;
            }
            if let Some(heading_deg) = self.user_location.heading_deg {
                let heading_rad = heading_deg.to_radians() - context.view.presentation.camera_state.bearing as f32;
                push_inst(&mut self.pins_scratch, screen, 10.0 * ppp, 0.0, [0.16, 0.52, 0.98, 0.45], [0.0; 4], 5.0, heading_rad, 34.0 * ppp, 1.0);
                self.pins_active_count += 1;
            }
            push_inst(&mut self.pins_scratch, screen, 7.5 * ppp, 2.5 * ppp, [0.12, 0.48, 0.98, 1.0], [1.0, 1.0, 1.0, 1.0], 3.0, 0.0, 0.0, 1.0);
            self.pins_active_count += 1;
        }

        // Order pins by draw_priority then selected last (drawn on top).
        let mut order: Vec<usize> = (0..self.pins.len()).collect();
        order.sort_by(|&a, &b| {
            let pa = &self.pins[a];
            let pb = &self.pins[b];
            pa.selected.cmp(&pb.selected).then(pa.draw_priority.cmp(&pb.draw_priority))
        });

        for idx in order {
            let pin = &self.pins[idx];
            let Some(world) = proj.geo_to_world(pin.lng, pin.lat, 0.0) else { continue };
            let Some(screen) = proj.world_to_screen(world) else { continue };
            if screen[0] < -120.0 || screen[0] > w + 120.0 || screen[1] < -120.0 || screen[1] > h + 120.0 {
                continue;
            }
            let radius = pin.radius_px.max(3.0) * ppp;
            let stroke = pin.stroke_px.max(0.0) * ppp;
            let (kind, extra) = if pin.selected {
                (1.0, 6.0 * ppp)
            } else if pin.is_cluster {
                (2.0, 3.0 * ppp)
            } else {
                (0.0, 0.0)
            };
            push_inst(&mut self.pins_scratch, screen, radius, stroke, pin.color_rgba, pin.stroke_rgba, kind, 0.0, extra, 1.0);
            self.pins_active_count += 1;
            self.projected_pin_hits.push(ProjectedPinHit {
                pin_index: idx,
                screen_x: screen[0],
                screen_y: screen[1],
                hit_radius_px: (radius + stroke + 6.0 * ppp).max(22.0 * ppp),
                draw_priority: pin.draw_priority,
                selected: pin.selected,
            });
        }

        if self.pins_active_count == 0 {
            return Ok(());
        }
        let ubo_floats = [w, h, 1.0 / w, 1.0 / h, context.time_seconds as f32, ppp, 0.0, 0.0];
        let mut ubo_bytes = [0u8; PINS_2D_UNIFORM_BYTES as usize];
        for (chunk, v) in ubo_bytes.as_chunks_mut::<4>().0.iter_mut().zip(ubo_floats) {
            *chunk = v.to_le_bytes();
        }
        frame.write(&self.pins_uniform_buffer, 0, &ubo_bytes);

        if self.pins_active_count as usize > self.pins_capacity {
            let cap = (self.pins_active_count as usize).next_power_of_two().max(64);
            self.pins_instance_buffer = Buffer::per_frame(&self.device, "endure pins 2d inst", vk::BufferUsageFlags::STORAGE_BUFFER, cap as u64 * PIN_2D_INSTANCE_BYTES)?;
            self.pins_group = Group::new(&self.pins_layout, "endure pins 2d", &[Resource::Buffer(&self.pins_uniform_buffer), Resource::Buffer(&self.pins_instance_buffer)])?;
            self.pins_capacity = cap;
        }
        frame.write(&self.pins_instance_buffer, 0, &self.pins_scratch);
        Ok(())
    }

    fn update_vector_layers_2d(&mut self, context: &FrameContext, frame: &Frame, proj: &SurfaceProjection) -> Result<(), VulkanError> {
        self.vector_builder.clear();
        if self.vector_layers.is_empty() {
            self.vector_mesh = None;
            return Ok(());
        }
        let wupp = proj.world_units_per_point();
        let mut ordered_polys: Vec<&EndurePolygon2D> = Vec::new();
        let mut ordered_lines: Vec<&EndurePolyline2D> = Vec::new();
        let mut ordered_circles: Vec<&EndureCircle2D> = Vec::new();
        for layer in self.vector_layers.values() {
            ordered_polys.extend(&layer.polygons);
            ordered_lines.extend(&layer.polylines);
            ordered_circles.extend(&layer.circles);
        }
        ordered_polys.sort_by_key(|p| p.z_order);
        ordered_lines.sort_by_key(|l| l.z_order);
        ordered_circles.sort_by_key(|c| c.z_order);

        for poly in ordered_polys {
            self.vector_builder.push_polygon(poly, wupp, proj);
        }
        for line in ordered_lines {
            if line.casing_rgba[3] > 0.002 && line.casing_width_px > 0.1 {
                self.vector_builder.push_polyline(&line.points, f64::from(line.width_px + line.casing_width_px * 2.0) * wupp, line.casing_rgba, 0.2, proj);
            }
            self.vector_builder.push_polyline(&line.points, f64::from(line.width_px) * wupp, line.color_rgba, 0.2, proj);
        }
        for circle in ordered_circles {
            self.vector_builder.push_circle(circle, wupp, proj);
        }

        if self.vector_builder.is_empty() {
            self.vector_mesh = None;
            return Ok(());
        }
        let mut ubo = [0u8; OVERLAY_2D_UNIFORM_BYTES as usize];
        let mut floats = [0.0f32; 20];
        floats[0..16].copy_from_slice(&context.projection_view);
        floats[16..20].copy_from_slice(&[0.0002, 1.0, 0.0, 0.0]);
        for (chunk, v) in ubo.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
            *chunk = v.to_le_bytes();
        }
        frame.write(&self.vector_uniform_buffer, 0, &ubo);

        let vb_raw = f32_bytes(&self.vector_builder.verts);
        let ib_raw = u32_bytes(&self.vector_builder.indices);
        let byte_size = (vb_raw.len() + ib_raw.len()) as u64;
        let vb = Buffer::with_contents(&self.device, "endure vec2d vb", vk::BufferUsageFlags::VERTEX_BUFFER, &vb_raw)?;
        let ib = Buffer::with_contents(&self.device, "endure vec2d ib", vk::BufferUsageFlags::INDEX_BUFFER, &ib_raw)?;
        self.vector_mesh = Some(DynamicMesh { vb, ib, index_count: self.vector_builder.indices.len() as u32, byte_size });
        Ok(())
    }

    fn update_raster_overlays(&mut self, context: &FrameContext, frame: &Frame, proj: &SurfaceProjection) -> Result<(), VulkanError> {
        self.raster_draws.clear();
        // Drain async decode outcomes.
        let mut finished = Vec::new();
        if let Some(rx) = &self.raster_done_rx {
            while let Ok(outcome) = rx.try_recv() {
                finished.push(outcome);
            }
        }
        for outcome in finished {
            self.raster_in_flight.remove(&outcome.key);
            let still_valid = self.raster_overlays.get(&outcome.key.overlay_id).is_some_and(|e| e.url_generation == outcome.key.url_generation);
            if !still_valid {
                continue;
            }
            match outcome.result {
                Ok((w, h, rgba)) => {
                    let _ = self.upload_raster_tile(outcome.key, w, h, &rgba);
                }
                Err(_) => {
                    self.raster_failed_at.insert(outcome.key, Instant::now());
                }
            }
        }

        if self.raster_overlays.is_empty() {
            return Ok(());
        }
        let zoom = context.view.presentation.camera_state.zoom as f32;
        let now = Instant::now();
        let mut to_fetch: Vec<RasterFetchJob> = Vec::new();

        for (overlay_id, entry) in &self.raster_overlays {
            if !entry.config.visible {
                continue;
            }
            let opacity = compute_raster_zoom_opacity(entry.config.opacity, zoom, entry.config.fade_start_zoom, entry.config.fade_end_zoom);
            if opacity <= 0.002 {
                continue;
            }
            let target_z = (context.view.target_zoom.max(0) as u8).clamp(entry.config.min_zoom, entry.config.max_zoom);
            let mut wanted: HashSet<(u32, u32, i32)> = HashSet::new();
            for slot in &context.view.content.targets {
                let sz = slot.tile.z.max(0) as u8;
                let (tx, ty) = if sz >= target_z {
                    let shift = u32::from(sz - target_z).min(24);
                    ((slot.tile.x.max(0) as u32) >> shift, (slot.tile.y.max(0) as u32) >> shift)
                } else {
                    (slot.tile.x.max(0) as u32, slot.tile.y.max(0) as u32)
                };
                let max_c = 1u32 << u32::from(target_z.min(20));
                if tx < max_c && ty < max_c {
                    wanted.insert((tx, ty, slot.tile.wrap));
                }
            }

            let mut ubo_floats = [0.0f32; 20];
            ubo_floats[0..16].copy_from_slice(&context.projection_view);
            ubo_floats[16] = opacity;
            ubo_floats[17] = 0.0001;
            ubo_floats[18] = 0.0;
            ubo_floats[19] = 0.0;
            let mut ubo_bytes = [0u8; RASTER_UNIFORM_BYTES as usize];
            for (chunk, v) in ubo_bytes.as_chunks_mut::<4>().0.iter_mut().zip(ubo_floats) {
                *chunk = v.to_le_bytes();
            }

            for (tx, ty, wrap) in wanted {
                let key = RasterTileKey { overlay_id: overlay_id.clone(), url_generation: entry.url_generation, z: target_z, x: tx, y: ty };
                if let Some(tile) = self.raster_tiles.get_mut(&key) {
                    self.raster_lru_clock += 1;
                    tile.last_used = self.raster_lru_clock;
                    let (verts, indices) = build_raster_tile_mesh(target_z, tx, ty, wrap, proj);
                    let vb = Buffer::with_contents(&self.device, "endure raster vb", vk::BufferUsageFlags::VERTEX_BUFFER, &f32_bytes(&verts))?;
                    let ib = Buffer::with_contents(&self.device, "endure raster ib", vk::BufferUsageFlags::INDEX_BUFFER, &u32_bytes(&indices))?;
                    let uniform_buf = Buffer::with_contents(&self.device, "endure raster ubo", vk::BufferUsageFlags::UNIFORM_BUFFER, &ubo_bytes)?;
                    let uniform_group = Group::new(&self.raster_uniform_layout, "endure raster ubo", &[Resource::Buffer(&uniform_buf)])?;
                    self.raster_draws.push(PreparedRasterDraw { uniform_buf, uniform_group, tile_key: key, vb, ib, index_count: indices.len() as u32 });
                } else if !entry.config.url_template.is_empty()
                    && !self.raster_in_flight.contains(&key)
                    && self.raster_failed_at.get(&key).is_none_or(|t| now.duration_since(*t) >= FAILED_RETRY_COOLDOWN)
                {
                    let url = format_tile_url(&entry.config.url_template, target_z, tx, ty);
                    to_fetch.push(RasterFetchJob { key, url });
                }
            }
        }

        if !to_fetch.is_empty() {
            self.ensure_raster_workers();
            if let Some(tx) = &self.raster_job_tx {
                for job in to_fetch {
                    self.raster_in_flight.insert(job.key.clone());
                    let _ = tx.send(job);
                }
            }
        }
        let _ = frame;
        Ok(())
    }

    fn update_mvt_routes(&mut self, context: &FrameContext, frame: &Frame, proj: &SurfaceProjection) -> Result<(), VulkanError> {
        self.mvt_builder.clear();
        self.mvt_visible_keys.clear();

        let mut finished = Vec::new();
        if let Some(rx) = &self.mvt_done_rx {
            while let Ok(outcome) = rx.try_recv() {
                finished.push(outcome);
            }
        }
        for outcome in finished {
            self.mvt_in_flight.remove(&outcome.key);
            let still_valid = self.mvt_overlays.get(&outcome.key.overlay_id).is_some_and(|e| e.generation == outcome.key.generation);
            if !still_valid {
                continue;
            }
            match outcome.result {
                Ok(features) => {
                    self.mvt_lru_clock += 1;
                    self.mvt_tiles.insert(outcome.key, CachedMvtTile { features, last_used: self.mvt_lru_clock });
                }
                Err(_) => {
                    self.mvt_failed_at.insert(outcome.key, Instant::now());
                }
            }
        }

        if self.mvt_overlays.is_empty() {
            self.mvt_mesh = None;
            return Ok(());
        }

        let now = Instant::now();
        let wupp = proj.world_units_per_point();
        let mut to_fetch: Vec<MvtFetchJob> = Vec::new();

        for (overlay_id, entry) in &self.mvt_overlays {
            if !entry.config.visible {
                continue;
            }
            let target_z = (context.view.target_zoom.max(0) as u8).clamp(entry.config.min_zoom, entry.config.max_zoom);
            let mut wanted: HashSet<(u32, u32)> = HashSet::new();
            for slot in &context.view.content.targets {
                let sz = slot.tile.z.max(0) as u8;
                let (tx, ty) = if sz >= target_z {
                    let shift = u32::from(sz - target_z).min(24);
                    ((slot.tile.x.max(0) as u32) >> shift, (slot.tile.y.max(0) as u32) >> shift)
                } else {
                    (slot.tile.x.max(0) as u32, slot.tile.y.max(0) as u32)
                };
                let max_c = 1u32 << u32::from(target_z.min(20));
                if tx < max_c && ty < max_c {
                    wanted.insert((tx, ty));
                }
            }
            for (tx, ty) in wanted {
                let key = MvtTileKey { overlay_id: overlay_id.clone(), generation: entry.generation, z: target_z, x: tx, y: ty };
                if let Some(tile) = self.mvt_tiles.get_mut(&key) {
                    self.mvt_lru_clock += 1;
                    tile.last_used = self.mvt_lru_clock;
                    self.mvt_visible_keys.push((overlay_id.clone(), key));
                    for feat in &tile.features {
                        if !activity_matches(&entry.config.filter_activity_types, &feat.hit.activity_type) {
                            continue;
                        }
                        let is_selected = entry.config.selected_route_ids.iter().any(|s| s == &feat.hit.id);
                        let color = route_activity_color(&feat.hit.activity_type);
                        for line in &feat.lines {
                            if is_selected {
                                self.mvt_builder.push_polyline(line, 11.0 * wupp, [1.0, 1.0, 1.0, 0.85], 0.35, proj);
                                self.mvt_builder.push_polyline(line, 5.5 * wupp, color, 0.2, proj);
                            } else {
                                self.mvt_builder.push_polyline(line, 3.6 * wupp, color, 0.25, proj);
                            }
                        }
                    }
                } else if !entry.config.url_template.is_empty()
                    && !self.mvt_in_flight.contains(&key)
                    && self.mvt_failed_at.get(&key).is_none_or(|t| now.duration_since(*t) >= FAILED_RETRY_COOLDOWN)
                {
                    let url = format_tile_url(&entry.config.url_template, target_z, tx, ty);
                    to_fetch.push(MvtFetchJob { key, url, source_layer: entry.config.source_layer.clone() });
                }
            }
        }

        if !to_fetch.is_empty() {
            self.ensure_mvt_workers();
            if let Some(tx) = &self.mvt_job_tx {
                for job in to_fetch {
                    self.mvt_in_flight.insert(job.key.clone());
                    let _ = tx.send(job);
                }
            }
        }

        if self.mvt_builder.is_empty() {
            self.mvt_mesh = None;
            return Ok(());
        }
        let mut ubo = [0u8; OVERLAY_2D_UNIFORM_BYTES as usize];
        let mut floats = [0.0f32; 20];
        floats[0..16].copy_from_slice(&context.projection_view);
        floats[16..20].copy_from_slice(&[0.0003, 1.0, 0.0, 0.0]);
        for (chunk, v) in ubo.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
            *chunk = v.to_le_bytes();
        }
        frame.write(&self.mvt_uniform_buffer, 0, &ubo);

        let vb_raw = f32_bytes(&self.mvt_builder.verts);
        let ib_raw = u32_bytes(&self.mvt_builder.indices);
        let byte_size = (vb_raw.len() + ib_raw.len()) as u64;
        let vb = Buffer::with_contents(&self.device, "endure mvt vb", vk::BufferUsageFlags::VERTEX_BUFFER, &vb_raw)?;
        let ib = Buffer::with_contents(&self.device, "endure mvt ib", vk::BufferUsageFlags::INDEX_BUFFER, &ib_raw)?;
        self.mvt_mesh = Some(DynamicMesh { vb, ib, index_count: self.mvt_builder.indices.len() as u32, byte_size });
        Ok(())
    }

    pub fn encode_app_layers(&self, pass: &mut Pass<'_>) {
        // 1. Raster overlays first (under vector layers & routes).
        if !self.raster_draws.is_empty() {
            pass.set_pipeline(&self.raster_pipeline);
            for draw in &self.raster_draws {
                let Some(tile) = self.raster_tiles.get(&draw.tile_key) else { continue };
                let _ = &draw.uniform_buf;
                pass.set_group(0, &draw.uniform_group);
                pass.set_group(1, &tile.group);
                pass.set_vertex_buffer(0, &draw.vb, 0);
                pass.set_index_buffer(&draw.ib, 0, vk::IndexType::UINT32);
                pass.draw_indexed(0..draw.index_count, 0, 0..1);
            }
        }
        // 2. 2D app vector layers (polygons, polylines, circles).
        if let Some(mesh) = &self.vector_mesh {
            pass.set_pipeline(&self.overlay2d_pipeline);
            pass.set_group(0, &self.vector_uniform_group);
            pass.set_vertex_buffer(0, &mesh.vb, 0);
            pass.set_index_buffer(&mesh.ib, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        // 3. Secondary MVT routes.
        if let Some(mesh) = &self.mvt_mesh {
            pass.set_pipeline(&self.overlay2d_pipeline);
            pass.set_group(0, &self.mvt_uniform_group);
            pass.set_vertex_buffer(0, &mesh.vb, 0);
            pass.set_index_buffer(&mesh.ib, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        // 4. 3D terrain-draped routes.
        if let Some(mesh) = &self.route_mesh {
            pass.set_pipeline(&self.route_pipeline);
            pass.set_group(0, &self.overlay3d_camera_group);
            pass.set_vertex_buffer(0, &mesh.vb, 0);
            pass.set_index_buffer(&mesh.ib, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        // 5. 3D hazard/AQI volumes.
        if let Some(mesh) = &self.volume_mesh {
            pass.set_pipeline(&self.volume_pipeline);
            pass.set_group(0, &self.overlay3d_camera_group);
            pass.set_vertex_buffer(0, &mesh.vb, 0);
            pass.set_index_buffer(&mesh.ib, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }

    pub fn encode_pins(&self, pass: &mut Pass<'_>) {
        if self.pins_active_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pins_pipeline);
        pass.set_group(0, &self.pins_group);
        pass.draw(0..6, 0..self.pins_active_count);
    }
}
