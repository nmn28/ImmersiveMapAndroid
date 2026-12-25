// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Endure ground water & swimming pool coping renderer (`endure/endure-water.wgsl`).
//!
//! Renders tile-local water surfaces and matte pool coping (`PoolCoping`/`PoolTile`
//! material IDs >= 5.5) with animated ripples, seasonal ice, GPU terrain relief lifts,
//! nearest-hit ray picking (`EndurePickKind::GroundWater`), and GPU byte accounting.

use std::collections::BTreeMap;
use std::sync::Arc;

use ash::vk;
use map_frame::planner::T;
use map_geo::FlatRenderState;
use map_geo::matrix::{self, Mat4};

use crate::frame::FrameContext;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

use super::geometry::{
    compute_vertex_aabb, flat_world_to_geo, mercator_tile_size_meters, parse_endure_tile_key,
    tile_local_model_matrix, transform_dir, transform_point,
};
use super::picking::{ray_aabb_intersect, ray_triangle_intersect};
use super::types::{
    ENDURE_BUILDING_TILE_BYTES, ENDURE_SURFACE_RELIEF_UNIFORM_BYTES, ENDURE_WATER_CAMERA_BYTES,
    ENDURE_WATER_VERTEX_FLOATS, ENDURE_WATER_VERTEX_STRIDE, EndurePickKind, EndurePickResult,
};

const WATER_SHADER: &str = "endure/endure-water.wgsl";

fn pack_water_camera(projection_view: &[f32; 16], eye: [f64; 3], meters_per_unit: f32, reflection_params: [f32; 4]) -> [u8; ENDURE_WATER_CAMERA_BYTES as usize] {
    let mut floats = [0.0f32; 24];
    floats[0..16].copy_from_slice(projection_view);
    floats[16] = eye[0] as f32;
    floats[17] = eye[1] as f32;
    floats[18] = eye[2] as f32;
    floats[19] = meters_per_unit;
    floats[20..24].copy_from_slice(&reflection_params);
    let mut out = [0u8; ENDURE_WATER_CAMERA_BYTES as usize];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *chunk = v.to_le_bytes();
    }
    out
}

/// Selected planar water reflection plane and strength for the current frame
/// (gated via Tiltshift `src/gl/reflection.ts` `river()`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct WaterReflectionPlan {
    pub strength: f32,
    pub plane_z_world: f32,
    pub mirror_pv: [f32; 16],
    pub mirror_eye: [f64; 3],
    pub clip_z_world: f32,
}

fn reflect_z_projection_view(pv: &[f32; 16], plane_z: f32) -> [f32; 16] {
    let mut out = *pv;
    let two_z = 2.0 * plane_z;
    for r in 0..4 {
        let m02 = pv[8 + r];
        out[8 + r] = -m02;
        out[12 + r] = pv[12 + r] + two_z * m02;
    }
    out
}

fn unproject_ndc(inv_pv: &Mat4, ndc: [f64; 3]) -> [f64; 3] {
    let x = inv_pv[0] * ndc[0] + inv_pv[4] * ndc[1] + inv_pv[8] * ndc[2] + inv_pv[12];
    let y = inv_pv[1] * ndc[0] + inv_pv[5] * ndc[1] + inv_pv[9] * ndc[2] + inv_pv[13];
    let z = inv_pv[2] * ndc[0] + inv_pv[6] * ndc[1] + inv_pv[10] * ndc[2] + inv_pv[14];
    let w = inv_pv[3] * ndc[0] + inv_pv[7] * ndc[1] + inv_pv[11] * ndc[2] + inv_pv[15];
    if w.abs() > 1e-12 { [x / w, y / w, z / w] } else { [x, y, z] }
}

fn compute_water_area_stats(vertices: &[f32], indices: &[u32]) -> (bool, f64, [f64; 3], f64) {
    let vcount = vertices.len() / ENDURE_WATER_VERTEX_FLOATS;
    let mut has_animated = false;
    let mut area_sum = 0.0_f64;
    let mut cx_sum = 0.0_f64;
    let mut cy_sum = 0.0_f64;
    let mut cz_sum = 0.0_f64;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vcount || i1 >= vcount || i2 >= vcount { continue; }
        let o0 = i0 * ENDURE_WATER_VERTEX_FLOATS;
        let o1 = i1 * ENDURE_WATER_VERTEX_FLOATS;
        let o2 = i2 * ENDURE_WATER_VERTEX_FLOATS;
        let mat = (vertices[o0 + 9].max(0.0) + 0.5) as u32;
        if !matches!(mat, 16 | 17 | 39 | 40 | 41) { continue; }
        has_animated = true;
        let p0 = [f64::from(vertices[o0]), f64::from(vertices[o0 + 1]), f64::from(vertices[o0 + 2])];
        let p1 = [f64::from(vertices[o1]), f64::from(vertices[o1 + 1]), f64::from(vertices[o1 + 2])];
        let p2 = [f64::from(vertices[o2]), f64::from(vertices[o2 + 1]), f64::from(vertices[o2 + 2])];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let area = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
        if !area.is_finite() || area <= 1e-6 { continue; }
        area_sum += area;
        cx_sum += ((p0[0] + p1[0] + p2[0]) / 3.0) * area;
        cy_sum += ((p0[1] + p1[1] + p2[1]) / 3.0) * area;
        cz_sum += ((p0[2] + p1[2] + p2[2]) / 3.0) * area;
        for p in [p0, p1, p2] {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
    }
    if area_sum <= 1e-3 {
        return (has_animated, 0.0, [0.0; 3], 0.0);
    }
    (has_animated, area_sum, [cx_sum / area_sum, cy_sum / area_sum, cz_sum / area_sum], 0.5 * (max_x - min_x).hypot(max_y - min_y))
}

fn pack_water_tile(model: &Mat4, origin_metres_and_scale: [f32; 4]) -> [u8; ENDURE_BUILDING_TILE_BYTES as usize] {
    let mut floats = [0.0f32; 20];
    for i in 0..16 {
        floats[i] = model[i] as f32;
    }
    floats[16..20].copy_from_slice(&origin_metres_and_scale);
    let mut out = [0u8; ENDURE_BUILDING_TILE_BYTES as usize];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *chunk = v.to_le_bytes();
    }
    out
}

fn pack_water_relief(subrect_vec: [f32; 4], frame_vec: [f32; 4]) -> [u8; ENDURE_SURFACE_RELIEF_UNIFORM_BYTES as usize] {
    let floats = [subrect_vec[0], subrect_vec[1], subrect_vec[2], subrect_vec[3], frame_vec[0], frame_vec[1], frame_vec[2], frame_vec[3]];
    let mut out = [0u8; ENDURE_SURFACE_RELIEF_UNIFORM_BYTES as usize];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *chunk = v.to_le_bytes();
    }
    out
}

fn f32_slice_as_bytes(slice: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_slice_as_bytes(slice: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct GroundWaterTile {
    tile_lat: f64,
    tile_lng: f64,
    parsed_tile: Option<T>,
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,
    tile_uniform: Buffer,
    tile_group: Group,
    relief_uniform: Buffer,
    relief_group: Group,
    cached_terrain_id: Option<u64>,
    cpu_vertices: Vec<f32>,
    cpu_indices: Vec<u32>,
    local_aabb: Option<([f32; 3], [f32; 3])>,
    has_animated_water: bool,
    water_area_m2: f64,
    water_centroid_local: [f64; 3],
    water_radius_m: f64,
    byte_size: u64,
}

pub(crate) struct EndureWaterRenderer {
    device: Arc<Device>,
    pipeline: Pipeline,
    camera_layout: GroupLayout,
    tile_layout: GroupLayout,
    relief_layout: GroupLayout,
    relief_sampler: Sampler,
    reflection_sampler: Sampler,
    dummy_relief_image: Image,
    fallback_reflection_image: Image,
    env_buffer: Buffer,
    camera_buffer: Buffer,
    camera_group: Group,
    bound_reflection_raw: vk::Image,
    tiles: BTreeMap<String, GroundWaterTile>,
}

impl EndureWaterRenderer {
    pub fn new(device: &Arc<Device>, pass: &FramePass, env_buffer: &Buffer) -> Result<Self, VulkanError> {
        let wgsl = map_shaders::module(WATER_SHADER).map_err(|e| VulkanError::new(format!("missing shader {WATER_SHADER}: {e}")))?;
        let shader = Shader::new("endure water", &wgsl)?;

        let camera_layout = GroupLayout::new(device, "endure water camera", &[Binding::Uniform, Binding::Uniform, Binding::Image, Binding::Sampler])?;
        let tile_layout = GroupLayout::new(device, "endure water tile", &[Binding::Uniform])?;
        let relief_layout = GroupLayout::new(device, "endure water relief", &[Binding::Uniform, Binding::Image, Binding::Sampler])?;

        let vertex_buffer = VertexBuffer {
            stride: ENDURE_WATER_VERTEX_STRIDE,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, vk::Format::R32G32B32_SFLOAT, 12),
                (2, vk::Format::R32G32B32_SFLOAT, 24),
                (3, vk::Format::R32_SFLOAT, 36),
            ],
        };

        let pipeline = Pipeline::new(
            device,
            pass,
            &PipelineDescription {
                name: "endure water",
                shader: &shader,
                constants: &[],
                vertex: "vs_main",
                fragment: "fs_main",
                groups: &[&camera_layout, &tile_layout, &relief_layout],
                buffers: &[vertex_buffer],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: false, bias: -1 },
                stencil: None,
                color: Color::Blended(Blend::OVER),
                subpass: Subpass::World,
            },
        )?;

        let relief_sampler = Sampler::linear(device)?;
        let reflection_sampler = Sampler::linear(device)?;
        let dummy_relief_image = Image::sampled(device, "endure water dummy relief", vk::Format::R16_SFLOAT, 1, 1, Some(&[0u8, 0u8]))?;
        let fallback_reflection_image = Image::sampled(device, "endure water fallback reflection", vk::Format::R8G8B8A8_UNORM, 1, 1, Some(&[0u8, 0, 0, 0]))?;
        let camera_buffer = Buffer::per_frame(device, "endure water camera", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_WATER_CAMERA_BYTES)?;
        let camera_group = Group::new(
            &camera_layout,
            "endure water camera",
            &[
                Resource::Buffer(&camera_buffer),
                Resource::Buffer(env_buffer),
                Resource::Image(&fallback_reflection_image),
                Resource::Sampler(&reflection_sampler),
            ],
        )?;
        let bound_reflection_raw = fallback_reflection_image.raw();

        Ok(Self {
            device: device.clone(),
            pipeline,
            camera_layout,
            tile_layout,
            relief_layout,
            relief_sampler,
            reflection_sampler,
            dummy_relief_image,
            fallback_reflection_image,
            env_buffer: env_buffer.clone(),
            camera_buffer,
            camera_group,
            bound_reflection_raw,
            tiles: BTreeMap::new(),
        })
    }

    pub fn upsert_ground_water_tile(
        &mut self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: &[f32],
        indices: &[u32],
    ) -> Result<(), String> {
        if vertices.is_empty() || indices.is_empty() {
            self.tiles.remove(&key);
            return Ok(());
        }
        if !vertices.len().is_multiple_of(ENDURE_WATER_VERTEX_FLOATS) {
            return Err(format!("ground water tile '{key}' vertex len {} not multiple of {ENDURE_WATER_VERTEX_FLOATS}", vertices.len()));
        }
        if !indices.len().is_multiple_of(3) {
            return Err(format!("ground water tile '{key}' index len {} not multiple of 3", indices.len()));
        }
        let v_bytes = f32_slice_as_bytes(vertices);
        let i_bytes = u32_slice_as_bytes(indices);
        let vertex_buffer = Buffer::with_contents(&self.device, &format!("endure water vb {key}"), vk::BufferUsageFlags::VERTEX_BUFFER, &v_bytes).map_err(|e| e.to_string())?;
        let index_buffer = Buffer::with_contents(&self.device, &format!("endure water ib {key}"), vk::BufferUsageFlags::INDEX_BUFFER, &i_bytes).map_err(|e| e.to_string())?;
        let tile_uniform = Buffer::per_frame(&self.device, &format!("endure water ubo {key}"), vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_BUILDING_TILE_BYTES).map_err(|e| e.to_string())?;
        let tile_group = Group::new(&self.tile_layout, "endure water tile", &[Resource::Buffer(&tile_uniform)]).map_err(|e| e.to_string())?;
        let relief_uniform = Buffer::per_frame(&self.device, &format!("endure water relief {key}"), vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_SURFACE_RELIEF_UNIFORM_BYTES).map_err(|e| e.to_string())?;
        let relief_group = Group::new(
            &self.relief_layout,
            "endure water relief",
            &[Resource::Buffer(&relief_uniform), Resource::Image(&self.dummy_relief_image), Resource::Sampler(&self.relief_sampler)],
        )
        .map_err(|e| e.to_string())?;

        let local_aabb = compute_vertex_aabb(vertices, ENDURE_WATER_VERTEX_FLOATS);
        let (has_animated_water, water_area_m2, water_centroid_local, water_radius_m) = compute_water_area_stats(vertices, indices);
        let byte_size = v_bytes.len() as u64 + i_bytes.len() as u64 + ENDURE_BUILDING_TILE_BYTES + ENDURE_SURFACE_RELIEF_UNIFORM_BYTES;
        self.tiles.insert(
            key.clone(),
            GroundWaterTile {
                tile_lat,
                tile_lng,
                parsed_tile: parse_endure_tile_key(&key),
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as u32,
                tile_uniform,
                tile_group,
                relief_uniform,
                relief_group,
                cached_terrain_id: None,
                cpu_vertices: vertices.to_vec(),
                cpu_indices: indices.to_vec(),
                local_aabb,
                has_animated_water,
                water_area_m2,
                water_centroid_local,
                water_radius_m,
                byte_size,
            },
        );
        Ok(())
    }

    pub fn remove_ground_water_tile(&mut self, key: &str) -> bool {
        self.tiles.remove(key).is_some()
    }

    pub fn has_tiles(&self) -> bool {
        !self.tiles.is_empty()
    }

    pub fn has_animated_water(&self) -> bool {
        self.tiles.values().any(|t| t.has_animated_water)
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn gpu_bytes(&self) -> u64 {
        self.tiles.values().map(|t| t.byte_size).sum()
    }

    pub fn buffer_count(&self) -> u32 {
        (self.tiles.len() * 4) as u32
    }

    pub fn clear(&mut self) {
        self.tiles.clear();
    }

    /// Evaluates Tiltshift `river()` gating for planar water reflection.
    /// Returns `None` when no animated water qualifies (zero GPU cost).
    pub fn evaluate_reflection(&self, context: &FrameContext, flat: &FlatRenderState, meters_per_unit: f32) -> Option<WaterReflectionPlan> {
        if self.tiles.is_empty() {
            return None;
        }
        let cs = &context.view.presentation.camera_state;
        let pitch_deg = cs.pitch.to_degrees();
        let lat_rad = map_geo::projection::latitude_from_normalized_world_y(cs.center_world_mercator[1]);
        let mpp = (156_543.03392 * lat_rad.cos().max(0.01)) / 2.0_f64.powf(cs.zoom);
        #[cfg(target_os = "android")]
        let limit = 1.78_f64;
        #[cfg(not(target_os = "android"))]
        let limit = 3.15_f64;
        if pitch_deg < 12.0 || mpp >= limit {
            return None;
        }
        let pv = &context.view.camera.projection_view;
        let inv_pv = matrix::inverted(pv)?;
        let eye = context.view.camera.eye;
        let near_c = unproject_ndc(&inv_pv, [0.0, 0.0, 0.0]);
        let far_c = unproject_ndc(&inv_pv, [0.0, 0.0, 1.0]);
        let fwd = [far_c[0] - near_c[0], far_c[1] - near_c[1], far_c[2] - near_c[2]];
        let fwd_len = (fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]).sqrt();
        if fwd_len <= 1e-9 { return None; }
        let cam_fwd = [fwd[0] / fwd_len, fwd[1] / fwd_len, fwd[2] / fwd_len];
        let mid_c = unproject_ndc(&inv_pv, [0.0, 0.0, 0.5]);
        let mid_t = unproject_ndc(&inv_pv, [0.0, 1.0, 0.5]);
        let mid_d = ((mid_c[0] - eye[0]).powi(2) + (mid_c[1] - eye[1]).powi(2) + (mid_c[2] - eye[2]).powi(2)).sqrt().max(1e-6);
        let tan_fov_y = (((mid_t[0] - mid_c[0]).powi(2) + (mid_t[1] - mid_c[1]).powi(2) + (mid_t[2] - mid_c[2]).powi(2)).sqrt() / mid_d).clamp(0.05, 4.0);
        let dw = f64::from(context.draw_width.max(1));
        let dh = f64::from(context.draw_height.max(1));
        let focal_px = (dh * 0.5) / tan_fov_y;
        let screen_px2 = dw * dh;
        let mpu = f64::from(meters_per_unit);
        let eye_z_m = eye[2] * mpu;

        let mut total_area = 0.0_f64;
        let mut best_score = 0.0_f64;
        let mut best_level_m = 0.0_f64;
        let mut level_votes: std::collections::HashMap<i32, f64> = std::collections::HashMap::new();

        for tile in self.tiles.values() {
            if !tile.has_animated_water || tile.water_area_m2 <= 1.0 { continue; }
            let (model, _, _) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, flat);
            let wc = transform_point(&model, tile.water_centroid_local);
            let rel = [wc[0] - eye[0], wc[1] - eye[1], wc[2] - eye[2]];
            let dist_m = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt() * mpu;
            if dist_m > 900.0 + tile.water_radius_m { continue; }
            let depth_m = (rel[0] * cam_fwd[0] + rel[1] * cam_fwd[1] + rel[2] * cam_fwd[2]) * mpu;
            if depth_m + tile.water_radius_m <= 1.0 { continue; }
            let cx = pv[0] * wc[0] + pv[4] * wc[1] + pv[8] * wc[2] + pv[12];
            let cy = pv[1] * wc[0] + pv[5] * wc[1] + pv[9] * wc[2] + pv[13];
            let cw = pv[3] * wc[0] + pv[7] * wc[1] + pv[11] * wc[2] + pv[15];
            if cw <= 1e-6 { continue; }
            let eff_depth_m = depth_m.max(10.0);
            let scale = focal_px / eff_depth_m;
            let ndc_pad = ((tile.water_radius_m * scale) / (dw.min(dh) * 0.5)).clamp(0.25, 2.0);
            if (cx / cw).abs() > 1.0 + ndc_pad || (cy / cw).abs() > 1.0 + ndc_pad { continue; }
            let z_m = wc[2] * mpu;
            let obliquity = ((eye_z_m - z_m).abs() / eff_depth_m).min(1.0);
            let size_px2 = tile.water_area_m2 * scale * scale * obliquity;
            total_area += size_px2;
            let bucket = (z_m * 2.0).round() as i32;
            let entry = level_votes.entry(bucket).or_insert(0.0);
            *entry += size_px2;
            if *entry > best_score {
                best_score = *entry;
                best_level_m = f64::from(bucket) * 0.5;
            }
        }
        let strength = ((total_area / screen_px2 - 0.003) * 45.0).clamp(0.0, 1.0)
            * ((limit - mpp) * 1.4).clamp(0.0, 1.0)
            * ((pitch_deg - 12.0) / 18.0).clamp(0.0, 1.0);
        if strength < 0.025 {
            return None;
        }
        let u = if mpu > 1e-12 { 1.0 / mpu } else { 1.0 };
        let plane_z_world = (best_level_m * u) as f32;
        Some(WaterReflectionPlan {
            strength: strength as f32,
            plane_z_world,
            mirror_pv: reflect_z_projection_view(&context.projection_view, plane_z_world),
            mirror_eye: [eye[0], eye[1], 2.0 * f64::from(plane_z_world) - eye[2]],
            clip_z_world: plane_z_world - (0.15 * u) as f32,
        })
    }

    pub fn bind_reflection_image(&mut self, reflection_image: Option<&Image>) -> Result<(), VulkanError> {
        let img = reflection_image.unwrap_or(&self.fallback_reflection_image);
        if img.raw() != self.bound_reflection_raw {
            self.camera_group = Group::new(
                &self.camera_layout,
                "endure water camera",
                &[
                    Resource::Buffer(&self.camera_buffer),
                    Resource::Buffer(&self.env_buffer),
                    Resource::Image(img),
                    Resource::Sampler(&self.reflection_sampler),
                ],
            )?;
            self.bound_reflection_raw = img.raw();
        }
        Ok(())
    }

    pub fn update(&mut self, context: &FrameContext, frame: &Frame, flat: &FlatRenderState, meters_per_unit: f32, reflection_params: [f32; 4]) -> Result<(), VulkanError> {
        if self.tiles.is_empty() {
            return Ok(());
        }
        frame.write(&self.camera_buffer, 0, &pack_water_camera(&context.projection_view, context.view.camera.eye, meters_per_unit, reflection_params));
        let ground_guard = context.ground.and_then(|g| g.lock().ok());
        for tile in self.tiles.values_mut() {
            let (model, origin, tile_u) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, flat);
            let origin_m_x = (origin[0] / tile_u.max(1e-12)) as f32;
            let origin_m_y = (origin[1] / tile_u.max(1e-12)) as f32;
            frame.write(&tile.tile_uniform, 0, &pack_water_tile(&model, [origin_m_x, origin_m_y, tile_u as f32, 0.0]));

            let mut wrote_relief = false;
            if let Some(ground) = ground_guard.as_ref()
                && ground.is_active()
                && let Some(pt) = tile.parsed_tile
                && let Some(lift) = ground.tile_lift_or_ancestor(pt, 0)
                && let Some(tex) = lift.texture()
            {
                let tid = lift.terrain_id();
                if tile.cached_terrain_id != Some(tid) {
                    tile.relief_group = Group::new(
                        &self.relief_layout,
                        "endure water relief",
                        &[Resource::Buffer(&tile.relief_uniform), Resource::Image(tex), Resource::Sampler(&self.relief_sampler)],
                    )?;
                    tile.cached_terrain_id = Some(tid);
                }
                let sub = lift.subrect();
                let tile_size_m = mercator_tile_size_meters(pt).max(1.0) as f32;
                frame.write(
                    &tile.relief_uniform,
                    0,
                    &pack_water_relief([sub[0], sub[1], sub[2], tile_size_m], [lift.rise_per_metre() as f32, lift.datum_metres() as f32, 1.0, 0.0]),
                );
                wrote_relief = true;
            }
            if !wrote_relief {
                frame.write(&tile.relief_uniform, 0, &pack_water_relief([0.0; 4], [0.0; 4]));
            }
        }
        Ok(())
    }

    pub fn encode(&self, pass: &mut Pass<'_>) {
        if self.tiles.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_group(0, &self.camera_group);
        for tile in self.tiles.values() {
            pass.set_group(1, &tile.tile_group);
            pass.set_group(2, &tile.relief_group);
            pass.set_vertex_buffer(0, &tile.vertex_buffer, 0);
            pass.set_index_buffer(&tile.index_buffer, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..tile.index_count, 0, 0..1);
        }
    }

    /// Nearest-hit ray picking against ground water / pool meshes.
    pub fn pick(&self, ray_origin: [f64; 3], ray_dir: [f64; 3], flat: &FlatRenderState, meters_per_unit: f64) -> Option<(f64, EndurePickResult)> {
        let mut best: Option<(f64, EndurePickResult)> = None;
        for (tile_key, tile) in &self.tiles {
            let Some((lmin, lmax)) = tile.local_aabb else { continue };
            let (model, _, _) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, flat);
            let Some(inv_model) = matrix::inverted(&model) else { continue };
            let local_orig = transform_point(&inv_model, ray_origin);
            let local_dir = transform_dir(&inv_model, ray_dir);
            let aabb_min = [f64::from(lmin[0]), f64::from(lmin[1]), f64::from(lmin[2]) - 1.0];
            let aabb_max = [f64::from(lmax[0]), f64::from(lmax[1]), f64::from(lmax[2]) + 1.0];
            if ray_aabb_intersect(local_orig, local_dir, aabb_min, aabb_max).is_none() {
                continue;
            }
            let vcount = tile.cpu_vertices.len() / ENDURE_WATER_VERTEX_FLOATS;
            for tri in tile.cpu_indices.as_chunks::<3>().0 {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= vcount || i1 >= vcount || i2 >= vcount {
                    continue;
                }
                let o0 = i0 * ENDURE_WATER_VERTEX_FLOATS;
                let o1 = i1 * ENDURE_WATER_VERTEX_FLOATS;
                let o2 = i2 * ENDURE_WATER_VERTEX_FLOATS;
                let v0 = [f64::from(tile.cpu_vertices[o0]), f64::from(tile.cpu_vertices[o0 + 1]), f64::from(tile.cpu_vertices[o0 + 2])];
                let v1 = [f64::from(tile.cpu_vertices[o1]), f64::from(tile.cpu_vertices[o1 + 1]), f64::from(tile.cpu_vertices[o1 + 2])];
                let v2 = [f64::from(tile.cpu_vertices[o2]), f64::from(tile.cpu_vertices[o2 + 1]), f64::from(tile.cpu_vertices[o2 + 2])];
                if let Some(t) = ray_triangle_intersect(local_orig, local_dir, v0, v1, v2)
                    && best.as_ref().is_none_or(|(bt, _)| t < *bt)
                {
                    let hit_world = [ray_origin[0] + ray_dir[0] * t, ray_origin[1] + ray_dir[1] * t, ray_origin[2] + ray_dir[2] * t];
                    let (lng, lat) = flat_world_to_geo([hit_world[0], hit_world[1]], flat);
                    let mat_id = tile.cpu_vertices[o0 + 9].round().max(0.0) as u64;
                    best = Some((
                        t,
                        EndurePickResult {
                            kind: EndurePickKind::GroundWater,
                            id: mat_id,
                            seed: tile.cpu_vertices[o0 + 9],
                            tile_key: tile_key.clone(),
                            lng,
                            lat,
                            elev_m: (local_orig[2] + local_dir[2] * t) as f32,
                            distance_m: (t * meters_per_unit) as f32,
                            model_id: String::new(),
                            landmark_slug: String::new(),
                        },
                    ));
                }
            }
        }
        best
    }
}
