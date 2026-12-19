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

fn pack_water_camera(projection_view: &[f32; 16], eye: [f64; 3], meters_per_unit: f32) -> [u8; ENDURE_WATER_CAMERA_BYTES as usize] {
    let mut floats = [0.0f32; 20];
    floats[0..16].copy_from_slice(projection_view);
    floats[16] = eye[0] as f32;
    floats[17] = eye[1] as f32;
    floats[18] = eye[2] as f32;
    floats[19] = meters_per_unit;
    let mut out = [0u8; ENDURE_WATER_CAMERA_BYTES as usize];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *chunk = v.to_le_bytes();
    }
    out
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
    byte_size: u64,
}

pub(crate) struct EndureWaterRenderer {
    device: Arc<Device>,
    pipeline: Pipeline,
    tile_layout: GroupLayout,
    relief_layout: GroupLayout,
    relief_sampler: Sampler,
    dummy_relief_image: Image,
    camera_buffer: Buffer,
    camera_group: Group,
    tiles: BTreeMap<String, GroundWaterTile>,
}

impl EndureWaterRenderer {
    pub fn new(device: &Arc<Device>, pass: &FramePass, env_buffer: &Buffer) -> Result<Self, VulkanError> {
        let wgsl = map_shaders::module(WATER_SHADER).map_err(|e| VulkanError::new(format!("missing shader {WATER_SHADER}: {e}")))?;
        let shader = Shader::new("endure water", &wgsl)?;

        let camera_layout = GroupLayout::new(device, "endure water camera", &[Binding::Uniform, Binding::Uniform])?;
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
        let dummy_relief_image = Image::sampled(device, "endure water dummy relief", vk::Format::R16_SFLOAT, 1, 1, Some(&[0u8, 0u8]))?;
        let camera_buffer = Buffer::per_frame(device, "endure water camera", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_WATER_CAMERA_BYTES)?;
        let camera_group = Group::new(&camera_layout, "endure water camera", &[Resource::Buffer(&camera_buffer), Resource::Buffer(env_buffer)])?;

        Ok(Self {
            device: device.clone(),
            pipeline,
            tile_layout,
            relief_layout,
            relief_sampler,
            dummy_relief_image,
            camera_buffer,
            camera_group,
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
        let has_animated_water = vertices
            .chunks_exact(ENDURE_WATER_VERTEX_FLOATS)
            .any(|v| matches!((v[9].max(0.0) + 0.5) as u32, 16 | 17 | 39 | 40 | 41));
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

    pub fn update(&mut self, context: &FrameContext, frame: &Frame, flat: &FlatRenderState, meters_per_unit: f32) -> Result<(), VulkanError> {
        if self.tiles.is_empty() {
            return Ok(());
        }
        frame.write(&self.camera_buffer, 0, &pack_water_camera(&context.projection_view, context.view.camera.eye, meters_per_unit));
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
