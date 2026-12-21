// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Endure pack-building kit instancing (`endure/endure-kit-tiles.wgsl`) and
//! instanced environmental props (`endure/endure-kits.wgsl`).
//!
//! - Pack-building kit tiles: normal pass, night-window pass (`kForceNightLit = 1.0`),
//!   and shadow caster pass (`vs_shadow`); IMKT v1 & v2 pack/chunk loaders;
//!   refcounted LRU mesh budget eviction; `KIT_MINIMUM_ZOOM` (14.5) density thinning
//!   and 600 m AABB distance culling; GPU relief lifts (`R16_SFLOAT`).
//! - Instanced environmental props: sRGB albedo textures, live suppression against
//!   `ReplacedBuildings::model_footprints` (reacting to `footprints_version`),
//!   ground-relief grounding (`relative_to_ground`), 600 m / 4500 m distance culling,
//!   shadow casting, and nearest-hit ray picking (`EndurePickKind::InstancedProp`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;

use ash::vk;
use map_frame::planner::T;
use map_geo::FlatRenderState;
use map_geo::matrix::{self, Mat4};
use map_geo::projection::world_mercator;

use crate::frame::FrameContext;
use crate::scene_models::math::Volume;
use crate::tiles::buildings::{STANDING_DEPTH, STANDING_STENCIL};
use crate::tiles::hidden_buildings::ArchiveModelFootprint;
use crate::tiles::pipelines::stencil;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

use super::geometry::{
    EndureReliefFrame, compute_vertex_aabb, flat_world_to_geo, geo_to_flat_world_relief,
    instance_world_matrix_with_ground, kit_density_share, kit_thinned_count,
    mercator_tile_size_meters, parse_endure_tile_key, prop_density_share, prop_thinned_count,
    resolve_prop_max_distance_m, tile_local_model_matrix, transform_dir, transform_point,
};
use super::immkit::{IMMKIT_CODEC_RAW, ImmKitContents, decode_immkit_v2_chunk, validate_immkit_v2_raw_payload};
use super::picking::ray_aabb_intersect;
use super::types::{
    DEFAULT_KIT_MESH_BUDGET_BYTES, ENDURE_FLAG_LANDMARK, ENDURE_INSTANCE_BYTES,
    ENDURE_KIT_CAMERA_BYTES, ENDURE_KIT_TILE_INSTANCE_FLOATS, ENDURE_KIT_TILE_INSTANCE_STRIDE,
    ENDURE_KIT_TILE_SLOT_BYTES, ENDURE_KIT_TILE_VERTEX_FLOATS, ENDURE_KIT_TILE_VERTEX_STRIDE,
    ENDURE_KIT_VERTEX_FLOATS, ENDURE_KIT_VERTEX_STRIDE, ENDURE_SURFACE_RELIEF_UNIFORM_BYTES,
    EndureInstanceInput, EndureKitBuildingPickSpan, EndurePickKind, EndurePickResult,
    KIT_MAX_DRAW_DISTANCE_METRES, KIT_MINIMUM_ZOOM, KitTileRange,
};

const KIT_TILES_SHADER: &str = "endure/endure-kit-tiles.wgsl";
const PROPS_SHADER: &str = "endure/endure-kits.wgsl";
const KIT_TILE_AABB_PAD_METRES: f32 = 40.0;
const STANDARD_PROP_CULL_METRES: f64 = 600.0;

fn pack_kit_camera(projection_view: &[f32; 16], eye: [f64; 3], meters_per_unit: f32, light_pv: &Mat4) -> [u8; ENDURE_KIT_CAMERA_BYTES as usize] {
    let mut floats = [0.0f32; 36];
    floats[0..16].copy_from_slice(projection_view);
    floats[16] = eye[0] as f32;
    floats[17] = eye[1] as f32;
    floats[18] = eye[2] as f32;
    floats[19] = meters_per_unit;
    for i in 0..16 {
        floats[20 + i] = light_pv[i] as f32;
    }
    let mut out = [0u8; ENDURE_KIT_CAMERA_BYTES as usize];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *chunk = v.to_le_bytes();
    }
    out
}

fn pack_surface_relief_uniform(subrect_vec: [f32; 4], frame_vec: [f32; 4]) -> [u8; ENDURE_SURFACE_RELIEF_UNIFORM_BYTES as usize] {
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

fn upload_srgb_texture(device: &Arc<Device>, name: &str, rgba: &[u8], width: u32, height: u32) -> Result<(Image, u64), VulkanError> {
    let w = width.max(1);
    let h = height.max(1);
    let expected = (w as usize) * (h as usize) * 4;
    let fallback;
    let data = if rgba.len() >= expected {
        &rgba[..expected]
    } else {
        fallback = vec![255u8; expected];
        &fallback
    };
    let image = Image::sampled(device, name, vk::Format::R8G8B8A8_SRGB, w, h, Some(data))?;
    Ok((image, expected as u64))
}

struct SharedKitPalette {
    _image: Image,
    group: Group,
    byte_size: u64,
}

struct LoadedImmKitPack {
    bytes: Vec<u8>,
    contents: ImmKitContents,
}

struct KitModuleMesh {
    palette_id: String,
    buffer: Buffer,
    index_offset: u64,
    std_index_count: u32,
    night_index_count: u32,
    byte_size: u64,
    last_used_frame: u64,
}

pub(crate) struct KitTileInstances {
    pub tile_lat: f64,
    pub tile_lng: f64,
    pub parsed_tile: Option<T>,
    instance_buffer: Buffer,
    instance_count: u32,
    ranges: Vec<KitTileRange>,
    pub building_spans: Vec<EndureKitBuildingPickSpan>,
    pub cached_span_lifts_m: Vec<f32>,
    aabb_min_m: [f32; 3],
    aabb_max_m: [f32; 3],
    relief_uniform: Buffer,
    relief_group: Group,
    cached_terrain_id: Option<u64>,
    cached_center_lift_world_z: f64,
    byte_size: u64,
}

struct KitTileDraw {
    tile_key: String,
    slot_idx: u32,
    thinned_ranges: Vec<(usize, u32)>,
}

struct RegisteredInstancedMesh {
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,
    _texture: Option<Image>,
    texture_group: Group,
    local_aabb: ([f32; 3], [f32; 3]),
    byte_size: u64,
}

struct InstancedBatch {
    asset_id: String,
    inputs: Vec<EndureInstanceInput>,
    cached_ground_m: Vec<Option<f32>>,
    instance_buffer: Buffer,
    instance_group: Group,
    capacity: usize,
    active_count: u32,
    max_draw_distance_m: f64,
    center_lng: f64,
    center_lat: f64,
    center_elev_m: f64,
    bounding_radius_m: f64,
    half_elev_span_m: f64,
    has_relative_to_ground: bool,
    byte_size: u64,
}

fn compute_batch_bounds(instances: &[EndureInstanceInput], mesh_radius_m: f64) -> (f64, f64, f64, f64, f64, f64, bool) {
    let mut min_lng = f64::INFINITY;
    let mut max_lng = f64::NEG_INFINITY;
    let mut min_lat = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    let mut min_elev = f64::INFINITY;
    let mut max_elev = f64::NEG_INFINITY;
    let mut max_scale = 1.0_f64;
    let mut max_draw_distance_m = 0.0_f64;
    let mut has_relative_to_ground = false;

    for inst in instances {
        min_lng = min_lng.min(inst.lng);
        max_lng = max_lng.max(inst.lng);
        min_lat = min_lat.min(inst.lat);
        max_lat = max_lat.max(inst.lat);
        let e = f64::from(inst.elev_m);
        min_elev = min_elev.min(e);
        max_elev = max_elev.max(e);
        let s = f64::from(inst.scale_xyz[0].abs().max(inst.scale_xyz[1].abs()).max(inst.scale_xyz[2].abs()));
        max_scale = max_scale.max(s);
        max_draw_distance_m = max_draw_distance_m.max(resolve_prop_max_distance_m(inst));
        if inst.relative_to_ground {
            has_relative_to_ground = true;
        }
    }

    if !min_lng.is_finite() {
        return (0.0, 0.0, 0.0, 0.0, 0.0, STANDARD_PROP_CULL_METRES, false);
    }
    let center_lng = 0.5 * (min_lng + max_lng);
    let center_lat = 0.5 * (min_lat + max_lat);
    let center_elev_m = 0.5 * (min_elev + max_elev);
    let pad_m = (mesh_radius_m * max_scale).max(25.0);
    let half_elev_span_m = 0.5 * (max_elev - min_elev) + pad_m;
    let bounding_radius_m = if (max_lng - min_lng) > 180.0 {
        f64::INFINITY
    } else {
        let cos_lat = center_lat.to_radians().cos().abs().max(0.05);
        let half_e_m = 0.5 * (max_lng - min_lng) * 111_320.0 * cos_lat;
        let half_n_m = 0.5 * (max_lat - min_lat) * 111_320.0;
        half_e_m.hypot(half_n_m) * 1.02 + pad_m
    };
    (center_lng, center_lat, center_elev_m, bounding_radius_m, half_elev_span_m, max_draw_distance_m, has_relative_to_ground)
}

pub struct KitSubsystemStats {
    pub kit_palette_bytes: u64,
    pub kit_palette_count: u32,
    pub kit_module_bytes: u64,
    pub kit_module_count: u32,
    pub kit_tile_instance_bytes: u64,
    pub kit_tile_count: u32,
    pub kit_instance_count: u32,
    pub kit_drawn_instances_last_frame: u32,
    pub kit_module_evictions_total: u64,
    pub kit_cpu_pack_bytes: u64,
    pub kit_module_refcounted_count: u32,
    pub props_bytes: u64,
    pub drawn_props: u32,
    pub buffer_count: u32,
    pub texture_count: u32,
}

pub(crate) struct EndureKitsRenderer {
    device: Arc<Device>,
    palette_sampler: Sampler,
    prop_sampler: Sampler,
    relief_sampler: Sampler,
    dummy_relief_image: Image,

    // Shared camera + env (@group(0) for both kits & props)
    camera_world_buffer: Buffer,
    camera_near_buffer: Buffer,
    camera_far_buffer: Buffer,
    camera_world_group: Group,
    camera_near_group: Group,
    camera_far_group: Group,
    empty_group: Group,

    // Pack-building kit tiles (`endure-kit-tiles.wgsl`)
    kit_tile_uniform_layout: GroupLayout,
    kit_palette_layout: GroupLayout,
    kit_relief_layout: GroupLayout,
    kit_tile_std_pipeline: Pipeline,
    kit_tile_night_pipeline: Pipeline,
    kit_tile_shadow_pipeline: Pipeline,
    kit_tile_uniforms_buf: Buffer,
    kit_tile_uniforms_group: Group,
    kit_tile_uniform_capacity_slots: usize,
    kit_tile_slots_scratch: Vec<u8>,
    kit_palettes: HashMap<String, SharedKitPalette>,
    default_palette_group: Group,
    _default_palette_image: Image,
    kit_modules: HashMap<String, KitModuleMesh>,
    kit_module_refcounts: HashMap<String, u32>,
    kit_modules_drawn_this_frame: HashSet<String>,
    kit_module_evictions_total: u64,
    kit_immkit_packs: HashMap<String, LoadedImmKitPack>,
    kit_mesh_budget_bytes: u64,
    kit_module_clock: u64,
    pub(crate) kit_tiles: BTreeMap<String, KitTileInstances>,
    kit_tile_draws: Vec<KitTileDraw>,
    kit_drawn_instances_last_frame: u32,

    // Instanced environmental props (`endure-kits.wgsl`)
    prop_instances_layout: GroupLayout,
    prop_texture_layout: GroupLayout,
    prop_pipeline: Pipeline,
    prop_shadow_pipeline: Pipeline,
    _white_prop_image: Image,
    white_prop_group: Group,
    instanced_meshes: HashMap<String, RegisteredInstancedMesh>,
    instanced_batches: BTreeMap<String, InstancedBatch>,
    instance_scratch: Vec<u8>,
    drawn_prop_count_last_frame: u32,
}

impl EndureKitsRenderer {
    pub fn new(
        device: &Arc<Device>,
        pass: &FramePass,
        caster_pass: &FramePass,
        env_buffer: &Buffer,
    ) -> Result<Self, VulkanError> {
        let palette_sampler = Sampler::nearest(device)?;
        let prop_sampler = Sampler::repeating(device)?;
        let relief_sampler = Sampler::linear(device)?;
        let dummy_relief_image = Image::sampled(device, "endure kit dummy relief", vk::Format::R16_SFLOAT, 1, 1, Some(&[0u8, 0u8]))?;
        let (default_palette_image, _) = upload_srgb_texture(device, "endure kit default palette", &[210, 210, 215, 255], 1, 1)?;
        let (white_prop_image, _) = upload_srgb_texture(device, "endure prop white fallback", &[255, 255, 255, 255], 1, 1)?;

        let camera_layout = GroupLayout::new(device, "endure kit camera", &[Binding::Uniform, Binding::Uniform])?;
        let empty_layout = GroupLayout::new(device, "endure kit empty", &[])?;
        let kit_tile_uniform_layout = GroupLayout::new(device, "endure kit tile uniform", &[Binding::MovingUniform])?;
        let kit_palette_layout = GroupLayout::new(device, "endure kit palette", &[Binding::Image, Binding::Sampler])?;
        let kit_relief_layout = GroupLayout::new(device, "endure kit relief", &[Binding::Uniform, Binding::Image, Binding::Sampler])?;

        let prop_instances_layout = GroupLayout::new(device, "endure prop instances", &[Binding::Storage])?;
        let prop_texture_layout = GroupLayout::new(device, "endure prop texture", &[Binding::Image, Binding::Sampler])?;

        // Compile `endure/endure-kit-tiles.wgsl`
        let kit_wgsl = map_shaders::module(KIT_TILES_SHADER).map_err(|e| VulkanError::new(format!("missing shader {KIT_TILES_SHADER}: {e}")))?;
        let kit_shader = Shader::new("endure kit tiles", &kit_wgsl)?;
        let kit_vb0 = VertexBuffer {
            stride: ENDURE_KIT_TILE_VERTEX_STRIDE,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, vk::Format::R32G32B32_SFLOAT, 12),
                (2, vk::Format::R32G32_SFLOAT, 24),
            ],
        };
        let kit_vb1 = VertexBuffer {
            stride: ENDURE_KIT_TILE_INSTANCE_STRIDE,
            is_per_instance: true,
            attributes: &[
                (3, vk::Format::R32G32B32A32_SFLOAT, 0),
                (4, vk::Format::R32G32B32A32_SFLOAT, 16),
                (5, vk::Format::R32G32B32A32_SFLOAT, 32),
                (6, vk::Format::R32G32B32A32_SFLOAT, 48),
            ],
        };
        let kit_shadow_vb0 = VertexBuffer {
            stride: ENDURE_KIT_TILE_VERTEX_STRIDE,
            is_per_instance: false,
            attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0)],
        };
        let kit_shadow_vb1 = VertexBuffer {
            stride: ENDURE_KIT_TILE_INSTANCE_STRIDE,
            is_per_instance: true,
            attributes: &[
                (3, vk::Format::R32G32B32A32_SFLOAT, 0),
                (4, vk::Format::R32G32B32A32_SFLOAT, 16),
                (5, vk::Format::R32G32B32A32_SFLOAT, 32),
            ],
        };

        let kit_std_desc = PipelineDescription {
            name: "endure kit tiles std",
            shader: &kit_shader,
            constants: &[],
            vertex: "vs_main",
            fragment: "fs_main",
            groups: &[&camera_layout, &kit_tile_uniform_layout, &kit_palette_layout, &kit_relief_layout],
            buffers: &[kit_vb0, kit_vb1],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::None,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        };
        let kit_night_desc = PipelineDescription {
            name: "endure kit tiles night",
            constants: &[("kForceNightLit", 1.0)],
            ..kit_std_desc
        };
        let mut kit_world = Pipeline::all(device, pass, &[kit_std_desc, kit_night_desc])?.into_iter();
        let kit_tile_std_pipeline = kit_world.next().expect("kit std pipeline");
        let kit_tile_night_pipeline = kit_world.next().expect("kit night pipeline");
        let kit_tile_shadow_pipeline = Pipeline::new(
            device,
            caster_pass,
            &PipelineDescription {
                name: "endure kit tiles shadow",
                shader: &kit_shader,
                constants: &[],
                vertex: "vs_shadow",
                fragment: "",
                groups: &[&camera_layout, &kit_tile_uniform_layout, &empty_layout, &kit_relief_layout],
                buffers: &[kit_shadow_vb0, kit_shadow_vb1],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                depth: STANDING_DEPTH,
                stencil: None,
                color: Color::Kept,
                subpass: Subpass::World,
            },
        )?;

        // Compile `endure/endure-kits.wgsl` (instanced props)
        let prop_wgsl = map_shaders::module(PROPS_SHADER).map_err(|e| VulkanError::new(format!("missing shader {PROPS_SHADER}: {e}")))?;
        let prop_shader = Shader::new("endure props", &prop_wgsl)?;
        let prop_vb = VertexBuffer {
            stride: ENDURE_KIT_VERTEX_STRIDE,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, vk::Format::R32G32B32_SFLOAT, 12),
                (2, vk::Format::R32G32_SFLOAT, 24),
                (3, vk::Format::R32_SFLOAT, 32),
            ],
        };
        let prop_shadow_vb = VertexBuffer {
            stride: ENDURE_KIT_VERTEX_STRIDE,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (3, vk::Format::R32_SFLOAT, 32),
            ],
        };
        let prop_pipeline = Pipeline::new(
            device,
            pass,
            &PipelineDescription {
                name: "endure props",
                shader: &prop_shader,
                constants: &[],
                vertex: "vs_main",
                fragment: "fs_main",
                groups: &[&camera_layout, &prop_instances_layout, &prop_texture_layout],
                buffers: &[prop_vb],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                depth: STANDING_DEPTH,
                stencil: Some(STANDING_STENCIL),
                color: Color::Replaced,
                subpass: Subpass::World,
            },
        )?;
        let prop_shadow_pipeline = Pipeline::new(
            device,
            caster_pass,
            &PipelineDescription {
                name: "endure props shadow",
                shader: &prop_shader,
                constants: &[],
                vertex: "vs_shadow",
                fragment: "",
                groups: &[&camera_layout, &prop_instances_layout],
                buffers: &[prop_shadow_vb],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                depth: STANDING_DEPTH,
                stencil: None,
                color: Color::Kept,
                subpass: Subpass::World,
            },
        )?;

        let camera_world_buffer = Buffer::per_frame(device, "endure kit camera world", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_KIT_CAMERA_BYTES)?;
        let camera_near_buffer = Buffer::per_frame(device, "endure kit camera near", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_KIT_CAMERA_BYTES)?;
        let camera_far_buffer = Buffer::per_frame(device, "endure kit camera far", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_KIT_CAMERA_BYTES)?;

        let camera_world_group = Group::new(&camera_layout, "endure kit cam world", &[Resource::Buffer(&camera_world_buffer), Resource::Buffer(env_buffer)])?;
        let camera_near_group = Group::new(&camera_layout, "endure kit cam near", &[Resource::Buffer(&camera_near_buffer), Resource::Buffer(env_buffer)])?;
        let camera_far_group = Group::new(&camera_layout, "endure kit cam far", &[Resource::Buffer(&camera_far_buffer), Resource::Buffer(env_buffer)])?;
        let empty_group = Group::new(&empty_layout, "endure kit empty", &[])?;

        let initial_slots = 32usize;
        let (kit_tile_uniforms_buf, kit_tile_uniforms_group) = Self::make_tile_uniforms(device, &kit_tile_uniform_layout, initial_slots)?;
        let default_palette_group = Group::new(&kit_palette_layout, "endure kit default palette", &[Resource::Image(&default_palette_image), Resource::Sampler(&palette_sampler)])?;
        let white_prop_group = Group::new(&prop_texture_layout, "endure prop white", &[Resource::Image(&white_prop_image), Resource::Sampler(&prop_sampler)])?;

        Ok(Self {
            device: device.clone(),
            palette_sampler,
            prop_sampler,
            relief_sampler,
            dummy_relief_image,
            camera_world_buffer,
            camera_near_buffer,
            camera_far_buffer,
            camera_world_group,
            camera_near_group,
            camera_far_group,
            empty_group,
            kit_tile_uniform_layout,
            kit_palette_layout,
            kit_relief_layout,
            kit_tile_std_pipeline,
            kit_tile_night_pipeline,
            kit_tile_shadow_pipeline,
            kit_tile_uniforms_buf,
            kit_tile_uniforms_group,
            kit_tile_uniform_capacity_slots: initial_slots,
            kit_tile_slots_scratch: Vec::new(),
            kit_palettes: HashMap::new(),
            default_palette_group,
            _default_palette_image: default_palette_image,
            kit_modules: HashMap::new(),
            kit_module_refcounts: HashMap::new(),
            kit_modules_drawn_this_frame: HashSet::new(),
            kit_module_evictions_total: 0,
            kit_immkit_packs: HashMap::new(),
            kit_mesh_budget_bytes: DEFAULT_KIT_MESH_BUDGET_BYTES,
            kit_module_clock: 0,
            kit_tiles: BTreeMap::new(),
            kit_tile_draws: Vec::new(),
            kit_drawn_instances_last_frame: 0,
            prop_instances_layout,
            prop_texture_layout,
            prop_pipeline,
            prop_shadow_pipeline,
            _white_prop_image: white_prop_image,
            white_prop_group,
            instanced_meshes: HashMap::new(),
            instanced_batches: BTreeMap::new(),
            instance_scratch: Vec::new(),
            drawn_prop_count_last_frame: 0,
        })
    }

    fn make_tile_uniforms(device: &Arc<Device>, layout: &GroupLayout, slots: usize) -> Result<(Buffer, Group), VulkanError> {
        let count = slots.max(1);
        let buffer = Buffer::per_frame(device, "endure kit tile uniforms", vk::BufferUsageFlags::UNIFORM_BUFFER, count as u64 * ENDURE_KIT_TILE_SLOT_BYTES)?;
        let group = Group::new(layout, "endure kit tile uniforms", &[Resource::Span { buffer: &buffer, offset: 0, size: 80 }])?;
        Ok((buffer, group))
    }

    // ---- Pack-building kit API ----

    pub fn set_kit_palette_rgba(&mut self, palette_id: String, rgba: &[u8], width: u32, height: u32) -> Result<(), VulkanError> {
        let (image, byte_size) = upload_srgb_texture(&self.device, &format!("endure kit palette {palette_id}"), rgba, width, height)?;
        let group = Group::new(&self.kit_palette_layout, "endure kit palette", &[Resource::Image(&image), Resource::Sampler(&self.palette_sampler)])?;
        self.kit_palettes.insert(palette_id, SharedKitPalette { _image: image, group, byte_size });
        Ok(())
    }

    pub fn has_kit_module(&self, module_key: &str) -> bool {
        self.kit_modules.contains_key(module_key)
    }

    pub fn set_kit_mesh_budget_bytes(&mut self, budget_bytes: u64) {
        self.kit_mesh_budget_bytes = budget_bytes;
        self.evict_kit_modules_to_budget(None);
    }

    pub fn register_kit_module(
        &mut self,
        module_key: String,
        palette_id: String,
        vertices: &[f32],
        std_indices: &[u32],
        night_indices: &[u32],
    ) -> Result<(), String> {
        if vertices.is_empty() || !vertices.len().is_multiple_of(ENDURE_KIT_TILE_VERTEX_FLOATS) {
            return Err(format!("kit module '{module_key}' invalid vertex length {}", vertices.len()));
        }
        if std_indices.is_empty() && night_indices.is_empty() {
            return Err(format!("kit module '{module_key}' has 0 indices"));
        }
        let v_bytes = f32_slice_as_bytes(vertices);
        let s_bytes = u32_slice_as_bytes(std_indices);
        let n_bytes = u32_slice_as_bytes(night_indices);
        self.upload_kit_module_bytes(module_key, palette_id, &v_bytes, &s_bytes, &n_bytes, std_indices.len() as u32, night_indices.len() as u32)
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_kit_module_bytes(
        &mut self,
        module_key: String,
        palette_id: String,
        v_bytes: &[u8],
        std_idx_bytes: &[u8],
        night_idx_bytes: &[u8],
        std_index_count: u32,
        night_index_count: u32,
    ) -> Result<(), String> {
        let mut combined = Vec::with_capacity(v_bytes.len() + std_idx_bytes.len() + night_idx_bytes.len() + 16);
        combined.extend_from_slice(v_bytes);
        while !combined.len().is_multiple_of(4) {
            combined.push(0);
        }
        let index_offset = combined.len() as u64;
        combined.extend_from_slice(std_idx_bytes);
        combined.extend_from_slice(night_idx_bytes);
        let byte_size = combined.len() as u64;
        let buffer = Buffer::with_contents(
            &self.device,
            &format!("endure kit module {module_key}"),
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER,
            &combined,
        )
        .map_err(|e| e.to_string())?;
        self.kit_module_clock += 1;
        let protect_key = module_key.clone();
        self.kit_modules.insert(
            module_key,
            KitModuleMesh {
                palette_id,
                buffer,
                index_offset,
                std_index_count,
                night_index_count,
                byte_size,
                last_used_frame: self.kit_module_clock,
            },
        );
        self.evict_kit_modules_to_budget(Some(&protect_key));
        Ok(())
    }

    pub fn load_kit_pack_immkit(&mut self, pack_id: String, bytes: Vec<u8>) -> Result<usize, String> {
        let contents = ImmKitContents::read(&bytes)?;
        let count = contents.len();
        self.kit_immkit_packs.insert(pack_id, LoadedImmKitPack { bytes, contents });
        Ok(count)
    }

    pub fn has_kit_pack_immkit(&self, pack_id: &str) -> bool {
        self.kit_immkit_packs.contains_key(pack_id)
    }

    pub fn unload_kit_pack_immkit(&mut self, pack_id: &str) -> bool {
        self.kit_immkit_packs.remove(pack_id).is_some()
    }

    pub fn register_kit_module_from_immkit(&mut self, pack_id: &str, module_id: &str, module_key: String, palette_id: String) -> Result<(), String> {
        let pack = self.kit_immkit_packs.get(pack_id).ok_or_else(|| format!("unknown immkit pack '{pack_id}'"))?;
        let entry = pack.contents.get(module_id).ok_or_else(|| format!("module '{module_id}' not found in pack '{pack_id}'"))?.clone();
        let v_bytes = pack.contents.vertex_bytes(&pack.bytes, &entry).to_vec();
        let s_bytes = pack.contents.std_index_bytes(&pack.bytes, &entry).to_vec();
        let n_bytes = pack.contents.night_index_bytes(&pack.bytes, &entry).to_vec();
        self.upload_kit_module_bytes(module_key, palette_id, &v_bytes, &s_bytes, &n_bytes, entry.std_index_count, entry.night_index_count)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_kit_module_immkit_v2_chunk(
        &mut self,
        module_key: String,
        palette_id: String,
        vertex_count: u32,
        std_index_count: u32,
        night_index_count: u32,
        codec: u32,
        chunk_bytes: &[u8],
    ) -> Result<(), String> {
        let owned;
        let raw: &[u8] = if codec == IMMKIT_CODEC_RAW {
            validate_immkit_v2_raw_payload(vertex_count, std_index_count, night_index_count, chunk_bytes)?;
            chunk_bytes
        } else {
            owned = decode_immkit_v2_chunk(vertex_count, std_index_count, night_index_count, codec, chunk_bytes)?;
            &owned
        };
        let v_len = vertex_count as usize * ENDURE_KIT_TILE_VERTEX_STRIDE as usize;
        let s_len = std_index_count as usize * 4;
        let n_len = night_index_count as usize * 4;
        self.upload_kit_module_bytes(
            module_key,
            palette_id,
            &raw[..v_len],
            &raw[v_len..v_len + s_len],
            &raw[v_len + s_len..v_len + s_len + n_len],
            std_index_count,
            night_index_count,
        )
    }

    fn evict_kit_modules_to_budget(&mut self, protect_key: Option<&str>) {
        let evicted = evict_lru_entries(
            &mut self.kit_modules,
            &self.kit_module_refcounts,
            &self.kit_modules_drawn_this_frame,
            self.kit_mesh_budget_bytes,
            protect_key,
            |m| m.byte_size,
            |m| m.last_used_frame,
        );
        self.kit_module_evictions_total = self.kit_module_evictions_total.saturating_add(evicted);
    }

    fn adjust_module_refcounts(&mut self, ranges: &[KitTileRange], delta: i32) {
        let mut seen: HashSet<&str> = HashSet::new();
        for r in ranges {
            if !seen.insert(r.module_key.as_str()) {
                continue;
            }
            if delta > 0 {
                *self.kit_module_refcounts.entry(r.module_key.clone()).or_insert(0) += delta as u32;
            } else {
                let dec = (-delta) as u32;
                if let Some(cnt) = self.kit_module_refcounts.get_mut(&r.module_key) {
                    *cnt = cnt.saturating_sub(dec);
                    if *cnt == 0 {
                        self.kit_module_refcounts.remove(&r.module_key);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_kit_tile_instances(
        &mut self,
        tile_key: String,
        tile_lat: f64,
        tile_lng: f64,
        instances: &[f32],
        ranges: Vec<KitTileRange>,
        building_spans: Vec<EndureKitBuildingPickSpan>,
    ) -> Result<(), String> {
        if instances.is_empty() || ranges.is_empty() {
            self.remove_kit_tile_instances(&tile_key);
            return Ok(());
        }
        if !instances.len().is_multiple_of(ENDURE_KIT_TILE_INSTANCE_FLOATS) {
            return Err(format!("kit tile '{tile_key}' instances len {} not multiple of {}", instances.len(), ENDURE_KIT_TILE_INSTANCE_FLOATS));
        }
        let instance_count = (instances.len() / ENDURE_KIT_TILE_INSTANCE_FLOATS) as u32;
        for r in &ranges {
            if u64::from(r.first_instance) + u64::from(r.instance_count) > u64::from(instance_count) {
                return Err(format!("kit tile '{tile_key}' range for '{}' exceeds instance count {instance_count}", r.module_key));
            }
        }

        let mut aabb_min_m = [f32::MAX; 3];
        let mut aabb_max_m = [f32::MIN; 3];
        for chunk in instances.as_chunks::<ENDURE_KIT_TILE_INSTANCE_FLOATS>().0 {
            // `endure-kit-tiles.wgsl` packs a row-major 3x4 affine + instMeta:
            // instRow0 = (r00, r01, r02, tx), instRow1 = (r10, r11, r12, ty),
            // instRow2 = (r20, r21, r22, tz), instMeta = (flags, seed, 0, 0).
            let tx = chunk[3];
            let ty = chunk[7];
            let tz = chunk[11];
            aabb_min_m[0] = aabb_min_m[0].min(tx - KIT_TILE_AABB_PAD_METRES);
            aabb_min_m[1] = aabb_min_m[1].min(ty - KIT_TILE_AABB_PAD_METRES);
            aabb_min_m[2] = aabb_min_m[2].min(tz);
            aabb_max_m[0] = aabb_max_m[0].max(tx + KIT_TILE_AABB_PAD_METRES);
            aabb_max_m[1] = aabb_max_m[1].max(ty + KIT_TILE_AABB_PAD_METRES);
            aabb_max_m[2] = aabb_max_m[2].max(tz + 80.0);
        }
        if !aabb_min_m[0].is_finite() {
            aabb_min_m = [0.0; 3];
            aabb_max_m = [0.0; 3];
        }

        let inst_bytes = f32_slice_as_bytes(instances);
        let instance_buffer = Buffer::with_contents(&self.device, &format!("endure kit tile {tile_key}"), vk::BufferUsageFlags::VERTEX_BUFFER, &inst_bytes)
            .map_err(|e| e.to_string())?;
        let relief_uniform = Buffer::per_frame(&self.device, "endure kit relief", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_SURFACE_RELIEF_UNIFORM_BYTES)
            .map_err(|e| e.to_string())?;
        let relief_group = Group::new(
            &self.kit_relief_layout,
            "endure kit relief",
            &[Resource::Buffer(&relief_uniform), Resource::Image(&self.dummy_relief_image), Resource::Sampler(&self.relief_sampler)],
        )
        .map_err(|e| e.to_string())?;

        if let Some(old) = self.kit_tiles.remove(&tile_key) {
            self.adjust_module_refcounts(&old.ranges, -1);
        }
        self.adjust_module_refcounts(&ranges, 1);

        let parsed_tile = parse_endure_tile_key(&tile_key);
        let cached_span_lifts_m = vec![0.0; building_spans.len()];
        let byte_size = inst_bytes.len() as u64 + ENDURE_SURFACE_RELIEF_UNIFORM_BYTES;
        self.kit_tiles.insert(
            tile_key,
            KitTileInstances {
                tile_lat,
                tile_lng,
                parsed_tile,
                instance_buffer,
                instance_count,
                ranges,
                building_spans,
                cached_span_lifts_m,
                aabb_min_m,
                aabb_max_m,
                relief_uniform,
                relief_group,
                cached_terrain_id: None,
                cached_center_lift_world_z: 0.0,
                byte_size,
            },
        );
        self.evict_kit_modules_to_budget(None);
        Ok(())
    }

    pub fn remove_kit_tile_instances(&mut self, tile_key: &str) -> bool {
        if let Some(old) = self.kit_tiles.remove(tile_key) {
            self.adjust_module_refcounts(&old.ranges, -1);
            self.evict_kit_modules_to_budget(None);
            true
        } else {
            false
        }
    }

    pub fn clear_kit_tile_instances(&mut self) {
        self.kit_tiles.clear();
        self.kit_module_refcounts.clear();
        self.kit_tile_draws.clear();
        self.kit_drawn_instances_last_frame = 0;
        self.evict_kit_modules_to_budget(None);
    }

    pub fn kit_drawn_instances_last_frame(&self) -> u32 {
        self.kit_drawn_instances_last_frame
    }

    // ---- Instanced environmental props API ----

    pub fn register_instanced_mesh(
        &mut self,
        asset_id: String,
        vertices: &[f32],
        indices: &[u32],
        texture_rgba: Option<(&[u8], u32, u32)>,
    ) -> Result<(), String> {
        if vertices.is_empty() || !vertices.len().is_multiple_of(ENDURE_KIT_VERTEX_FLOATS) {
            return Err(format!("instanced mesh '{asset_id}' invalid vertex length {}", vertices.len()));
        }
        if indices.is_empty() || !indices.len().is_multiple_of(3) {
            return Err(format!("instanced mesh '{asset_id}' invalid index length {}", indices.len()));
        }
        let v_bytes = f32_slice_as_bytes(vertices);
        let i_bytes = u32_slice_as_bytes(indices);
        let vertex_buffer = Buffer::with_contents(&self.device, &format!("endure prop vb {asset_id}"), vk::BufferUsageFlags::VERTEX_BUFFER, &v_bytes).map_err(|e| e.to_string())?;
        let index_buffer = Buffer::with_contents(&self.device, &format!("endure prop ib {asset_id}"), vk::BufferUsageFlags::INDEX_BUFFER, &i_bytes).map_err(|e| e.to_string())?;
        let (texture, texture_group, tex_bytes) = if let Some((rgba, w, h)) = texture_rgba {
            let (img, bytes) = upload_srgb_texture(&self.device, &format!("endure prop tex {asset_id}"), rgba, w, h).map_err(|e| e.to_string())?;
            let group = Group::new(&self.prop_texture_layout, "endure prop tex", &[Resource::Image(&img), Resource::Sampler(&self.prop_sampler)]).map_err(|e| e.to_string())?;
            (Some(img), group, bytes)
        } else {
            (None, self.white_prop_group.clone(), 0)
        };
        let local_aabb = compute_vertex_aabb(vertices, ENDURE_KIT_VERTEX_FLOATS).unwrap_or(([0.0; 3], [0.0; 3]));
        let byte_size = v_bytes.len() as u64 + i_bytes.len() as u64 + tex_bytes;
        self.instanced_meshes.insert(
            asset_id,
            RegisteredInstancedMesh {
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as u32,
                _texture: texture,
                texture_group,
                local_aabb,
                byte_size,
            },
        );
        Ok(())
    }

    pub fn set_instanced_batch(&mut self, batch_key: String, asset_id: String, instances: Vec<EndureInstanceInput>) -> Result<(), String> {
        if instances.is_empty() {
            self.instanced_batches.remove(&batch_key);
            return Ok(());
        }
        let capacity = instances.len().next_power_of_two().max(16);
        let byte_size = capacity as u64 * ENDURE_INSTANCE_BYTES;
        let instance_buffer = Buffer::per_frame(&self.device, &format!("endure prop batch {batch_key}"), vk::BufferUsageFlags::STORAGE_BUFFER, byte_size).map_err(|e| e.to_string())?;
        let instance_group = Group::new(&self.prop_instances_layout, "endure prop batch", &[Resource::Buffer(&instance_buffer)]).map_err(|e| e.to_string())?;
        let mesh_radius_m = self.instanced_meshes.get(&asset_id).map_or(8.0, |m| {
            let (mn, mx) = m.local_aabb;
            let rx = f64::from(mn[0].abs().max(mx[0].abs()));
            let ry = f64::from(mn[1].abs().max(mx[1].abs()));
            let rz = f64::from(mn[2].abs().max(mx[2].abs()));
            (rx * rx + ry * ry + rz * rz).sqrt()
        });
        let (center_lng, center_lat, center_elev_m, bounding_radius_m, half_elev_span_m, max_draw_distance_m, has_relative_to_ground) =
            compute_batch_bounds(&instances, mesh_radius_m);
        let cached_ground_m = vec![None; instances.len()];
        self.instanced_batches.insert(
            batch_key,
            InstancedBatch {
                asset_id,
                inputs: instances,
                cached_ground_m,
                instance_buffer,
                instance_group,
                capacity,
                active_count: 0,
                max_draw_distance_m,
                center_lng,
                center_lat,
                center_elev_m,
                bounding_radius_m,
                half_elev_span_m,
                has_relative_to_ground,
                byte_size,
            },
        );
        Ok(())
    }

    pub fn remove_instanced_batch(&mut self, batch_key: &str) -> bool {
        self.instanced_batches.remove(batch_key).is_some()
    }

    pub fn drawn_prop_count(&self) -> u32 {
        self.drawn_prop_count_last_frame
    }

    pub fn has_any_world_draws(&self) -> bool {
        !self.kit_tile_draws.is_empty() || self.drawn_prop_count_last_frame > 0
    }

    pub fn has_wind_sway(&self) -> bool {
        self.instanced_batches
            .values()
            .any(|b| b.active_count > 0 && b.inputs.iter().any(|i| (i.flags & super::types::ENDURE_FLAG_WIND_ENABLED) != 0))
    }

    pub fn clear(&mut self) {
        self.kit_tiles.clear();
        self.kit_module_refcounts.clear();
        self.kit_tile_draws.clear();
        self.kit_modules.clear();
        self.kit_palettes.clear();
        self.kit_immkit_packs.clear();
        self.kit_drawn_instances_last_frame = 0;
        self.instanced_batches.clear();
        self.instanced_meshes.clear();
        self.drawn_prop_count_last_frame = 0;
    }

    pub fn stats(&self) -> KitSubsystemStats {
        let kit_palette_bytes: u64 = self.kit_palettes.values().map(|p| p.byte_size).sum();
        let kit_module_bytes: u64 = self.kit_modules.values().map(|m| m.byte_size).sum();
        let kit_tile_instance_bytes: u64 = self.kit_tiles.values().map(|t| t.byte_size).sum();
        let kit_instance_count: u32 = self.kit_tiles.values().map(|t| t.instance_count).sum();
        let kit_cpu_pack_bytes: u64 = self.kit_immkit_packs.values().map(|p| p.bytes.len() as u64).sum();
        let props_bytes: u64 = self.instanced_meshes.values().map(|m| m.byte_size).sum::<u64>()
            + self.instanced_batches.values().map(|b| b.byte_size).sum::<u64>();
        let buffer_count = (self.kit_modules.len()
            + self.kit_tiles.len() * 2
            + self.instanced_meshes.len() * 2
            + self.instanced_batches.len()) as u32;
        let texture_count = (self.kit_palettes.len()
            + self.instanced_meshes.values().filter(|m| m._texture.is_some()).count()) as u32;
        KitSubsystemStats {
            kit_palette_bytes,
            kit_palette_count: self.kit_palettes.len() as u32,
            kit_module_bytes,
            kit_module_count: self.kit_modules.len() as u32,
            kit_tile_instance_bytes,
            kit_tile_count: self.kit_tiles.len() as u32,
            kit_instance_count,
            kit_drawn_instances_last_frame: self.kit_drawn_instances_last_frame,
            kit_module_evictions_total: self.kit_module_evictions_total,
            kit_cpu_pack_bytes,
            kit_module_refcounted_count: self.kit_module_refcounts.len() as u32,
            props_bytes,
            drawn_props: self.drawn_prop_count_last_frame,
            buffer_count,
            texture_count,
        }
    }

    // ---- Frame update & encode ----

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        context: &FrameContext,
        frame: &Frame,
        flat: &FlatRenderState,
        wupm: f64,
        meters_per_unit: f32,
        relief: EndureReliefFrame,
        footprints: &[ArchiveModelFootprint],
        footprints_version: u64,
        caster_hashes: &mut [std::collections::hash_map::DefaultHasher; 2],
        has_casters: &mut [bool; 2],
    ) -> Result<(), VulkanError> {
        let eye = context.view.camera.eye;
        let near_pv = context.shadows.map(|s| s.near.light_projection_view).unwrap_or(matrix::IDENTITY);
        let far_pv = context.shadows.and_then(|s| s.far.as_ref().map(|f| f.light_projection_view)).unwrap_or(near_pv);

        if !self.kit_tiles.is_empty() || !self.instanced_batches.is_empty() {
            frame.write(&self.camera_world_buffer, 0, &pack_kit_camera(&context.projection_view, eye, meters_per_unit, &near_pv));
            frame.write(&self.camera_near_buffer, 0, &pack_kit_camera(&context.projection_view, eye, meters_per_unit, &near_pv));
            frame.write(&self.camera_far_buffer, 0, &pack_kit_camera(&context.projection_view, eye, meters_per_unit, &far_pv));
        }

        // 1. Update GPU relief textures & span lifts for kit tiles.
        if let Some(shared_ground) = context.ground {
            let ground = shared_ground.lock().expect("ground heights");
            let active = ground.is_active();
            for tile in self.kit_tiles.values_mut() {
                let mut wrote = false;
                if active
                    && let Some(pt) = tile.parsed_tile
                    && let Some(lift) = ground.tile_lift_or_ancestor(pt, 0)
                {
                    let tile_size_m = mercator_tile_size_meters(pt).max(1.0);
                    if let Some(tex) = lift.texture() {
                        let tid = lift.terrain_id();
                        if tile.cached_terrain_id != Some(tid) {
                            tile.relief_group = Group::new(
                                &self.kit_relief_layout,
                                "endure kit relief",
                                &[Resource::Buffer(&tile.relief_uniform), Resource::Image(tex), Resource::Sampler(&self.relief_sampler)],
                            )?;
                            tile.cached_terrain_id = Some(tid);
                        }
                        let sub = lift.subrect();
                        frame.write(
                            &tile.relief_uniform,
                            0,
                            &pack_surface_relief_uniform([sub[0], sub[1], sub[2], tile_size_m as f32], [lift.rise_per_metre() as f32, lift.datum_metres() as f32, 1.0, 0.0]),
                        );
                        tile.cached_center_lift_world_z = lift.world_units(0.5, 0.5);
                        for (dst, span) in tile.cached_span_lifts_m.iter_mut().zip(&tile.building_spans) {
                            let cx = 0.5 * f64::from(span.min_x + span.max_x);
                            let cy = 0.5 * f64::from(span.min_y + span.max_y);
                            let u = (cx / tile_size_m).clamp(0.0, 1.0);
                            let v = (1.0 - cy / tile_size_m).clamp(0.0, 1.0);
                            *dst = lift.metres(u, v) as f32;
                        }
                        wrote = true;
                    }
                }
                if !wrote {
                    frame.write(&tile.relief_uniform, 0, &pack_surface_relief_uniform([0.0; 4], [0.0; 4]));
                    tile.cached_center_lift_world_z = 0.0;
                    tile.cached_span_lifts_m.fill(0.0);
                }
            }
            // Sample ground heights for relative-to-ground prop batches.
            for batch in self.instanced_batches.values_mut() {
                if active {
                    for (dst, inst) in batch.cached_ground_m.iter_mut().zip(&batch.inputs) {
                        *dst = if inst.relative_to_ground {
                            ground.elevation(inst.lng, inst.lat).map(|h| h as f32)
                        } else {
                            None
                        };
                    }
                } else {
                    batch.cached_ground_m.fill(None);
                }
            }
        } else {
            for tile in self.kit_tiles.values_mut() {
                frame.write(&tile.relief_uniform, 0, &pack_surface_relief_uniform([0.0; 4], [0.0; 4]));
                tile.cached_center_lift_world_z = 0.0;
                tile.cached_span_lifts_m.fill(0.0);
            }
            for batch in self.instanced_batches.values_mut() {
                batch.cached_ground_m.fill(None);
            }
        }

        // 2. Update instanced environmental props:
        //    - Zoom prefix-thinning by max_draw_distance_m tier (priority-ordered blue-noise prefix slice)
        //    - Fast per-tile bounding-sphere distance & frustum early-out (skips distant/off-screen tiles in O(1))
        //    - Filtering against archive model footprints + per-instance distance culling
        //    - 1 GPU instanced draw call per model per tile
        let view_frustum = Volume::new(&context.view.camera.projection_view);
        let shadow_frustums = [
            context.shadows.map(|s| Volume::new(&s.near.light_projection_view)),
            context.shadows.and_then(|s| s.far.as_ref().map(|f| Volume::new(&f.light_projection_view))),
        ];
        let mut total_props = 0u32;
        for (batch_key, batch) in &mut self.instanced_batches {
            if !self.instanced_meshes.contains_key(&batch.asset_id) {
                batch.active_count = 0;
                continue;
            }
            let share = prop_density_share(batch.max_draw_distance_m, context.planning_zoom);
            let prefix_len = prop_thinned_count(batch.inputs.len(), share);
            if prefix_len == 0 {
                batch.active_count = 0;
                continue;
            }
            if batch.bounding_radius_m.is_finite() {
                let (center_w, center_u) = geo_to_flat_world_relief(batch.center_lng, batch.center_lat, batch.center_elev_m, flat, relief);
                let horiz_dist_m = (center_w[0] - eye[0]).hypot(center_w[1] - eye[1]) / wupm.max(1e-12);
                if horiz_dist_m - batch.bounding_radius_m > batch.max_draw_distance_m {
                    batch.active_count = 0;
                    continue;
                }
                let relief_pad_m = if relief.is_active && batch.has_relative_to_ground { 250.0 } else { 0.0 };
                let frustum_center = if batch.has_relative_to_ground && relief.is_active {
                    let g0 = f64::from(batch.cached_ground_m.first().copied().flatten().unwrap_or(relief.datum_metres as f32));
                    let z = (g0 - relief.datum_metres) * relief.rise_per_metre + batch.center_elev_m * center_u;
                    [center_w[0], center_w[1], z]
                } else {
                    center_w
                };
                let frustum_radius = (batch.bounding_radius_m + batch.half_elev_span_m + relief_pad_m) * center_u;
                let in_view = view_frustum.holds_sphere(frustum_center, frustum_radius);
                let in_shadow = shadow_frustums.iter().flatten().any(|sf| sf.holds_sphere(frustum_center, frustum_radius));
                if !in_view && !in_shadow {
                    batch.active_count = 0;
                    continue;
                }
            }
            self.instance_scratch.clear();
            let mut active = 0u32;
            for (idx, inst) in batch.inputs[..prefix_len].iter().enumerate() {
                if !footprints.is_empty() && (inst.flags & ENDURE_FLAG_LANDMARK) == 0 {
                    let [nx, ny] = world_mercator(inst.lat.to_radians(), inst.lng.to_radians());
                    if footprints.iter().any(|fp| fp.contains_mercator_xyz(nx, ny, inst.elev_m)) {
                        continue;
                    }
                }
                let ground_m = batch.cached_ground_m.get(idx).copied().flatten();
                let (model, pos, _) = instance_world_matrix_with_ground(inst, ground_m, flat, relief);
                let dx = pos[0] - eye[0];
                let dy = pos[1] - eye[1];
                let dz = pos[2] - eye[2];
                let dist_m = (dx * dx + dy * dy + dz * dz).sqrt() / wupm.max(1e-12);
                let max_dist = resolve_prop_max_distance_m(inst);
                if dist_m > max_dist {
                    continue;
                }
                for &v in &model {
                    self.instance_scratch.extend_from_slice(&(v as f32).to_le_bytes());
                }
                self.instance_scratch.extend_from_slice(&inst.tint_rgb[0].to_le_bytes());
                self.instance_scratch.extend_from_slice(&inst.tint_rgb[1].to_le_bytes());
                self.instance_scratch.extend_from_slice(&inst.tint_rgb[2].to_le_bytes());
                self.instance_scratch.extend_from_slice(&(inst.flags as f32).to_le_bytes());
                active += 1;
            }
            if active as usize > batch.capacity {
                let new_cap = (active as usize).next_power_of_two().max(16);
                let new_bytes = new_cap as u64 * ENDURE_INSTANCE_BYTES;
                batch.instance_buffer = Buffer::per_frame(&self.device, &format!("endure prop batch {batch_key}"), vk::BufferUsageFlags::STORAGE_BUFFER, new_bytes)?;
                batch.instance_group = Group::new(&self.prop_instances_layout, "endure prop batch", &[Resource::Buffer(&batch.instance_buffer)])?;
                batch.capacity = new_cap;
                batch.byte_size = new_bytes;
            }
            batch.active_count = active;
            if !self.instance_scratch.is_empty() {
                frame.write(&batch.instance_buffer, 0, &self.instance_scratch);
                total_props = total_props.saturating_add(active);
                for i in 0..2 {
                    batch_key.hash(&mut caster_hashes[i]);
                    active.hash(&mut caster_hashes[i]);
                    footprints_version.hash(&mut caster_hashes[i]);
                    has_casters[i] = true;
                }
            }
        }
        self.drawn_prop_count_last_frame = total_props;

        // 3. Update pack-building kit tiles (KIT_MINIMUM_ZOOM, density ramp, 600m AABB cull).
        self.kit_tile_draws.clear();
        self.kit_modules_drawn_this_frame.clear();
        self.kit_drawn_instances_last_frame = 0;
        let kit_share = kit_density_share(context.planning_zoom);
        if !self.kit_tiles.is_empty() && kit_share > 0.0 {
            self.kit_module_clock += 1;
            self.kit_tile_slots_scratch.clear();
            let mut slot_idx = 0u32;
            for (tile_key, tile) in &self.kit_tiles {
                let (model, origin, tile_u) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, flat);
                let z_scale = model[10];
                let min_w = [
                    origin[0] + f64::from(tile.aabb_min_m[0]) * tile_u,
                    origin[1] + f64::from(tile.aabb_min_m[1]) * tile_u,
                    origin[2] + f64::from(tile.aabb_min_m[2]) * z_scale + tile.cached_center_lift_world_z,
                ];
                let max_w = [
                    origin[0] + f64::from(tile.aabb_max_m[0]) * tile_u,
                    origin[1] + f64::from(tile.aabb_max_m[1]) * tile_u,
                    origin[2] + f64::from(tile.aabb_max_m[2]) * z_scale + tile.cached_center_lift_world_z,
                ];
                let dx = (eye[0] - eye[0].clamp(min_w[0], max_w[0])) * f64::from(meters_per_unit);
                let dy = (eye[1] - eye[1].clamp(min_w[1], max_w[1])) * f64::from(meters_per_unit);
                let dz = (eye[2] - eye[2].clamp(min_w[2], max_w[2])) * f64::from(meters_per_unit);
                let aabb_dist_m = (dx * dx + dy * dy + dz * dz).sqrt() as f32;
                if aabb_dist_m > KIT_MAX_DRAW_DISTANCE_METRES {
                    continue;
                }

                let mut thinned_ranges = Vec::with_capacity(tile.ranges.len());
                let mut tile_drawn = 0u32;
                for (range_idx, range) in tile.ranges.iter().enumerate() {
                    let drawn = kit_thinned_count(range.instance_count, kit_share);
                    if drawn > 0
                        && let Some(module) = self.kit_modules.get_mut(&range.module_key)
                    {
                        module.last_used_frame = self.kit_module_clock;
                        self.kit_modules_drawn_this_frame.insert(range.module_key.clone());
                        thinned_ranges.push((range_idx, drawn));
                        tile_drawn = tile_drawn.saturating_add(drawn);
                    }
                }
                if thinned_ranges.is_empty() {
                    continue;
                }
                for &v in &model {
                    self.kit_tile_slots_scratch.extend_from_slice(&(v as f32).to_le_bytes());
                }
                for v in [origin[0] as f32, origin[1] as f32, origin[2] as f32, tile_u as f32] {
                    self.kit_tile_slots_scratch.extend_from_slice(&v.to_le_bytes());
                }
                self.kit_tile_slots_scratch.resize((slot_idx as usize + 1) * ENDURE_KIT_TILE_SLOT_BYTES as usize, 0);
                self.kit_tile_draws.push(KitTileDraw { tile_key: tile_key.clone(), slot_idx, thinned_ranges });
                self.kit_drawn_instances_last_frame = self.kit_drawn_instances_last_frame.saturating_add(tile_drawn);
                for i in 0..2 {
                    tile_key.hash(&mut caster_hashes[i]);
                    tile_drawn.hash(&mut caster_hashes[i]);
                    has_casters[i] = true;
                }
                slot_idx += 1;
            }
            if slot_idx > 0 {
                let needed = slot_idx as usize;
                if needed > self.kit_tile_uniform_capacity_slots {
                    let next_cap = needed.next_power_of_two().max(32);
                    (self.kit_tile_uniforms_buf, self.kit_tile_uniforms_group) = Self::make_tile_uniforms(&self.device, &self.kit_tile_uniform_layout, next_cap)?;
                    self.kit_tile_uniform_capacity_slots = next_cap;
                }
                frame.write(&self.kit_tile_uniforms_buf, 0, &self.kit_tile_slots_scratch);
            }
        }
        Ok(())
    }

    pub fn encode_world(&self, pass: &mut Pass<'_>) {
        // 1. Instanced environmental props (`endure-kits.wgsl`).
        if self.drawn_prop_count_last_frame > 0 {
            pass.set_pipeline(&self.prop_pipeline);
            pass.set_group(0, &self.camera_world_group);
            pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
            for batch in self.instanced_batches.values() {
                if batch.active_count == 0 {
                    continue;
                }
                let Some(mesh) = self.instanced_meshes.get(&batch.asset_id) else { continue };
                pass.set_group(1, &batch.instance_group);
                pass.set_group(2, &mesh.texture_group);
                pass.set_vertex_buffer(0, &mesh.vertex_buffer, 0);
                pass.set_index_buffer(&mesh.index_buffer, 0, vk::IndexType::UINT32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..batch.active_count);
            }
        }

        // 2. Pack-building kit tiles (`endure-kit-tiles.wgsl`): std submeshes, then night-window submeshes.
        if !self.kit_tile_draws.is_empty() {
            pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
            let mut any_night = false;
            let mut bound_std = false;
            for draw in &self.kit_tile_draws {
                let Some(tile) = self.kit_tiles.get(&draw.tile_key) else { continue };
                let mut tile_bound = false;
                for &(range_idx, drawn_count) in &draw.thinned_ranges {
                    let Some(range) = tile.ranges.get(range_idx) else { continue };
                    let Some(module) = self.kit_modules.get(&range.module_key) else { continue };
                    if module.night_index_count > 0 {
                        any_night = true;
                    }
                    if module.std_index_count == 0 {
                        continue;
                    }
                    if !bound_std {
                        pass.set_pipeline(&self.kit_tile_std_pipeline);
                        pass.set_group(0, &self.camera_world_group);
                        bound_std = true;
                    }
                    if !tile_bound {
                        pass.set_group_at(1, &self.kit_tile_uniforms_group, draw.slot_idx * ENDURE_KIT_TILE_SLOT_BYTES as u32);
                        pass.set_group(3, &tile.relief_group);
                        tile_bound = true;
                    }
                    let pal = self.kit_palettes.get(&module.palette_id).map_or(&self.default_palette_group, |p| &p.group);
                    pass.set_group(2, pal);
                    pass.set_vertex_buffer(0, &module.buffer, 0);
                    let inst_offset = u64::from(range.first_instance) * u64::from(ENDURE_KIT_TILE_INSTANCE_STRIDE);
                    pass.set_vertex_buffer(1, &tile.instance_buffer, inst_offset);
                    pass.set_index_buffer(&module.buffer, module.index_offset, vk::IndexType::UINT32);
                    pass.draw_indexed(0..module.std_index_count, 0, 0..drawn_count);
                }
            }
            if any_night {
                pass.set_pipeline(&self.kit_tile_night_pipeline);
                pass.set_group(0, &self.camera_world_group);
                for draw in &self.kit_tile_draws {
                    let Some(tile) = self.kit_tiles.get(&draw.tile_key) else { continue };
                    let mut tile_bound = false;
                    for &(range_idx, drawn_count) in &draw.thinned_ranges {
                        let Some(range) = tile.ranges.get(range_idx) else { continue };
                        let Some(module) = self.kit_modules.get(&range.module_key) else { continue };
                        if module.night_index_count == 0 {
                            continue;
                        }
                        if !tile_bound {
                            pass.set_group_at(1, &self.kit_tile_uniforms_group, draw.slot_idx * ENDURE_KIT_TILE_SLOT_BYTES as u32);
                            pass.set_group(3, &tile.relief_group);
                            tile_bound = true;
                        }
                        let pal = self.kit_palettes.get(&module.palette_id).map_or(&self.default_palette_group, |p| &p.group);
                        pass.set_group(2, pal);
                        pass.set_vertex_buffer(0, &module.buffer, 0);
                        let inst_offset = u64::from(range.first_instance) * u64::from(ENDURE_KIT_TILE_INSTANCE_STRIDE);
                        pass.set_vertex_buffer(1, &tile.instance_buffer, inst_offset);
                        pass.set_index_buffer(&module.buffer, module.index_offset, vk::IndexType::UINT32);
                        let start = module.std_index_count;
                        pass.draw_indexed(start..start + module.night_index_count, 0, 0..drawn_count);
                    }
                }
            }
        }
    }

    pub fn encode_casters(&self, pass: &mut Pass<'_>, window: usize) {
        let cam_group = if window == 0 { &self.camera_near_group } else { &self.camera_far_group };
        if self.drawn_prop_count_last_frame > 0 {
            pass.set_pipeline(&self.prop_shadow_pipeline);
            pass.set_group(0, cam_group);
            for batch in self.instanced_batches.values() {
                if batch.active_count == 0 {
                    continue;
                }
                let Some(mesh) = self.instanced_meshes.get(&batch.asset_id) else { continue };
                pass.set_group(1, &batch.instance_group);
                pass.set_vertex_buffer(0, &mesh.vertex_buffer, 0);
                pass.set_index_buffer(&mesh.index_buffer, 0, vk::IndexType::UINT32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..batch.active_count);
            }
        }
        if !self.kit_tile_draws.is_empty() {
            pass.set_pipeline(&self.kit_tile_shadow_pipeline);
            pass.set_group(0, cam_group);
            pass.set_group(2, &self.empty_group);
            for draw in &self.kit_tile_draws {
                let Some(tile) = self.kit_tiles.get(&draw.tile_key) else { continue };
                pass.set_group_at(1, &self.kit_tile_uniforms_group, draw.slot_idx * ENDURE_KIT_TILE_SLOT_BYTES as u32);
                pass.set_group(3, &tile.relief_group);
                for &(range_idx, drawn_count) in &draw.thinned_ranges {
                    let Some(range) = tile.ranges.get(range_idx) else { continue };
                    let Some(module) = self.kit_modules.get(&range.module_key) else { continue };
                    let total = module.std_index_count + module.night_index_count;
                    if total == 0 {
                        continue;
                    }
                    pass.set_vertex_buffer(0, &module.buffer, 0);
                    let inst_offset = u64::from(range.first_instance) * u64::from(ENDURE_KIT_TILE_INSTANCE_STRIDE);
                    pass.set_vertex_buffer(1, &tile.instance_buffer, inst_offset);
                    pass.set_index_buffer(&module.buffer, module.index_offset, vk::IndexType::UINT32);
                    pass.draw_indexed(0..total, 0, 0..drawn_count);
                }
            }
        }
    }

    // ---- Ray picking for instanced props & kit building spans ----

    #[allow(clippy::too_many_arguments)]
    pub fn pick_props(
        &self,
        ray_origin: [f64; 3],
        ray_dir: [f64; 3],
        flat: &FlatRenderState,
        relief: EndureReliefFrame,
        planning_zoom: f64,
        meters_per_unit: f64,
        footprints: &[ArchiveModelFootprint],
    ) -> Option<(f64, EndurePickResult)> {
        let mut best: Option<(f64, EndurePickResult)> = None;
        for (batch_key, batch) in &self.instanced_batches {
            let Some(mesh) = self.instanced_meshes.get(&batch.asset_id) else { continue };
            let share = prop_density_share(batch.max_draw_distance_m, planning_zoom);
            let prefix_len = prop_thinned_count(batch.inputs.len(), share);
            if prefix_len == 0 {
                continue;
            }
            let (lmin, lmax) = mesh.local_aabb;
            let aabb_min = [f64::from(lmin[0]), f64::from(lmin[1]), f64::from(lmin[2])];
            let aabb_max = [f64::from(lmax[0]), f64::from(lmax[1]), f64::from(lmax[2])];
            for (idx, inst) in batch.inputs[..prefix_len].iter().enumerate() {
                if !footprints.is_empty() && (inst.flags & ENDURE_FLAG_LANDMARK) == 0 {
                    let [nx, ny] = world_mercator(inst.lat.to_radians(), inst.lng.to_radians());
                    if footprints.iter().any(|fp| fp.contains_mercator_xyz(nx, ny, inst.elev_m)) {
                        continue;
                    }
                }
                let ground_m = batch.cached_ground_m.get(idx).copied().flatten();
                let (model, _, _) = instance_world_matrix_with_ground(inst, ground_m, flat, relief);
                let Some(inv_model) = matrix::inverted(&model) else { continue };
                let local_orig = transform_point(&inv_model, ray_origin);
                let local_dir = transform_dir(&inv_model, ray_dir);
                if let Some(t) = ray_aabb_intersect(local_orig, local_dir, aabb_min, aabb_max)
                    && t > 0.0
                    && best.as_ref().is_none_or(|(bt, _)| t < *bt)
                {
                    let hit_world = [ray_origin[0] + ray_dir[0] * t, ray_origin[1] + ray_dir[1] * t, ray_origin[2] + ray_dir[2] * t];
                    let (lng, lat) = flat_world_to_geo([hit_world[0], hit_world[1]], flat);
                    best = Some((
                        t,
                        EndurePickResult {
                            kind: EndurePickKind::InstancedProp,
                            id: inst.pick_id,
                            seed: 0.0,
                            tile_key: batch_key.clone(),
                            lng,
                            lat,
                            elev_m: inst.elev_m,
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

    #[allow(clippy::too_many_arguments)]
    pub fn pick_kit_tiles(
        &self,
        ray_origin: [f64; 3],
        ray_dir: [f64; 3],
        eye: [f64; 3],
        flat: &FlatRenderState,
        relief: EndureReliefFrame,
        planning_zoom: f64,
        meters_per_unit: f64,
    ) -> Option<(f64, EndurePickResult)> {
        if planning_zoom < KIT_MINIMUM_ZOOM {
            return None;
        }
        let mut best: Option<(f64, EndurePickResult)> = None;
        for (tile_key, tile) in &self.kit_tiles {
            if tile.building_spans.is_empty() {
                continue;
            }
            let (model, origin, tile_u) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, flat);
            let Some(inv_model) = matrix::inverted(&model) else { continue };
            let local_orig = transform_point(&inv_model, ray_origin);
            let local_dir = transform_dir(&inv_model, ray_dir);
            let has_lifts = relief.is_active && tile.cached_span_lifts_m.len() == tile.building_spans.len() && tile_u > 1e-12;
            let lift_to_local_z = if has_lifts { relief.rise_per_metre / tile_u } else { 0.0 };
            for (idx, span) in tile.building_spans.iter().enumerate() {
                let lift_m = if has_lifts { tile.cached_span_lifts_m[idx] } else { 0.0 };
                let lift_world_z = if has_lifts { (f64::from(lift_m) - relief.datum_metres) * relief.rise_per_metre } else { 0.0 };
                let dz_local = if has_lifts { (f64::from(lift_m) - relief.datum_metres) * lift_to_local_z } else { 0.0 };
                let cx = 0.5 * f64::from(span.min_x + span.max_x);
                let cy = 0.5 * f64::from(span.min_y + span.max_y);
                let base_w = [origin[0] + cx * tile_u, origin[1] + cy * tile_u, lift_world_z];
                let dx = (base_w[0] - eye[0]) * meters_per_unit;
                let dy = (base_w[1] - eye[1]) * meters_per_unit;
                let dz = (base_w[2] - eye[2]) * meters_per_unit;
                if (dx * dx + dy * dy + dz * dz).sqrt() as f32 > KIT_MAX_DRAW_DISTANCE_METRES {
                    continue;
                }
                let aabb_min = [f64::from(span.min_x.min(span.max_x)), f64::from(span.min_y.min(span.max_y)), f64::from(span.min_z.min(span.max_z)) + dz_local];
                let aabb_max = [f64::from(span.min_x.max(span.max_x)), f64::from(span.min_y.max(span.max_y)), f64::from(span.min_z.max(span.max_z)) + dz_local];
                if let Some(t) = ray_aabb_intersect(local_orig, local_dir, aabb_min, aabb_max)
                    && t > 0.0
                    && best.as_ref().is_none_or(|(bt, _)| t < *bt)
                {
                    let hit_world = [ray_origin[0] + ray_dir[0] * t, ray_origin[1] + ray_dir[1] * t, ray_origin[2] + ray_dir[2] * t];
                    let (lng, lat) = flat_world_to_geo([hit_world[0], hit_world[1]], flat);
                    let hit_local_z = local_orig[2] + local_dir[2] * t;
                    let hit_elev_m = if has_lifts { (f64::from(lift_m) + (hit_local_z - dz_local)) as f32 } else { hit_local_z as f32 };
                    best = Some((
                        t,
                        EndurePickResult {
                            kind: EndurePickKind::ProceduralBuilding,
                            id: span.osm_id,
                            seed: span.seed,
                            tile_key: tile_key.clone(),
                            lng,
                            lat,
                            elev_m: hit_elev_m,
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

/// Evicts unreferenced, undrawn LRU entries until total bytes fit within `budget_bytes`,
/// never evicting `protect_key` (e.g. a freshly uploaded `refcount == 0` module).
fn evict_lru_entries<T>(
    modules: &mut HashMap<String, T>,
    refcounts: &HashMap<String, u32>,
    drawn_this_frame: &HashSet<String>,
    budget_bytes: u64,
    protect_key: Option<&str>,
    byte_size: impl Fn(&T) -> u64,
    last_used_frame: impl Fn(&T) -> u64,
) -> u64 {
    if budget_bytes == 0 {
        return 0;
    }
    let mut total: u64 = modules.values().map(&byte_size).sum();
    let mut evicted = 0u64;
    while total > budget_bytes {
        let victim = modules
            .iter()
            .filter(|(k, _)| {
                refcounts.get(*k).copied().unwrap_or(0) == 0
                    && !drawn_this_frame.contains(*k)
                    && protect_key.is_none_or(|p| p != k.as_str())
            })
            .min_by_key(|(k, m)| (last_used_frame(m), k.as_str()))
            .map(|(k, _)| k.clone());
        let Some(victim) = victim else { break };
        if let Some(removed) = modules.remove(&victim) {
            total = total.saturating_sub(byte_size(&removed));
            evicted = evicted.saturating_add(1);
        }
    }
    evicted
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyModule {
        byte_size: u64,
        last_used_frame: u64,
    }

    #[test]
    fn protect_key_survives_over_budget_eviction_when_pinned_modules_fill_budget() {
        let mib = 1024 * 1024;
        let budget = 48 * mib;
        let mut modules = HashMap::new();
        // Pinned modules already consume >= 48 MiB.
        modules.insert("pack/pinned_a".to_string(), DummyModule { byte_size: 24 * mib, last_used_frame: 1 });
        modules.insert("pack/pinned_b".to_string(), DummyModule { byte_size: 24 * mib, last_used_frame: 2 });
        // Older unreferenced module (eligible for eviction).
        modules.insert("pack/stale_unpinned".to_string(), DummyModule { byte_size: 4 * mib, last_used_frame: 3 });
        // Freshly uploaded module (refcount == 0, not yet referenced by a tile).
        modules.insert("pack/fresh_upload".to_string(), DummyModule { byte_size: 2 * mib, last_used_frame: 10 });

        let mut refcounts = HashMap::new();
        refcounts.insert("pack/pinned_a".to_string(), 1);
        refcounts.insert("pack/pinned_b".to_string(), 2);
        let drawn = HashSet::new();

        // With protect_key = Some("pack/fresh_upload"), the stale unpinned module is evicted,
        // while pinned modules and the freshly uploaded module survive even though total (50 MiB) > 48 MiB.
        let evicted = evict_lru_entries(
            &mut modules,
            &refcounts,
            &drawn,
            budget,
            Some("pack/fresh_upload"),
            |m| m.byte_size,
            |m| m.last_used_frame,
        );
        assert_eq!(evicted, 1);
        assert!(!modules.contains_key("pack/stale_unpinned"));
        assert!(modules.contains_key("pack/fresh_upload"), "newly uploaded module must survive eviction");
        assert!(modules.contains_key("pack/pinned_a"));
        assert!(modules.contains_key("pack/pinned_b"));

        // Without protect_key, an unreferenced module over budget is evicted.
        let evicted_unprotected = evict_lru_entries(
            &mut modules,
            &refcounts,
            &drawn,
            budget,
            None,
            |m| m.byte_size,
            |m| m.last_used_frame,
        );
        assert_eq!(evicted_unprotected, 1);
        assert!(!modules.contains_key("pack/fresh_upload"));
    }
}
