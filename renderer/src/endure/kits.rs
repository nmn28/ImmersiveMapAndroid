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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;

use ash::vk;
use map_frame::planner::T;
use map_geo::FlatRenderState;
use map_geo::matrix::{self, Mat4};
use map_geo::projection::{max_mercator_latitude, world_mercator};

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
    BuildingSpanBounds, EndureReliefFrame, SharedPropTexKey, TILE_PROP_MAXIMUM_PER_TILE,
    build_endure_tree_suppression, building_spans_hit_expanded, compute_building_span_bounds,
    compute_rgba_content_key, compute_vertex_aabb, compute_vertex_horizontal_radius_xy,
    flat_world_to_geo, geo_to_flat_world, geo_to_flat_world_relief, instance_tile_local_matrix,
    instance_world_matrix_with_ground, is_endure_foliage_asset_id, is_endure_tree_asset_id,
    is_low_groundcover_asset_id, kit_density_share, kit_thinned_count, mercator_tile_size_meters,
    parse_endure_tile_key, parse_tile_prop_key, partition_and_sort_tile_quarters,
    prop_building_clearance_radius_m, prop_density_share, prop_thinned_count,
    resolve_prop_max_distance_m, tile_center_geo, tile_local_model_matrix,
    tile_prop_density_share, tile_prop_detail_level, tile_prop_quarter_detail_level,
    tile_prop_quarter_drawn_count, transform_dir, transform_point,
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

fn pack_kit_camera(projection_view: &[f32; 16], eye: [f64; 3], meters_per_unit: f32, light_pv: &Mat4, shadow_world_origin_scale: [f32; 4]) -> [u8; ENDURE_KIT_CAMERA_BYTES as usize] {
    let mut floats = [0.0f32; 40];
    floats[0..16].copy_from_slice(projection_view);
    floats[16] = eye[0] as f32;
    floats[17] = eye[1] as f32;
    floats[18] = eye[2] as f32;
    floats[19] = meters_per_unit;
    for i in 0..16 {
        floats[20 + i] = light_pv[i] as f32;
    }
    floats[36..40].copy_from_slice(&shadow_world_origin_scale);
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
    pub span_bounds: Option<BuildingSpanBounds>,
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

struct SlotTable<T> {
    slots: Vec<Option<T>>,
    free: Vec<usize>,
}

impl<T> Default for SlotTable<T> {
    fn default() -> Self {
        Self { slots: Vec::new(), free: Vec::new() }
    }
}

impl<T> SlotTable<T> {
    fn insert(&mut self, value: T) -> usize {
        if let Some(idx) = self.free.pop() {
            self.slots[idx] = Some(value);
            idx
        } else {
            let idx = self.slots.len();
            self.slots.push(Some(value));
            idx
        }
    }

    fn get(&self, idx: usize) -> Option<&T> {
        self.slots.get(idx).and_then(Option::as_ref)
    }

    fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        self.slots.get_mut(idx).and_then(Option::as_mut)
    }

    fn remove(&mut self, idx: usize) -> Option<T> {
        let removed = self.slots.get_mut(idx).and_then(Option::take);
        if removed.is_some() {
            self.free.push(idx);
        }
        removed
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.free.clear();
    }

    fn values(&self) -> impl Iterator<Item = &T> {
        self.slots.iter().filter_map(Option::as_ref)
    }

    fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.slots.iter_mut().filter_map(Option::as_mut)
    }
}

/// Returns the closest XY distance (metres) from `eye_local` to the tile-local AABB `[aabb_min, aabb_max]`.
pub fn tile_aabb_xy_distance(
    eye_local: [f64; 3],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
) -> f64 {
    let cx = eye_local[0].clamp(f64::from(aabb_min[0]), f64::from(aabb_max[0]));
    let cy = eye_local[1].clamp(f64::from(aabb_min[1]), f64::from(aabb_max[1]));
    (cx - eye_local[0]).hypot(cy - eye_local[1])
}

/// Returns the XY distance (metres) from `eye_local` to the center of the tile-local AABB `[aabb_min, aabb_max]`.
pub fn tile_aabb_center_xy_distance(
    eye_local: [f64; 3],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
) -> f64 {
    let cx = 0.5 * (f64::from(aabb_min[0]) + f64::from(aabb_max[0]));
    let cy = 0.5 * (f64::from(aabb_min[1]) + f64::from(aabb_max[1]));
    (cx - eye_local[0]).hypot(cy - eye_local[1])
}

/// Returns `true` when the closest XY point on the tile-local AABB `[aabb_min, aabb_max]`
/// to `eye_local` lies within `max_draw_distance_m` metres.
pub fn tile_aabb_within_xy_distance(
    eye_local: [f64; 3],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    max_draw_distance_m: f64,
) -> bool {
    tile_aabb_xy_distance(eye_local, aabb_min, aabb_max) <= max_draw_distance_m
}

/// Exact 8-corner clip-space AABB frustum test against a column-major `pv_tile` matrix
/// using `[0, 1]` clip Z (Vulkan / Metal / WebGPU).
/// Returns `false` (culled) if all 8 corners fail any single frustum plane:
/// `cx < -cw`, `cx > cw`, `cy < -cw`, `cy > cw`, `cz < 0`, `cz > cw`, or `cw <= 0`.
pub fn is_tile_aabb_visible_in_clip(
    pv_tile: &Mat4,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    z_pad_m: f64,
) -> bool {
    let xs = [f64::from(aabb_min[0]), f64::from(aabb_max[0])];
    let ys = [f64::from(aabb_min[1]), f64::from(aabb_max[1])];
    let zs = [f64::from(aabb_min[2]) - z_pad_m, f64::from(aabb_max[2]) + z_pad_m];

    let mut all_left = true;
    let mut all_right = true;
    let mut all_bottom = true;
    let mut all_top = true;
    let mut all_near = true;
    let mut all_far = true;
    let mut all_behind = true;

    for &x in &xs {
        let m0x = pv_tile[0] * x + pv_tile[12];
        let m1x = pv_tile[1] * x + pv_tile[13];
        let m2x = pv_tile[2] * x + pv_tile[14];
        let m3x = pv_tile[3] * x + pv_tile[15];
        for &y in &ys {
            let m0xy = m0x + pv_tile[4] * y;
            let m1xy = m1x + pv_tile[5] * y;
            let m2xy = m2x + pv_tile[6] * y;
            let m3xy = m3x + pv_tile[7] * y;
            for &z in &zs {
                let cx = m0xy + pv_tile[8] * z;
                let cy = m1xy + pv_tile[9] * z;
                let cz = m2xy + pv_tile[10] * z;
                let cw = m3xy + pv_tile[11] * z;
                all_left &= cx < -cw;
                all_right &= cx > cw;
                all_bottom &= cy < -cw;
                all_top &= cy > cw;
                all_near &= cz < 0.0;
                all_far &= cz > cw;
                all_behind &= cw <= 0.0;
            }
        }
    }
    !(all_left || all_right || all_bottom || all_top || all_near || all_far || all_behind)
}

type TilePropCameraKey = (i32, i32, i32, bool);
const GLOBAL_PROP_CAM_SLOT: u32 = u32::MAX;

struct TilePropCameraSlot {
    cam_world_buf: Buffer,
    cam_world_group: Group,
    cam_near_buf: Buffer,
    cam_near_group: Group,
    #[allow(dead_code)]
    cam_far_buf: Buffer,
    cam_far_group: Group,
    last_computed_frame: u64,
    last_world_uploaded_frame: u64,
    last_shadow_uploaded_frame: u64,
    eye_local: [f64; 3],
    tile_origin_and_scale: [f32; 4],
    pv_tile: Mat4,
    pv_tile_f32: [f32; 16],
    near_lpv_tile: Mat4,
    far_lpv_tile: Mat4,
}

#[derive(Clone, Copy)]
struct SortedPropDraw {
    tex_sort_id: u32,
    mesh_slot: u32,
    cam_slot: u32,
    batch_slot: u32,
    quarter_idx: u8,
    instance_count: u32,
}

struct SharedPropTexture {
    id: u32,
    _image: Image,
    group: Group,
    byte_size: u64,
    ref_count: u32,
}

struct RegisteredInstancedMesh {
    tex_sort_id: u32,
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,
    shared_tex_key: Option<SharedPropTexKey>,
    texture_group: Group,
    local_aabb: ([f32; 3], [f32; 3]),
    /// Horizontal local half-extent `max_i hypot(v.x, v.y)` in metres (Z-up mesh space).
    local_radius_xz_m: f32,
    byte_size: u64,
}

struct TilePropQuarterGpu {
    count: u32,
    _buffer: Buffer,
    group: Group,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
}

struct TilePropBatchData {
    tile: (i32, i32, i32),
    tile_lat: f64,
    tile_lng: f64,
    cam_key: TilePropCameraKey,
    quarter_starts: [usize; 5],
    quarters: [Option<TilePropQuarterGpu>; 4],
    built_footprints_version: u64,
    built_building_version: u64,
    built_relief_sig: u64,
    built_local_radius_bits: u32,
    byte_size: u64,
}

struct InstancedBatch {
    asset_id: String,
    lod1_asset_id: String,
    active_detail_level: u8,
    inputs: Vec<EndureInstanceInput>,
    cached_ground_m: Vec<Option<f32>>,
    instance_buffer: Option<Buffer>,
    instance_group: Option<Group>,
    tile_prop: Option<TilePropBatchData>,
    /// Cached per-instance building-clearance suppression mask for non-tile batches,
    /// recomputed ONLY when building/footprint versions or mesh radius change (0 per-frame work).
    suppressed_mask: Vec<bool>,
    suppressed_footprints_version: u64,
    suppressed_building_version: u64,
    suppressed_local_radius_bits: u32,
    rejected_by_building_clearance: u32,
    capacity: usize,
    active_count: u32,
    max_draw_distance_m: f64,
    center_lng: f64,
    center_lat: f64,
    center_elev_m: f64,
    bounding_radius_m: f64,
    half_elev_span_m: f64,
    has_relative_to_ground: bool,
    mesh_radius_m: f64,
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

    // Shared camera + env + shadows (@group(0) for both kits & props)
    camera_layout: GroupLayout,
    env_buffer: Buffer,
    shadow_uniform: Buffer,
    shadow_map: Image,
    shadow_sampler: Sampler,
    camera_world_buffer: Buffer,
    camera_near_buffer: Buffer,
    camera_far_buffer: Buffer,
    camera_refl_buffer: Buffer,
    camera_world_group: Group,
    camera_near_group: Group,
    camera_far_group: Group,
    camera_refl_group: Group,
    empty_group: Group,

    // Pack-building kit tiles (`endure-kit-tiles.wgsl`)
    kit_tile_uniform_layout: GroupLayout,
    kit_palette_layout: GroupLayout,
    kit_relief_layout: GroupLayout,
    kit_tile_std_pipeline: Pipeline,
    kit_tile_night_pipeline: Pipeline,
    kit_tile_std_refl_pipeline: Pipeline,
    kit_tile_night_refl_pipeline: Pipeline,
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
    shared_prop_textures: HashMap<SharedPropTexKey, SharedPropTexture>,
    next_shared_prop_tex_id: u32,
    instanced_mesh_slots: SlotTable<RegisteredInstancedMesh>,
    instanced_meshes: HashMap<String, usize>,
    instanced_batch_slots: SlotTable<InstancedBatch>,
    instanced_batches: BTreeMap<String, usize>,
    tile_prop_camera_slots: SlotTable<TilePropCameraSlot>,
    tile_prop_cameras: HashMap<TilePropCameraKey, usize>,
    prop_frame_counter: u64,
    sorted_prop_world_draws: Vec<SortedPropDraw>,
    sorted_prop_near_shadow_draws: Vec<SortedPropDraw>,
    sorted_prop_far_shadow_draws: Vec<SortedPropDraw>,
    instance_scratch: Vec<u8>,
    kit_buildings_version: u64,
    endure_tree_covered_z15_tiles: BTreeSet<(i32, i32, i32)>,
    endure_tree_sparse_footprints: Vec<ArchiveModelFootprint>,
    endure_tree_suppression_version: u64,
    drawn_prop_count_last_frame: u32,
    drawn_instanced_triangle_count_last_frame: u64,
    instanced_batch_rebuilds_total: u64,
}

impl EndureKitsRenderer {
    pub fn new(
        device: &Arc<Device>,
        pass: &FramePass,
        caster_pass: &FramePass,
        reflection_pass: &FramePass,
        env_buffer: &Buffer,
        shadow_uniform: &Buffer,
        initial_shadow_map: &Image,
    ) -> Result<Self, VulkanError> {
        let palette_sampler = Sampler::nearest(device)?;
        let prop_sampler = Sampler::repeating(device)?;
        let relief_sampler = Sampler::linear(device)?;
        let shadow_sampler = Sampler::comparison(device)?;
        let dummy_relief_image = Image::sampled(device, "endure kit dummy relief", vk::Format::R16_SFLOAT, 1, 1, Some(&[0u8, 0u8]))?;
        let (default_palette_image, _) = upload_srgb_texture(device, "endure kit default palette", &[210, 210, 215, 255], 1, 1)?;
        let (white_prop_image, _) = upload_srgb_texture(device, "endure prop white fallback", &[255, 255, 255, 255], 1, 1)?;

        let camera_layout = GroupLayout::new(
            device,
            "endure kit camera",
            &[Binding::Uniform, Binding::Uniform, Binding::Uniform, Binding::Image, Binding::Sampler],
        )?;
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
        let kit_std_refl_desc = PipelineDescription {
            name: "endure kit tiles std refl",
            stencil: None,
            ..kit_std_desc
        };
        let kit_night_refl_desc = PipelineDescription {
            name: "endure kit tiles night refl",
            stencil: None,
            ..kit_night_desc
        };
        let mut kit_refl = Pipeline::all(device, reflection_pass, &[kit_std_refl_desc, kit_night_refl_desc])?.into_iter();
        let kit_tile_std_refl_pipeline = kit_refl.next().expect("kit std refl pipeline");
        let kit_tile_night_refl_pipeline = kit_refl.next().expect("kit night refl pipeline");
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
        let camera_refl_buffer = Buffer::per_frame(device, "endure kit camera refl", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_KIT_CAMERA_BYTES)?;

        let make_cam_group = |cam_buf: &Buffer, name: &str| -> Result<Group, VulkanError> {
            Group::new(
                &camera_layout,
                name,
                &[
                    Resource::Buffer(cam_buf),
                    Resource::Buffer(env_buffer),
                    Resource::Buffer(shadow_uniform),
                    Resource::Image(initial_shadow_map),
                    Resource::Sampler(&shadow_sampler),
                ],
            )
        };
        let camera_world_group = make_cam_group(&camera_world_buffer, "endure kit cam world")?;
        let camera_near_group = make_cam_group(&camera_near_buffer, "endure kit cam near")?;
        let camera_far_group = make_cam_group(&camera_far_buffer, "endure kit cam far")?;
        let camera_refl_group = make_cam_group(&camera_refl_buffer, "endure kit cam refl")?;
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
            camera_layout,
            env_buffer: env_buffer.clone(),
            shadow_uniform: shadow_uniform.clone(),
            shadow_map: initial_shadow_map.clone(),
            shadow_sampler,
            camera_world_buffer,
            camera_near_buffer,
            camera_far_buffer,
            camera_refl_buffer,
            camera_world_group,
            camera_near_group,
            camera_far_group,
            camera_refl_group,
            empty_group,
            kit_tile_uniform_layout,
            kit_palette_layout,
            kit_relief_layout,
            kit_tile_std_pipeline,
            kit_tile_night_pipeline,
            kit_tile_std_refl_pipeline,
            kit_tile_night_refl_pipeline,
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
            shared_prop_textures: HashMap::new(),
            next_shared_prop_tex_id: 1,
            instanced_mesh_slots: SlotTable::default(),
            instanced_meshes: HashMap::new(),
            instanced_batch_slots: SlotTable::default(),
            instanced_batches: BTreeMap::new(),
            tile_prop_camera_slots: SlotTable::default(),
            tile_prop_cameras: HashMap::new(),
            prop_frame_counter: 0,
            sorted_prop_world_draws: Vec::new(),
            sorted_prop_near_shadow_draws: Vec::new(),
            sorted_prop_far_shadow_draws: Vec::new(),
            instance_scratch: Vec::new(),
            kit_buildings_version: 0,
            endure_tree_covered_z15_tiles: BTreeSet::new(),
            endure_tree_sparse_footprints: Vec::new(),
            endure_tree_suppression_version: 0,
            drawn_prop_count_last_frame: 0,
            drawn_instanced_triangle_count_last_frame: 0,
            instanced_batch_rebuilds_total: 0,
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
        let span_bounds = compute_building_span_bounds(tile_lat, tile_lng, &building_spans);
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
                span_bounds,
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
        self.kit_buildings_version = self.kit_buildings_version.wrapping_add(1);
        self.evict_kit_modules_to_budget(None);
        Ok(())
    }

    pub fn remove_kit_tile_instances(&mut self, tile_key: &str) -> bool {
        if let Some(old) = self.kit_tiles.remove(tile_key) {
            self.adjust_module_refcounts(&old.ranges, -1);
            self.kit_buildings_version = self.kit_buildings_version.wrapping_add(1);
            self.evict_kit_modules_to_budget(None);
            true
        } else {
            false
        }
    }

    pub fn clear_kit_tile_instances(&mut self) {
        if !self.kit_tiles.is_empty() {
            self.kit_buildings_version = self.kit_buildings_version.wrapping_add(1);
        }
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

    fn release_shared_prop_texture(&mut self, key: SharedPropTexKey) {
        let should_remove = if let Some(entry) = self.shared_prop_textures.get_mut(&key) {
            entry.ref_count = entry.ref_count.saturating_sub(1);
            entry.ref_count == 0
        } else {
            false
        };
        if should_remove {
            self.shared_prop_textures.remove(&key);
        }
    }

    fn ensure_tile_prop_camera_slot(&mut self, key: TilePropCameraKey) -> Result<usize, VulkanError> {
        if let Some(&slot_idx) = self.tile_prop_cameras.get(&key) {
            return Ok(slot_idx);
        }
        let cam_world_buf = Buffer::per_frame(&self.device, "endure tile prop cam w", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_KIT_CAMERA_BYTES)?;
        let cam_near_buf = Buffer::per_frame(&self.device, "endure tile prop cam n", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_KIT_CAMERA_BYTES)?;
        let cam_far_buf = Buffer::per_frame(&self.device, "endure tile prop cam f", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_KIT_CAMERA_BYTES)?;
        let cam_world_group = Group::new(
            &self.camera_layout,
            "endure tile prop cam w",
            &[
                Resource::Buffer(&cam_world_buf),
                Resource::Buffer(&self.env_buffer),
                Resource::Buffer(&self.shadow_uniform),
                Resource::Image(&self.shadow_map),
                Resource::Sampler(&self.shadow_sampler),
            ],
        )?;
        let cam_near_group = Group::new(
            &self.camera_layout,
            "endure tile prop cam n",
            &[
                Resource::Buffer(&cam_near_buf),
                Resource::Buffer(&self.env_buffer),
                Resource::Buffer(&self.shadow_uniform),
                Resource::Image(&self.shadow_map),
                Resource::Sampler(&self.shadow_sampler),
            ],
        )?;
        let cam_far_group = Group::new(
            &self.camera_layout,
            "endure tile prop cam f",
            &[
                Resource::Buffer(&cam_far_buf),
                Resource::Buffer(&self.env_buffer),
                Resource::Buffer(&self.shadow_uniform),
                Resource::Image(&self.shadow_map),
                Resource::Sampler(&self.shadow_sampler),
            ],
        )?;
        let slot_idx = self.tile_prop_camera_slots.insert(TilePropCameraSlot {
            cam_world_buf,
            cam_world_group,
            cam_near_buf,
            cam_near_group,
            cam_far_buf,
            cam_far_group,
            last_computed_frame: 0,
            last_world_uploaded_frame: 0,
            last_shadow_uploaded_frame: 0,
            eye_local: [0.0; 3],
            tile_origin_and_scale: [0.0, 0.0, 0.0, 1.0],
            pv_tile: matrix::IDENTITY,
            pv_tile_f32: [0.0; 16],
            near_lpv_tile: matrix::IDENTITY,
            far_lpv_tile: matrix::IDENTITY,
        });
        self.tile_prop_cameras.insert(key, slot_idx);
        Ok(slot_idx)
    }

    fn prune_unused_tile_prop_cameras(&mut self) {
        let mut active: HashSet<TilePropCameraKey> = HashSet::new();
        for b in self.instanced_batch_slots.values() {
            if let Some(tp) = &b.tile_prop {
                active.insert(tp.cam_key);
            }
        }
        let stale: Vec<TilePropCameraKey> = self
            .tile_prop_cameras
            .keys()
            .copied()
            .filter(|k| !active.contains(k))
            .collect();
        for k in stale {
            if let Some(slot_idx) = self.tile_prop_cameras.remove(&k) {
                self.tile_prop_camera_slots.remove(slot_idx);
            }
        }
    }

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
        if let Some(old_slot) = self.instanced_meshes.remove(&asset_id)
            && let Some(old) = self.instanced_mesh_slots.remove(old_slot)
            && let Some(tex_key) = old.shared_tex_key
        {
            self.release_shared_prop_texture(tex_key);
        }
        let v_bytes = f32_slice_as_bytes(vertices);
        let i_bytes = u32_slice_as_bytes(indices);
        let vertex_buffer = Buffer::with_contents(&self.device, &format!("endure prop vb {asset_id}"), vk::BufferUsageFlags::VERTEX_BUFFER, &v_bytes).map_err(|e| e.to_string())?;
        let index_buffer = Buffer::with_contents(&self.device, &format!("endure prop ib {asset_id}"), vk::BufferUsageFlags::INDEX_BUFFER, &i_bytes).map_err(|e| e.to_string())?;
        let (shared_tex_key, tex_sort_id, texture_group) = if let Some((rgba, w, h)) = texture_rgba {
            let key = compute_rgba_content_key(rgba, w, h);
            if let Some(existing) = self.shared_prop_textures.get_mut(&key) {
                existing.ref_count += 1;
                (Some(key), existing.id, existing.group.clone())
            } else {
                let (img, bytes) = upload_srgb_texture(&self.device, &format!("endure prop tex {asset_id}"), rgba, w, h).map_err(|e| e.to_string())?;
                let group = Group::new(&self.prop_texture_layout, "endure prop tex", &[Resource::Image(&img), Resource::Sampler(&self.prop_sampler)]).map_err(|e| e.to_string())?;
                let id = self.next_shared_prop_tex_id;
                self.next_shared_prop_tex_id = self.next_shared_prop_tex_id.wrapping_add(1).max(1);
                self.shared_prop_textures.insert(key, SharedPropTexture { id, _image: img, group: group.clone(), byte_size: bytes, ref_count: 1 });
                (Some(key), id, group)
            }
        } else {
            (None, 0, self.white_prop_group.clone())
        };
        let local_aabb = compute_vertex_aabb(vertices, ENDURE_KIT_VERTEX_FLOATS).unwrap_or(([0.0; 3], [0.0; 3]));
        let local_radius_xz_m = compute_vertex_horizontal_radius_xy(vertices, ENDURE_KIT_VERTEX_FLOATS);
        let byte_size = v_bytes.len() as u64 + i_bytes.len() as u64;
        let slot = self.instanced_mesh_slots.insert(RegisteredInstancedMesh {
            tex_sort_id,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            shared_tex_key,
            texture_group,
            local_aabb,
            local_radius_xz_m,
            byte_size,
        });
        self.instanced_meshes.insert(asset_id, slot);
        Ok(())
    }

    fn is_suppressed_by_building_clearance(
        asset_id: &str,
        local_radius_xz_m: f32,
        inst: &EndureInstanceInput,
        is_static_tile_prop: bool,
        footprints: &[ArchiveModelFootprint],
        proc_building_spans: &[(Option<BuildingSpanBounds>, &[EndureKitBuildingPickSpan])],
        kit_tiles: &BTreeMap<String, KitTileInstances>,
    ) -> bool {
        if (inst.flags & ENDURE_FLAG_LANDMARK) != 0 {
            return false;
        }
        let is_foliage = is_endure_foliage_asset_id(asset_id);
        let crown_r_m = prop_building_clearance_radius_m(asset_id, local_radius_xz_m, inst.scale_xyz);
        let limit = max_mercator_latitude();
        let inst_lat_rad = inst.lat.to_radians().clamp(-limit, limit);
        let [inst_nx, inst_ny] = world_mercator(inst_lat_rad, inst.lng.to_radians());

        if !footprints.is_empty() {
            let pad_norm = if crown_r_m > 0.0 {
                f64::from(crown_r_m) / (40_075_016.686 * inst_lat_rad.cos().abs().max(1e-6))
            } else {
                0.0
            };
            if footprints.iter().any(|fp| fp.contains_mercator_xyz_expanded(inst_nx, inst_ny, inst.elev_m, pad_norm)) {
                return true;
            }
        }

        if is_static_tile_prop || is_foliage {
            for &(bounds_opt, spans) in proc_building_spans {
                if let Some(bounds) = bounds_opt
                    && building_spans_hit_expanded(inst_nx, inst_ny, crown_r_m, bounds, spans)
                {
                    return true;
                }
            }
            for kt in kit_tiles.values() {
                if let Some(bounds) = kt.span_bounds
                    && building_spans_hit_expanded(inst_nx, inst_ny, crown_r_m, bounds, &kt.building_spans)
                {
                    return true;
                }
            }
        }
        false
    }

    fn rebuild_non_tile_suppression_mask(
        asset_id: &str,
        local_radius_xz_m: f32,
        inputs: &[EndureInstanceInput],
        footprints: &[ArchiveModelFootprint],
        proc_building_spans: &[(Option<BuildingSpanBounds>, &[EndureKitBuildingPickSpan])],
        kit_tiles: &BTreeMap<String, KitTileInstances>,
        mask: &mut Vec<bool>,
    ) -> u32 {
        mask.clear();
        mask.reserve(inputs.len());
        let mut rejected = 0u32;
        for inst in inputs {
            let suppressed = Self::is_suppressed_by_building_clearance(
                asset_id,
                local_radius_xz_m,
                inst,
                false,
                footprints,
                proc_building_spans,
                kit_tiles,
            );
            mask.push(suppressed);
            if suppressed {
                rejected = rejected.saturating_add(1);
            }
        }
        rejected
    }

    #[allow(clippy::too_many_arguments)]
    fn build_tile_prop_quarters(
        device: &Arc<Device>,
        prop_instances_layout: &GroupLayout,
        batch_key: &str,
        asset_id: &str,
        local_radius_xz_m: f32,
        tile_lat: f64,
        tile_lng: f64,
        inputs: &[EndureInstanceInput],
        quarter_starts: &[usize; 5],
        cached_ground_m: &[Option<f32>],
        relief_strength: f64,
        mesh_radius_m: f64,
        footprints: &[ArchiveModelFootprint],
        proc_building_spans: &[(Option<BuildingSpanBounds>, &[EndureKitBuildingPickSpan])],
        kit_tiles: &BTreeMap<String, KitTileInstances>,
    ) -> Result<([Option<TilePropQuarterGpu>; 4], u64, u32), VulkanError> {
        let mut quarters: [Option<TilePropQuarterGpu>; 4] = [None, None, None, None];
        let mut total_bytes = 0u64;
        let mut rejected_count = 0u32;
        let mut bytes_scratch = Vec::new();
        let _ = mesh_radius_m;

        for q in 0..4 {
            let start = quarter_starts[q];
            let end = quarter_starts[q + 1].min(inputs.len());
            if start >= end {
                continue;
            }
            bytes_scratch.clear();
            let mut count = 0u32;
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut min_z = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut max_z = f32::NEG_INFINITY;
            let mut max_scale_xz = 0.0f32;
            let mut max_scale_y = 0.0f32;
            for idx in start..end {
                let inst = &inputs[idx];
                if Self::is_suppressed_by_building_clearance(
                    asset_id,
                    local_radius_xz_m,
                    inst,
                    true,
                    footprints,
                    proc_building_spans,
                    kit_tiles,
                ) {
                    rejected_count = rejected_count.saturating_add(1);
                    continue;
                }
                let gm = cached_ground_m.get(idx).copied().flatten();
                let model = instance_tile_local_matrix(inst, tile_lat, tile_lng, gm, relief_strength);
                for &v in &model {
                    bytes_scratch.extend_from_slice(&(v as f32).to_le_bytes());
                }
                bytes_scratch.extend_from_slice(&inst.tint_rgb[0].to_le_bytes());
                bytes_scratch.extend_from_slice(&inst.tint_rgb[1].to_le_bytes());
                bytes_scratch.extend_from_slice(&inst.tint_rgb[2].to_le_bytes());
                bytes_scratch.extend_from_slice(&(inst.flags as f32).to_le_bytes());
                let tx = model[12] as f32;
                let ty = model[13] as f32;
                let tz = model[14] as f32;
                min_x = min_x.min(tx);
                max_x = max_x.max(tx);
                min_y = min_y.min(ty);
                max_y = max_y.max(ty);
                min_z = min_z.min(tz);
                max_z = max_z.max(tz);
                max_scale_xz = max_scale_xz.max(inst.scale_xyz[0].abs().max(inst.scale_xyz[1].abs()));
                max_scale_y = max_scale_y.max(inst.scale_xyz[2].abs());
                count += 1;
            }
            if count == 0 {
                continue;
            }
            let pad_xy = max_scale_xz * 4.0;
            let aabb_min = [min_x - pad_xy, min_y - pad_xy, min_z - 2.0];
            let aabb_max = [max_x + pad_xy, max_y + pad_xy, max_z + max_scale_y * 12.0];
            let buffer = Buffer::with_contents(
                device,
                &format!("endure tile prop {batch_key} q{q}"),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                &bytes_scratch,
            )?;
            let group = Group::new(prop_instances_layout, "endure tile prop q", &[Resource::Buffer(&buffer)])?;
            let byte_size = bytes_scratch.len() as u64;
            total_bytes += byte_size;
            quarters[q] = Some(TilePropQuarterGpu {
                count,
                _buffer: buffer,
                group,
                aabb_min,
                aabb_max,
            });
        }
        Ok((quarters, total_bytes, rejected_count))
    }

    pub fn set_instanced_batch(&mut self, batch_key: String, asset_id: String, instances: Vec<EndureInstanceInput>) -> Result<(), String> {
        if instances.is_empty() {
            self.remove_instanced_batch(&batch_key);
            return Ok(());
        }
        let lod1_asset_id = format!("{asset_id}_lod1");
        let (mesh_radius_m, local_radius_xz_m) = self
            .instanced_meshes
            .get(&asset_id)
            .and_then(|&slot| self.instanced_mesh_slots.get(slot))
            .map_or((8.0, 0.0_f32), |m| {
                let (mn, mx) = m.local_aabb;
                let rx = f64::from(mn[0].abs().max(mx[0].abs()));
                let ry = f64::from(mn[1].abs().max(mx[1].abs()));
                let rz = f64::from(mn[2].abs().max(mx[2].abs()));
                ((rx * rx + ry * ry + rz * rz).sqrt(), m.local_radius_xz_m)
            });
        let raw_max_draw_m = instances.iter().map(resolve_prop_max_distance_m).fold(0.0_f64, f64::max);
        let parsed_tile = parse_tile_prop_key(&batch_key);
        let is_static_tile_prop = parsed_tile.is_some() && raw_max_draw_m <= 700.0;

        let old_was_tree = if let Some(old_slot) = self.instanced_batches.remove(&batch_key) {
            self.instanced_batch_slots
                .remove(old_slot)
                .is_some_and(|b| is_endure_tree_asset_id(&b.asset_id))
        } else {
            false
        };
        let new_is_tree = is_endure_tree_asset_id(&asset_id);

        if let (true, Some(tile)) = (is_static_tile_prop, parsed_tile) {
            let (sorted_inputs, quarter_starts) =
                partition_and_sort_tile_quarters(tile, instances, TILE_PROP_MAXIMUM_PER_TILE);
            let (center_lng, center_lat, center_elev_m, bounding_radius_m, half_elev_span_m, max_draw_distance_m, has_relative_to_ground) =
                compute_batch_bounds(&sorted_inputs, mesh_radius_m);
            let (tile_lat, tile_lng) = tile_center_geo(tile.0, tile.1, tile.2);
            let cached_ground_m = vec![None; sorted_inputs.len()];
            let (quarters, q_bytes, rejected_by_building_clearance) = Self::build_tile_prop_quarters(
                &self.device,
                &self.prop_instances_layout,
                &batch_key,
                &asset_id,
                local_radius_xz_m,
                tile_lat,
                tile_lng,
                &sorted_inputs,
                &quarter_starts,
                &cached_ground_m,
                0.0,
                mesh_radius_m,
                &[],
                &[],
                &self.kit_tiles,
            )
            .map_err(|e| e.to_string())?;
            self.instanced_batch_rebuilds_total += 1;

            let cam_key = (tile.0, tile.1, tile.2, has_relative_to_ground);
            self.ensure_tile_prop_camera_slot(cam_key).map_err(|e| e.to_string())?;
            let slot = self.instanced_batch_slots.insert(InstancedBatch {
                asset_id,
                lod1_asset_id,
                active_detail_level: 0,
                inputs: sorted_inputs,
                cached_ground_m,
                instance_buffer: None,
                instance_group: None,
                tile_prop: Some(TilePropBatchData {
                    tile,
                    tile_lat,
                    tile_lng,
                    cam_key,
                    quarter_starts,
                    quarters,
                    built_footprints_version: 0,
                    built_building_version: self.kit_buildings_version,
                    built_relief_sig: 0,
                    built_local_radius_bits: local_radius_xz_m.to_bits(),
                    byte_size: q_bytes,
                }),
                suppressed_mask: Vec::new(),
                suppressed_footprints_version: 0,
                suppressed_building_version: self.kit_buildings_version,
                suppressed_local_radius_bits: local_radius_xz_m.to_bits(),
                rejected_by_building_clearance,
                capacity: 0,
                active_count: 0,
                max_draw_distance_m,
                center_lng,
                center_lat,
                center_elev_m,
                bounding_radius_m,
                half_elev_span_m,
                has_relative_to_ground,
                mesh_radius_m,
                byte_size: q_bytes,
            });
            self.instanced_batches.insert(batch_key, slot);
            self.prune_unused_tile_prop_cameras();
            if old_was_tree || new_is_tree {
                self.rebuild_endure_tree_suppression();
            }
            return Ok(());
        }

        let capacity = instances.len().next_power_of_two().max(16);
        let byte_size = capacity as u64 * ENDURE_INSTANCE_BYTES;
        let instance_buffer = Buffer::per_frame(&self.device, &format!("endure prop batch {batch_key}"), vk::BufferUsageFlags::STORAGE_BUFFER, byte_size).map_err(|e| e.to_string())?;
        let instance_group = Group::new(&self.prop_instances_layout, "endure prop batch", &[Resource::Buffer(&instance_buffer)]).map_err(|e| e.to_string())?;
        let (center_lng, center_lat, center_elev_m, bounding_radius_m, half_elev_span_m, max_draw_distance_m, has_relative_to_ground) =
            compute_batch_bounds(&instances, mesh_radius_m);
        let cached_ground_m = vec![None; instances.len()];
        let mut suppressed_mask = Vec::with_capacity(instances.len());
        let rejected_by_building_clearance = Self::rebuild_non_tile_suppression_mask(
            &asset_id,
            local_radius_xz_m,
            &instances,
            &[],
            &[],
            &self.kit_tiles,
            &mut suppressed_mask,
        );
        let slot = self.instanced_batch_slots.insert(InstancedBatch {
            asset_id,
            lod1_asset_id,
            active_detail_level: 0,
            inputs: instances,
            cached_ground_m,
            instance_buffer: Some(instance_buffer),
            instance_group: Some(instance_group),
            tile_prop: None,
            suppressed_mask,
            suppressed_footprints_version: 0,
            suppressed_building_version: self.kit_buildings_version,
            suppressed_local_radius_bits: local_radius_xz_m.to_bits(),
            rejected_by_building_clearance,
            capacity,
            active_count: 0,
            max_draw_distance_m,
            center_lng,
            center_lat,
            center_elev_m,
            bounding_radius_m,
            half_elev_span_m,
            has_relative_to_ground,
            mesh_radius_m,
            byte_size,
        });
        self.instanced_batches.insert(batch_key, slot);
        self.prune_unused_tile_prop_cameras();
        if old_was_tree || new_is_tree {
            self.rebuild_endure_tree_suppression();
        }
        Ok(())
    }

    pub fn remove_instanced_batch(&mut self, batch_key: &str) -> bool {
        let mut removed_tree = false;
        let removed = if let Some(slot) = self.instanced_batches.remove(batch_key) {
            if let Some(batch) = self.instanced_batch_slots.remove(slot) {
                removed_tree = is_endure_tree_asset_id(&batch.asset_id);
                true
            } else {
                false
            }
        } else {
            false
        };
        if removed {
            self.prune_unused_tile_prop_cameras();
            if removed_tree {
                self.rebuild_endure_tree_suppression();
            }
        }
        removed
    }

    /// Dense CHM-covered `z15` tiles (`>= 30` Endure trees) suppressing upstream trees at `z >= 15`.
    pub fn endure_tree_covered_z15_tiles(&self) -> &BTreeSet<(i32, i32, i32)> {
        &self.endure_tree_covered_z15_tiles
    }

    /// `8.0 m` normalized Mercator clearance boxes for sparse Endure trees (`1..29` per z15 tile).
    pub fn endure_tree_sparse_footprints(&self) -> &[ArchiveModelFootprint] {
        &self.endure_tree_sparse_footprints
    }

    /// Monotonic revision bumped ONLY when an Endure tree prop batch is added, updated, or removed.
    pub fn endure_tree_suppression_version(&self) -> u64 {
        self.endure_tree_suppression_version
    }

    fn rebuild_endure_tree_suppression(&mut self) {
        let (covered, sparse) = build_endure_tree_suppression(
            self.instanced_batches.values().filter_map(|&slot| {
                let batch = self.instanced_batch_slots.get(slot)?;
                is_endure_tree_asset_id(&batch.asset_id).then_some(batch.inputs.as_slice())
            }),
        );
        if self.endure_tree_covered_z15_tiles != covered || self.endure_tree_sparse_footprints != sparse {
            self.endure_tree_covered_z15_tiles = covered;
            self.endure_tree_sparse_footprints = sparse;
            self.endure_tree_suppression_version = self.endure_tree_suppression_version.wrapping_add(1);
        }
    }

    pub fn drawn_prop_count(&self) -> u32 {
        self.drawn_prop_count_last_frame
    }

    pub fn drawn_instanced_triangle_count(&self) -> u64 {
        self.drawn_instanced_triangle_count_last_frame
    }

    pub fn instanced_batch_rebuilds_total(&self) -> u64 {
        self.instanced_batch_rebuilds_total
    }

    pub fn shared_instanced_texture_count(&self) -> u32 {
        self.shared_prop_textures.len() as u32
    }

    pub fn rejected_by_building_clearance_count(&self) -> u32 {
        self.instanced_batch_slots.values().map(|b| b.rejected_by_building_clearance).sum()
    }

    #[allow(dead_code)]
    pub fn has_any_world_draws(&self) -> bool {
        !self.kit_tile_draws.is_empty() || self.drawn_prop_count_last_frame > 0
    }

    pub fn has_wind_sway(&self) -> bool {
        self.instanced_batch_slots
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
        self.instanced_batch_slots.clear();
        self.rebuild_endure_tree_suppression();
        self.instanced_meshes.clear();
        self.instanced_mesh_slots.clear();
        self.shared_prop_textures.clear();
        self.tile_prop_cameras.clear();
        self.tile_prop_camera_slots.clear();
        self.sorted_prop_world_draws.clear();
        self.sorted_prop_near_shadow_draws.clear();
        self.sorted_prop_far_shadow_draws.clear();
        self.drawn_prop_count_last_frame = 0;
        self.drawn_instanced_triangle_count_last_frame = 0;
    }

    pub fn stats(&self) -> KitSubsystemStats {
        let kit_palette_bytes: u64 = self.kit_palettes.values().map(|p| p.byte_size).sum();
        let kit_module_bytes: u64 = self.kit_modules.values().map(|m| m.byte_size).sum();
        let kit_tile_instance_bytes: u64 = self.kit_tiles.values().map(|t| t.byte_size).sum();
        let kit_instance_count: u32 = self.kit_tiles.values().map(|t| t.instance_count).sum();
        let kit_cpu_pack_bytes: u64 = self.kit_immkit_packs.values().map(|p| p.bytes.len() as u64).sum();
        let tile_prop_cam_bytes: u64 = self.tile_prop_cameras.len() as u64 * (ENDURE_KIT_CAMERA_BYTES * 3);
        let props_bytes: u64 = self.instanced_mesh_slots.values().map(|m| m.byte_size).sum::<u64>()
            + self.shared_prop_textures.values().map(|t| t.byte_size).sum::<u64>()
            + self.instanced_batch_slots.values().map(|b| b.byte_size).sum::<u64>()
            + tile_prop_cam_bytes;
        let mut batch_bufs = self.tile_prop_cameras.len() * 3;
        for b in self.instanced_batch_slots.values() {
            if let Some(tp) = &b.tile_prop {
                batch_bufs += tp.quarters.iter().filter(|q| q.is_some()).count();
            } else {
                batch_bufs += 1;
            }
        }
        let buffer_count = (self.kit_modules.len()
            + self.kit_tiles.len() * 2
            + self.instanced_meshes.len() * 2
            + batch_bufs) as u32;
        let texture_count = (self.kit_palettes.len() + self.shared_prop_textures.len()) as u32;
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
        proc_building_spans: &[(Option<BuildingSpanBounds>, &[EndureKitBuildingPickSpan])],
        proc_buildings_version: u64,
        caster_hashes: &mut [std::collections::hash_map::DefaultHasher; 2],
        has_casters: &mut [bool; 2],
    ) -> Result<(), VulkanError> {
        let eye = context.view.camera.eye;
        let near_pv = context.shadows.map(|s| s.near.light_projection_view).unwrap_or(matrix::IDENTITY);
        let far_pv = context.shadows.and_then(|s| s.far.as_ref().map(|f| f.light_projection_view)).unwrap_or(near_pv);

        if context.shadow_map.raw() != self.shadow_map.raw() {
            self.shadow_map = context.shadow_map.clone();
            let rebuild = |cam_buf: &Buffer, name: &str| -> Result<Group, VulkanError> {
                Group::new(
                    &self.camera_layout,
                    name,
                    &[
                        Resource::Buffer(cam_buf),
                        Resource::Buffer(&self.env_buffer),
                        Resource::Buffer(&self.shadow_uniform),
                        Resource::Image(&self.shadow_map),
                        Resource::Sampler(&self.shadow_sampler),
                    ],
                )
            };
            self.camera_world_group = rebuild(&self.camera_world_buffer, "endure kit cam world")?;
            self.camera_near_group = rebuild(&self.camera_near_buffer, "endure kit cam near")?;
            self.camera_far_group = rebuild(&self.camera_far_buffer, "endure kit cam far")?;
            self.camera_refl_group = rebuild(&self.camera_refl_buffer, "endure kit cam refl")?;
            for slot in self.tile_prop_camera_slots.values_mut() {
                slot.cam_world_group = rebuild(&slot.cam_world_buf, "endure tile prop cam w")?;
                slot.cam_near_group = rebuild(&slot.cam_near_buf, "endure tile prop cam n")?;
                slot.cam_far_group = rebuild(&slot.cam_far_buf, "endure tile prop cam f")?;
            }
        }

        if !self.kit_tiles.is_empty() || !self.instanced_batches.is_empty() {
            let identity_origin = [0.0, 0.0, 0.0, 1.0];
            frame.write(&self.camera_world_buffer, 0, &pack_kit_camera(&context.projection_view, eye, meters_per_unit, &near_pv, identity_origin));
            frame.write(&self.camera_near_buffer, 0, &pack_kit_camera(&context.projection_view, eye, meters_per_unit, &near_pv, identity_origin));
            frame.write(&self.camera_far_buffer, 0, &pack_kit_camera(&context.projection_view, eye, meters_per_unit, &far_pv, identity_origin));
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
            for batch in self.instanced_batch_slots.values_mut() {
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
            for batch in self.instanced_batch_slots.values_mut() {
                batch.cached_ground_m.fill(None);
            }
        }

        // 2. Update instanced environmental props:
        //    - Tile prop batches: static 4-quarter GPU buffers built ONCE (0 rebuilds/frame!),
        //      shared per-tile EndureKitCamera uniform (<= 4 writes/frame), tight 8-corner AABB
        //      frustum + closest-point XY distance culling, state-sorted draw submission.
        //    - Non-tile / landmark batches: existing world-space path.
        self.prop_frame_counter = self.prop_frame_counter.wrapping_add(1).max(1);
        let prop_frame_id = self.prop_frame_counter;
        self.sorted_prop_world_draws.clear();
        self.sorted_prop_near_shadow_draws.clear();
        self.sorted_prop_far_shadow_draws.clear();

        let view_frustum = Volume::new(&context.view.camera.projection_view);
        let shadow_frustums = [
            context.shadows.map(|s| Volume::new(&s.near.light_projection_view)),
            context.shadows.and_then(|s| s.far.as_ref().map(|f| Volume::new(&f.light_projection_view))),
        ];
        let has_shadows = context.shadows.is_some();
        let has_far_shadow = context.shadows.and_then(|s| s.far.as_ref()).is_some();
        let detail_level = tile_prop_detail_level(context.planning_zoom);
        let combined_building_ver = proc_buildings_version.wrapping_add(self.kit_buildings_version);
        let relief_strength = if relief.is_active && wupm > 1e-12 { relief.rise_per_metre / wupm } else { 0.0 };
        let relief_sig = if relief.is_active { relief_strength.to_bits() } else { 0 };

        let mut tile_totals: HashMap<(i32, i32, i32), usize> = HashMap::new();
        for batch in self.instanced_batch_slots.values() {
            if let Some(tp) = &batch.tile_prop {
                let c: usize = tp.quarters.iter().flatten().map(|q| q.count as usize).sum();
                *tile_totals.entry(tp.tile).or_insert(0) += c;
            }
        }

        let mut total_props = 0u32;
        let mut total_tris = 0u64;
        for (batch_key, &batch_slot) in &self.instanced_batches {
            let Some(batch) = self.instanced_batch_slots.get_mut(batch_slot) else { continue };
            batch.active_detail_level = detail_level;
            let lod0_mesh_info = self
                .instanced_meshes
                .get(&batch.asset_id)
                .and_then(|&s| self.instanced_mesh_slots.get(s).map(|m| (s, m.index_count, m.tex_sort_id, m.local_radius_xz_m)));
            let local_radius_xz_m = lod0_mesh_info.map_or(0.0_f32, |(_, _, _, r)| r);
            let local_radius_bits = local_radius_xz_m.to_bits();
            let lod0_mesh = lod0_mesh_info.map(|(s, ic, ts, _)| (s, ic, ts));
            let lod1_mesh = self
                .instanced_meshes
                .get(&batch.lod1_asset_id)
                .and_then(|&s| self.instanced_mesh_slots.get(s).map(|m| (s, m.index_count, m.tex_sort_id)))
                .or(lod0_mesh);
            let resolved_mesh = if detail_level >= 1 { lod1_mesh } else { lod0_mesh.or(lod1_mesh) };
            let Some((mesh_slot, mesh_index_count, tex_sort_id)) = resolved_mesh else {
                batch.active_count = 0;
                continue;
            };
            let (shadow_mesh_slot, _, shadow_tex_sort_id) = lod1_mesh.unwrap_or((mesh_slot, mesh_index_count, tex_sort_id));

            if let Some(tp) = &mut batch.tile_prop {
                let needs_relief = batch.has_relative_to_ground && tp.built_relief_sig != relief_sig;
                if tp.built_footprints_version != footprints_version
                    || tp.built_building_version != combined_building_ver
                    || tp.built_local_radius_bits != local_radius_bits
                    || needs_relief
                {
                    let (new_quarters, q_bytes, rejected_count) = Self::build_tile_prop_quarters(
                        &self.device,
                        &self.prop_instances_layout,
                        batch_key,
                        &batch.asset_id,
                        local_radius_xz_m,
                        tp.tile_lat,
                        tp.tile_lng,
                        &batch.inputs,
                        &tp.quarter_starts,
                        &batch.cached_ground_m,
                        relief_strength,
                        batch.mesh_radius_m,
                        footprints,
                        proc_building_spans,
                        &self.kit_tiles,
                    )?;
                    tp.quarters = new_quarters;
                    tp.built_footprints_version = footprints_version;
                    tp.built_building_version = combined_building_ver;
                    tp.built_relief_sig = relief_sig;
                    tp.built_local_radius_bits = local_radius_bits;
                    tp.byte_size = q_bytes;
                    batch.byte_size = q_bytes;
                    batch.rejected_by_building_clearance = rejected_count;
                    self.instanced_batch_rebuilds_total += 1;
                }

                let raw_share = tile_prop_density_share(batch.max_draw_distance_m, context.planning_zoom);
                let tile_total = tile_totals.get(&tp.tile).copied().unwrap_or(0);
                let cap_scale = if tile_total > TILE_PROP_MAXIMUM_PER_TILE {
                    TILE_PROP_MAXIMUM_PER_TILE as f32 / tile_total as f32
                } else {
                    1.0
                };
                let effective_share = raw_share * cap_scale;
                if effective_share <= 0.0 {
                    batch.active_count = 0;
                    continue;
                }

                // Shared per-tile camera uniform: compute `pv_tile`, `eye_local`, `light_pv_tile`
                // AT MOST ONCE per active tile per frame (<= 4 tiles instead of 91 batches!).
                let Some(&cam_slot_idx) = self.tile_prop_cameras.get(&tp.cam_key) else {
                    batch.active_count = 0;
                    continue;
                };
                let Some(cam_slot) = self.tile_prop_camera_slots.get_mut(cam_slot_idx) else {
                    batch.active_count = 0;
                    continue;
                };
                if cam_slot.last_computed_frame != prop_frame_id {
                    let (mut t_tile, tile_origin, tile_u) = tile_local_model_matrix(tp.tile_lat, tp.tile_lng, flat);
                    if relief.is_active && batch.has_relative_to_ground {
                        t_tile[14] = -relief.datum_metres * relief.rise_per_metre;
                    }
                    let inv_u = 1.0 / tile_u.max(1e-12);
                    cam_slot.eye_local = [
                        (eye[0] - tile_origin[0]) * inv_u,
                        (eye[1] - tile_origin[1]) * inv_u,
                        (eye[2] - t_tile[14]) * inv_u,
                    ];
                    cam_slot.tile_origin_and_scale = [tile_origin[0] as f32, tile_origin[1] as f32, t_tile[14] as f32, tile_u as f32];
                    cam_slot.pv_tile = matrix::multiply(&context.view.camera.projection_view, &t_tile);
                    // GPU depth buffer uses `RenderCamera::gpu_clip_depth_adjustment()` (scaling clip Z by
                    // REAL_DEPTH_SCALE so basemap flat layers & Endure ground/water share exact clip depth).
                    let gpu_pv_tile = matrix::multiply(
                        &map_camera::RenderCamera::gpu_clip_depth_adjustment(),
                        &cam_slot.pv_tile,
                    );
                    for (dst, &src) in cam_slot.pv_tile_f32.iter_mut().zip(&gpu_pv_tile) {
                        *dst = src as f32;
                    }
                    cam_slot.near_lpv_tile = matrix::multiply(&near_pv, &t_tile);
                    cam_slot.far_lpv_tile = if has_far_shadow {
                        matrix::multiply(&far_pv, &t_tile)
                    } else {
                        cam_slot.near_lpv_tile
                    };
                    cam_slot.last_computed_frame = prop_frame_id;
                }

                let mut batch_world = 0u32;
                let mut batch_world_tris = 0u64;
                let mut batch_near_shadow = 0u32;
                let relief_pad_m = if relief.is_active && batch.has_relative_to_ground { 250.0 } else { 0.0 };
                let casts_near_shadow = has_shadows && !is_low_groundcover_asset_id(&batch.asset_id);
                for (q_idx, q_opt) in tp.quarters.iter().enumerate() {
                    let Some(q) = q_opt.as_ref() else { continue };
                    if q.count == 0 {
                        continue;
                    }
                    let quarter_dist_m = tile_aabb_xy_distance(cam_slot.eye_local, q.aabb_min, q.aabb_max);
                    if quarter_dist_m > batch.max_draw_distance_m {
                        continue;
                    }
                    let quarter_center_dist_m = tile_aabb_center_xy_distance(cam_slot.eye_local, q.aabb_min, q.aabb_max);
                    let q_detail = tile_prop_quarter_detail_level(context.planning_zoom, quarter_center_dist_m);
                    let Some((q_mesh_slot, q_mesh_index_count, q_tex_sort_id)) =
                        (if q_detail >= 1 { lod1_mesh } else { lod0_mesh.or(lod1_mesh) })
                    else {
                        continue;
                    };
                    let in_view = is_tile_aabb_visible_in_clip(&cam_slot.pv_tile, q.aabb_min, q.aabb_max, relief_pad_m);
                    // Static tile props (<= 700 m) cast NEAR shadows only (never FarShadowCasters),
                    // and low groundcover (grass/flower/bush) skips shadow-map rendering.
                    let in_near_shadow = casts_near_shadow
                        && is_tile_aabb_visible_in_clip(&cam_slot.near_lpv_tile, q.aabb_min, q.aabb_max, relief_pad_m);
                    let drawn = tile_prop_quarter_drawn_count(q.count as usize, effective_share) as u32;
                    if in_view && drawn > 0 {
                        batch_world = batch_world.saturating_add(drawn);
                        batch_world_tris = batch_world_tris.saturating_add(u64::from(q_mesh_index_count / 3) * u64::from(drawn));
                        self.sorted_prop_world_draws.push(SortedPropDraw {
                            tex_sort_id: q_tex_sort_id,
                            mesh_slot: q_mesh_slot as u32,
                            cam_slot: cam_slot_idx as u32,
                            batch_slot: batch_slot as u32,
                            quarter_idx: q_idx as u8,
                            instance_count: drawn,
                        });
                    }
                    if in_near_shadow && drawn > 0 {
                        batch_near_shadow = batch_near_shadow.saturating_add(drawn);
                        self.sorted_prop_near_shadow_draws.push(SortedPropDraw {
                            tex_sort_id: shadow_tex_sort_id,
                            mesh_slot: shadow_mesh_slot as u32,
                            cam_slot: cam_slot_idx as u32,
                            batch_slot: batch_slot as u32,
                            quarter_idx: q_idx as u8,
                            instance_count: drawn,
                        });
                    }
                }
                batch.active_count = batch_world;
                if batch_world > 0 && cam_slot.last_world_uploaded_frame != prop_frame_id {
                    frame.write(
                        &cam_slot.cam_world_buf,
                        0,
                        &pack_kit_camera(&cam_slot.pv_tile_f32, cam_slot.eye_local, 1.0, &cam_slot.near_lpv_tile, cam_slot.tile_origin_and_scale),
                    );
                    cam_slot.last_world_uploaded_frame = prop_frame_id;
                }
                if batch_near_shadow > 0 {
                    if cam_slot.last_shadow_uploaded_frame != prop_frame_id {
                        frame.write(
                            &cam_slot.cam_near_buf,
                            0,
                            &pack_kit_camera(&cam_slot.pv_tile_f32, cam_slot.eye_local, 1.0, &cam_slot.near_lpv_tile, cam_slot.tile_origin_and_scale),
                        );
                        cam_slot.last_shadow_uploaded_frame = prop_frame_id;
                    }
                    batch_key.hash(&mut caster_hashes[0]);
                    batch_near_shadow.hash(&mut caster_hashes[0]);
                    footprints_version.hash(&mut caster_hashes[0]);
                    combined_building_ver.hash(&mut caster_hashes[0]);
                    tp.built_relief_sig.hash(&mut caster_hashes[0]);
                    has_casters[0] = true;
                }
                total_props = total_props.saturating_add(batch_world);
                total_tris = total_tris.saturating_add(batch_world_tris);
                continue;
            }

            if batch.suppressed_footprints_version != footprints_version
                || batch.suppressed_building_version != combined_building_ver
                || batch.suppressed_local_radius_bits != local_radius_bits
            {
                batch.rejected_by_building_clearance = Self::rebuild_non_tile_suppression_mask(
                    &batch.asset_id,
                    local_radius_xz_m,
                    &batch.inputs,
                    footprints,
                    proc_building_spans,
                    &self.kit_tiles,
                    &mut batch.suppressed_mask,
                );
                batch.suppressed_footprints_version = footprints_version;
                batch.suppressed_building_version = combined_building_ver;
                batch.suppressed_local_radius_bits = local_radius_bits;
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
                if batch.suppressed_mask.get(idx).copied().unwrap_or(false) {
                    continue;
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
                let buf = Buffer::per_frame(&self.device, &format!("endure prop batch {batch_key}"), vk::BufferUsageFlags::STORAGE_BUFFER, new_bytes)?;
                let grp = Group::new(&self.prop_instances_layout, "endure prop batch", &[Resource::Buffer(&buf)])?;
                batch.instance_buffer = Some(buf);
                batch.instance_group = Some(grp);
                batch.capacity = new_cap;
                batch.byte_size = new_bytes;
            }
            batch.active_count = active;
            if !self.instance_scratch.is_empty()
                && let Some(buf) = &batch.instance_buffer
            {
                frame.write(buf, 0, &self.instance_scratch);
                let draw = SortedPropDraw {
                    tex_sort_id,
                    mesh_slot: mesh_slot as u32,
                    cam_slot: GLOBAL_PROP_CAM_SLOT,
                    batch_slot: batch_slot as u32,
                    quarter_idx: u8::MAX,
                    instance_count: active,
                };
                self.sorted_prop_world_draws.push(draw);
                if has_shadows {
                    let shadow_draw = SortedPropDraw {
                        tex_sort_id: shadow_tex_sort_id,
                        mesh_slot: shadow_mesh_slot as u32,
                        ..draw
                    };
                    self.sorted_prop_near_shadow_draws.push(shadow_draw);
                    if has_far_shadow {
                        self.sorted_prop_far_shadow_draws.push(shadow_draw);
                    }
                }
                total_props = total_props.saturating_add(active);
                total_tris = total_tris.saturating_add(u64::from(mesh_index_count / 3) * u64::from(active));
                for i in 0..2 {
                    if i == 1 && !has_far_shadow {
                        continue;
                    }
                    batch_key.hash(&mut caster_hashes[i]);
                    active.hash(&mut caster_hashes[i]);
                    footprints_version.hash(&mut caster_hashes[i]);
                    has_casters[i] = true;
                }
            }
        }
        self.sorted_prop_world_draws
            .sort_unstable_by_key(|d| (d.tex_sort_id, d.mesh_slot, d.cam_slot, d.batch_slot, d.quarter_idx));
        self.sorted_prop_near_shadow_draws
            .sort_unstable_by_key(|d| (d.tex_sort_id, d.mesh_slot, d.cam_slot, d.batch_slot, d.quarter_idx));
        self.sorted_prop_far_shadow_draws
            .sort_unstable_by_key(|d| (d.tex_sort_id, d.mesh_slot, d.cam_slot, d.batch_slot, d.quarter_idx));
        self.drawn_prop_count_last_frame = total_props;
        self.drawn_instanced_triangle_count_last_frame = total_tris;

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

    /// Updates mirrored kit camera for the half-res water reflection pass.
    pub fn update_reflection(&self, frame: &Frame, mirror_pv: &[f32; 16], mirror_eye: [f64; 3], meters_per_unit: f32) {
        if self.kit_tile_draws.is_empty() {
            return;
        }
        frame.write(
            &self.camera_refl_buffer,
            0,
            &pack_kit_camera(mirror_pv, mirror_eye, meters_per_unit, &matrix::IDENTITY, [0.0, 0.0, 0.0, 1.0]),
        );
    }

    /// Encodes pack-building kit tiles into the half-res water planar reflection pass.
    pub fn encode_reflection(&self, pass: &mut Pass<'_>) {
        if self.kit_tile_draws.is_empty() {
            return;
        }
        let mut any_night = false;
        let mut bound_std = false;
        for draw in &self.kit_tile_draws {
            let Some(tile) = self.kit_tiles.get(&draw.tile_key) else { continue };
            let mut tile_bound = false;
            for &(range_idx, drawn_count) in &draw.thinned_ranges {
                let Some(range) = tile.ranges.get(range_idx) else { continue };
                let Some(module) = self.kit_modules.get(&range.module_key) else { continue };
                if module.night_index_count > 0 { any_night = true; }
                if module.std_index_count == 0 { continue; }
                if !bound_std {
                    pass.set_pipeline(&self.kit_tile_std_refl_pipeline);
                    pass.set_group(0, &self.camera_refl_group);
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
            pass.set_pipeline(&self.kit_tile_night_refl_pipeline);
            pass.set_group(0, &self.camera_refl_group);
            for draw in &self.kit_tile_draws {
                let Some(tile) = self.kit_tiles.get(&draw.tile_key) else { continue };
                let mut tile_bound = false;
                for &(range_idx, drawn_count) in &draw.thinned_ranges {
                    let Some(range) = tile.ranges.get(range_idx) else { continue };
                    let Some(module) = self.kit_modules.get(&range.module_key) else { continue };
                    if module.night_index_count == 0 { continue; }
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
                    pass.draw_indexed(module.std_index_count..module.std_index_count + module.night_index_count, 0, 0..drawn_count);
                }
            }
        }
    }

    /// Collects night-only near-range point light pools from placed streetlamp & stadium-lamp props.
    pub fn collect_lamp_lights(
        &self,
        flat: &FlatRenderState,
        eye: [f64; 3],
        meters_per_unit: f32,
        night: f32,
        relief: EndureReliefFrame,
        out: &mut Vec<[f32; 8]>,
    ) {
        out.clear();
        if night <= 0.05 || self.instanced_batches.is_empty() {
            return;
        }
        let max_dist_m = 320.0_f64;
        let max_lights = 512usize;
        for &batch_slot in self.instanced_batches.values() {
            let Some(batch) = self.instanced_batch_slots.get(batch_slot) else { continue };
            let lower = batch.asset_id.to_ascii_lowercase();
            let is_stadium = lower.contains("stadium_lamp") || lower.contains("stadiumlamp") || lower.contains("floodlight");
            let is_street = !is_stadium && (lower.contains("streetlamp") || lower.contains("street_lamp") || lower.contains("streetlight") || lower.contains("lamppost") || lower.contains("lamp_post") || lower.contains("lamp_street"));
            if !is_stadium && !is_street {
                continue;
            }
            for (idx, inst) in batch.inputs.iter().enumerate() {
                if out.len() >= max_lights { return; }
                let (wpos, _) = geo_to_flat_world(inst.lng, inst.lat, 0.0, flat);
                if (wpos[0] - eye[0]).hypot(wpos[1] - eye[1]) * f64::from(meters_per_unit) > max_dist_m {
                    continue;
                }
                let ground_m = batch.cached_ground_m.get(idx).copied().flatten();
                let (m, _, _) = instance_world_matrix_with_ground(inst, ground_m, flat, relief);
                let lat_rad = inst.lat.to_radians();
                let upm = map_geo::projection::world_units_per_meter(lat_rad, flat.render_map_size);
                let scale_y = f64::from(inst.scale_xyz[2].abs().max(inst.scale_xyz[1].abs()).max(0.1));
                let bulb_h_m = if is_stadium { (18.0 * scale_y).max(12.0) } else { (6.2 * scale_y).max(3.8) };
                let wx = m[12];
                let wy = m[13];
                let wz = m[14] + bulb_h_m * upm;
                let dist_m = ((wx - eye[0]).powi(2) + (wy - eye[1]).powi(2) + (wz - eye[2]).powi(2)).sqrt() * f64::from(meters_per_unit);
                if dist_m > max_dist_m { continue; }
                let dist_fade = (1.0 - ((dist_m - max_dist_m * 0.65) / (max_dist_m * 0.35)).clamp(0.0, 1.0)) as f32;
                let radius_w = (if is_stadium { 32.0 } else { 12.5 } * upm) as f32;
                let brightness = (if is_stadium { 1.55 } else { 1.05 }) * night * dist_fade;
                if brightness <= 0.01 { continue; }
                let (cr, cg, cb, spread) = if is_stadium { (0.94, 0.96, 1.0, 1.0) } else { (1.0, 0.78, 0.46, 0.65) };
                out.push([wx as f32, wy as f32, wz as f32, radius_w, cr * brightness, cg * brightness, cb * brightness, spread]);
            }
        }
    }

    pub fn encode_world(&self, pass: &mut Pass<'_>) {
        // 1. Instanced environmental props (`endure-kits.wgsl`), state-sorted by (tex, mesh, tile_cam).
        if !self.sorted_prop_world_draws.is_empty() {
            pass.set_pipeline(&self.prop_pipeline);
            pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
            let mut last_tex_id = u32::MAX;
            let mut last_mesh_slot = u32::MAX;
            let mut last_cam_slot = u32::MAX - 1;
            for draw in &self.sorted_prop_world_draws {
                let Some(mesh) = self.instanced_mesh_slots.get(draw.mesh_slot as usize) else { continue };
                let Some(batch) = self.instanced_batch_slots.get(draw.batch_slot as usize) else { continue };
                let inst_group = if draw.quarter_idx < 4 {
                    batch
                        .tile_prop
                        .as_ref()
                        .and_then(|tp| tp.quarters[draw.quarter_idx as usize].as_ref())
                        .map(|q| &q.group)
                } else {
                    batch.instance_group.as_ref()
                };
                let Some(ig) = inst_group else { continue };
                if draw.tex_sort_id != last_tex_id {
                    pass.set_group(2, &mesh.texture_group);
                    last_tex_id = draw.tex_sort_id;
                }
                if draw.mesh_slot != last_mesh_slot {
                    pass.set_vertex_buffer(0, &mesh.vertex_buffer, 0);
                    pass.set_index_buffer(&mesh.index_buffer, 0, vk::IndexType::UINT32);
                    last_mesh_slot = draw.mesh_slot;
                }
                if draw.cam_slot != last_cam_slot {
                    if draw.cam_slot == GLOBAL_PROP_CAM_SLOT {
                        pass.set_group(0, &self.camera_world_group);
                    } else if let Some(slot) = self.tile_prop_camera_slots.get(draw.cam_slot as usize) {
                        pass.set_group(0, &slot.cam_world_group);
                    }
                    last_cam_slot = draw.cam_slot;
                }
                pass.set_group(1, ig);
                pass.draw_indexed(0..mesh.index_count, 0, 0..draw.instance_count);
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
        let shadow_draws = if window == 0 {
            &self.sorted_prop_near_shadow_draws
        } else {
            &self.sorted_prop_far_shadow_draws
        };
        if !shadow_draws.is_empty() {
            pass.set_pipeline(&self.prop_shadow_pipeline);
            let mut last_mesh_slot = u32::MAX;
            let mut last_cam_slot = u32::MAX - 1;
            for draw in shadow_draws {
                let Some(mesh) = self.instanced_mesh_slots.get(draw.mesh_slot as usize) else { continue };
                let Some(batch) = self.instanced_batch_slots.get(draw.batch_slot as usize) else { continue };
                let inst_group = if draw.quarter_idx < 4 {
                    batch
                        .tile_prop
                        .as_ref()
                        .and_then(|tp| tp.quarters[draw.quarter_idx as usize].as_ref())
                        .map(|q| &q.group)
                } else {
                    batch.instance_group.as_ref()
                };
                let Some(ig) = inst_group else { continue };
                if draw.mesh_slot != last_mesh_slot {
                    pass.set_vertex_buffer(0, &mesh.vertex_buffer, 0);
                    pass.set_index_buffer(&mesh.index_buffer, 0, vk::IndexType::UINT32);
                    last_mesh_slot = draw.mesh_slot;
                }
                if draw.cam_slot != last_cam_slot {
                    if draw.cam_slot == GLOBAL_PROP_CAM_SLOT {
                        pass.set_group(0, cam_group);
                    } else if let Some(slot) = self.tile_prop_camera_slots.get(draw.cam_slot as usize) {
                        pass.set_group(0, if window == 0 { &slot.cam_near_group } else { &slot.cam_far_group });
                    }
                    last_cam_slot = draw.cam_slot;
                }
                pass.set_group(1, ig);
                pass.draw_indexed(0..mesh.index_count, 0, 0..draw.instance_count);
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
        proc_building_spans: &[(Option<BuildingSpanBounds>, &[EndureKitBuildingPickSpan])],
    ) -> Option<(f64, EndurePickResult)> {
        let mut best: Option<(f64, EndurePickResult)> = None;
        for (batch_key, &batch_slot) in &self.instanced_batches {
            let Some(batch) = self.instanced_batch_slots.get(batch_slot) else { continue };
            let Some(mesh) = self
                .instanced_meshes
                .get(&batch.asset_id)
                .and_then(|&s| self.instanced_mesh_slots.get(s))
            else {
                continue;
            };
            let (lmin, lmax) = mesh.local_aabb;
            let aabb_min = [f64::from(lmin[0]), f64::from(lmin[1]), f64::from(lmin[2])];
            let aabb_max = [f64::from(lmax[0]), f64::from(lmax[1]), f64::from(lmax[2])];
            let ranges: Vec<std::ops::Range<usize>> = if let Some(tp) = &batch.tile_prop {
                let share = tile_prop_density_share(batch.max_draw_distance_m, planning_zoom);
                if share <= 0.0 {
                    continue;
                }
                (0..4)
                    .filter_map(|q| {
                        let s = tp.quarter_starts[q];
                        let e = tp.quarter_starts[q + 1].min(batch.inputs.len());
                        let drawn = tile_prop_quarter_drawn_count(e.saturating_sub(s), share);
                        (drawn > 0).then_some(s..(s + drawn))
                    })
                    .collect()
            } else {
                let share = prop_density_share(batch.max_draw_distance_m, planning_zoom);
                let prefix_len = prop_thinned_count(batch.inputs.len(), share);
                if prefix_len == 0 {
                    continue;
                }
                vec![0..prefix_len]
            };
            for range in ranges {
                for idx in range {
                    let inst = &batch.inputs[idx];
                    if Self::is_suppressed_by_building_clearance(
                        &batch.asset_id,
                        mesh.local_radius_xz_m,
                        inst,
                        batch.tile_prop.is_some(),
                        footprints,
                        proc_building_spans,
                        &self.kit_tiles,
                    ) {
                        continue;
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

    #[test]
    fn tight_aabb_quarter_culling_accepts_onscreen_and_rejects_offscreen() {
        #[rustfmt::skip]
        let pv_tile: Mat4 = [
            0.01, 0.0,  0.0,  0.0,
            0.0,  0.01, 0.0,  0.0,
            0.0,  0.0,  0.01, 0.0,
            0.0,  0.0,  0.0,  1.0,
        ];
        let on_min = [-20.0f32, -20.0, 0.0];
        let on_max = [40.0f32, 40.0, 15.0];
        assert!(is_tile_aabb_visible_in_clip(&pv_tile, on_min, on_max, 0.0));
        assert!(tile_aabb_within_xy_distance([0.0, 0.0, 50.0], on_min, on_max, 600.0));

        // Off-screen quarter to the right (x in [150, 350] => clip x > w).
        let off_min = [150.0f32, -20.0, 0.0];
        let off_max = [350.0f32, 40.0, 15.0];
        assert!(!is_tile_aabb_visible_in_clip(&pv_tile, off_min, off_max, 0.0));

        // Distant quarter beyond 600 m XY distance.
        let far_min = [700.0f32, -20.0, 0.0];
        let far_max = [900.0f32, 40.0, 15.0];
        assert!(!tile_aabb_within_xy_distance([0.0, 0.0, 50.0], far_min, far_max, 600.0));
        assert!(tile_aabb_within_xy_distance([200.0, 0.0, 50.0], far_min, far_max, 600.0));
    }

    fn geo_offset_east_north(origin_lat: f64, origin_lng: f64, east_m: f64, north_m: f64) -> (f64, f64) {
        let limit = max_mercator_latitude();
        let o_lat_rad = origin_lat.to_radians().clamp(-limit, limit);
        let [o_nx, o_ny] = world_mercator(o_lat_rad, origin_lng.to_radians());
        let m_per_norm = 40_075_016.686 * o_lat_rad.cos().abs().max(1e-6);
        let nx = o_nx + east_m / m_per_norm;
        let ny = o_ny - north_m / m_per_norm;
        let lat = map_geo::projection::latitude_from_normalized_world_y(ny).to_degrees();
        let lng = map_geo::projection::longitude_from_normalized_world_x(nx).to_degrees();
        (lat, lng)
    }

    #[test]
    fn foliage_crown_radius_clearance_covers_procedural_kit_archive_nontile_furniture_and_landmarks() {
        use super::super::geometry::is_instance_suppressed_by_building_clearance;

        let (tile_lat, tile_lng) = tile_center_geo(15, 5269, 12708);
        let proc_span = EndureKitBuildingPickSpan {
            osm_id: 1001,
            seed: 1.0,
            min_x: -10.0,
            min_y: -10.0,
            min_z: 0.0,
            max_x: 10.0,
            max_y: 10.0,
            max_z: 20.0,
        };
        let (kit_lat, kit_lng) = tile_center_geo(15, 5268, 12708);
        let kit_span = EndureKitBuildingPickSpan {
            osm_id: 2002,
            seed: 2.0,
            min_x: -8.0,
            min_y: -8.0,
            min_z: 0.0,
            max_x: 8.0,
            max_y: 8.0,
            max_z: 16.0,
        };
        let (arc_min_lat, arc_min_lng) = geo_offset_east_north(tile_lat, tile_lng, -5.0, 55.0);
        let (arc_max_lat, arc_max_lng) = geo_offset_east_north(tile_lat, tile_lng, 5.0, 65.0);
        let [anx0, any1] = world_mercator(arc_min_lat.to_radians(), arc_min_lng.to_radians());
        let [anx1, any0] = world_mercator(arc_max_lat.to_radians(), arc_max_lng.to_radians());
        let archive_fp = ArchiveModelFootprint {
            min_x: anx0.min(anx1),
            min_y: any0.min(any1),
            max_x: anx0.max(anx1),
            max_y: any0.max(any1),
            min_z_m: 0.0,
            max_z_m: 40.0,
        };

        let tree_verts: [f32; 27] = [
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            4.0, 0.0, 8.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
            0.0, -4.0, 8.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
        ];
        let local_r = compute_vertex_horizontal_radius_xy(&tree_verts, ENDURE_KIT_VERTEX_FLOATS);
        assert!((local_r - 4.0).abs() < 1e-5);
        assert!(is_endure_foliage_asset_id("h4bp_tree_oak_m_flat"));
        assert!(is_endure_foliage_asset_id("tp_palm_tall"));
        assert!(is_endure_foliage_asset_id("bush_round"));
        assert!(is_endure_foliage_asset_id("shrub_01"));
        assert!(is_endure_foliage_asset_id("cactus_saguaro"));
        assert!(!is_endure_foliage_asset_id("wisl_53_table"));
        assert!((prop_building_clearance_radius_m("h4bp_tree_oak_m_flat", local_r, [1.0, 1.0, 1.0]) - 4.0).abs() < 1e-5);
        assert_eq!(prop_building_clearance_radius_m("wisl_53_table", 1.2, [1.0, 1.0, 1.0]), 0.0);

        let proc_bounds = compute_building_span_bounds(tile_lat, tile_lng, std::slice::from_ref(&proc_span));
        let kit_bounds = compute_building_span_bounds(kit_lat, kit_lng, std::slice::from_ref(&kit_span));
        let proc_sources = [(proc_bounds, std::slice::from_ref(&proc_span))];
        let kit_sources = [(kit_bounds, std::slice::from_ref(&kit_span))];
        let both_sources = [
            (proc_bounds, std::slice::from_ref(&proc_span)),
            (kit_bounds, std::slice::from_ref(&kit_span)),
        ];

        // 1. Tree trunk 2.0 m outside procedural building & crown_r = 4.0 m -> SUPPRESSED
        let (lat_2m, lng_2m) = geo_offset_east_north(tile_lat, tile_lng, 12.0, 0.0);
        let tree_2m = EndureInstanceInput { lng: lng_2m, lat: lat_2m, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &tree_2m, true, &[], &proc_sources));

        // 2. Tree trunk 5.5 m outside procedural building & crown_r = 4.0 m -> KEPT
        let (lat_55m, lng_55m) = geo_offset_east_north(tile_lat, tile_lng, 15.5, 0.0);
        let tree_55m = EndureInstanceInput { lng: lng_55m, lat: lat_55m, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(!is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &tree_55m, true, &[], &proc_sources));

        // 3. Tree overlapping kit building span by crown radius -> SUPPRESSED
        let (kit_tree_lat, kit_tree_lng) = geo_offset_east_north(kit_lat, kit_lng, 10.0, 0.0);
        let tree_kit = EndureInstanceInput { lng: kit_tree_lng, lat: kit_tree_lat, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &tree_kit, true, &[], &kit_sources));

        // 4. Tree overlapping archive model / landmark footprint by crown radius -> SUPPRESSED
        let (arc_tree_lat, arc_tree_lng) = geo_offset_east_north(tile_lat, tile_lng, 7.0, 60.0);
        let tree_arc = EndureInstanceInput { lng: arc_tree_lng, lat: arc_tree_lat, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &tree_arc, true, &[archive_fp], &[]));

        // 5. Non-tile `prop_*` tree batch overlapping procedural building -> SUPPRESSED
        assert!(is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &tree_2m, false, &[], &both_sources));

        // 6. Café table (`wisl_53_table`, non-foliage) 0.7 m from building wall -> NOT SUPPRESSED
        let (table_lat, table_lng) = geo_offset_east_north(tile_lat, tile_lng, 10.7, 0.0);
        let cafe_table = EndureInstanceInput { lng: table_lng, lat: table_lat, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(!is_instance_suppressed_by_building_clearance("wisl_53_table", 1.2, &cafe_table, true, &[archive_fp], &both_sources));
        assert!(!is_instance_suppressed_by_building_clearance("wisl_53_table", 1.2, &cafe_table, false, &[archive_fp], &both_sources));

        // 7. Landmark (`ENDURE_FLAG_LANDMARK`) -> NEVER SUPPRESSED
        let landmark = EndureInstanceInput { lng: tile_lng, lat: tile_lat, flags: ENDURE_FLAG_LANDMARK, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(!is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &landmark, true, &[archive_fp], &both_sources));
    }
}
