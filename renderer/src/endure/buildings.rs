// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Endure Run 1 Vulkan rendering subsystem (`EndureWorldSubsystem`):
//! procedural buildings (`endure/endure-buildings.wgsl` compiled via `naga` from Core `map-shaders`),
//! sRGB palette v4 + straight-alpha linear-mipmapped facade atlas v2, GPU relief grounding,
//! contact-shadow AO + opaque + shadow-caster passes, LRU byte budget eviction, basemap
//! suppression, and nearest-hit ray picking across procedural buildings, kit spans,
//! archive/landmark models, and terrain.

use std::collections::{BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use ash::vk;
use map_camera::SurfaceMode;
use map_frame::planner::T;
use map_geo::FlatRenderState;
use map_geo::matrix::{self, Mat4};
use map_geo::projection::{latitude_from_normalized_world_y, world_units_per_meter};

use crate::frame::{FrameContext, RenderSubsystem};
use crate::model_tiles::ModelTilesSubsystem;
use crate::model_tiles::SharedModelTileReflection;
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::scene_models::math::Volume;
use crate::tiles::buildings::{STANDING_DEPTH, STANDING_STENCIL};
use crate::tiles::hidden_buildings::{ArchiveModelFootprint, SharedReplacedBuildings};
use crate::tiles::pipelines::stencil;
use crate::tiles::subsystem::SharedCasters;
use crate::vulkan::image::LevelTexels;
use crate::vulkan::passes::{FramePass, ReflectionTargets, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

use super::geometry::{
    EndureReliefFrame, SurfaceProjection, compute_vertex_aabb, flat_world_to_geo,
    is_prop_suppressed_by_model_footprints, mercator_tile_size_meters, parse_endure_tile_key,
    tile_local_model_matrix, transform_dir, transform_point, validate_procedural_building_buffer,
};
use super::kits::EndureKitsRenderer;
use super::overlays::EndureOverlaysRenderer;
use super::picking::{
    lookup_span_osm_id_in_tile, ray_aabb_intersect, raycast_building_tile_local_with_lifts_and_ordinal,
    resolve_procedural_span_osm_id, unproject_screen_ray,
};
use super::types::{
    ENDURE_BUILDING_CAMERA_BYTES, ENDURE_BUILDING_RELIEF_UNIFORM_BYTES, ENDURE_BUILDING_TILE_BYTES,
    ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_BUILDING_VERTEX_STRIDE, ENDURE_ENVIRONMENT_UNIFORM_BYTES,
    ENDURE_LIGHT_CAMERA_BYTES, EndureBuildingStats, EndureCircle2D, EndureDrapedRoute,
    EndureEnvironmentConfig, EndureGpuStats, EndureInstanceInput, EndureKitBuildingPickSpan,
    EndureMvtRouteHit, EndureOverlayVolume, EndurePickKind, EndurePickResult, EndurePin2D,
    EndurePolygon2D, EndurePolyline2D, EndureVector2DHit, EndureWeatherConfig,
    KIT_MAX_DRAW_DISTANCE_METRES, KIT_MINIMUM_ZOOM, KitTileRange, string_id_to_u64,
};
use super::water::EndureWaterRenderer;
use super::weather::EndureWeatherRenderer;

const BUILDINGS_SHADER: &str = "endure/endure-buildings.wgsl";

fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = f32::from(v) / 255.0;
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Generates a full straight-alpha mipmap chain in linear RGB + straight alpha so
/// `alpha == 0` wall RGB is never premultiplied or darkened during downsampling.
fn build_straight_alpha_srgb_mips(rgba: &[u8], width: u32, height: u32) -> Vec<(u32, u32, Vec<u8>)> {
    let w0 = width.max(1);
    let h0 = height.max(1);
    let expected = (w0 as usize) * (h0 as usize) * 4;
    let level0 = if rgba.len() >= expected { rgba[..expected].to_vec() } else { vec![255u8; expected] };
    let mut levels = vec![(w0, h0, level0)];
    let (mut cur_w, mut cur_h) = (w0, h0);
    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let prev = &levels.last().expect("at least level 0").2;
        let mut next = vec![0u8; (next_w as usize) * (next_h as usize) * 4];
        for y in 0..next_h {
            let sy0 = (y * 2).min(cur_h - 1);
            let sy1 = (y * 2 + 1).min(cur_h - 1);
            for x in 0..next_w {
                let sx0 = (x * 2).min(cur_w - 1);
                let sx1 = (x * 2 + 1).min(cur_w - 1);
                let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
                let (mut r_sum, mut g_sum, mut b_sum, mut a_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for (sx, sy) in coords {
                    let idx = ((sy * cur_w + sx) as usize) * 4;
                    r_sum += srgb_u8_to_linear(prev[idx]);
                    g_sum += srgb_u8_to_linear(prev[idx + 1]);
                    b_sum += srgb_u8_to_linear(prev[idx + 2]);
                    a_sum += f32::from(prev[idx + 3]);
                }
                let dst = ((y * next_w + x) as usize) * 4;
                next[dst] = linear_to_srgb_u8(r_sum * 0.25);
                next[dst + 1] = linear_to_srgb_u8(g_sum * 0.25);
                next[dst + 2] = linear_to_srgb_u8(b_sum * 0.25);
                next[dst + 3] = (a_sum * 0.25).round().clamp(0.0, 255.0) as u8;
            }
        }
        levels.push((next_w, next_h, next));
        cur_w = next_w;
        cur_h = next_h;
    }
    levels
}

fn upload_srgb_texture_no_mips(device: &Arc<Device>, name: &str, rgba: &[u8], width: u32, height: u32) -> Result<(Image, u64), VulkanError> {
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

fn upload_srgb_mipmapped_texture(device: &Arc<Device>, name: &str, rgba: &[u8], width: u32, height: u32) -> Result<(Image, u64), VulkanError> {
    let mips = build_straight_alpha_srgb_mips(rgba, width, height);
    let (w0, h0) = (mips[0].0, mips[0].1);
    let mut packed = Vec::new();
    let mut levels = Vec::with_capacity(mips.len());
    for (level, (mw, mh, data)) in mips.iter().enumerate() {
        levels.push(LevelTexels { level: level as u32, layer: 0, offset: packed.len() as u64, size: [*mw, *mh] });
        packed.extend_from_slice(data);
    }
    let total = packed.len() as u64;
    let image = Image::sampled_levels(device, name, vk::Format::R8G8B8A8_SRGB, (w0, h0), None, &packed, &levels)?;
    Ok((image, total))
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

fn pack_building_camera(pv: &[f32; 16], eye: [f64; 3], meters_per_unit: f32, light_pv: &[f64; 16], clip_plane: [f32; 4]) -> [u8; ENDURE_BUILDING_CAMERA_BYTES as usize] {
    let mut out = [0u8; ENDURE_BUILDING_CAMERA_BYTES as usize];
    let mut floats = [0.0f32; 40];
    floats[0..16].copy_from_slice(pv);
    floats[16..20].copy_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
    for (dst, &src) in floats[20..36].iter_mut().zip(light_pv.iter()) {
        *dst = src as f32;
    }
    floats[36..40].copy_from_slice(&clip_plane);
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *chunk = v.to_le_bytes();
    }
    out
}

fn pack_light_camera(
    pv: &[f32; 16],
    eye: [f64; 3],
    meters_per_unit: f32,
    cam_right: [f32; 3],
    tan_fov_x: f32,
    cam_up: [f32; 3],
    tan_fov_y: f32,
    cam_fwd: [f32; 3],
    near: f32,
    far: f32,
    width: f32,
    height: f32,
    night: f32,
) -> [u8; ENDURE_LIGHT_CAMERA_BYTES as usize] {
    let mut floats = [0.0f32; 36];
    floats[0..16].copy_from_slice(pv);
    floats[16..20].copy_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
    floats[20..24].copy_from_slice(&[cam_right[0], cam_right[1], cam_right[2], tan_fov_x]);
    floats[24..28].copy_from_slice(&[cam_up[0], cam_up[1], cam_up[2], tan_fov_y]);
    floats[28..32].copy_from_slice(&[cam_fwd[0], cam_fwd[1], cam_fwd[2], near]);
    floats[32..36].copy_from_slice(&[far, width, height, night]);
    let mut out = [0u8; ENDURE_LIGHT_CAMERA_BYTES as usize];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *chunk = v.to_le_bytes();
    }
    out
}

fn pack_building_tile(model: &Mat4, origin_and_scale: [f32; 4]) -> [u8; ENDURE_BUILDING_TILE_BYTES as usize] {
    let mut out = [0u8; ENDURE_BUILDING_TILE_BYTES as usize];
    let mut floats = [0.0f32; 20];
    for (dst, &src) in floats[0..16].iter_mut().zip(model.iter()) {
        *dst = src as f32;
    }
    floats[16..20].copy_from_slice(&origin_and_scale);
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *chunk = v.to_le_bytes();
    }
    out
}

fn pack_relief_lift_uniform(frame: [f32; 4], displacement_subrect: [f32; 4]) -> [u8; ENDURE_BUILDING_RELIEF_UNIFORM_BYTES as usize] {
    let mut out = [0u8; ENDURE_BUILDING_RELIEF_UNIFORM_BYTES as usize];
    let floats = [frame[0], frame[1], frame[2], frame[3], displacement_subrect[0], displacement_subrect[1], displacement_subrect[2], displacement_subrect[3]];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *chunk = v.to_le_bytes();
    }
    out
}

struct BuildingPipelines {
    opaque: Pipeline,
    opaque_day: Pipeline,
    opaque_night: Pipeline,
    refl_opaque: Pipeline,
    refl_day: Pipeline,
    refl_night: Pipeline,
    contact: Pipeline,
    caster: Pipeline,
}

impl BuildingPipelines {
    fn new(
        device: &Arc<Device>,
        pass: &FramePass,
        caster_pass: &FramePass,
        reflection_pass: &FramePass,
        camera_layout: &GroupLayout,
        tile_layout: &GroupLayout,
        relief_layout: &GroupLayout,
    ) -> Result<Self, VulkanError> {
        let source = map_shaders::module(BUILDINGS_SHADER).expect("map-shaders has endure/endure-buildings.wgsl");
        let shader = Shader::new("endure buildings", &source)?;
        let vertex = VertexBuffer {
            stride: ENDURE_BUILDING_VERTEX_STRIDE,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, vk::Format::R32G32B32_SFLOAT, 12),
                (2, vk::Format::R32G32_SFLOAT, 24),
                (3, vk::Format::R32G32_SFLOAT, 32),
                (4, vk::Format::R32G32B32A32_SFLOAT, 40),
            ],
        };
        let shadow_vertex = VertexBuffer {
            stride: ENDURE_BUILDING_VERTEX_STRIDE,
            is_per_instance: false,
            attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0), (4, vk::Format::R32G32B32A32_SFLOAT, 40)],
        };
        let groups = &[camera_layout, tile_layout, relief_layout];
        let opaque_desc = PipelineDescription {
            name: "endure buildings opaque",
            shader: &shader,
            constants: &[],
            vertex: "vs_main",
            fragment: "fs_main",
            groups,
            buffers: &[vertex],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // Match WebGPU (`cullMode: "none"`), Core (`cull_mode: None`), and Swift Metal (`setCullMode(.none)`).
            cull: Cull::None,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        };
        let opaque_day_desc = PipelineDescription {
            name: "endure buildings opaque day",
            constants: &[("kDayOnly", 1.0)],
            ..opaque_desc
        };
        let opaque_night_desc = PipelineDescription {
            name: "endure buildings opaque night",
            constants: &[("kNightOnly", 1.0)],
            ..opaque_desc
        };
        let contact_desc = PipelineDescription {
            name: "endure buildings contact",
            vertex: "vs_contact",
            fragment: "fs_contact",
            cull: Cull::None,
            depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: false, bias: -2 },
            stencil: None,
            color: Color::Blended(Blend::OVER),
            ..opaque_desc
        };
        let mut world = Pipeline::all(device, pass, &[opaque_desc, opaque_day_desc, opaque_night_desc, contact_desc])?.into_iter();
        let refl_base = PipelineDescription {
            name: "endure buildings refl",
            stencil: None,
            ..opaque_desc
        };
        let refl_day_desc = PipelineDescription {
            name: "endure buildings refl day",
            constants: &[("kDayOnly", 1.0)],
            ..refl_base
        };
        let refl_night_desc = PipelineDescription {
            name: "endure buildings refl night",
            constants: &[("kNightOnly", 1.0)],
            ..refl_base
        };
        let mut refl = Pipeline::all(device, reflection_pass, &[refl_base, refl_day_desc, refl_night_desc])?.into_iter();
        let caster = Pipeline::new(
            device,
            caster_pass,
            &PipelineDescription {
                name: "endure buildings caster",
                vertex: "vs_shadow",
                fragment: "",
                buffers: &[shadow_vertex],
                cull: Cull::None,
                depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: true, bias: 0 },
                stencil: None,
                color: Color::Kept,
                ..opaque_desc
            },
        )?;
        Ok(Self {
            opaque: world.next().expect("opaque"),
            opaque_day: world.next().expect("opaque_day"),
            opaque_night: world.next().expect("opaque_night"),
            refl_opaque: refl.next().expect("refl_opaque"),
            refl_day: refl.next().expect("refl_day"),
            refl_night: refl.next().expect("refl_night"),
            contact: world.next().expect("contact"),
            caster,
        })
    }
}

struct ProceduralBuildingTile {
    tile_lat: f64,
    tile_lng: f64,
    parsed_tile: Option<T>,
    vertex_buffer: Buffer,
    opaque_index_buffer: Option<Buffer>,
    opaque_index_count: u32,
    contact_index_buffer: Option<Buffer>,
    contact_index_count: u32,
    tile_uniform: Buffer,
    tile_group: Group,
    relief_uniform: Buffer,
    lifts_buffer: Buffer,
    relief_group: Group,
    relief_signature: u64,
    byte_size: u64,
    last_used: u64,
    local_aabb: Option<([f32; 3], [f32; 3])>,
    /// Flat `[centroidEastM, centroidNorthM, minEastM, minNorthM, maxEastM, maxNorthM]` per building.
    building_anchors: Vec<f32>,
    /// Per-building `[upperLiftM, baseLiftM]` sampled from `GroundHeights` for lifted CPU ray picking.
    cached_lifts: Vec<[f32; 2]>,
    cached_lift_min_m: f32,
    cached_lift_max_m: f32,
    /// Per-building pick spans (`osm_id`, `seed`, local AABB).
    building_spans: Vec<EndureKitBuildingPickSpan>,
    span_bounds: Option<super::geometry::BuildingSpanBounds>,
    /// Retained CPU geometry for exact Möller–Trumbore triangle ray picking.
    cpu_vertices: Vec<f32>,
    cpu_opaque_indices: Vec<u32>,
}

struct KitPickTile {
    tile_lat: f64,
    tile_lng: f64,
    parsed_tile: Option<T>,
    building_spans: Vec<EndureKitBuildingPickSpan>,
    cached_span_lifts_m: Vec<f32>,
}

#[derive(Clone, Copy)]
struct LastPickCamera {
    cpu_projection_view: Mat4,
    eye: [f64; 3],
    flat: FlatRenderState,
    world_units_per_meter: f64,
    planning_zoom: f64,
    relief_active: bool,
    relief_datum_metres: f64,
    relief_rise_per_metre: f64,
}

/// Android Vulkan Endure world subsystem (Run 1 + Run 2):
/// procedural buildings, pack-building kits (IMKT v1/v2), instanced environmental props,
/// ground water & pool coping, volumetric weather, 3D draped routes & volumes,
/// 2D GPU pins & user location puck, 2D vector layers, raster overlays, and MVT routes.
pub struct EndureWorldSubsystem {
    device: Arc<Device>,
    pipelines: BuildingPipelines,
    camera_layout: GroupLayout,
    tile_layout: GroupLayout,
    relief_layout: GroupLayout,
    camera_world_buffer: Buffer,
    camera_near_buffer: Buffer,
    camera_far_buffer: Buffer,
    camera_refl_buffer: Buffer,
    env_buffer: Buffer,
    shadow_uniform: Buffer,
    shadow_map: Image,
    shadow_sampler: Sampler,
    palette_image: Image,
    facade_image: Image,
    palette_sampler: Sampler,
    facade_sampler: Sampler,
    relief_sampler: Sampler,
    dummy_relief_image: Image,
    camera_world_group: Group,
    camera_near_group: Group,
    camera_far_group: Group,
    camera_refl_group: Group,
    reflection_pass: FramePass,
    reflection_format: vk::Format,
    reflection_targets: Option<ReflectionTargets>,
    water_reflection_active: bool,
    refl_drawn_keys: Vec<String>,
    model_tile_reflection: SharedModelTileReflection,
    lamp_light_camera_bytes: Option<[u8; ENDURE_LIGHT_CAMERA_BYTES as usize]>,
    lamp_light_instances: Vec<[f32; 8]>,
    building_textures_bytes: u64,
    env: EndureEnvironmentConfig,
    building_tiles: HashMap<String, ProceduralBuildingTile>,
    proc_buildings_version: u64,
    kit_pick_tiles: HashMap<String, KitPickTile>,
    explicit_procedural_covered: BTreeSet<(i32, i32, i32)>,
    lru_clock: u64,
    drawn_keys: Vec<String>,
    caster_keys: [Vec<String>; 2],
    casters: SharedCasters,
    replaced: SharedReplacedBuildings,
    last_camera: Option<LastPickCamera>,
    has_flat_frame: bool,
    stats: EndureBuildingStats,

    // Run 2 subsystems
    kits: EndureKitsRenderer,
    water: EndureWaterRenderer,
    weather: EndureWeatherRenderer,
    overlays: EndureOverlaysRenderer,
}

impl EndureWorldSubsystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &Arc<Device>,
        pass: &FramePass,
        caster_pass: &FramePass,
        reflection_pass: FramePass,
        format: vk::Format,
        shadow_uniform: Buffer,
        initial_shadow_map: &Image,
        casters: SharedCasters,
        replaced: SharedReplacedBuildings,
        model_tile_reflection: SharedModelTileReflection,
    ) -> Result<Self, VulkanError> {
        let camera_layout = GroupLayout::new(
            device,
            "endure building camera",
            &[
                Binding::Uniform,
                Binding::Uniform,
                Binding::Image,
                Binding::Image,
                Binding::Sampler,
                Binding::Sampler,
                Binding::Uniform,
                Binding::Image,
                Binding::Sampler,
            ],
        )?;
        let tile_layout = GroupLayout::new(device, "endure building tile", &[Binding::Uniform])?;
        let relief_layout = GroupLayout::new(device, "endure building relief", &[Binding::Storage, Binding::Uniform, Binding::Image, Binding::Sampler])?;
        let pipelines = BuildingPipelines::new(device, pass, caster_pass, &reflection_pass, &camera_layout, &tile_layout, &relief_layout)?;

        let camera_world_buffer = Buffer::per_frame(device, "endure camera world", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_BUILDING_CAMERA_BYTES)?;
        let camera_near_buffer = Buffer::per_frame(device, "endure camera near", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_BUILDING_CAMERA_BYTES)?;
        let camera_far_buffer = Buffer::per_frame(device, "endure camera far", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_BUILDING_CAMERA_BYTES)?;
        let camera_refl_buffer = Buffer::per_frame(device, "endure camera refl", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_BUILDING_CAMERA_BYTES)?;
        let env_buffer = Buffer::per_frame(device, "endure env", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_ENVIRONMENT_UNIFORM_BYTES)?;

        let white = [255u8, 255, 255, 255];
        let (palette_image, pal_b) = upload_srgb_texture_no_mips(device, "endure default palette", &white, 1, 1)?;
        let (facade_image, fac_b) = upload_srgb_mipmapped_texture(device, "endure default facade", &white, 1, 1)?;
        let dummy_relief_image = Image::sampled(device, "endure dummy relief", vk::Format::R32_SFLOAT, 1, 1, Some(&0.0f32.to_le_bytes()))?;

        let palette_sampler = Sampler::nearest(device)?;
        let facade_sampler = Sampler::of_levels(device, 4)?;
        let relief_sampler = Sampler::linear(device)?;
        let shadow_sampler = Sampler::comparison(device)?;

        let make_cam_group = |cam_buf: &Buffer, name: &str| -> Result<Group, VulkanError> {
            Group::new(
                &camera_layout,
                name,
                &[
                    Resource::Buffer(cam_buf),
                    Resource::Buffer(&env_buffer),
                    Resource::Image(&palette_image),
                    Resource::Image(&facade_image),
                    Resource::Sampler(&palette_sampler),
                    Resource::Sampler(&facade_sampler),
                    Resource::Buffer(&shadow_uniform),
                    Resource::Image(initial_shadow_map),
                    Resource::Sampler(&shadow_sampler),
                ],
            )
        };
        let camera_world_group = make_cam_group(&camera_world_buffer, "endure cam world")?;
        let camera_near_group = make_cam_group(&camera_near_buffer, "endure cam near")?;
        let camera_far_group = make_cam_group(&camera_far_buffer, "endure cam far")?;
        let camera_refl_group = make_cam_group(&camera_refl_buffer, "endure cam refl")?;

        let kits = EndureKitsRenderer::new(device, pass, caster_pass, &reflection_pass, &env_buffer, &shadow_uniform, initial_shadow_map)?;
        let water = EndureWaterRenderer::new(device, pass, &env_buffer)?;
        let weather = EndureWeatherRenderer::new(device, pass, &env_buffer)?;
        let overlays = EndureOverlaysRenderer::new(device, pass, &env_buffer)?;

        Ok(Self {
            device: device.clone(),
            pipelines,
            camera_layout,
            tile_layout,
            relief_layout,
            camera_world_buffer,
            camera_near_buffer,
            camera_far_buffer,
            camera_refl_buffer,
            env_buffer,
            shadow_uniform,
            shadow_map: initial_shadow_map.clone(),
            shadow_sampler,
            palette_image,
            facade_image,
            palette_sampler,
            facade_sampler,
            relief_sampler,
            dummy_relief_image,
            camera_world_group,
            camera_near_group,
            camera_far_group,
            camera_refl_group,
            reflection_pass,
            reflection_format: format,
            reflection_targets: None,
            water_reflection_active: false,
            refl_drawn_keys: Vec::new(),
            model_tile_reflection,
            lamp_light_camera_bytes: None,
            lamp_light_instances: Vec::new(),
            building_textures_bytes: pal_b + fac_b,
            env: EndureEnvironmentConfig::default(),
            building_tiles: HashMap::new(),
            proc_buildings_version: 0,
            kit_pick_tiles: HashMap::new(),
            explicit_procedural_covered: BTreeSet::new(),
            lru_clock: 0,
            drawn_keys: Vec::new(),
            caster_keys: [Vec::new(), Vec::new()],
            casters,
            replaced,
            last_camera: None,
            has_flat_frame: true,
            stats: EndureBuildingStats::default(),
            kits,
            water,
            weather,
            overlays,
        })
    }

    /// Updates lighting, atmosphere, night/dusk, snow/wetness, highlightSeed, and fog state.
    pub fn set_environment(&mut self, config: EndureEnvironmentConfig) {
        self.env = config;
    }

    pub fn environment(&self) -> EndureEnvironmentConfig {
        self.env
    }

    pub fn set_highlighted_building_seed(&mut self, seed: f32) {
        self.env.highlight_seed = seed;
    }

    fn rebuild_camera_groups(&mut self) -> Result<(), VulkanError> {
        let rebuild = |cam_buf: &Buffer, name: &str| -> Result<Group, VulkanError> {
            Group::new(
                &self.camera_layout,
                name,
                &[
                    Resource::Buffer(cam_buf),
                    Resource::Buffer(&self.env_buffer),
                    Resource::Image(&self.palette_image),
                    Resource::Image(&self.facade_image),
                    Resource::Sampler(&self.palette_sampler),
                    Resource::Sampler(&self.facade_sampler),
                    Resource::Buffer(&self.shadow_uniform),
                    Resource::Image(&self.shadow_map),
                    Resource::Sampler(&self.shadow_sampler),
                ],
            )
        };
        self.camera_world_group = rebuild(&self.camera_world_buffer, "endure cam world")?;
        self.camera_near_group = rebuild(&self.camera_near_buffer, "endure cam near")?;
        self.camera_far_group = rebuild(&self.camera_far_buffer, "endure cam far")?;
        self.camera_refl_group = rebuild(&self.camera_refl_buffer, "endure cam refl")?;
        Ok(())
    }

    pub fn lamp_lights_frame(&self) -> (Option<&[u8; ENDURE_LIGHT_CAMERA_BYTES as usize]>, &[[f32; 8]]) {
        (self.lamp_light_camera_bytes.as_ref(), &self.lamp_light_instances)
    }

    /// Uploads procedural building palette v4 texture (sRGB, Nearest + ClampToEdge) and
    /// facade atlas v2 texture (sRGB, straight-alpha linear mipmap chain, Linear + MipmapLinear).
    pub fn set_procedural_building_textures(&mut self, palette_rgba: &[u8], pal_w: u32, pal_h: u32, facade_rgba: &[u8], fac_w: u32, fac_h: u32) -> Result<(), VulkanError> {
        let (palette_image, pal_b) = upload_srgb_texture_no_mips(&self.device, "endure palette v4", palette_rgba, pal_w, pal_h)?;
        let (facade_image, fac_b) = upload_srgb_mipmapped_texture(&self.device, "endure facade atlas v2", facade_rgba, fac_w, fac_h)?;
        self.palette_image = palette_image;
        self.facade_image = facade_image;
        self.building_textures_bytes = pal_b + fac_b;
        self.rebuild_camera_groups()
    }

    /// Fallible procedural building tile upload enforcing the strict v2 14-float (56-byte) vertex
    /// layout, updating LRU eviction and basemap building suppression atomically.
    #[allow(clippy::too_many_arguments)]
    pub fn try_upsert_procedural_building_tile_with_spans(
        &mut self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: &[f32],
        opaque_indices: &[u32],
        contact_indices: &[u32],
        building_anchors: &[f32],
        building_spans: Vec<EndureKitBuildingPickSpan>,
        byte_budget_bytes: usize,
    ) -> Result<(), String> {
        self.lru_clock += 1;
        if vertices.is_empty() || (opaque_indices.is_empty() && contact_indices.is_empty()) {
            if !vertices.is_empty() {
                validate_procedural_building_buffer(vertices, opaque_indices, contact_indices)?;
            }
            if self.building_tiles.remove(&key).is_some() {
                self.proc_buildings_version = self.proc_buildings_version.wrapping_add(1);
            }
            self.sync_procedural_covered_tiles();
            return Ok(());
        }
        validate_procedural_building_buffer(vertices, opaque_indices, contact_indices)?;

        let v_bytes = f32_slice_as_bytes(vertices);
        let vertex_buffer = Buffer::with_contents(&self.device, "endure building vb", vk::BufferUsageFlags::VERTEX_BUFFER, &v_bytes).map_err(|e| e.to_string())?;
        let opaque_index_buffer = if !opaque_indices.is_empty() {
            Some(Buffer::with_contents(&self.device, "endure building opaque ib", vk::BufferUsageFlags::INDEX_BUFFER, &u32_slice_as_bytes(opaque_indices)).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let contact_index_buffer = if !contact_indices.is_empty() {
            Some(Buffer::with_contents(&self.device, "endure building contact ib", vk::BufferUsageFlags::INDEX_BUFFER, &u32_slice_as_bytes(contact_indices)).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let tile_uniform = Buffer::per_frame(&self.device, "endure building tile ubo", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_BUILDING_TILE_BYTES).map_err(|e| e.to_string())?;
        let tile_group = Group::new(&self.tile_layout, "endure building tile", &[Resource::Buffer(&tile_uniform)]).map_err(|e| e.to_string())?;

        let relief_uniform = Buffer::per_frame(&self.device, "endure building relief ubo", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_BUILDING_RELIEF_UNIFORM_BYTES).map_err(|e| e.to_string())?;
        let dummy_lifts = [0.0f32; 2];
        let lifts_buffer = Buffer::with_contents(&self.device, "endure building lifts", vk::BufferUsageFlags::STORAGE_BUFFER, &f32_slice_as_bytes(&dummy_lifts)).map_err(|e| e.to_string())?;
        let relief_group = Group::new(
            &self.relief_layout,
            "endure building relief",
            &[
                Resource::Buffer(&lifts_buffer),
                Resource::Buffer(&relief_uniform),
                Resource::Image(&self.dummy_relief_image),
                Resource::Sampler(&self.relief_sampler),
            ],
        )
        .map_err(|e| e.to_string())?;

        let byte_size = v_bytes.len() as u64
            + (opaque_indices.len() * 4) as u64
            + (contact_indices.len() * 4) as u64
            + ENDURE_BUILDING_TILE_BYTES
            + ENDURE_BUILDING_RELIEF_UNIFORM_BYTES;
        let local_aabb = compute_vertex_aabb(vertices, ENDURE_BUILDING_VERTEX_FLOATS);
        let span_bounds = super::geometry::compute_building_span_bounds(tile_lat, tile_lng, &building_spans);
        let anchor_len = (building_anchors.len() / 6) * 6;
        let parsed_tile = parse_endure_tile_key(&key);

        self.building_tiles.insert(
            key.clone(),
            ProceduralBuildingTile {
                tile_lat,
                tile_lng,
                parsed_tile,
                vertex_buffer,
                opaque_index_buffer,
                opaque_index_count: opaque_indices.len() as u32,
                contact_index_buffer,
                contact_index_count: contact_indices.len() as u32,
                tile_uniform,
                tile_group,
                relief_uniform,
                lifts_buffer,
                relief_group,
                relief_signature: u64::MAX,
                byte_size,
                last_used: self.lru_clock,
                local_aabb,
                building_anchors: building_anchors[..anchor_len].to_vec(),
                cached_lifts: Vec::new(),
                cached_lift_min_m: 0.0,
                cached_lift_max_m: 0.0,
                building_spans,
                span_bounds,
                cpu_vertices: vertices.to_vec(),
                cpu_opaque_indices: opaque_indices.to_vec(),
            },
        );
        self.evict_lru(&key, byte_budget_bytes as u64);
        self.proc_buildings_version = self.proc_buildings_version.wrapping_add(1);
        self.sync_procedural_covered_tiles();
        Ok(())
    }

    pub fn remove_procedural_building_tile(&mut self, key: &str) -> bool {
        let removed = self.building_tiles.remove(key).is_some();
        if removed {
            self.proc_buildings_version = self.proc_buildings_version.wrapping_add(1);
            self.sync_procedural_covered_tiles();
        }
        removed
    }

    /// Registers or replaces per-building kit pick spans for a tile (so kit buildings return
    /// exact non-zero `osm_id`s in Run 1 picking alongside procedural and archive models).
    pub fn upsert_kit_pick_spans(&mut self, key: String, tile_lat: f64, tile_lng: f64, spans: Vec<EndureKitBuildingPickSpan>) {
        if spans.is_empty() {
            self.kit_pick_tiles.remove(&key);
            return;
        }
        let parsed_tile = parse_endure_tile_key(&key);
        let cached_span_lifts_m = vec![0.0; spans.len()];
        self.kit_pick_tiles.insert(key, KitPickTile { tile_lat, tile_lng, parsed_tile, building_spans: spans, cached_span_lifts_m });
    }

    pub fn remove_kit_pick_spans(&mut self, key: &str) {
        self.kit_pick_tiles.remove(key);
    }

    pub fn stats(&self) -> EndureBuildingStats {
        self.stats
    }

    // ---- Run 2 Kit Tiles & Instanced Props delegation ----

    pub fn set_kit_palette_rgba(&mut self, palette_id: String, rgba: &[u8], w: u32, h: u32) -> Result<(), VulkanError> {
        self.kits.set_kit_palette_rgba(palette_id, rgba, w, h)
    }

    pub fn register_kit_module(&mut self, module_key: String, palette_id: String, vertices: &[f32], std_indices: &[u32], night_indices: &[u32]) -> Result<(), String> {
        self.kits.register_kit_module(module_key, palette_id, vertices, std_indices, night_indices)
    }

    pub fn has_kit_module(&self, module_key: &str) -> bool {
        self.kits.has_kit_module(module_key)
    }

    pub fn load_kit_pack_immkit(&mut self, pack_id: String, bytes: Vec<u8>) -> Result<usize, String> {
        self.kits.load_kit_pack_immkit(pack_id, bytes)
    }

    pub fn has_kit_pack_immkit(&self, pack_id: &str) -> bool {
        self.kits.has_kit_pack_immkit(pack_id)
    }

    pub fn register_kit_module_from_immkit(&mut self, pack_id: &str, module_id: &str, module_key: String, palette_id: String) -> Result<(), String> {
        self.kits.register_kit_module_from_immkit(pack_id, module_id, module_key, palette_id)
    }

    pub fn unload_kit_pack_immkit(&mut self, pack_id: &str) -> bool {
        self.kits.unload_kit_pack_immkit(pack_id)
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
        self.kits.register_kit_module_immkit_v2_chunk(module_key, palette_id, vertex_count, std_index_count, night_index_count, codec, chunk_bytes)
    }

    pub fn set_kit_mesh_budget_bytes(&mut self, budget_bytes: u64) {
        self.kits.set_kit_mesh_budget_bytes(budget_bytes);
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
        self.kits.upsert_kit_tile_instances(tile_key, tile_lat, tile_lng, instances, ranges, building_spans)
    }

    pub fn remove_kit_tile_instances(&mut self, tile_key: &str) -> bool {
        self.kits.remove_kit_tile_instances(tile_key)
    }

    pub fn clear_kit_tile_instances(&mut self) {
        self.kits.clear_kit_tile_instances();
    }

    pub fn kit_drawn_instances_last_frame(&self) -> u32 {
        self.kits.kit_drawn_instances_last_frame()
    }

    pub fn register_instanced_mesh(&mut self, asset_id: String, vertices: &[f32], indices: &[u32], texture_rgba: Option<(&[u8], u32, u32)>) -> Result<(), String> {
        self.kits.register_instanced_mesh(asset_id, vertices, indices, texture_rgba)
    }

    pub fn set_instanced_batch(&mut self, batch_key: String, asset_id: String, instances: Vec<EndureInstanceInput>) -> Result<(), String> {
        let prev_ver = self.kits.endure_tree_suppression_version();
        let res = self.kits.set_instanced_batch(batch_key, asset_id, instances);
        if self.kits.endure_tree_suppression_version() != prev_ver {
            self.sync_endure_tree_suppression();
        }
        res
    }

    pub fn remove_instanced_batch(&mut self, batch_key: &str) -> bool {
        let prev_ver = self.kits.endure_tree_suppression_version();
        let removed = self.kits.remove_instanced_batch(batch_key);
        if self.kits.endure_tree_suppression_version() != prev_ver {
            self.sync_endure_tree_suppression();
        }
        removed
    }

    fn sync_endure_tree_suppression(&self) {
        self.replaced.lock().expect("the replaced buildings").set_endure_tree_suppression(
            self.kits.endure_tree_covered_z15_tiles().clone(),
            self.kits.endure_tree_sparse_footprints().to_vec(),
        );
    }

    pub fn drawn_prop_count(&self) -> u32 {
        self.kits.drawn_prop_count()
    }

    pub fn drawn_instanced_triangle_count(&self) -> u64 {
        self.kits.drawn_instanced_triangle_count()
    }

    pub fn instanced_batch_rebuilds_total(&self) -> u64 {
        self.kits.instanced_batch_rebuilds_total()
    }

    pub fn shared_instanced_texture_count(&self) -> u32 {
        self.kits.shared_instanced_texture_count()
    }

    // ---- Run 2 Water delegation ----

    pub fn upsert_ground_water_tile(&mut self, key: String, tile_lat: f64, tile_lng: f64, vertices: &[f32], indices: &[u32]) -> Result<(), String> {
        self.water.upsert_ground_water_tile(key, tile_lat, tile_lng, vertices, indices)
    }

    pub fn remove_ground_water_tile(&mut self, key: &str) -> bool {
        self.water.remove_ground_water_tile(key)
    }

    // ---- Run 2 Weather delegation ----

    pub fn set_weather_state(&mut self, config: EndureWeatherConfig) {
        self.env.cloud_cover = config.cloud_cover;
        self.env.rain_intensity = config.precip_intensity;
        self.env.lightning_flash = config.lightning_flash;
        self.weather.set_weather_state(config);
    }

    // ---- Run 2 Overlays (3D routes/volumes, 2D pins/location/vectors, raster, MVT routes) ----

    pub fn set_draped_routes(&mut self, routes: Vec<EndureDrapedRoute>) {
        self.overlays.set_draped_routes(routes);
    }

    pub fn set_overlay_volumes(&mut self, volumes: Vec<EndureOverlayVolume>) {
        self.overlays.set_overlay_volumes(volumes);
    }

    pub fn set_pins_2d(&mut self, pins: Vec<EndurePin2D>) {
        self.overlays.set_pins_2d(pins);
    }

    pub fn pick_pin_2d(&self, screen_x: f32, screen_y: f32) -> Option<EndurePin2D> {
        self.overlays.pick_pin_2d(screen_x, screen_y)
    }

    pub fn set_user_location(&mut self, lng: f64, lat: f64, accuracy_m: f32, heading_deg: Option<f32>, visible: bool) {
        self.overlays.set_user_location(lng, lat, accuracy_m, heading_deg, visible);
    }

    pub fn set_geojson_polygons_2d(&mut self, layer_id: String, polygons: Vec<EndurePolygon2D>) {
        self.overlays.set_geojson_polygons_2d(layer_id, polygons);
    }

    pub fn set_polylines_2d(&mut self, layer_id: String, polylines: Vec<EndurePolyline2D>) {
        self.overlays.set_polylines_2d(layer_id, polylines);
    }

    pub fn set_circles_2d(&mut self, layer_id: String, circles: Vec<EndureCircle2D>) {
        self.overlays.set_circles_2d(layer_id, circles);
    }

    pub fn remove_vector_layer_2d(&mut self, layer_id: &str) -> bool {
        self.overlays.remove_vector_layer_2d(layer_id)
    }

    pub fn pick_vector_layer_2d(&self, screen_x: f32, screen_y: f32, radius_px: f32) -> Option<EndureVector2DHit> {
        self.overlays.pick_vector_layer_2d(screen_x, screen_y, radius_px)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_raster_overlay(&mut self, id: String, url_template: String, min_zoom: u8, max_zoom: u8, opacity: f32, fade_start_zoom: f32, fade_end_zoom: f32, visible: bool) {
        self.overlays.set_raster_overlay(id, url_template, min_zoom, max_zoom, opacity, fade_start_zoom, fade_end_zoom, visible);
    }

    pub fn remove_raster_overlay(&mut self, id: &str) -> bool {
        self.overlays.remove_raster_overlay(id)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_raster_overlay_tile_rgba(&mut self, overlay_id: &str, z: u8, x: u32, y: u32, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
        self.overlays.upsert_raster_overlay_tile_rgba(overlay_id, z, x, y, width, height, rgba)
    }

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
        self.overlays.set_mvt_route_overlay(id, url_template, source_layer, min_zoom, max_zoom, visible, filter_activity_types, selected_route_ids);
    }

    pub fn refresh_mvt_route_overlay(&mut self, id: &str) -> bool {
        self.overlays.refresh_mvt_route_overlay(id)
    }

    pub fn remove_mvt_route_overlay(&mut self, id: &str) -> bool {
        self.overlays.remove_mvt_route_overlay(id)
    }

    pub fn upsert_mvt_route_tile_bytes(&mut self, overlay_id: &str, z: u8, x: u32, y: u32, pbf_bytes: &[u8]) -> Result<usize, String> {
        self.overlays.upsert_mvt_route_tile_bytes(overlay_id, z, x, y, pbf_bytes)
    }

    pub fn pick_mvt_routes(&self, screen_x: f32, screen_y: f32, radius_px: f32) -> Vec<EndureMvtRouteHit> {
        self.overlays.pick_mvt_routes(screen_x, screen_y, radius_px)
    }

    pub fn set_procedural_covered_tiles(&mut self, tiles: Vec<(i32, i32, i32)>) {
        self.explicit_procedural_covered = tiles.into_iter().collect();
        self.sync_procedural_covered_tiles();
    }

    pub fn is_loading(&self) -> bool {
        self.overlays.is_loading()
    }

    pub fn has_ambient_animation(&self) -> bool {
        self.water.has_animated_water()
            || self.weather.has_ambient_animation()
            || self.kits.has_wind_sway()
            || self.overlays.has_ambient_animation()
    }

    pub fn building_and_water_gpu_bytes(&self) -> u64 {
        let b: u64 = self.building_tiles.values().map(|t| t.byte_size).sum();
        b + self.building_textures_bytes + self.water.gpu_bytes()
    }

    pub fn gpu_stats(&self, basemap_resident_tiles: u32, frame_count: u64) -> EndureGpuStats {
        let building_and_water_bytes = self.building_and_water_gpu_bytes();
        let ks = self.kits.stats();
        let props_and_other_bytes = ks.props_bytes + self.weather.gpu_bytes() + self.overlays.gpu_bytes();
        let total_bytes = building_and_water_bytes
            + ks.kit_palette_bytes
            + ks.kit_module_bytes
            + ks.kit_tile_instance_bytes
            + props_and_other_bytes;
        let buffer_count = (self.building_tiles.len() * 5) as u32 + self.water.buffer_count() + ks.buffer_count;
        let texture_count = 2 + ks.texture_count;
        let tile_count = (self.building_tiles.len() + self.water.tile_count()) as u32 + ks.kit_tile_count + basemap_resident_tiles;
        EndureGpuStats {
            building_and_water_bytes,
            kit_palette_bytes: ks.kit_palette_bytes,
            kit_palette_count: ks.kit_palette_count,
            kit_module_bytes: ks.kit_module_bytes,
            kit_module_count: ks.kit_module_count,
            kit_tile_instance_bytes: ks.kit_tile_instance_bytes,
            kit_tile_count: ks.kit_tile_count,
            kit_instance_count: ks.kit_instance_count,
            kit_drawn_instances_last_frame: ks.kit_drawn_instances_last_frame,
            kit_module_evictions_total: ks.kit_module_evictions_total,
            kit_cpu_pack_bytes: ks.kit_cpu_pack_bytes,
            kit_module_refcounted_count: ks.kit_module_refcounted_count,
            props_and_other_bytes,
            total_bytes,
            gpu_memory_bytes: total_bytes,
            buffer_count,
            texture_count,
            tile_count,
            frame_count,
        }
    }

    pub fn gpu_bytes(&self) -> u64 {
        self.gpu_stats(0, 0).total_bytes
    }

    pub fn clear(&mut self) {
        if !self.building_tiles.is_empty() {
            self.proc_buildings_version = self.proc_buildings_version.wrapping_add(1);
        }
        self.building_tiles.clear();
        self.kit_pick_tiles.clear();
        self.explicit_procedural_covered.clear();
        self.drawn_keys.clear();
        self.caster_keys.iter_mut().for_each(Vec::clear);
        self.kits.clear();
        self.sync_endure_tree_suppression();
        self.water.clear();
        self.weather.clear();
        self.overlays.clear();
        self.sync_procedural_covered_tiles();
    }

    /// Footprint suppression helper exposed for Run 1/Run 2 Endure instanced props.
    pub fn is_prop_suppressed(&self, lng_deg: f64, lat_deg: f64, elev_m: f32, is_landmark: bool) -> bool {
        let rb = self.replaced.lock().expect("the replaced buildings");
        is_prop_suppressed_by_model_footprints(lng_deg, lat_deg, elev_m, is_landmark, &rb.model_footprints)
    }

    /// Current archive model footprints snapshot (from `ModelTilesSubsystem`).
    pub fn active_model_footprints(&self) -> Vec<ArchiveModelFootprint> {
        self.replaced.lock().expect("the replaced buildings").model_footprints.clone()
    }

    /// Total instanced prop/tree instances currently suppressed by procedural, kit, or archive
    /// building clearance across all resident batches (static tile-prop + non-tile).
    pub fn rejected_by_building_clearance_count(&self) -> u32 {
        self.kits.rejected_by_building_clearance_count()
    }

    fn evict_lru(&mut self, protected_key: &str, budget: u64) {
        if budget == 0 {
            return;
        }
        let mut total: u64 = self.building_tiles.values().map(|t| t.byte_size).sum();
        while total > budget && self.building_tiles.len() > 1 {
            let victim = self
                .building_tiles
                .iter()
                .filter(|(k, _)| k.as_str() != protected_key)
                .min_by_key(|(_, t)| t.last_used)
                .map(|(k, _)| k.clone());
            let Some(victim) = victim else { break };
            if let Some(removed) = self.building_tiles.remove(&victim) {
                total = total.saturating_sub(removed.byte_size);
            }
        }
    }

    fn sync_procedural_covered_tiles(&self) {
        let mut covered: BTreeSet<(i32, i32, i32)> = self.building_tiles.values().filter_map(|t| t.parsed_tile.map(|pt| (pt.z, pt.x, pt.y))).collect();
        covered.extend(self.explicit_procedural_covered.iter().copied());
        self.replaced.lock().expect("the replaced buildings").set_procedural_covered_tiles(covered);
    }

    fn lookup_span_osm_id_at_geo(&self, lng: f64, lat: f64) -> Option<u64> {
        for kt in self.kits.kit_tiles.values() {
            if let Some(id) = lookup_span_osm_id_in_tile(kt.tile_lat, kt.tile_lng, &kt.building_spans, lng, lat) {
                return Some(id);
            }
        }
        for kt in self.kit_pick_tiles.values() {
            if let Some(id) = lookup_span_osm_id_in_tile(kt.tile_lat, kt.tile_lng, &kt.building_spans, lng, lat) {
                return Some(id);
            }
        }
        for bt in self.building_tiles.values() {
            if let Some(id) = lookup_span_osm_id_in_tile(bt.tile_lat, bt.tile_lng, &bt.building_spans, lng, lat) {
                return Some(id);
            }
        }
        None
    }

    /// Nearest-hit picking across 2D pins, MVT routes, instanced props, kit tiles/spans,
    /// archive/landmark models, procedural buildings, ground water, and terrain.
    pub fn pick_with_models(&self, screen_x: f32, screen_y: f32, viewport_w: u32, viewport_h: u32, model_tiles: Option<&ModelTilesSubsystem>) -> Option<EndurePickResult> {
        // 0a. 2D GPU pins (screen-space priority).
        if let Some(pin) = self.overlays.pick_pin_2d(screen_x, screen_y) {
            return Some(EndurePickResult {
                kind: EndurePickKind::Pin2D,
                id: string_id_to_u64(&pin.id),
                seed: 0.0,
                tile_key: pin.id,
                lng: pin.lng,
                lat: pin.lat,
                elev_m: 0.0,
                distance_m: 0.0,
                model_id: String::new(),
                landmark_slug: String::new(),
            });
        }

        // 0b. Secondary MVT routes within 22px tap radius.
        if let Some(route) = self.overlays.pick_mvt_routes(screen_x, screen_y, 22.0).into_iter().next() {
            return Some(EndurePickResult {
                kind: EndurePickKind::RouteMvt,
                id: string_id_to_u64(&route.id),
                seed: 0.0,
                tile_key: route.id,
                lng: 0.0,
                lat: 0.0,
                elev_m: 0.0,
                distance_m: 0.0,
                model_id: String::new(),
                landmark_slug: String::new(),
            });
        }

        let cam = self.last_camera?;
        let (ray_origin, ray_dir) = unproject_screen_ray(screen_x, screen_y, viewport_w, viewport_h, &cam.cpu_projection_view, cam.eye)?;
        let meters_per_unit = 1.0 / cam.world_units_per_meter.max(1e-12);
        let relief = EndureReliefFrame { is_active: cam.relief_active, datum_metres: cam.relief_datum_metres, rise_per_metre: cam.relief_rise_per_metre };

        let mut best_solid: Option<(f64, EndurePickResult)> = None;
        let mut consider_solid = |t_world: f64, res: EndurePickResult| {
            if t_world > 0.0 && best_solid.as_ref().is_none_or(|(bt, _)| t_world < *bt) {
                best_solid = Some((t_world, res));
            }
        };

        // 1. Instanced environmental props.
        let footprints = self.replaced.lock().expect("the replaced buildings").model_footprints.clone();
        let proc_spans: Vec<(Option<super::geometry::BuildingSpanBounds>, &[EndureKitBuildingPickSpan])> = self
            .building_tiles
            .values()
            .filter(|t| t.span_bounds.is_some())
            .map(|t| (t.span_bounds, t.building_spans.as_slice()))
            .collect();
        if let Some((t, res)) = self.kits.pick_props(ray_origin, ray_dir, &cam.flat, relief, cam.planning_zoom, meters_per_unit, &footprints, &proc_spans) {
            consider_solid(t, res);
        }

        // 1a-0. Pack-building kit tiles (`upsert_kit_tile_instances`).
        if let Some((t, res)) = self.kits.pick_kit_tiles(ray_origin, ray_dir, cam.eye, &cam.flat, relief, cam.planning_zoom, meters_per_unit) {
            consider_solid(t, res);
        }

        // 1a. Kit building spans (respecting KIT_MINIMUM_ZOOM 14.5 & KIT_MAX_DRAW_DISTANCE_METRES 600 m).
        if cam.planning_zoom >= KIT_MINIMUM_ZOOM {
            for (tile_key, tile) in &self.kit_pick_tiles {
                if tile.building_spans.is_empty() {
                    continue;
                }
                let (model, origin, tile_u) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, &cam.flat);
                let Some(inv_model) = matrix::inverted(&model) else { continue };
                let local_orig = transform_point(&inv_model, ray_origin);
                let local_dir = transform_dir(&inv_model, ray_dir);
                let has_lifts = cam.relief_active && tile.cached_span_lifts_m.len() == tile.building_spans.len() && tile_u > 1e-12;
                let lift_to_local_z = if has_lifts { cam.relief_rise_per_metre / tile_u } else { 0.0 };
                for (idx, span) in tile.building_spans.iter().enumerate() {
                    let lift_m = if has_lifts { tile.cached_span_lifts_m[idx] } else { 0.0 };
                    let lift_world_z = if has_lifts { (f64::from(lift_m) - cam.relief_datum_metres) * cam.relief_rise_per_metre } else { 0.0 };
                    let dz_local = if has_lifts { (f64::from(lift_m) - cam.relief_datum_metres) * lift_to_local_z } else { 0.0 };
                    let cx = 0.5 * f64::from(span.min_x + span.max_x);
                    let cy = 0.5 * f64::from(span.min_y + span.max_y);
                    let base_w = [origin[0] + cx * tile_u, origin[1] + cy * tile_u, lift_world_z];
                    let dx = (base_w[0] - cam.eye[0]) * meters_per_unit;
                    let dy = (base_w[1] - cam.eye[1]) * meters_per_unit;
                    let dz = (base_w[2] - cam.eye[2]) * meters_per_unit;
                    if (dx * dx + dy * dy + dz * dz).sqrt() as f32 > KIT_MAX_DRAW_DISTANCE_METRES {
                        continue;
                    }
                    let aabb_min = [f64::from(span.min_x.min(span.max_x)), f64::from(span.min_y.min(span.max_y)), f64::from(span.min_z.min(span.max_z)) + dz_local];
                    let aabb_max = [f64::from(span.min_x.max(span.max_x)), f64::from(span.min_y.max(span.max_y)), f64::from(span.min_z.max(span.max_z)) + dz_local];
                    if let Some(t) = ray_aabb_intersect(local_orig, local_dir, aabb_min, aabb_max) {
                        let hit_world = [ray_origin[0] + ray_dir[0] * t, ray_origin[1] + ray_dir[1] * t, ray_origin[2] + ray_dir[2] * t];
                        let (lng, lat) = flat_world_to_geo([hit_world[0], hit_world[1]], &cam.flat);
                        let hit_local_z = local_orig[2] + local_dir[2] * t;
                        let hit_elev_m = if has_lifts { (f64::from(lift_m) + (hit_local_z - dz_local)) as f32 } else { hit_local_z as f32 };
                        let resolved_id = if span.osm_id > 0 {
                            span.osm_id
                        } else if span.seed > 0.0 {
                            self.building_tiles
                                .get(tile_key)
                                .and_then(|pt| pt.building_spans.iter().find(|s| s.osm_id > 0 && (s.seed - span.seed).abs() < 0.001).map(|s| s.osm_id))
                                .unwrap_or(0)
                        } else {
                            0
                        };
                        consider_solid(
                            t,
                            EndurePickResult {
                                kind: EndurePickKind::ProceduralBuilding,
                                id: resolved_id,
                                seed: span.seed,
                                tile_key: tile_key.clone(),
                                lng,
                                lat,
                                elev_m: hit_elev_m,
                                distance_m: (t * meters_per_unit) as f32,
                                model_id: String::new(),
                                landmark_slug: String::new(),
                            },
                        );
                    }
                }
            }
        }

        // 1b. Baked model-archive & landmark models (`ModelTilesSubsystem`).
        if let Some(models) = model_tiles
            && let Some(hit) = models.pick_models(ray_origin, ray_dir, meters_per_unit)
        {
            let resolved_id = if hit.osm_id > 0 { hit.osm_id } else { self.lookup_span_osm_id_at_geo(hit.lng, hit.lat).unwrap_or(0) };
            consider_solid(
                hit.t_world,
                EndurePickResult {
                    kind: EndurePickKind::ProceduralBuilding,
                    id: resolved_id,
                    seed: 0.0,
                    tile_key: hit.tile_key,
                    lng: hit.lng,
                    lat: hit.lat,
                    elev_m: hit.elev_m,
                    distance_m: hit.distance_m,
                    model_id: hit.model_id,
                    landmark_slug: hit.landmark_slug,
                },
            );
        }

        // 1c. Procedural building tiles (AABB reject + exact triangle raycast with relief lifts).
        for (tile_key, tile) in &self.building_tiles {
            let Some((lmin, lmax)) = tile.local_aabb else { continue };
            let (model, _, tile_u) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, &cam.flat);
            let Some(inv_model) = matrix::inverted(&model) else { continue };
            let local_orig = transform_point(&inv_model, ray_origin);
            let local_dir = transform_dir(&inv_model, ray_dir);
            let lift_to_local_z = if cam.relief_active && !tile.cached_lifts.is_empty() && tile_u > 1e-12 { cam.relief_rise_per_metre / tile_u } else { 0.0 };
            let min_dz = if lift_to_local_z > 0.0 { (f64::from(tile.cached_lift_min_m) - cam.relief_datum_metres) * lift_to_local_z } else { 0.0 };
            let max_dz = if lift_to_local_z > 0.0 { (f64::from(tile.cached_lift_max_m) - cam.relief_datum_metres) * lift_to_local_z } else { 0.0 };
            let aabb_min = [f64::from(lmin[0]), f64::from(lmin[1]), f64::from(lmin[2]) + min_dz];
            let aabb_max = [f64::from(lmax[0]), f64::from(lmax[1]), f64::from(lmax[2]) + max_dz];
            if ray_aabb_intersect(local_orig, local_dir, aabb_min, aabb_max).is_none() {
                continue;
            }
            if let Some((t, seed, hit_elev_m, ordinal, hit_local_xy)) = raycast_building_tile_local_with_lifts_and_ordinal(local_orig, local_dir, &tile.cpu_vertices, &tile.cpu_opaque_indices, &tile.cached_lifts, cam.relief_datum_metres, lift_to_local_z) {
                let hit_world = [ray_origin[0] + ray_dir[0] * t, ray_origin[1] + ray_dir[1] * t, ray_origin[2] + ray_dir[2] * t];
                let (lng, lat) = flat_world_to_geo([hit_world[0], hit_world[1]], &cam.flat);
                let resolved_osm_id = resolve_procedural_span_osm_id(&tile.building_spans, ordinal, seed, hit_local_xy)
                    .or_else(|| self.kit_pick_tiles.get(tile_key).and_then(|kt| resolve_procedural_span_osm_id(&kt.building_spans, ordinal, seed, hit_local_xy)))
                    .unwrap_or(0);
                consider_solid(
                    t,
                    EndurePickResult {
                        kind: EndurePickKind::ProceduralBuilding,
                        id: resolved_osm_id,
                        seed,
                        tile_key: tile_key.clone(),
                        lng,
                        lat,
                        elev_m: hit_elev_m,
                        distance_m: (t * meters_per_unit) as f32,
                        model_id: String::new(),
                        landmark_slug: String::new(),
                    },
                );
            }
        }
        if let Some((_, res)) = best_solid {
            return Some(res);
        }

        // 1d. Ground water & pool tiles.
        if let Some((_, res)) = self.water.pick(ray_origin, ray_dir, &cam.flat, meters_per_unit) {
            return Some(res);
        }

        // 2. Flat ground plane (z = 0) fallback.
        if ray_dir[2] < -1e-6 {
            let t = -ray_origin[2] / ray_dir[2];
            if t > 0.0 && t.is_finite() {
                let p = [ray_origin[0] + ray_dir[0] * t, ray_origin[1] + ray_dir[1] * t];
                let (lng, lat) = flat_world_to_geo(p, &cam.flat);
                return Some(EndurePickResult {
                    kind: EndurePickKind::Terrain,
                    id: 0,
                    seed: 0.0,
                    tile_key: String::new(),
                    lng,
                    lat,
                    elev_m: 0.0,
                    distance_m: (t * meters_per_unit) as f32,
                    model_id: String::new(),
                    landmark_slug: String::new(),
                });
            }
        }
        None
    }

    fn update_tile_relief_lifts(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        let Some(shared_ground) = context.ground else {
            for tile in self.building_tiles.values_mut() {
                frame.write(&tile.relief_uniform, 0, &pack_relief_lift_uniform([0.0; 4], [0.0; 4]));
                tile.cached_lifts.clear();
            }
            return Ok(());
        };
        let ground = shared_ground.lock().expect("the ground heights");
        let sig = ground.signature();
        let active = ground.is_active();
        for tile in self.building_tiles.values_mut() {
            if !active || tile.building_anchors.is_empty() {
                frame.write(&tile.relief_uniform, 0, &pack_relief_lift_uniform([0.0; 4], [0.0; 4]));
                tile.cached_lifts.clear();
                tile.relief_signature = 0;
                continue;
            }
            let Some(pt) = tile.parsed_tile else {
                frame.write(&tile.relief_uniform, 0, &pack_relief_lift_uniform([0.0; 4], [0.0; 4]));
                tile.cached_lifts.clear();
                continue;
            };
            let Some(lift) = ground.tile_lift_or_ancestor(pt, 0) else {
                frame.write(&tile.relief_uniform, 0, &pack_relief_lift_uniform([0.0; 4], [0.0; 4]));
                tile.cached_lifts.clear();
                continue;
            };
            let tile_size_m = mercator_tile_size_meters(pt).max(1.0);
            if tile.relief_signature != sig {
                let mut pairs: Vec<[f32; 2]> = Vec::with_capacity(tile.building_anchors.len() / 6);
                let mut min_m = f32::MAX;
                let mut max_m = f32::MIN;
                for anchor in tile.building_anchors.as_chunks::<6>().0 {
                    let sample = |east_m: f32, north_m: f32| -> f32 {
                        let u = (f64::from(east_m) / tile_size_m).clamp(0.0, 1.0);
                        let v = (1.0 - f64::from(north_m) / tile_size_m).clamp(0.0, 1.0);
                        lift.metres(u, v) as f32
                    };
                    let upper = sample(anchor[0], anchor[1]);
                    let c0 = sample(anchor[2], anchor[3]);
                    let c1 = sample(anchor[4], anchor[3]);
                    let c2 = sample(anchor[2], anchor[5]);
                    let c3 = sample(anchor[4], anchor[5]);
                    let base = upper.min(c0).min(c1).min(c2).min(c3);
                    min_m = min_m.min(base);
                    max_m = max_m.max(upper);
                    pairs.push([upper, base]);
                }
                if !pairs.is_empty() {
                    let mut raw = Vec::with_capacity(pairs.len() * 8);
                    for [u, b] in &pairs {
                        raw.extend_from_slice(&u.to_le_bytes());
                        raw.extend_from_slice(&b.to_le_bytes());
                    }
                    let lifts_buffer = Buffer::with_contents(&self.device, "endure building lifts", vk::BufferUsageFlags::STORAGE_BUFFER, &raw)?;
                    let relief_group = Group::new(
                        &self.relief_layout,
                        "endure building relief",
                        &[
                            Resource::Buffer(&lifts_buffer),
                            Resource::Buffer(&tile.relief_uniform),
                            Resource::Image(&self.dummy_relief_image),
                            Resource::Sampler(&self.relief_sampler),
                        ],
                    )?;
                    tile.lifts_buffer = lifts_buffer;
                    tile.relief_group = relief_group;
                    tile.cached_lifts = pairs;
                    tile.cached_lift_min_m = min_m;
                    tile.cached_lift_max_m = max_m;
                }
                tile.relief_signature = sig;
            }
            let lift_count = tile.cached_lifts.len() as f32;
            // `rise_per_metre` = worldUnitsPerMetre * strength; encode as (rise_per_metre, datum, 1.0, count).
            let frame_vec = [lift.rise_per_metre() as f32, lift.datum_metres() as f32, 1.0, lift_count];
            let subrect_vec = [0.0, 0.0, 0.0, tile_size_m as f32];
            frame.write(&tile.relief_uniform, 0, &pack_relief_lift_uniform(frame_vec, subrect_vec));
        }

        // Update cached span lifts for kit pick spans too.
        for kt in self.kit_pick_tiles.values_mut() {
            if !active {
                kt.cached_span_lifts_m.fill(0.0);
                continue;
            }
            let Some(pt) = kt.parsed_tile else { continue };
            let Some(lift) = ground.tile_lift_or_ancestor(pt, 0) else { continue };
            let tile_size_m = mercator_tile_size_meters(pt).max(1.0);
            for (dst, span) in kt.cached_span_lifts_m.iter_mut().zip(&kt.building_spans) {
                let cx = 0.5 * f64::from(span.min_x + span.max_x);
                let cy = 0.5 * f64::from(span.min_y + span.max_y);
                let u = (cx / tile_size_m).clamp(0.0, 1.0);
                let v = (1.0 - cy / tile_size_m).clamp(0.0, 1.0);
                *dst = lift.metres(u, v) as f32;
            }
        }
        Ok(())
    }

    fn encode_world(&self, pass: &mut Pass<'_>) {
        if self.drawn_keys.is_empty() {
            return;
        }
        // 1. Contact shadow AO rings first (blended under opaque walls).
        let has_contact = self.drawn_keys.iter().any(|k| self.building_tiles.get(k).is_some_and(|t| t.contact_index_buffer.is_some()));
        if has_contact {
            pass.set_pipeline(&self.pipelines.contact);
            pass.set_group(0, &self.camera_world_group);
            for key in &self.drawn_keys {
                let Some(tile) = self.building_tiles.get(key) else { continue };
                let Some(contact_ib) = &tile.contact_index_buffer else { continue };
                pass.set_group(1, &tile.tile_group);
                pass.set_group(2, &tile.relief_group);
                pass.set_vertex_buffer(0, &tile.vertex_buffer, 0);
                pass.set_index_buffer(contact_ib, 0, vk::IndexType::UINT32);
                pass.draw_indexed(0..tile.contact_index_count, 0, 0..1);
            }
        }
        // 2. Opaque procedural buildings (day / night / blended dusk variant selection).
        let bldg_pipeline = if self.env.highlight_seed < -1.5 {
            &self.pipelines.opaque
        } else if self.env.night <= 0.001 {
            &self.pipelines.opaque_day
        } else if self.env.night >= 0.999 {
            &self.pipelines.opaque_night
        } else {
            &self.pipelines.opaque
        };
        pass.set_pipeline(bldg_pipeline);
        pass.set_group(0, &self.camera_world_group);
        pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
        for key in &self.drawn_keys {
            let Some(tile) = self.building_tiles.get(key) else { continue };
            let Some(opaque_ib) = &tile.opaque_index_buffer else { continue };
            pass.set_group(1, &tile.tile_group);
            pass.set_group(2, &tile.relief_group);
            pass.set_vertex_buffer(0, &tile.vertex_buffer, 0);
            pass.set_index_buffer(opaque_ib, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..tile.opaque_index_count, 0, 0..1);
        }
    }

    fn encode_casters(&self, pass: &mut Pass<'_>, window: usize) {
        let keys = &self.caster_keys[window];
        if keys.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipelines.caster);
        pass.set_group(0, if window == 0 { &self.camera_near_group } else { &self.camera_far_group });
        for key in keys {
            let Some(tile) = self.building_tiles.get(key) else { continue };
            let Some(opaque_ib) = &tile.opaque_index_buffer else { continue };
            pass.set_group(1, &tile.tile_group);
            pass.set_group(2, &tile.relief_group);
            pass.set_vertex_buffer(0, &tile.vertex_buffer, 0);
            pass.set_index_buffer(opaque_ib, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..tile.opaque_index_count, 0, 0..1);
        }
    }
}

impl RenderSubsystem for EndureWorldSubsystem {
    fn name(&self) -> &'static str {
        "endure world"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[
            RenderLayer::ShadowCasters,
            RenderLayer::FarShadowCasters,
            RenderLayer::BuildingExtrusion,
            RenderLayer::AppLayers,
            RenderLayer::Pins,
        ]
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        if (self.has_flat_frame && (self.water.has_tiles() || self.weather.has_ambient_animation())) || self.overlays.has_app_layers() {
            availability.app_layers_enabled = true;
        }
        if self.overlays.has_pins() {
            availability.pins_enabled = true;
        }
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        self.drawn_keys.clear();
        self.caster_keys.iter_mut().for_each(Vec::clear);
        let view = context.view;
        let flat = &view.presentation.flat;
        let lat_rad = latitude_from_normalized_world_y(view.presentation.camera_state.center_world_mercator[1]);
        let wupm = world_units_per_meter(lat_rad, flat.render_map_size);
        let meters_per_unit = (1.0 / wupm.max(1e-12)) as f32;
        self.has_flat_frame = view.presentation.surface_mode == SurfaceMode::Flat;

        let (relief_active, relief_datum_metres, relief_rise_per_metre) = context
            .ground
            .and_then(|g| g.lock().ok().map(|guard| guard.frame_params()))
            .unwrap_or((false, 0.0, 0.0));
        let relief = EndureReliefFrame { is_active: relief_active, datum_metres: relief_datum_metres, rise_per_metre: relief_rise_per_metre };

        self.last_camera = Some(LastPickCamera {
            cpu_projection_view: view.camera.projection_view,
            eye: view.camera.eye,
            flat: *flat,
            world_units_per_meter: wupm,
            planning_zoom: context.planning_zoom,
            relief_active,
            relief_datum_metres,
            relief_rise_per_metre,
        });

        let aspect = (context.draw_width.max(1) as f32) / (context.draw_height.max(1) as f32);
        frame.write(&self.env_buffer, 0, &self.env.to_uniform_bytes(context.time_seconds as f32, meters_per_unit, aspect));

        // Overlays (2D pins, vector layers, raster overlays, MVT routes + Flat 3D routes/volumes).
        let proj = SurfaceProjection::from_frame(view.presentation, &view.camera, context.draw_width, context.draw_height, context.pixels_per_point, relief);
        self.overlays.update(context, frame, flat, meters_per_unit, relief, proj)?;

        let resident_bytes: u64 = self.building_tiles.values().map(|t| t.byte_size).sum();
        if !self.has_flat_frame {
            self.stats = EndureBuildingStats { resident_tiles: self.building_tiles.len(), resident_bytes, drawn_tiles: 0 };
            *self.casters.lock().expect("endure casters") = Default::default();
            return Ok(());
        }

        let mut caster_hashes = [std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new()];
        let mut has_casters = [false, false];

        if context.shadow_map.raw() != self.shadow_map.raw() {
            self.shadow_map = context.shadow_map.clone();
            self.rebuild_camera_groups()?;
        }

        // Evaluate Tiltshift `river()` planar water reflection gating before building draws.
        let refl_plan = self.water.evaluate_reflection(context, flat, meters_per_unit);
        self.water_reflection_active = refl_plan.is_some();
        self.refl_drawn_keys.clear();
        let reflection_params = if let Some(plan) = refl_plan {
            let rw = (context.draw_width / 2).max(1);
            let rh = (context.draw_height / 2).max(1);
            let needs_alloc = self.reflection_targets.as_ref().is_none_or(|t| t.width != rw || t.height != rh);
            if needs_alloc {
                self.reflection_targets = Some(ReflectionTargets::new(&self.device, &self.reflection_pass, self.reflection_format, (rw, rh))?);
            }
            if let Some(targets) = &self.reflection_targets {
                self.water.bind_reflection_image(Some(targets.color()))?;
            }
            frame.write(
                &self.camera_refl_buffer,
                0,
                &pack_building_camera(&plan.mirror_pv, plan.mirror_eye, meters_per_unit, &matrix::IDENTITY, [plan.clip_z_world, 1.0, 0.0, 0.0]),
            );
            if let Some(refl) = self.model_tile_reflection.lock().expect("model tile reflection").as_mut() {
                refl.prepare_frame(frame, &plan.mirror_pv, plan.mirror_eye, plan.clip_z_world, view.camera.eye, meters_per_unit, context.shadow_map)?;
            }
            [
                plan.strength,
                plan.plane_z_world,
                1.0 / f64::from(context.draw_width.max(1)) as f32,
                1.0 / f64::from(context.draw_height.max(1)) as f32,
            ]
        } else {
            if let Some(refl) = self.model_tile_reflection.lock().expect("model tile reflection").as_mut() {
                refl.clear_prepared();
            }
            self.water.bind_reflection_image(None)?;
            [0.0; 4]
        };

        // 1. Procedural buildings.
        if !self.building_tiles.is_empty() {
            let near_pv = context.shadows.map(|s| s.near.light_projection_view).unwrap_or(matrix::IDENTITY);
            let far_pv = context.shadows.and_then(|s| s.far.as_ref().map(|f| f.light_projection_view)).unwrap_or(near_pv);
            let no_clip = [0.0f32; 4];
            frame.write(&self.camera_world_buffer, 0, &pack_building_camera(&context.projection_view, view.camera.eye, meters_per_unit, &near_pv, no_clip));
            frame.write(&self.camera_near_buffer, 0, &pack_building_camera(&context.projection_view, view.camera.eye, meters_per_unit, &near_pv, no_clip));
            frame.write(&self.camera_far_buffer, 0, &pack_building_camera(&context.projection_view, view.camera.eye, meters_per_unit, &far_pv, no_clip));

            self.update_tile_relief_lifts(context, frame)?;

            let frustum = Volume::new(&view.camera.projection_view);
            let light_volumes = [
                context.shadows.map(|s| Volume::new(&s.near.light_projection_view)),
                context.shadows.and_then(|s| s.far.as_ref().map(|f| Volume::new(&f.light_projection_view))),
            ];

            let mut keys: Vec<String> = self.building_tiles.keys().cloned().collect();
            keys.sort_unstable();
            for key in keys {
                let Some(tile) = self.building_tiles.get_mut(&key) else { continue };
                let (model, origin, u) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, flat);
                let mut visible_world = true;
                let mut center_and_radius = None;
                if let Some((lmin, lmax)) = tile.local_aabb {
                    let min_w = [origin[0] + f64::from(lmin[0]) * u, origin[1] + f64::from(lmin[1]) * u, f64::from(lmin[2]) * u];
                    let max_w = [origin[0] + f64::from(lmax[0]) * u, origin[1] + f64::from(lmax[1]) * u, f64::from(lmax[2]) * u];
                    let c = [(min_w[0] + max_w[0]) * 0.5, (min_w[1] + max_w[1]) * 0.5, (min_w[2] + max_w[2]) * 0.5];
                    let r = ((max_w[0] - min_w[0]).powi(2) + (max_w[1] - min_w[1]).powi(2) + (max_w[2] - min_w[2]).powi(2)).sqrt() * 0.5;
                    if r > 0.0 {
                        visible_world = frustum.holds_sphere(c, r);
                        center_and_radius = Some((c, r));
                    }
                }
                let mut casts_any = false;
                if tile.opaque_index_buffer.is_some() {
                    for (w_idx, lvol) in light_volumes.iter().enumerate() {
                        let Some(lvol) = lvol else { continue };
                        let visible_light = center_and_radius.is_none_or(|(c, r)| lvol.holds_sphere(c, r));
                        if visible_light {
                            self.caster_keys[w_idx].push(key.clone());
                            key.hash(&mut caster_hashes[w_idx]);
                            tile.relief_signature.hash(&mut caster_hashes[w_idx]);
                            has_casters[w_idx] = true;
                            casts_any = true;
                        }
                    }
                }
                let mut visible_refl = false;
                if self.water_reflection_active && tile.opaque_index_buffer.is_some() {
                    let dist_m = if let Some((c, r)) = center_and_radius {
                        let dx = c[0] - view.camera.eye[0];
                        let dy = c[1] - view.camera.eye[1];
                        ((dx * dx + dy * dy).sqrt() - r).max(0.0) * f64::from(meters_per_unit)
                    } else {
                        let dx = origin[0] - view.camera.eye[0];
                        let dy = origin[1] - view.camera.eye[1];
                        (dx * dx + dy * dy).sqrt() * f64::from(meters_per_unit)
                    };
                    visible_refl = dist_m <= 3200.0;
                }
                if visible_world || casts_any || visible_refl {
                    frame.write(&tile.tile_uniform, 0, &pack_building_tile(&model, [origin[0] as f32, origin[1] as f32, origin[2] as f32, u as f32]));
                }
                if visible_refl {
                    self.refl_drawn_keys.push(key.clone());
                }
                if visible_world {
                    self.lru_clock += 1;
                    tile.last_used = self.lru_clock;
                    self.drawn_keys.push(key);
                }
            }
        }
        self.stats = EndureBuildingStats { resident_tiles: self.building_tiles.len(), resident_bytes, drawn_tiles: self.drawn_keys.len() };

        // 2. Pack-building kit tiles & instanced environmental props.
        let (footprints, footprints_version) = {
            let rb = self.replaced.lock().expect("the replaced buildings");
            (rb.model_footprints.clone(), rb.footprints_version)
        };
        let proc_spans: Vec<(Option<super::geometry::BuildingSpanBounds>, &[EndureKitBuildingPickSpan])> = self
            .building_tiles
            .values()
            .filter(|t| t.span_bounds.is_some())
            .map(|t| (t.span_bounds, t.building_spans.as_slice()))
            .collect();
        self.kits.update(
            context,
            frame,
            flat,
            wupm,
            meters_per_unit,
            relief,
            &footprints,
            footprints_version,
            &proc_spans,
            self.proc_buildings_version,
            &mut caster_hashes,
            &mut has_casters,
        )?;

        if let Some(plan) = refl_plan {
            self.kits.update_reflection(frame, &plan.mirror_pv, plan.mirror_eye, meters_per_unit);
        }

        // Collect night lamp light instances & light camera uniform for EndurePost (`endure-lights.wgsl`).
        self.kits.collect_lamp_lights(flat, view.camera.eye, meters_per_unit, self.env.night, relief, &mut self.lamp_light_instances);
        if self.env.night > 0.05 && !self.lamp_light_instances.is_empty() {
            if let Some(inv_pv) = matrix::inverted(&view.camera.projection_view) {
                let unproj = |nx: f64, ny: f64, nz: f64| -> [f64; 3] {
                    let x = inv_pv[0] * nx + inv_pv[4] * ny + inv_pv[8] * nz + inv_pv[12];
                    let y = inv_pv[1] * nx + inv_pv[5] * ny + inv_pv[9] * nz + inv_pv[13];
                    let z = inv_pv[2] * nx + inv_pv[6] * ny + inv_pv[10] * nz + inv_pv[14];
                    let w = inv_pv[3] * nx + inv_pv[7] * ny + inv_pv[11] * nz + inv_pv[15];
                    if w.abs() > 1e-12 { [x / w, y / w, z / w] } else { [x, y, z] }
                };
                let nc = unproj(0.0, 0.0, 0.0);
                let fc = unproj(0.0, 0.0, 1.0);
                let mc = unproj(0.0, 0.0, 0.5);
                let mr = unproj(1.0, 0.0, 0.5);
                let mt = unproj(0.0, 1.0, 0.5);
                let norm = |v: [f64; 3]| -> [f32; 3] {
                    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
                    [(v[0] / l) as f32, (v[1] / l) as f32, (v[2] / l) as f32]
                };
                let len3 = |a: [f64; 3], b: [f64; 3]| -> f64 {
                    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
                };
                let fwd = norm([fc[0] - nc[0], fc[1] - nc[1], fc[2] - nc[2]]);
                let right = norm([mr[0] - mc[0], mr[1] - mc[1], mr[2] - mc[2]]);
                let up = norm([mt[0] - mc[0], mt[1] - mc[1], mt[2] - mc[2]]);
                let mid_d = len3(mc, view.camera.eye).max(1e-6);
                let tan_x = (len3(mr, mc) / mid_d).clamp(0.05, 4.0) as f32;
                let tan_y = (len3(mt, mc) / mid_d).clamp(0.05, 4.0) as f32;
                self.lamp_light_camera_bytes = Some(pack_light_camera(
                    &context.projection_view,
                    view.camera.eye,
                    meters_per_unit,
                    right,
                    tan_x,
                    up,
                    tan_y,
                    fwd,
                    map_camera::RenderCamera::NEAR_PLANE as f32,
                    map_camera::RenderCamera::GPU_FAR_PLANE as f32,
                    context.draw_width.max(1) as f32,
                    context.draw_height.max(1) as f32,
                    self.env.night,
                ));
            } else {
                self.lamp_light_camera_bytes = None;
            }
        } else {
            self.lamp_light_camera_bytes = None;
        }

        // 3. Ground water & pool coping tiles.
        self.water.update(context, frame, flat, meters_per_unit, reflection_params)?;

        // 4. Volumetric weather (clouds, precip, lightning).
        self.weather.update(context, frame, flat, wupm, meters_per_unit, relief)?;

        let mut casters = self.casters.lock().expect("endure casters");
        casters.casts = has_casters;
        casters.contents = caster_hashes.map(|h| h.finish());
        Ok(())
    }

    fn prepare(&self, device: &Device, frame: &Frame, _context: &FrameContext) {
        if !self.has_flat_frame || !self.water_reflection_active {
            return;
        }
        let Some(targets) = &self.reflection_targets else { return };
        let mut pass = Pass::begin_reflection(device, frame, &self.reflection_pass, targets);
        if !self.refl_drawn_keys.is_empty() {
            let bldg_pipeline = if self.env.highlight_seed < -1.5 {
                &self.pipelines.refl_opaque
            } else if self.env.night <= 0.001 {
                &self.pipelines.refl_day
            } else if self.env.night >= 0.999 {
                &self.pipelines.refl_night
            } else {
                &self.pipelines.refl_opaque
            };
            pass.set_pipeline(bldg_pipeline);
            pass.set_group(0, &self.camera_refl_group);
            for key in &self.refl_drawn_keys {
                let Some(tile) = self.building_tiles.get(key) else { continue };
                let Some(opaque_ib) = &tile.opaque_index_buffer else { continue };
                pass.set_group(1, &tile.tile_group);
                pass.set_group(2, &tile.relief_group);
                pass.set_vertex_buffer(0, &tile.vertex_buffer, 0);
                pass.set_index_buffer(opaque_ib, 0, vk::IndexType::UINT32);
                pass.draw_indexed(0..tile.opaque_index_count, 0, 0..1);
            }
        }
        self.kits.encode_reflection(&mut pass);
        if let Some(refl) = self.model_tile_reflection.lock().expect("model tile reflection").as_ref() {
            refl.encode(&mut pass);
        }
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        match layer {
            RenderLayer::BuildingExtrusion if self.has_flat_frame => {
                self.encode_world(pass);
                self.kits.encode_world(pass);
            }
            RenderLayer::AppLayers => {
                if self.has_flat_frame {
                    self.water.encode(pass);
                }
                self.overlays.encode_app_layers(pass);
                if self.has_flat_frame {
                    self.weather.encode(pass);
                }
            }
            RenderLayer::Pins => self.overlays.encode_pins(pass),
            RenderLayer::ShadowCasters if self.has_flat_frame => {
                self.encode_casters(pass, 0);
                self.kits.encode_casters(pass, 0);
            }
            RenderLayer::FarShadowCasters if self.has_flat_frame => {
                self.encode_casters(pass, 1);
                self.kits.encode_casters(pass, 1);
            }
            _ => {}
        }
    }
}
