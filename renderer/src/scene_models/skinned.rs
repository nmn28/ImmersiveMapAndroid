// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Vulkan skinned & rigid GLB scene-model subsystem (`RenderLayer::SceneModels`)
//! using Core's `scene-models/shaders/scene-model-skinned.wgsl` unchanged.
//!
//! Supports numeric-ID GLB avatars & scene models with:
//! - Linear-blend skeletal skinning (4 joints/weights per vertex, dynamic `joint_matrices`)
//! - `EXT_meshopt_compression` & `KHR_mesh_quantization` via `glb.rs` + `meshopt.rs`
//! - Exact ENU tangent-frame placement with ground-relief elevation and Globe/Unroll support
//! - 2-cascade shadow casting (`ShadowCasters` & `FarShadowCasters`)
//! - `SceneModelLocalBounds` (`min_x..max_z`, `height_meters`, `foot_offset_meters`).

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use ash::vk;
use map_camera::{Presentation, SurfaceMode};
use map_geo::matrix::{self, Mat4};
use map_geo::projection::{
    EARTH_CIRCUMFERENCE_METERS, max_mercator_latitude, world_mercator, world_units_per_meter,
    y_mercator_normalized,
};
use map_geo::unroll;

use crate::endure::EndureReliefFrame;
use crate::frame::{FrameContext, RenderSubsystem};
use crate::globe::GlobeFrameConstants;
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::tiles::buildings::{STANDING_DEPTH, STANDING_STENCIL};
use crate::tiles::pipelines::{globe_shader, stencil};
use crate::tiles::subsystem::{SharedCasters, SharedGroup};
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

use super::glb::{SKINNED_VERTEX_STRIDE, parse_glb};

/// Byte size of `SkinnedSceneModelDraw` in `scene-model-skinned.wgsl` (128 bytes).
pub const SKINNED_SCENE_MODEL_DRAW_BYTES: u64 = 128;
/// Byte size of one `mat4x4f` joint matrix (64 bytes).
pub const JOINT_MATRIX_BYTES: u64 = 64;

const SKINNED_SHADER: &str = "scene-models/shaders/scene-model-skinned.wgsl";

/// Local glTF scene-space axis-aligned bounding box and grounding metrics for a loaded scene model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneModelLocalBounds {
    pub min_x: f32,
    pub min_y: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
    /// Vertical extent along glTF `+Y` in local metres (`max_y - min_y`).
    pub height_meters: f32,
    /// Offset in local metres to shift the lowest point (`min_y`) onto ground (`-min_y`).
    pub foot_offset_meters: f32,
}

impl SceneModelLocalBounds {
    pub fn from_min_max(min: [f32; 3], max: [f32; 3]) -> Self {
        Self {
            min_x: min[0],
            min_y: min[1],
            min_z: min[2],
            max_x: max[0],
            max_y: max[1],
            max_z: max[2],
            height_meters: (max[1] - min[1]).max(0.0),
            foot_offset_meters: -min[1],
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ResolvedAnchor {
    model_matrix: Mat4,
    ground_surface: [f64; 3],
    ground_up: [f64; 3],
    visible: bool,
}

fn wrap_signed(x: f64, size: f64) -> f64 {
    if !size.is_finite() || size <= 0.0 {
        return x;
    }
    x - size * ((x + size * 0.5) / size).floor()
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-12 { [v[0] / len, v[1] / len, v[2] / len] } else { [0.0, 0.0, 1.0] }
}

fn mix3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn rot_z(r: f64) -> Mat4 {
    let (s, c) = r.sin_cos();
    [c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn rot_x(r: f64) -> Mat4 {
    let (s, c) = r.sin_cos();
    [1.0, 0.0, 0.0, 0.0, 0.0, c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn rot_y(r: f64) -> Mat4 {
    let (s, c) = r.sin_cos();
    [c, 0.0, -s, 0.0, 0.0, 1.0, 0.0, 0.0, s, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn uniform_scale(s: f64) -> Mat4 {
    [s, 0.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn transform_dir_transpose_rot(m: &Mat4, dir: [f64; 3]) -> [f64; 3] {
    [
        m[0] * dir[0] + m[1] * dir[1] + m[2] * dir[2],
        m[4] * dir[0] + m[5] * dir[1] + m[6] * dir[2],
        m[8] * dir[0] + m[9] * dir[1] + m[10] * dir[2],
    ]
}

#[allow(clippy::too_many_arguments)]
fn resolve_anchor_oriented(
    longitude_deg: f64,
    latitude_deg: f64,
    altitude_m: f32,
    bearing_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
    scale: f32,
    presentation: &Presentation,
    camera_eye: [f64; 3],
    relief: EndureReliefFrame,
    ground_elevation_m: Option<f64>,
) -> ResolvedAnchor {
    let lat_rad = latitude_deg.to_radians();
    let lon_rad = longitude_deg.to_radians();
    let limit = max_mercator_latitude();
    let clamped_lat = lat_rad.clamp(-limit, limit);
    let [nx, _] = world_mercator(clamped_lat, lon_rad);
    let mercator_y = y_mercator_normalized(clamped_lat);
    let cos_lat = clamped_lat.cos().max(limit.cos());

    let (surface_pos, east, north, up, units_per_meter, lift, visible) = if presentation.surface_mode == SurfaceMode::Flat {
        let map_size = presentation.flat.render_map_size;
        let half = map_size * 0.5;
        let x_world = wrap_signed(nx * map_size - half + presentation.flat.pan[0] * half, map_size);
        let y_world = (mercator_y - presentation.flat.pan[1]) * half;
        let local_u = world_units_per_meter(clamped_lat, map_size);
        let (ground_z, lift_z) = if relief.is_active {
            let g_m = ground_elevation_m.unwrap_or(relief.datum_metres);
            let g_z = (g_m - relief.datum_metres) * relief.rise_per_metre;
            (g_z, f64::from(altitude_m) * local_u)
        } else {
            (0.0, f64::from(altitude_m) * local_u)
        };
        ([x_world, y_world, ground_z], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], local_u, lift_z, true)
    } else {
        let globe = presentation.globe;
        let constants = GlobeFrameConstants::new(&globe, &[0.0; 16]);
        let sphere_unit = [clamped_lat.cos() * lon_rad.sin(), clamped_lat.sin(), clamped_lat.cos() * lon_rad.cos()];
        let sw = &constants.sphere_world;
        let sphere_world = [
            sw[0] * sphere_unit[0] + sw[4] * sphere_unit[1] + sw[8] * sphere_unit[2] + sw[12],
            sw[1] * sphere_unit[0] + sw[5] * sphere_unit[1] + sw[9] * sphere_unit[2] + sw[13],
            sw[2] * sphere_unit[0] + sw[6] * sphere_unit[1] + sw[10] * sphere_unit[2] + sw[14],
        ];
        let half = constants.map_size * 0.5;
        let flat_x = wrap_signed(nx * constants.map_size - half + globe.pan_x * half, constants.map_size);
        let flat_y = (mercator_y - constants.pan_mercator_y) * half;
        let transition = globe.transition;
        let world_pos = if transition <= 0.0 {
            sphere_world
        } else {
            unroll::world_position(sphere_world, [flat_x, flat_y], transition, globe.radius)
        };
        let east_raw_x = sphere_unit[2];
        let east_raw_z = -sphere_unit[0];
        let east_len = east_raw_x.hypot(east_raw_z);
        let sphere_east = if east_len > 1e-5 { [east_raw_x / east_len, 0.0, east_raw_z / east_len] } else { [1.0, 0.0, 0.0] };
        let rotated_up = transform_dir_transpose_rot(&constants.rotation, sphere_unit);
        let rotated_east = transform_dir_transpose_rot(&constants.rotation, sphere_east);
        let up = normalize3(mix3(rotated_up, [0.0, 0.0, 1.0], transition));
        let east_ref = normalize3(mix3(rotated_east, [1.0, 0.0, 0.0], transition));
        let north = normalize3(cross3(up, east_ref));
        let east = cross3(north, up);
        let sphere_scale = (2.0 * PI * globe.radius) / EARTH_CIRCUMFERENCE_METERS;
        let flat_scale = constants.map_size / (EARTH_CIRCUMFERENCE_METERS * cos_lat);
        let units_per_m = sphere_scale + (flat_scale - sphere_scale) * transition;
        let horizon_ok = unroll::horizon_alpha(world_pos, camera_eye, transition, globe.radius) > 0.0;
        let cut_ok = transition <= 0.0 || unroll::cut_clearance(sphere_world, [flat_x, flat_y], transition, globe.radius) >= 0.0;
        (world_pos, east, north, up, units_per_m, f64::from(altitude_m) * units_per_m, horizon_ok && cut_ok)
    };

    let world_scale = units_per_meter * f64::from(scale);
    let tangent_and_translation: Mat4 = [
        east[0], east[1], east[2], 0.0,
        north[0], north[1], north[2], 0.0,
        up[0], up[1], up[2], 0.0,
        surface_pos[0] + up[0] * lift,
        surface_pos[1] + up[1] * lift,
        surface_pos[2] + up[2] * lift,
        1.0,
    ];
    let m1 = matrix::multiply(&tangent_and_translation, &rot_z(-f64::from(bearing_deg).to_radians()));
    let m1p = matrix::multiply(&m1, &rot_x(f64::from(pitch_deg).to_radians()));
    let m1r = matrix::multiply(&m1p, &rot_y(f64::from(roll_deg).to_radians()));
    let m2 = matrix::multiply(&m1r, &rot_x(FRAC_PI_2));
    let model_matrix = matrix::multiply(&m2, &uniform_scale(world_scale));
    ResolvedAnchor { model_matrix, ground_surface: surface_pos, ground_up: up, visible }
}

fn identity_joint_matrices(count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count * 16);
    for _ in 0..count {
        out.extend_from_slice(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    }
    out
}

struct GpuSkinnedPrimitive {
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,
    local_transform: [f64; 16],
    base_color: [f32; 4],
    double_sided: bool,
    _texture: Option<Image>,
    texture_group: Group,
    is_skinned: bool,
}

struct SkinnedModelInstance {
    primitives: Vec<GpuSkinnedPrimitive>,
    bounds: SceneModelLocalBounds,
    lng: f64,
    lat: f64,
    elev_m: f32,
    bearing_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
    scale: f32,
    visible: bool,
    joint_matrices: Vec<f32>,
    joint_count: u32,
}

struct PreparedDraw {
    model_id: i32,
    primitive_index: usize,
    instance: u32,
    double_sided: bool,
}

pub struct SkinnedSceneModelsSubsystem {
    device: Arc<Device>,
    standing: SharedGroup,
    casters: SharedCasters,
    draws_layout: GroupLayout,
    texture_layout: GroupLayout,
    sampler: Sampler,
    _white_image: Image,
    white_texture_group: Group,
    empty_group: Group,
    pipeline_culled: Pipeline,
    pipeline_double_sided: Pipeline,
    shadow_pipeline: Pipeline,
    draws_buffer: Buffer,
    shadow_near_buffer: Buffer,
    shadow_far_buffer: Buffer,
    joints_buffer: Buffer,
    draws_capacity: usize,
    joints_capacity: usize,
    draws_group: Group,
    shadow_near_group: Group,
    shadow_far_group: Group,
    models: BTreeMap<i32, SkinnedModelInstance>,
    draw_records: Vec<u8>,
    shadow_records_near: Vec<u8>,
    shadow_records_far: Vec<u8>,
    joint_bytes: Vec<u8>,
    prepared_draws: Vec<PreparedDraw>,
}

impl SkinnedSceneModelsSubsystem {
    pub fn new(
        device: &Arc<Device>,
        pass: &FramePass,
        caster_pass: &FramePass,
        standing: (GroupLayout, SharedGroup),
        casters: SharedCasters,
    ) -> Result<Self, VulkanError> {
        let draws_layout = GroupLayout::new(device, "skinned scene model draws", &[Binding::Storage, Binding::Storage])?;
        let texture_layout = GroupLayout::new(device, "skinned scene model texture", &[Binding::Image, Binding::Sampler])?;
        let empty_layout = GroupLayout::new(device, "skinned scene model empty", &[])?;

        let shader = Shader::new("skinned scene models", &globe_shader(SKINNED_SHADER, device.capabilities.clip_distances))?;
        let full_vb = VertexBuffer {
            stride: SKINNED_VERTEX_STRIDE as u32,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, vk::Format::R32G32B32_SFLOAT, 12),
                (2, vk::Format::R32G32_SFLOAT, 24),
                (3, vk::Format::R16G16B16A16_UINT, 32),
                (4, vk::Format::R32G32B32A32_SFLOAT, 40),
            ],
        };
        let shadow_vb = VertexBuffer {
            stride: SKINNED_VERTEX_STRIDE as u32,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (3, vk::Format::R16G16B16A16_UINT, 32),
                (4, vk::Format::R32G32B32A32_SFLOAT, 40),
            ],
        };

        let culled_desc = PipelineDescription {
            name: "skinned scene models culled",
            shader: &shader,
            constants: &[],
            vertex: "skinnedSceneModelVertex",
            fragment: "skinnedSceneModelFragment",
            groups: &[&standing.0, &draws_layout, &texture_layout],
            buffers: &[full_vb],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::Clockwise,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        };
        let double_sided_desc = PipelineDescription { name: "skinned scene models double-sided", cull: Cull::None, ..culled_desc };
        let mut world = Pipeline::all(device, pass, &[culled_desc, double_sided_desc])?.into_iter();
        let pipeline_culled = world.next().expect("culled skinned pipeline");
        let pipeline_double_sided = world.next().expect("double-sided skinned pipeline");

        let shadow_pipeline = Pipeline::new(
            device,
            caster_pass,
            &PipelineDescription {
                name: "skinned scene models shadow",
                vertex: "skinnedSceneModelShadowVertex",
                fragment: "",
                groups: &[&empty_layout, &draws_layout],
                buffers: &[shadow_vb],
                cull: Cull::None,
                stencil: None,
                color: Color::Kept,
                ..culled_desc
            },
        )?;

        let sampler = Sampler::repeating(device)?;
        let white_image = Image::sampled(device, "skinned white fallback", vk::Format::R8G8B8A8_UNORM, 1, 1, Some(&[255, 255, 255, 255]))?;
        let white_texture_group = Group::new(&texture_layout, "skinned white tex", &[Resource::Image(&white_image), Resource::Sampler(&sampler)])?;
        let empty_group = Group::new(&empty_layout, "skinned empty", &[])?;

        let draws_capacity = 32usize;
        let joints_capacity = 128usize;
        let draws_buffer = Buffer::per_frame(device, "skinned draws", vk::BufferUsageFlags::STORAGE_BUFFER, draws_capacity as u64 * SKINNED_SCENE_MODEL_DRAW_BYTES)?;
        let shadow_near_buffer = Buffer::per_frame(device, "skinned shadow near", vk::BufferUsageFlags::STORAGE_BUFFER, draws_capacity as u64 * SKINNED_SCENE_MODEL_DRAW_BYTES)?;
        let shadow_far_buffer = Buffer::per_frame(device, "skinned shadow far", vk::BufferUsageFlags::STORAGE_BUFFER, draws_capacity as u64 * SKINNED_SCENE_MODEL_DRAW_BYTES)?;
        let joints_buffer = Buffer::per_frame(device, "skinned joints", vk::BufferUsageFlags::STORAGE_BUFFER, joints_capacity as u64 * JOINT_MATRIX_BYTES)?;

        let draws_group = Group::new(&draws_layout, "skinned draws", &[Resource::Buffer(&draws_buffer), Resource::Buffer(&joints_buffer)])?;
        let shadow_near_group = Group::new(&draws_layout, "skinned shadow near", &[Resource::Buffer(&shadow_near_buffer), Resource::Buffer(&joints_buffer)])?;
        let shadow_far_group = Group::new(&draws_layout, "skinned shadow far", &[Resource::Buffer(&shadow_far_buffer), Resource::Buffer(&joints_buffer)])?;

        Ok(Self {
            device: device.clone(),
            standing: standing.1,
            casters,
            draws_layout,
            texture_layout,
            sampler,
            _white_image: white_image,
            white_texture_group,
            empty_group,
            pipeline_culled,
            pipeline_double_sided,
            shadow_pipeline,
            draws_buffer,
            shadow_near_buffer,
            shadow_far_buffer,
            joints_buffer,
            draws_capacity,
            joints_capacity,
            draws_group,
            shadow_near_group,
            shadow_far_group,
            models: BTreeMap::new(),
            draw_records: Vec::new(),
            shadow_records_near: Vec::new(),
            shadow_records_far: Vec::new(),
            joint_bytes: Vec::new(),
            prepared_draws: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_scene_model_from_glb(
        &mut self,
        id: i32,
        glb_bytes: &[u8],
        lng: f64,
        lat: f64,
        elev_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
    ) -> Result<(), String> {
        let parsed = parse_glb(glb_bytes).map_err(|e| e.to_string())?;
        let mut uploaded_images: Vec<Option<(Image, Group)>> = Vec::with_capacity(parsed.images.len());
        for maybe_img in &parsed.images {
            if let Some(img) = maybe_img
                && img.width > 0
                && img.height > 0
            {
                let tex = Image::sampled(&self.device, "skinned baseColor", vk::Format::R8G8B8A8_UNORM, img.width, img.height, Some(&img.rgba))
                    .map_err(|e| e.to_string())?;
                let grp = Group::new(&self.texture_layout, "skinned baseColor", &[Resource::Image(&tex), Resource::Sampler(&self.sampler)])
                    .map_err(|e| e.to_string())?;
                uploaded_images.push(Some((tex, grp)));
            } else {
                uploaded_images.push(None);
            }
        }

        let mut primitives = Vec::with_capacity(parsed.primitives.len());
        for prim in parsed.primitives {
            let vertex_buffer = Buffer::with_contents(&self.device, "skinned vb", vk::BufferUsageFlags::VERTEX_BUFFER, &prim.vertex_bytes)
                .map_err(|e| e.to_string())?;
            let index_bytes: Vec<u8> = prim.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
            let index_buffer = Buffer::with_contents(&self.device, "skinned ib", vk::BufferUsageFlags::INDEX_BUFFER, &index_bytes)
                .map_err(|e| e.to_string())?;
            let (texture, texture_group) = prim
                .image_index
                .and_then(|idx| uploaded_images.get(idx).and_then(|x| x.as_ref()))
                .map(|(img, grp)| (Some(img.clone()), grp.clone()))
                .unwrap_or_else(|| (None, self.white_texture_group.clone()));
            primitives.push(GpuSkinnedPrimitive {
                vertex_buffer,
                index_buffer,
                index_count: prim.indices.len() as u32,
                local_transform: prim.local_transform,
                base_color: prim.base_color,
                double_sided: prim.double_sided,
                _texture: texture,
                texture_group,
                is_skinned: prim.is_skinned,
            });
        }

        let joint_count = parsed.joint_count;
        let joint_matrices = identity_joint_matrices(joint_count);
        let bounds = SceneModelLocalBounds::from_min_max(parsed.bounds_min, parsed.bounds_max);
        self.models.insert(
            id,
            SkinnedModelInstance {
                primitives,
                bounds,
                lng,
                lat,
                elev_m,
                bearing_deg,
                pitch_deg,
                roll_deg,
                scale,
                visible,
                joint_matrices,
                joint_count: joint_count as u32,
            },
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_scene_model(
        &mut self,
        id: i32,
        lng: f64,
        lat: f64,
        elev_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
        joint_matrices: Option<&[f32]>,
    ) -> bool {
        let Some(model) = self.models.get_mut(&id) else { return false };
        model.lng = lng;
        model.lat = lat;
        model.elev_m = elev_m;
        model.bearing_deg = bearing_deg;
        model.pitch_deg = pitch_deg;
        model.roll_deg = roll_deg;
        model.scale = scale;
        model.visible = visible;
        if let Some(joints) = joint_matrices {
            let count = joints.len() / 16;
            if count > 0 {
                model.joint_matrices.clear();
                model.joint_matrices.extend_from_slice(&joints[..count * 16]);
                model.joint_count = count as u32;
            }
        }
        true
    }

    pub fn set_scene_model_visible(&mut self, id: i32, visible: bool) -> bool {
        let Some(model) = self.models.get_mut(&id) else { return false };
        model.visible = visible;
        true
    }

    pub fn remove_scene_model(&mut self, id: i32) -> bool {
        self.models.remove(&id).is_some()
    }

    pub fn scene_model_local_bounds(&self, id: i32) -> Option<SceneModelLocalBounds> {
        self.models.get(&id).map(|m| m.bounds)
    }

    pub fn has_models(&self) -> bool {
        !self.models.is_empty()
    }

    pub fn drawn_count(&self) -> usize {
        self.prepared_draws.len()
    }
}

impl RenderSubsystem for SkinnedSceneModelsSubsystem {
    fn name(&self) -> &'static str {
        "skinned scene models"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::ShadowCasters, RenderLayer::FarShadowCasters, RenderLayer::SceneModels]
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.scene_models_enabled |= !self.prepared_draws.is_empty();
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        self.draw_records.clear();
        self.shadow_records_near.clear();
        self.shadow_records_far.clear();
        self.joint_bytes.clear();
        self.prepared_draws.clear();

        if self.models.is_empty() {
            *self.casters.lock().expect("skinned casters") = Default::default();
            return Ok(());
        }

        let ground_guard = context.ground.and_then(|g| g.lock().ok());
        let (relief_active, datum_metres, rise_per_metre) = ground_guard.as_ref().map_or((false, 0.0, 0.0), |g| g.frame_params());
        let relief = EndureReliefFrame { is_active: relief_active, datum_metres, rise_per_metre };

        let near_pv = context.shadows.map(|s| s.near.light_projection_view);
        let far_pv = context.shadows.and_then(|s| s.far.as_ref().map(|f| f.light_projection_view)).or(near_pv);

        let mut joint_offset: u32 = 0;
        let mut caster_hash = std::collections::hash_map::DefaultHasher::new();

        for (&id, model) in &self.models {
            if !model.visible || !(model.scale > 0.0 && model.scale.is_finite()) {
                continue;
            }
            let ground_m = if relief.is_active {
                ground_guard.as_ref().and_then(|g| g.elevation(model.lng, model.lat))
            } else {
                None
            };
            let anchor = resolve_anchor_oriented(
                model.lng,
                model.lat,
                model.elev_m,
                model.bearing_deg,
                model.pitch_deg,
                model.roll_deg,
                model.scale,
                &context.view.presentation,
                context.view.camera.eye,
                relief,
                ground_m,
            );
            if !anchor.visible {
                continue;
            }
            let model_joint_offset = joint_offset;
            let model_joint_count = model.joint_count;
            if model_joint_count > 0 {
                for &f in &model.joint_matrices[..model_joint_count as usize * 16] {
                    self.joint_bytes.extend_from_slice(&f.to_le_bytes());
                    f.to_bits().hash(&mut caster_hash);
                }
                joint_offset += model_joint_count;
            }
            id.hash(&mut caster_hash);
            for (prim_idx, prim) in model.primitives.iter().enumerate() {
                let composed = matrix::multiply(&anchor.model_matrix, &prim.local_transform);
                let instance = (self.draw_records.len() as u64 / SKINNED_SCENE_MODEL_DRAW_BYTES) as u32;
                for &v in &composed {
                    self.draw_records.extend_from_slice(&(v as f32).to_le_bytes());
                }
                for v in [anchor.ground_surface[0] as f32, anchor.ground_surface[1] as f32, anchor.ground_surface[2] as f32, 0.0] {
                    self.draw_records.extend_from_slice(&v.to_le_bytes());
                }
                for v in [anchor.ground_up[0] as f32, anchor.ground_up[1] as f32, anchor.ground_up[2] as f32, 0.0] {
                    self.draw_records.extend_from_slice(&v.to_le_bytes());
                }
                for c in prim.base_color {
                    self.draw_records.extend_from_slice(&c.to_le_bytes());
                }
                let (j_off, j_cnt) = if prim.is_skinned { (model_joint_offset, model_joint_count) } else { (0u32, 0u32) };
                self.draw_records.extend_from_slice(&j_off.to_le_bytes());
                self.draw_records.extend_from_slice(&j_cnt.to_le_bytes());
                self.draw_records.extend_from_slice(&0u32.to_le_bytes());
                self.draw_records.extend_from_slice(&0u32.to_le_bytes());

                if let (Some(near), Some(far)) = (near_pv, far_pv) {
                    let near_m = matrix::multiply(&near, &composed);
                    let far_m = matrix::multiply(&far, &composed);
                    let tail = &self.draw_records[self.draw_records.len() - 64..];
                    for &v in &near_m {
                        self.shadow_records_near.extend_from_slice(&(v as f32).to_le_bytes());
                    }
                    self.shadow_records_near.extend_from_slice(tail);
                    for &v in &far_m {
                        self.shadow_records_far.extend_from_slice(&(v as f32).to_le_bytes());
                    }
                    self.shadow_records_far.extend_from_slice(tail);
                }

                self.prepared_draws.push(PreparedDraw { model_id: id, primitive_index: prim_idx, instance, double_sided: prim.double_sided });
            }
        }

        if self.prepared_draws.is_empty() {
            *self.casters.lock().expect("skinned casters") = Default::default();
            return Ok(());
        }

        if self.joint_bytes.is_empty() {
            for f in identity_joint_matrices(1) {
                self.joint_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }

        let needed_draws = (self.draw_records.len() as u64 / SKINNED_SCENE_MODEL_DRAW_BYTES) as usize;
        let needed_joints = (self.joint_bytes.len() as u64 / JOINT_MATRIX_BYTES) as usize;
        let mut rebuild = false;
        if needed_draws > self.draws_capacity {
            self.draws_capacity = needed_draws.next_power_of_two().max(32);
            let bytes = self.draws_capacity as u64 * SKINNED_SCENE_MODEL_DRAW_BYTES;
            self.draws_buffer = Buffer::per_frame(&self.device, "skinned draws", vk::BufferUsageFlags::STORAGE_BUFFER, bytes)?;
            self.shadow_near_buffer = Buffer::per_frame(&self.device, "skinned shadow near", vk::BufferUsageFlags::STORAGE_BUFFER, bytes)?;
            self.shadow_far_buffer = Buffer::per_frame(&self.device, "skinned shadow far", vk::BufferUsageFlags::STORAGE_BUFFER, bytes)?;
            rebuild = true;
        }
        if needed_joints > self.joints_capacity {
            self.joints_capacity = needed_joints.next_power_of_two().max(128);
            let bytes = self.joints_capacity as u64 * JOINT_MATRIX_BYTES;
            self.joints_buffer = Buffer::per_frame(&self.device, "skinned joints", vk::BufferUsageFlags::STORAGE_BUFFER, bytes)?;
            rebuild = true;
        }
        if rebuild {
            self.draws_group = Group::new(&self.draws_layout, "skinned draws", &[Resource::Buffer(&self.draws_buffer), Resource::Buffer(&self.joints_buffer)])?;
            self.shadow_near_group = Group::new(&self.draws_layout, "skinned shadow near", &[Resource::Buffer(&self.shadow_near_buffer), Resource::Buffer(&self.joints_buffer)])?;
            self.shadow_far_group = Group::new(&self.draws_layout, "skinned shadow far", &[Resource::Buffer(&self.shadow_far_buffer), Resource::Buffer(&self.joints_buffer)])?;
        }

        frame.write(&self.draws_buffer, 0, &self.draw_records);
        frame.write(&self.joints_buffer, 0, &self.joint_bytes);
        if !self.shadow_records_near.is_empty() {
            frame.write(&self.shadow_near_buffer, 0, &self.shadow_records_near);
            frame.write(&self.shadow_far_buffer, 0, &self.shadow_records_far);
        }

        let casts = !self.shadow_records_near.is_empty();
        let h = caster_hash.finish();
        let mut casters = self.casters.lock().expect("skinned casters");
        casters.casts = [casts, casts];
        casters.contents = [h, h];
        Ok(())
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        if self.prepared_draws.is_empty() {
            return;
        }
        match layer {
            RenderLayer::SceneModels => {
                let standing = self.standing.lock().expect("standing frame").clone();
                pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
                let mut current_double_sided: Option<bool> = None;
                for draw in &self.prepared_draws {
                    let Some(model) = self.models.get(&draw.model_id) else { continue };
                    let Some(prim) = model.primitives.get(draw.primitive_index) else { continue };
                    if current_double_sided != Some(draw.double_sided) {
                        pass.set_pipeline(if draw.double_sided { &self.pipeline_double_sided } else { &self.pipeline_culled });
                        pass.set_group(0, &standing);
                        pass.set_group(1, &self.draws_group);
                        current_double_sided = Some(draw.double_sided);
                    }
                    pass.set_group(2, &prim.texture_group);
                    pass.set_vertex_buffer(0, &prim.vertex_buffer, 0);
                    pass.set_index_buffer(&prim.index_buffer, 0, vk::IndexType::UINT32);
                    pass.draw_indexed(0..prim.index_count, 0, draw.instance..draw.instance + 1);
                }
            }
            RenderLayer::ShadowCasters | RenderLayer::FarShadowCasters => {
                if self.shadow_records_near.is_empty() {
                    return;
                }
                pass.set_pipeline(&self.shadow_pipeline);
                pass.set_group(0, &self.empty_group);
                pass.set_group(1, if layer == RenderLayer::ShadowCasters { &self.shadow_near_group } else { &self.shadow_far_group });
                for draw in &self.prepared_draws {
                    let Some(model) = self.models.get(&draw.model_id) else { continue };
                    let Some(prim) = model.primitives.get(draw.primitive_index) else { continue };
                    pass.set_vertex_buffer(0, &prim.vertex_buffer, 0);
                    pass.set_index_buffer(&prim.index_buffer, 0, vk::IndexType::UINT32);
                    pass.draw_indexed(0..prim.index_count, 0, draw.instance..draw.instance + 1);
                }
            }
            _ => {}
        }
    }
}
