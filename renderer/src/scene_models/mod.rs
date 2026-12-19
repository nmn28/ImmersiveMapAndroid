// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The app's 3D models (the Swift engine's `SceneModels`): meshes read
//! from files and stood on coordinates of the map, drawn in the world's
//! pass with the scene's depth, on the plane, the globe and the unroll
//! between them. They are lit as the buildings are, by the shadow map
//! alone, cast shadows into the light's windows, sink into the ground's
//! fog, and a tap finds the nearest one under it by its box.
//!
//! The shader is the core's `scene-model.wgsl`: a draw record for each
//! part of each model drawn, read at the draw's instance index, over the
//! standing frame the buildings read. Nothing of it is made until the map
//! has a model.

pub mod asset;
pub mod glb;
pub mod math;
pub mod meshes;
pub mod meshopt;
pub mod presentation;
pub mod skinned;

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use ash::vk;
use map_camera::SurfaceMode;
use map_geo::matrix::{self, Mat4};

pub use asset::{DiskFiles, ModelFiles};
pub use skinned::{SceneModelLocalBounds, SkinnedSceneModelsSubsystem};
use math::{Anchor, Bounds, SurfaceConstants, Volume};
use meshes::{GpuMesh, MeshStore, VERTEX_STRIDE};
pub use presentation::{PathAnimation, PathResult, SceneModel};
use presentation::ScenePresentation;

use crate::frame::{FrameContext, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::tiles::buildings::{STANDING_DEPTH, STANDING_STENCIL};
use crate::tiles::pipelines::{globe_shader, stencil};
use crate::tiles::subsystem::{SharedCasters, SharedGroup};
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest, StencilTest, VertexBuffer};
use crate::vulkan::ring::FRAMES;
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Pass, Pipeline, PipelineDescription, Resource, VulkanError};

/// The bytes of a draw record, the shader's `SceneModelDraw`.
pub const DRAW_BYTES: usize = 128;

/// The side of the square a tap finds a model in when the model is drawn smaller, points.
pub const MINIMUM_TOUCH_POINTS: f64 = 44.0;

const SHADER: &str = "scene-models/shaders/scene-model.wgsl";

struct Pipelines {
    /// A model on the ground: the scene's depth, the surface bit raised where it lands.
    standing: Pipeline,
    /// The two draws of a model that cuts into the ground: whole where the
    /// pit's bit is raised, and without what is below the ground where it is not.
    in_pit: Pipeline,
    beside_pit: Pipeline,
    /// The model flattened onto the ground, raising or lowering the pit's bit.
    footprint: Pipeline,
    caster: Pipeline,
}

impl Pipelines {
    fn new(device: &Arc<Device>, pass: &FramePass, caster_pass: &FramePass, standing_frame: &GroupLayout, draws: &GroupLayout, material: &GroupLayout) -> Result<Pipelines, VulkanError> {
        let shader = Shader::new("scene models", &globe_shader(SHADER, device.capabilities.clip_distances))?;
        let nothing = GroupLayout::new(device, "nothing", &[])?;
        let whole = VertexBuffer { stride: VERTEX_STRIDE, is_per_instance: false, attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0), (1, vk::Format::R32G32B32_SFLOAT, 12), (2, vk::Format::R32G32_SFLOAT, 24)] };
        let positions = VertexBuffer { stride: VERTEX_STRIDE, is_per_instance: false, attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0)] };
        let standing = PipelineDescription {
            name: "scene models",
            shader: &shader,
            constants: &[],
            vertex: "sceneModelVertex",
            fragment: "sceneModelFragment",
            groups: &[standing_frame, draws, material],
            buffers: &[whole],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // The meshes are wound counter-clockwise seen from outside.
            cull: Cull::Clockwise,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        };
        // Drawn where the pit's bit is what the reference says, the surface bit raised as the model lands.
        let pit = StencilTest { compare: vk::CompareOp::EQUAL, pass: vk::StencilOp::REPLACE, read_mask: GROUND_HOLE_BIT, write_mask: stencil::SURFACE_MASK_BIT };
        let in_pit = PipelineDescription { name: "scene models in their pit", stencil: Some(pit), ..standing };
        let beside_pit = PipelineDescription { name: "scene models beside their pit", constants: &[("kSceneModelClipsBelowGround", 1.0)], stencil: Some(pit), ..standing };
        let footprint = PipelineDescription {
            name: "scene model footprints",
            vertex: "sceneModelGroundFootprintVertex",
            fragment: "sceneModelFootprintFragment",
            groups: &[standing_frame, draws],
            buffers: &[positions],
            cull: Cull::None,
            // The outline on the ground, whatever stands before it.
            depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
            stencil: Some(StencilTest { compare: vk::CompareOp::ALWAYS, pass: vk::StencilOp::REPLACE, read_mask: 0, write_mask: GROUND_HOLE_BIT }),
            color: Color::Kept,
            ..standing
        };
        let mut world = Pipeline::all(device, pass, &[standing, in_pit, beside_pit, footprint])?.into_iter();
        let caster = Pipeline::new(
            device,
            caster_pass,
            &PipelineDescription { name: "scene model casters", vertex: "sceneModelShadowVertex", fragment: "", groups: &[&nothing, draws], buffers: &[positions], cull: Cull::None, stencil: None, color: Color::Kept, ..standing },
        )?;
        let mut next = || world.next().expect("four pipelines");
        Ok(Pipelines { standing: next(), in_pit: next(), beside_pit: next(), footprint: next(), caster })
    }
}

/// The stencil bit of a pit a model cuts into the ground (`TileSourceStencilPriority.groundHoleBit`): beside the tiles' ranks and the surface bit.
pub const GROUND_HOLE_BIT: u32 = 0x40;

/// A model the frame draws: its mesh and where its parts' records start.
struct Item {
    mesh: Arc<GpuMesh>,
    first_record: u32,
    cuts_into_ground: bool,
}

/// A model a tap may find, as the frame drew it (`SceneModelSelectionEntry`).
struct Hit {
    id: u64,
    coordinate: [f64; 2],
    model: Mat4,
    bounds: Bounds,
    center: [f64; 3],
}

/// What a tap on a model found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneModelHit {
    pub id: u64,
    /// Where the frame drew the model: latitude and longitude, degrees.
    pub coordinate: [f64; 2],
}

/// The app's models, drawn.
pub struct SceneModelsSubsystem {
    device: Arc<Device>,
    pipelines: Pipelines,
    draws_layout: GroupLayout,
    draws: Buffer,
    draws_group: Group,
    /// What of the records each frame's copy holds: a copy is written when the records are others.
    written: [u64; FRAMES],
    standing: SharedGroup,
    casters: SharedCasters,
    presentation: ScenePresentation,
    store: MeshStore,
    records: Vec<u8>,
    items: Vec<Item>,
    /// What casts into each of the light's windows: the mesh and its record.
    caster_items: [Vec<(Arc<GpuMesh>, u32)>; 2],
    hits: Vec<Hit>,
    /// The files of the models the last frame showed whose mesh is not in (`pendingSceneModelMeshes`).
    pending_meshes: usize,
    /// The frame the hits were drawn by: its projection-view, its eye and its size in pixels.
    hit_frame: (Mat4, [f64; 3], [f64; 2]),
}

fn draws_of(device: &Arc<Device>, layout: &GroupLayout, records: usize) -> Result<(Buffer, Group), VulkanError> {
    let buffer = Buffer::per_frame(device, "scene model draws", vk::BufferUsageFlags::STORAGE_BUFFER, (records.max(16) * DRAW_BYTES) as u64)?;
    let group = Group::new(layout, "scene model draws", &[Resource::Buffer(&buffer)])?;
    Ok((buffer, group))
}

fn push_record(records: &mut Vec<u8>, model: &Mat4, ground_surface: [f64; 3], ground_up: [f64; 3], base_color: [f32; 4]) {
    for value in model {
        records.extend_from_slice(&(*value as f32).to_le_bytes());
    }
    for value in ground_surface.iter().chain(&[0.0]).chain(&ground_up).chain(&[0.0]) {
        records.extend_from_slice(&(*value as f32).to_le_bytes());
    }
    for value in base_color.iter().chain(&[0.0; 4]) {
        records.extend_from_slice(&value.to_le_bytes());
    }
}

impl SceneModelsSubsystem {
    /// `standing` is the frame the buildings are drawn by, and `casters`
    /// where the tiles read what of the models casts into the light's windows.
    pub fn new(device: &Arc<Device>, pass: &FramePass, caster_pass: &FramePass, standing: (GroupLayout, SharedGroup), casters: SharedCasters, files: Arc<dyn ModelFiles>) -> Result<SceneModelsSubsystem, VulkanError> {
        let draws_layout = GroupLayout::new(device, "scene model draws", &[Binding::Storage])?;
        let material = GroupLayout::new(device, "scene model material", &[Binding::Image, Binding::Sampler])?;
        let pipelines = Pipelines::new(device, pass, caster_pass, &standing.0, &draws_layout, &material)?;
        let (draws, draws_group) = draws_of(device, &draws_layout, 16)?;
        Ok(SceneModelsSubsystem {
            device: device.clone(),
            pipelines,
            draws_layout,
            draws,
            draws_group,
            written: [0; FRAMES],
            standing: standing.1,
            casters,
            presentation: ScenePresentation::default(),
            store: MeshStore::new(device, &material, files)?,
            records: Vec::new(),
            items: Vec::new(),
            caster_items: [Vec::new(), Vec::new()],
            hits: Vec::new(),
            pending_meshes: 0,
            hit_frame: (matrix::IDENTITY, [0.0; 3], [0.0; 2]),
        })
    }

    /// Takes the app's models as they are now (`ScenePresentation::apply`).
    pub fn set_models(&mut self, models: Vec<SceneModel>, turn_durations: &HashMap<u64, f64>, flights: HashMap<u64, PathAnimation>, cancelled: &[u64], time: f64) {
        self.presentation.apply(models, turn_durations, flights, cancelled, time);
    }

    pub fn set_files(&mut self, files: Arc<dyn ModelFiles>) {
        self.store.set_files(files);
    }

    pub fn has_models(&self) -> bool {
        !self.presentation.is_empty()
    }

    /// Whether the map has a model of `id`.
    pub fn contains(&self, id: u64) -> bool {
        self.presentation.contains(id)
    }

    /// Whether a model moves, turns or flies: the frames keep coming.
    pub fn is_animating(&self) -> bool {
        self.presentation.is_animating()
    }

    /// Whether a model's file is being read.
    pub fn is_loading(&self) -> bool {
        self.store.is_loading()
    }

    /// How long until a file that could not be read is read again, `None` with none waiting.
    pub fn retry_after(&self) -> Option<std::time::Duration> {
        self.store.retry_after()
    }

    /// The files of the models the last frame showed whose mesh has not
    /// finished loading: being read, or waiting to be read again after a
    /// failure (the Swift `pendingSceneModelMeshes`, the files asked for
    /// less the meshes in).
    pub fn pending(&self) -> usize {
        self.pending_meshes
    }

    /// The models the last frame drew.
    pub fn drawn_count(&self) -> usize {
        self.items.len()
    }

    /// The flights along paths that ended since the last call.
    pub fn take_path_results(&mut self) -> Vec<PathResult> {
        self.presentation.take_path_results()
    }

    /// Lets go of the meshes no model draws: the system is short of memory.
    pub fn trim(&mut self) {
        self.store.trim();
    }

    /// The model the last frame drew under a point, device pixels from the
    /// top left: the nearest whose box the point's ray enters, and failing
    /// that the nearest of the models drawn smaller than `minimum_touch`
    /// pixels whose square of that side round its middle holds the point
    /// (`SceneModelSelectionSnapshot.hitTest`).
    pub fn model_at(&self, x: f64, y: f64, minimum_touch: f64) -> Option<SceneModelHit> {
        let (projection_view, eye, size) = &self.hit_frame;
        let pixel = [x, size[1] - y];
        let ray = math::ray(pixel, *size, projection_view, *eye)?;
        let found = |hit: &Hit| SceneModelHit { id: hit.id, coordinate: hit.coordinate };
        let entered = self.hits.iter().filter_map(|hit| Some((math::intersection_distance(&ray, &hit.bounds, &math::affine_inverted(&hit.model)?)?, hit)));
        if let Some((_, hit)) = entered.min_by(|a, b| a.0.total_cmp(&b.0)) {
            return Some(found(hit));
        }
        if minimum_touch <= 0.0 {
            return None;
        }
        let small = self.hits.iter().filter(|hit| {
            let Some((minimum, maximum)) = math::screen_bounds(&hit.bounds, &hit.model, projection_view, *size) else { return false };
            let fits = (0..2).all(|axis| maximum[axis] - minimum[axis] <= minimum_touch);
            fits && (0..2).all(|axis| (pixel[axis] - (minimum[axis] + maximum[axis]) * 0.5).abs() <= minimum_touch * 0.5)
        });
        small.min_by(|a, b| math::length(math::subtract(a.center, *eye)).total_cmp(&math::length(math::subtract(b.center, *eye)))).map(found)
    }

    /// The frame's models: each stood on the surface where the frame has
    /// it, culled by the camera for the draws and by the light for the
    /// casters, its records written.
    fn record(&mut self, context: &FrameContext) {
        self.records.clear();
        self.items.clear();
        self.hits.clear();
        self.caster_items.iter_mut().for_each(Vec::clear);
        self.store.begin_frame();
        let view = context.view;
        let constants = SurfaceConstants::new(context);
        let volume = Volume::new(&view.camera.projection_view);
        // The light's windows are the plane's.
        let shadows = context.shadows.filter(|_| view.presentation.surface_mode == SurfaceMode::Flat);
        let windows = shadows.map(|shadows| [Some(&shadows.near), shadows.far.as_ref()]).unwrap_or([None, None]);
        let lights = windows.map(|window| window.map(|window| (window.light_projection_view, Volume::new(&window.light_projection_view))));
        let mut contents = [std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new()];
        self.presentation.advance(context.time_seconds);
        let (presentation, store) = (&self.presentation, &mut self.store);
        let mut missing = std::collections::HashSet::new();
        for presented in presentation.shown() {
            let source = presentation.source(presented.entry);
            let Some(mesh) = store.mesh(source) else {
                missing.insert(source);
                continue;
            };
            let anchor: Anchor = math::anchor(&constants.resolve(&presented.basis), &presented.placed, &mesh.bounds);
            if !anchor.is_visible {
                continue;
            }
            for (window, light) in lights.iter().enumerate() {
                let Some((light_projection_view, light_volume)) = light else { continue };
                if !light_volume.holds_sphere(anchor.center, anchor.radius) {
                    continue;
                }
                let record = (self.records.len() / DRAW_BYTES) as u32;
                push_record(&mut self.records, &matrix::multiply(light_projection_view, &anchor.model), anchor.ground_surface, anchor.ground_up, [1.0; 4]);
                self.caster_items[window].push((mesh.clone(), record));
                // What the model is on the map, whatever the camera does: a window's map is drawn again when it moves.
                let placed = &presented.placed;
                (presented.id, Arc::as_ptr(&mesh) as usize, presented.coordinate.map(f64::to_bits), placed.orientation.map(f64::to_bits), placed.scale.to_bits(), placed.altitude_meters.to_bits(), placed.fit_diameter_meters.map(f64::to_bits)).hash(&mut contents[window]);
            }
            if !volume.holds_sphere(anchor.center, anchor.radius) {
                continue;
            }
            let first_record = (self.records.len() / DRAW_BYTES) as u32;
            for part in &mesh.parts {
                push_record(&mut self.records, &anchor.model, anchor.ground_surface, anchor.ground_up, part.base_color);
            }
            self.hits.push(Hit { id: presented.id, coordinate: presented.coordinate, model: anchor.model, bounds: mesh.bounds, center: anchor.center });
            self.items.push(Item { mesh, first_record, cuts_into_ground: presented.cuts_into_ground });
        }
        store.end_frame();
        self.pending_meshes = missing.len();
        self.hit_frame = (view.camera.projection_view, view.camera.eye, [f64::from(context.draw_width), f64::from(context.draw_height)]);
        let mut casters = self.casters.lock().expect("the models' casters");
        for (window, content) in contents.iter_mut().enumerate() {
            casters.casts[window] = !self.caster_items[window].is_empty();
            casters.contents[window] = std::mem::take(content).finish();
        }
    }

    fn encode_models(&self, pass: &mut Pass<'_>) {
        if self.items.is_empty() {
            return;
        }
        let standing = self.standing.lock().expect("the standing frame");
        let draw = |pass: &mut Pass<'_>, item: &Item, with_materials: bool| {
            for (at, part) in item.mesh.parts.iter().enumerate() {
                if with_materials {
                    pass.set_group(2, &part.material);
                }
                let record = item.first_record + at as u32;
                pass.draw_indexed(part.first_index..part.first_index + part.index_count, 0, record..record + 1);
            }
        };
        let mut bound: Option<*const Pipeline> = None;
        let mut bind = |pass: &mut Pass<'_>, pipeline: &Pipeline| {
            if bound != Some(std::ptr::from_ref(pipeline)) {
                bound = Some(std::ptr::from_ref(pipeline));
                pass.set_pipeline(pipeline);
                pass.set_group(0, &standing);
                pass.set_group(1, &self.draws_group);
            }
        };
        for item in &self.items {
            pass.set_vertex_buffer(0, &item.mesh.vertices, 0);
            pass.set_index_buffer(&item.mesh.indices, 0, vk::IndexType::UINT32);
            if !item.cuts_into_ground {
                bind(pass, &self.pipelines.standing);
                pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
                draw(pass, item, true);
                continue;
            }
            // The pit: the outline on the ground raised, the model whole
            // inside it and cut at the ground beside it, the outline lowered.
            bind(pass, &self.pipelines.footprint);
            pass.set_stencil_reference(GROUND_HOLE_BIT);
            draw(pass, item, false);
            bind(pass, &self.pipelines.in_pit);
            pass.set_stencil_reference(GROUND_HOLE_BIT | stencil::SURFACE_MASK_BIT);
            draw(pass, item, true);
            bind(pass, &self.pipelines.beside_pit);
            pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
            draw(pass, item, true);
            bind(pass, &self.pipelines.footprint);
            pass.set_stencil_reference(0);
            draw(pass, item, false);
        }
    }

    fn encode_casters(&self, pass: &mut Pass<'_>, window: usize) {
        let items = &self.caster_items[window];
        if items.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipelines.caster);
        pass.set_group(1, &self.draws_group);
        for (mesh, record) in items {
            pass.set_vertex_buffer(0, &mesh.vertices, 0);
            pass.set_index_buffer(&mesh.indices, 0, vk::IndexType::UINT32);
            // Its parts in one draw: a caster has no material.
            let count: u32 = mesh.parts.iter().map(|part| part.index_count).sum();
            pass.draw_indexed(0..count, 0, *record..*record + 1);
        }
    }
}

impl RenderSubsystem for SceneModelsSubsystem {
    fn name(&self) -> &'static str {
        "scene models"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::ShadowCasters, RenderLayer::FarShadowCasters, RenderLayer::SceneModels]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        self.record(context);
        if self.records.is_empty() {
            return Ok(());
        }
        if self.records.len() as u64 > self.draws.size() {
            (self.draws, self.draws_group) = draws_of(&self.device, &self.draws_layout, (self.records.len() / DRAW_BYTES).next_power_of_two())?;
            self.written = [0; FRAMES];
        }
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.records.hash(&mut hasher);
        // Never zero, which is a copy that holds nothing.
        let contents = hasher.finish() | 1;
        if self.written[frame.slot()] != contents {
            self.written[frame.slot()] = contents;
            frame.write(&self.draws, 0, &self.records);
        }
        Ok(())
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.scene_models_enabled |= !self.items.is_empty();
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        match layer {
            RenderLayer::SceneModels => self.encode_models(pass),
            RenderLayer::ShadowCasters => self.encode_casters(pass, 0),
            RenderLayer::FarShadowCasters => self.encode_casters(pass, 1),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The record's size and its fields' places, as the shader's own layout has them.
    #[test]
    fn a_draw_record_is_laid_out_as_the_shader_reads_it() {
        let source = globe_shader(SHADER, true);
        let module = naga::front::wgsl::parse_str(&source).expect("the shader parses");
        let (_, record) = module.types.iter().find(|(_, kind)| kind.name.as_deref() == Some("SceneModelDraw")).expect("the record");
        let naga::TypeInner::Struct { members, span } = &record.inner else { panic!("a struct") };
        assert_eq!(*span as usize, DRAW_BYTES);
        let offsets: Vec<(&str, u32)> = members.iter().map(|member| (member.name.as_deref().unwrap_or(""), member.offset)).collect();
        assert_eq!(offsets, [("model", 0), ("groundSurface", 64), ("groundUp", 80), ("baseColor", 96), ("padding", 112)]);
        let mut records = Vec::new();
        push_record(&mut records, &matrix::IDENTITY, [1.0, 2.0, 3.0], [0.0, 0.0, 1.0], [0.5; 4]);
        assert_eq!(records.len(), DRAW_BYTES);
        let float = |at: usize| f32::from_le_bytes(records[at..at + 4].try_into().expect("four bytes"));
        assert_eq!((float(0), float(64), float(72), float(88), float(96)), (1.0, 1.0, 3.0, 1.0, 0.5));
    }
}
