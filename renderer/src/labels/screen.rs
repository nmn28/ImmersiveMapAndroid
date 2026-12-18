// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The screen labels: the frame's decisions, their upload and their draws in
//! the overlay pass (the web's `ScreenLabelSubsystem` and `LabelGpu`, the
//! Swift `ScreenLabelSubsystem`), with `label-text.wgsl`.
//!
//! The tile subsystem hands the frame's label sources over
//! ([`SharedLabelSources`]) as it plans its placements; this subsystem,
//! updated after it, decides the labels ([`BaseLabelPrepare`]) and draws
//! every visible tile's label runs: the POIs' discs first, then the route
//! plates over them, then every name's text over both (a sign's number is a
//! glyph run of its own), then the road names, one draw per road tile, with
//! the glyphs laid along their roads by the frame's road glyph records.
//! Each draw is one instance whose record (80 bytes, `LabelDraw`) carries
//! its style and the first label (or road glyph) of its tile.
//!
//! The road names hide behind the buildings from the file's zoom on, on the
//! flat map (`LabelBaseSettings::road_names_hide_behind_buildings_from_zoom`):
//! on those frames a pixel of a name is dropped where the world drew
//! something nearer than the glyph's place on the road. The names read the
//! world's depth where the world left it in the pass
//! (`FrameContext::scene_depth`), with no copy of it made. On the other
//! frames the road scene is switched off.

use std::sync::{Arc, Mutex};

use ash::vk;
use map_style::style::{ColorId, LabelFontWeight, LabelOpacity, LabelOpacityFrame, LabelTextStyle, RouteShieldShape};
use tile_parse::prepared_labels::RouteShieldRunStyle;

use super::atlases::LabelAtlases;
use super::cache::{LabelSource, record};
use super::prepare::{BaseLabelPrepare, LabelBaseSettings, LabelFrameInput, ROAD_GLYPH_FLOATS};
use super::tile_labels::{LABEL_VERTEX_BYTES, TileLabels};
use crate::frame::{FrameContext, RenderSubsystem};
use crate::tiles::buildings::SharedBuildingRise;
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, VulkanError};

/// The frame's label sources, written by the tile subsystem as it plans and
/// read by the labels after it.
pub type SharedLabelSources = Arc<Mutex<Vec<LabelSource>>>;

/// `LabelFrame`: the screen matrix and the pixels per point, padded to 80 bytes.
pub const LABEL_FRAME_BYTES: u64 = 80;
/// `LabelDraw`.
pub const LABEL_DRAW_BYTES: u64 = 80;
/// `RoadLabelScene`: two matrices, the eye and the switch, the viewport, padded.
pub const ROAD_LABEL_SCENE_BYTES: u64 = 160;
/// A road glyph's record (`RoadGlyphRecord`).
const ROAD_GLYPH_RECORD_BYTES: u64 = (ROAD_GLYPH_FLOATS * 4) as u64;

/// The four kinds of `label-text.wgsl`'s screen labels, each with its pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Poi,
    RouteShield,
    Text,
    RoadText,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Atlas {
    Bold,
    Thin,
    Poi,
}

/// One draw of the frame: a run of a tile's label vertices.
struct DrawCall {
    kind: Kind,
    atlas: Atlas,
    tile: Arc<TileLabels>,
    byte_offset: u64,
    vertex_count: u32,
    instance: u32,
}

/// The two lines of `label-text.wgsl` that read the world's depth as a
/// texture of the drawable's size, and what they become to read it in the
/// pass, at the fragment's own pixel (`Binding::PassInput`).
const SCENE_DEPTH_IN_THE_PASS: [(&str, &str); 2] = [("let size = textureDimensions(sceneDepth);", "let size = vec2u(roadScene.viewportSize);"), ("textureLoad(sceneDepth, min(pixel, size - 1u), 0);", "textureLoad(sceneDepth, vec2i(0, 0), 0);")];

/// `label-text.wgsl` with the road names' scene depth read in the pass. The
/// rest of the shader is the web's, unchanged.
fn label_text_source(source: &str) -> Result<String, VulkanError> {
    match SCENE_DEPTH_IN_THE_PASS.iter().find(|(from, _)| source.matches(from).count() != 1) {
        Some((from, _)) => Err(VulkanError::new(format!("label-text.wgsl reads its scene depth in a new way: it has no line {from:?}"))),
        None => Ok(SCENE_DEPTH_IN_THE_PASS.iter().fold(source.to_string(), |source, (from, to)| source.replace(from, to))),
    }
}

/// Room for `size` bytes of records a frame.
fn storage(device: &Arc<Device>, name: &str, size: u64) -> Result<Buffer, VulkanError> {
    Buffer::per_frame(device, name, vk::BufferUsageFlags::STORAGE_BUFFER, size)
}

/// A buffer `current` bytes long grown to hold `needed`: doubled until it does.
fn grown_size(current: u64, needed: u64) -> u64 {
    let mut size = current.max(256);
    while size < needed {
        size *= 2;
    }
    size
}

/// The RGB of a colour of the frame's palette (`FrameContext::palette`),
/// black for a place the palette does not have. The colour's alpha is not
/// a label's: its opacity is its style's.
pub fn palette_rgb(palette: &[f32], color: ColorId) -> [f32; 3] {
    let at = color.index() as usize * map_style::style::Palette::FRAME_FLOATS_PER_COLOR;
    match palette.get(at..at + 3) {
        Some(rgb) => [rgb[0], rgb[1], rgb[2]],
        None => [0.0; 3],
    }
}

/// A text style's draw record: fill, halo, halo width and fill bias in pixels, opacity, halo softness.
pub fn text_style_record(style: &LabelTextStyle, palette: &[f32], pixels_per_point: f64, opacity: f32) -> [f32; 16] {
    let fill = palette_rgb(palette, style.fill_color);
    let stroke = palette_rgb(palette, style.stroke_color);
    let ppp = pixels_per_point as f32;
    let mut f = [0.0; 16];
    f[..3].copy_from_slice(&fill);
    f[3] = 1.0;
    f[4..7].copy_from_slice(&stroke);
    f[7] = 1.0;
    f[12] = style.halo_em * style.size_points * ppp;
    f[13] = style.embolden_points * ppp;
    f[14] = opacity;
    f[15] = style.halo_softness.clamp(0.0, 1.0);
    f
}

/// A POI disc's draw record: the plate's colour, the icon white, the opacity.
pub fn poi_style_record(style: &LabelTextStyle, palette: &[f32], opacity: f32) -> [f32; 16] {
    let mut f = [0.0; 16];
    f[..3].copy_from_slice(&palette_rgb(palette, style.fill_color));
    f[3] = 1.0;
    f[4..8].fill(1.0);
    f[14] = opacity;
    f
}

/// A route plate's draw record: fill, border, band, border width, corner radius, band share, shape.
pub fn route_shield_record(style: &RouteShieldRunStyle, palette: &[f32]) -> [f32; 16] {
    let header = palette_rgb(palette, style.header_color.unwrap_or(style.fill_color));
    let mut f = [0.0; 16];
    f[..3].copy_from_slice(&palette_rgb(palette, style.fill_color));
    f[3] = 1.0;
    f[4..7].copy_from_slice(&palette_rgb(palette, style.border_color));
    f[7] = 1.0;
    f[8..11].copy_from_slice(&header);
    f[11] = 1.0;
    f[12] = style.border_width_points;
    f[13] = style.corner_radius_points;
    f[14] = if style.header_color.is_some() { style.header_fraction } else { 0.0 };
    f[15] = match style.shape {
        RouteShieldShape::Rectangle => 0.0,
        RouteShieldShape::Capsule => 1.0,
        RouteShieldShape::Escutcheon => 2.0,
    };
    f
}

/// The screen labels.
pub struct ScreenLabelSubsystem {
    device: Arc<Device>,
    sources: SharedLabelSources,
    /// The frame's building rise, written by the tiles: the labels on the roofs stand on it.
    building_rise: SharedBuildingRise,
    prepare: BaseLabelPrepare,
    label_opacity: LabelOpacity,
    /// In `Kind`'s order.
    pipelines: Vec<Pipeline>,
    frame_layout: GroupLayout,
    draw_layout: GroupLayout,
    atlas_groups: [Group; 3],
    scene_layout: GroupLayout,
    scene_uniform: Buffer,
    /// The road names' scene with the world depth it is over, made again when that is another image.
    scene_group: Option<(Image, Group)>,
    frame_uniform: Buffer,
    label_buffer: Buffer,
    road_glyph_buffer: Buffer,
    frame_group: Group,
    draw_buffer: Buffer,
    draw_group: Group,
    draw_records: Vec<u8>,
    draws: Vec<DrawCall>,
}

impl ScreenLabelSubsystem {
    pub fn new(device: &Arc<Device>, pass: &FramePass, atlases: LabelAtlases, sources: SharedLabelSources, building_rise: SharedBuildingRise, settings: LabelBaseSettings) -> Result<ScreenLabelSubsystem, VulkanError> {
        let shader = Shader::new("labels", &label_text_source(map_shaders::source("labels/shaders/label-text.wgsl").expect("map-shaders has the label shader"))?)?;
        let frame_layout = GroupLayout::new(device, "label frame", &[Binding::Uniform, Binding::Storage, Binding::Storage])?;
        let draw_layout = GroupLayout::new(device, "label draws", &[Binding::Storage])?;
        let atlas_layout = GroupLayout::new(device, "label atlas", &[Binding::Image, Binding::Sampler])?;
        let scene_layout = GroupLayout::new(device, "road label scene", &[Binding::Uniform, Binding::PassInput])?;
        // The field the text atlas keeps: the baked atlases' four channels, or the system's glyphs' one.
        let constants = atlases.field.label_constants();
        let poi = PipelineDescription {
            name: "labels",
            shader: &shader,
            constants: &constants,
            vertex: "labelVertex",
            fragment: "poiSpriteFragment",
            groups: &[&frame_layout, &draw_layout, &atlas_layout, &scene_layout],
            buffers: &[VertexBuffer { stride: LABEL_VERTEX_BYTES as u32, is_per_instance: false, attributes: &[(0, vk::Format::R32G32_SFLOAT, 0), (1, vk::Format::R32G32_SFLOAT, 8), (2, vk::Format::R32_SINT, 16), (3, vk::Format::R32G32_SFLOAT, 24)] }],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::None,
            // The overlay's own depth, cleared to 1: the fill and halo depths order the glyphs.
            depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: true, bias: 0 },
            stencil: None,
            color: Color::Blended(Blend::OVER),
            subpass: Subpass::Overlay,
        };
        let descriptions = [poi, PipelineDescription { fragment: "routeShieldFragment", ..poi }, PipelineDescription { fragment: "labelTextFragment", ..poi }, PipelineDescription { vertex: "roadLabelVertex", fragment: "roadLabelTextFragment", ..poi }];
        let pipelines = Pipeline::all(device, pass, &descriptions)?;
        let atlas_group = |image: &Image| Group::new(&atlas_layout, "label atlas", &[Resource::Image(image), Resource::Sampler(&atlases.sampler)]);
        let atlas_groups = [atlas_group(&atlases.text)?, atlas_group(&atlases.thin_text)?, atlas_group(&atlases.poi_sprites)?];
        let scene_uniform = Buffer::per_frame(device, "road label scene", vk::BufferUsageFlags::UNIFORM_BUFFER, ROAD_LABEL_SCENE_BYTES)?;
        let frame_uniform = Buffer::per_frame(device, "label frame", vk::BufferUsageFlags::UNIFORM_BUFFER, LABEL_FRAME_BYTES)?;
        let label_buffer = storage(device, "label records", 32 * 1024)?;
        let road_glyph_buffer = storage(device, "road glyph records", ROAD_GLYPH_RECORD_BYTES * 1024)?;
        let frame_group = Self::frame_group(&frame_layout, &frame_uniform, &label_buffer, &road_glyph_buffer)?;
        let draw_buffer = storage(device, "label draws", 16 * 1024)?;
        let draw_group = Group::new(&draw_layout, "label draws", &[Resource::Buffer(&draw_buffer)])?;
        Ok(ScreenLabelSubsystem {
            device: device.clone(),
            sources,
            building_rise,
            prepare: BaseLabelPrepare::new(settings),
            label_opacity: LabelOpacity::solid(),
            pipelines,
            frame_layout,
            draw_layout,
            atlas_groups,
            scene_layout,
            scene_uniform,
            scene_group: None,
            frame_uniform,
            label_buffer,
            road_glyph_buffer,
            frame_group,
            draw_buffer,
            draw_group,
            draw_records: Vec::new(),
            draws: Vec::new(),
        })
    }

    fn frame_group(layout: &GroupLayout, uniform: &Buffer, labels: &Buffer, road_glyphs: &Buffer) -> Result<Group, VulkanError> {
        Group::new(layout, "label frame", &[Resource::Buffer(uniform), Resource::Buffer(labels), Resource::Buffer(road_glyphs)])
    }

    /// The camera zoom from which the road names hide behind the buildings
    /// on the flat map, `None` where they never do or are not drawn.
    pub fn hides_road_names_from_zoom(&self) -> Option<f64> {
        let settings = self.prepare.settings();
        settings.road_names.then_some(settings.road_names_hide_behind_buildings_from_zoom).flatten()
    }

    /// The road names' scene for the frame (`RoadLabelScene` in
    /// `label-text.wgsl`): the GPU's camera matrix, whose depth is the
    /// world's, the inverse of the CPU's, the eye and the drawable, with the
    /// test on; all zero, the test off, on a frame the names hide behind
    /// nothing in.
    fn write_scene(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        let mut scene = [0u8; ROAD_LABEL_SCENE_BYTES as usize];
        let camera = &context.view.camera;
        let inverse = if context.hides_road_names { map_geo::matrix::inverted(&camera.projection_view) } else { None };
        if let Some(inverse) = inverse {
            let floats = context.projection_view.iter().copied().chain(inverse.iter().map(|&value| value as f32)).chain(camera.eye.iter().map(|&value| value as f32));
            for (bytes, value) in scene.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
                bytes.copy_from_slice(&value.to_le_bytes());
            }
            scene[140..144].copy_from_slice(&1u32.to_le_bytes());
            scene[144..148].copy_from_slice(&(context.draw_width as f32).to_le_bytes());
            scene[148..152].copy_from_slice(&(context.draw_height as f32).to_le_bytes());
        }
        frame.write(&self.scene_uniform, 0, &scene);
        if self.scene_group.as_ref().is_none_or(|(depth, _)| depth.raw() != context.scene_depth.raw()) {
            let group = Group::new(&self.scene_layout, "road label scene", &[Resource::Buffer(&self.scene_uniform), Resource::Image(context.scene_depth)])?;
            self.scene_group = Some((context.scene_depth.clone(), group));
        }
        Ok(())
    }

    /// How the labels place, fade and reach from now on.
    pub fn set_base_settings(&mut self, settings: LabelBaseSettings) {
        self.prepare.set_settings(settings);
    }

    /// The style's label opacity by zoom.
    pub fn set_label_opacity(&mut self, opacity: LabelOpacity) {
        self.label_opacity = opacity;
    }

    /// Whether a label is still fading: the host draws again while one is.
    pub fn is_fading(&self) -> bool {
        self.prepare.fades_active()
    }

    /// The labels the last frame showed, at least partly: the base labels and the road names' instances.
    pub fn shown_count(&self) -> usize {
        self.prepare.alphas().iter().chain(self.prepare.road_alphas()).filter(|&&alpha| alpha > 0.0).count()
    }

    /// The base labels the last frame showed, at least partly, standing on a roof.
    pub fn labels_on_roofs(&self) -> usize {
        self.prepare.alphas().iter().zip(self.prepare.on_roofs()).filter(|(alpha, on_roof)| **alpha > 0.0 && **on_roof != 0).count()
    }

    /// The road names the last frame showed, at least partly, one per road and anchor.
    pub fn road_names_shown(&self) -> usize {
        self.prepare.road_alphas().iter().filter(|&&alpha| alpha > 0.0).count()
    }

    fn push_draw(&mut self, kind: Kind, atlas: Atlas, tile: &Arc<TileLabels>, span: super::tile_labels::LabelVertexSpan, values: [f32; 16], shift: usize) {
        let instance = (self.draw_records.len() as u64 / LABEL_DRAW_BYTES) as u32;
        for value in values {
            self.draw_records.extend_from_slice(&value.to_le_bytes());
        }
        self.draw_records.extend_from_slice(&(shift as i32).to_le_bytes());
        self.draw_records.extend_from_slice(&[0u8; 12]);
        self.draws.push(DrawCall { kind, atlas, tile: tile.clone(), byte_offset: span.byte_offset, vertex_count: span.vertex_count, instance });
    }

    /// The frame's draws in their order, with their records.
    fn record_draws(&mut self, palette: &[f32], pixels_per_point: f64, opacity: LabelOpacityFrame) {
        self.draw_records.clear();
        self.draws.clear();
        let tiles: Vec<(Arc<TileLabels>, usize)> = self.prepare.cache.records.iter().filter(|record| record.count > 0).map(|record| (record.labels.clone(), record.start)).collect();
        for (tile, shift) in &tiles {
            let text = &tile.meta.text;
            for (span, style) in tile.runs.poi_icon_runs.iter().zip(&text.poi_icon_run_styles).filter(|(span, _)| span.vertex_count > 0) {
                self.push_draw(Kind::Poi, Atlas::Poi, tile, *span, poi_style_record(style, palette, opacity.opacity(style)), *shift);
            }
        }
        for (tile, shift) in &tiles {
            let text = &tile.meta.text;
            for (span, style) in tile.runs.route_shield_runs.iter().zip(&text.route_shield_run_styles).filter(|(span, _)| span.vertex_count > 0) {
                self.push_draw(Kind::RouteShield, Atlas::Poi, tile, *span, route_shield_record(style, palette), *shift);
            }
        }
        for (tile, shift) in &tiles {
            let text = &tile.meta.text;
            for (span, style) in tile.runs.glyph_runs.iter().zip(&text.glyph_run_styles).filter(|(span, _)| span.vertex_count > 0) {
                let atlas = match style.weight {
                    LabelFontWeight::Bold => Atlas::Bold,
                    LabelFontWeight::Thin => Atlas::Thin,
                };
                self.push_draw(Kind::Text, atlas, tile, *span, text_style_record(style, palette, pixels_per_point, opacity.opacity(style)), *shift);
            }
        }
        // The road names, after every base label: their shift is the record's first glyph in the frame's glyph records.
        let roads: Vec<(Arc<TileLabels>, LabelTextStyle, usize)> = self.prepare.road_draws.iter().map(|&(index, shift)| {
            let record = &self.prepare.road.records[index];
            (record.labels.clone(), record.style, shift)
        }).collect();
        for (tile, style, shift) in &roads {
            let atlas = match style.weight {
                LabelFontWeight::Bold => Atlas::Bold,
                LabelFontWeight::Thin => Atlas::Thin,
            };
            // The road names stand on the plane alone: the plane's colours.
            self.push_draw(Kind::RoadText, atlas, tile, tile.runs.road_glyphs, text_style_record(style, palette, pixels_per_point, opacity.opacity(style)), *shift);
        }
    }
}

impl RenderSubsystem for ScreenLabelSubsystem {
    fn name(&self) -> &'static str {
        "screen labels"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::Labels]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        let sources = std::mem::take(&mut *self.sources.lock().expect("the label sources"));
        let building_rise = self.building_rise.lock().expect("the building rise").clone();
        let ground = context.ground.map(|ground| ground.lock().expect("the ground heights"));
        let view = context.view;
        let presentation = &view.presentation;
        let input = LabelFrameInput {
            sources: &sources,
            flat: presentation.surface_mode == map_camera::SurfaceMode::Flat,
            projection_view: &view.camera.projection_view,
            eye: view.camera.eye,
            camera_state: presentation.camera_state,
            draw_width: f64::from(context.draw_width),
            draw_height: f64::from(context.draw_height),
            planning_zoom: context.planning_zoom,
            // The targets come finest first.
            tile_zoom_level: view.content.targets.first().map_or(0, |target| target.tile.z),
            pixels_per_point: context.pixels_per_point,
            time_seconds: context.time_seconds,
            flat_render_state: presentation.flat,
            globe: presentation.globe,
            building_rise: &building_rise,
            ground: ground.as_deref(),
        };
        self.prepare.update(&input);
        drop(ground);
        *self.sources.lock().expect("the label sources") = sources;
        if !self.prepare.has_renderable_labels() {
            self.draws.clear();
            return Ok(());
        }
        let opacity = self.label_opacity.frame(context.planning_zoom);
        self.record_draws(context.palette, context.pixels_per_point, opacity);

        // The frame: the screen matrix and the pixels per point, then the records.
        let mut uniform = [0u8; LABEL_FRAME_BYTES as usize];
        for (bytes, value) in uniform.as_chunks_mut::<4>().0.iter_mut().zip(view.camera.screen.iter().map(|&value| value as f32).chain([context.pixels_per_point as f32])) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        frame.write(&self.frame_uniform, 0, &uniform);
        let records = &self.prepare.cache.frame_records[..self.prepare.cache.label_count * record::FLOATS];
        let record_bytes: Vec<u8> = records.iter().flat_map(|value| value.to_le_bytes()).collect();
        if record_bytes.len() as u64 > self.label_buffer.size() {
            self.label_buffer = storage(&self.device, "label records", grown_size(self.label_buffer.size(), record_bytes.len() as u64))?;
            self.frame_group = Self::frame_group(&self.frame_layout, &self.frame_uniform, &self.label_buffer, &self.road_glyph_buffer)?;
        }
        frame.write(&self.label_buffer, 0, &record_bytes);
        let road_records = &self.prepare.road_glyph_records[..self.prepare.road_glyph_count * ROAD_GLYPH_FLOATS];
        if !road_records.is_empty() {
            let road_bytes: Vec<u8> = road_records.iter().flat_map(|value| value.to_le_bytes()).collect();
            if road_bytes.len() as u64 > self.road_glyph_buffer.size() {
                self.road_glyph_buffer = storage(&self.device, "road glyph records", grown_size(self.road_glyph_buffer.size(), road_bytes.len() as u64))?;
                self.frame_group = Self::frame_group(&self.frame_layout, &self.frame_uniform, &self.label_buffer, &self.road_glyph_buffer)?;
            }
            frame.write(&self.road_glyph_buffer, 0, &road_bytes);
        }
        if self.draw_records.len() as u64 > self.draw_buffer.size() {
            self.draw_buffer = storage(&self.device, "label draws", grown_size(self.draw_buffer.size(), self.draw_records.len() as u64))?;
            self.draw_group = Group::new(&self.draw_layout, "label draws", &[Resource::Buffer(&self.draw_buffer)])?;
        }
        frame.write(&self.draw_buffer, 0, &self.draw_records);
        self.write_scene(context, frame)
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        if !self.draws.is_empty() {
            availability.labels_enabled = true;
        }
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        let Some((_, scene_group)) = &self.scene_group else { return };
        if layer != RenderLayer::Labels || self.draws.is_empty() {
            return;
        }
        pass.set_group(0, &self.frame_group);
        pass.set_group(1, &self.draw_group);
        pass.set_group(3, scene_group);
        let (mut bound_kind, mut bound_atlas) = (None, None);
        for draw in &self.draws {
            if bound_kind != Some(draw.kind) {
                pass.set_pipeline(&self.pipelines[draw.kind as usize]);
                bound_kind = Some(draw.kind);
            }
            if bound_atlas != Some(draw.atlas) {
                pass.set_group(2, &self.atlas_groups[draw.atlas as usize]);
                bound_atlas = Some(draw.atlas);
            }
            pass.set_vertex_buffer(0, &draw.tile.buffer, draw.byte_offset);
            pass.draw(0..draw.vertex_count, draw.instance..draw.instance + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shared_shader_reads_its_scene_depth_as_the_rewrite_expects() {
        // An edit to these lines of label-text.wgsl shows here, not as a map without labels.
        let source = label_text_source(map_shaders::source("labels/shaders/label-text.wgsl").expect("the label shader")).expect("the lines the rewrite expects");
        assert!(source.contains("textureLoad(sceneDepth, vec2i(0, 0), 0);") && !source.contains("textureDimensions(sceneDepth)"));
        assert!(label_text_source("fn main() {}").is_err());
    }
}
