// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The pins the app puts on the map (the web's `PinsRenderer`, the Swift
//! one): pictures in a frame, standing on their coordinates over the
//! labels. A pin whose coordinate changes glides to it, a selected one
//! breathes, the pins fade at the globe's horizon, push each other apart
//! where they crowd and gather into flowers where they pile
//! (`map_frame::pins`, the solver the web runs), and a merged pin wears a
//! counter. Drawn in the overlay with the shared `pin.wgsl`: the cones to
//! the pushed pins' places, then the pins, then the counters.
//!
//! The app's pictures come through `PinImages` when a pin that shows one
//! is first in view, into cells of an atlas that grows by pages (`atlas`).
//! Nothing here is made until the map has a pin.

pub mod atlas;
pub mod fades;
pub mod presentation;
pub mod shape;
pub mod style;

use std::collections::HashSet;
use std::sync::Arc;

use ash::vk;
use map_frame::pins::{FLAG_EVENT, FLAG_SELECTED, PIN_INPUT_STRIDE, PinCollisionSolver, PinSolveParameters, math as collision};

use self::atlas::{PinAtlasCells, Slot, badges};
use self::fades::{ACTIVE_ALPHA_THRESHOLD, PinFades};
use self::presentation::{PinPresentation, PresentedPin};
use self::style::{CountBadgeStyle, PinShapeMetrics, PinStyle};
use crate::frame::{FrameContext, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::screen::ScreenProjection;
use crate::settings::{PinSettings, PinShape, PinShapeKind, PinShapePoint, PinShapeRect};
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// A pin: a picture standing on a coordinate (`ImmersiveMapPin`).
#[derive(Debug, Clone, PartialEq)]
pub struct Pin {
    /// What tells it from the map's other pins, below 2^53.
    pub id: u64,
    /// Degrees, north and east positive.
    pub latitude: f64,
    pub longitude: f64,
    /// The picture it shows, as `PinImages` knows it: pins of one picture share a cell of the atlas.
    pub image: u64,
    /// The number on its counter, zero for none.
    pub count: u32,
    /// The outline's colour, the settings' for `None`.
    pub border_color: Option<[f32; 4]>,
    /// Its size, in the settings' size.
    pub screen_size_scale: f32,
    pub is_selected: bool,
    /// A pin of a higher priority draws over one of a lower.
    pub draw_priority: i32,
    /// An event's pin: it leads the flower of a pile it is in.
    pub is_event: bool,
}

impl Default for Pin {
    fn default() -> Pin {
        Pin { id: 0, latitude: 0.0, longitude: 0.0, image: 0, count: 0, border_color: None, screen_size_scale: 1.0, is_selected: false, draw_priority: 0, is_event: false }
    }
}

/// What draws the app's pictures for the pins. Called on the thread that
/// draws the map, a few pictures a frame.
pub trait PinImages: Send + Sync {
    /// The picture `image` scaled to `size` texels a side: RGBA with the
    /// colour multiplied by its alpha, the top row first. `None` for a
    /// picture the app no longer has: its pins are not drawn.
    fn picture(&self, image: u64, size: u32) -> Option<Vec<u8>>;
    /// A counter reading `text`, in the same form.
    fn count_badge(&self, text: &str, size: u32) -> Option<Vec<u8>>;
    /// The coverage of the settings' shape, `side` bytes a side, the top
    /// row first, the shape's unit square inside a margin of `margin`
    /// sides: 255 inside the shape, 0 outside.
    fn shape_coverage(&self, shape: &PinShape, side: u32, margin: f64) -> Option<Vec<u8>>;
}

/// The bytes of a pin's record and of the frame's uniform (`pin.wgsl`).
const RECORD_BYTES: usize = 128;
const FRAME_BYTES: usize = 192;
/// The pictures drawn into the atlas a frame: the rest follow in the next
/// frames, so a batch of new pins never stalls one.
const UPLOADS_PER_FRAME: usize = 24;
/// The counters that may be on screen at once: a cell each, eight a side.
const BADGE_CELLS_PER_SIDE: u32 = 8;
/// A pin pushed farther than this from its place has its cone drawn (`displacedMorphStartPx`).
const DISPLACED_START_PX: f32 = 2.0;
/// The pixels a point the pins' sizes are given at (Swift's
/// `ScreenScale.reference`): a map of more or fewer draws them larger or
/// smaller, so a pin keeps its size in points beside the labels.
pub const REFERENCE_PIXELS_PER_POINT: f64 = 2.0;

/// The words of a record, by field.
mod record {
    pub const POSITION: usize = 0;
    pub const VISIBILITY_ALPHA: usize = 2;
    pub const VISIBLE: usize = 3;
    pub const UV_RECT: usize = 4;
    pub const BORDER_COLOR: usize = 8;
    pub const SQUASH_SCALE: usize = 12;
    pub const ATLAS_INDEX: usize = 14;
    pub const FLAGS: usize = 15;
    pub const MORPH: usize = 16;
    pub const BADGE_CONTENT_ALPHA: usize = 17;
    pub const BADGE_FLAGS: usize = 18;
    pub const SCREEN_SIZE_SCALE: usize = 19;
    pub const BADGE_UV_RECT: usize = 20;
    pub const BEAM_ANCHOR: usize = 24;
    pub const BEAM_ANCHOR_VISIBLE: usize = 26;
    pub const BEAM_ANCHOR_ALPHA: usize = 27;
    pub const BEAM_OFFSET: usize = 28;
    pub const BEAM_SCALE: usize = 30;
}

fn put(bytes: &mut [u8], word: usize, values: &[f32]) {
    for (index, value) in values.iter().enumerate() {
        bytes[(word + index) * 4..(word + index + 1) * 4].copy_from_slice(&value.to_le_bytes());
    }
}

fn put_u32(bytes: &mut [u8], word: usize, value: u32) {
    bytes[word * 4..(word + 1) * 4].copy_from_slice(&value.to_le_bytes());
}

/// What the pins' sizes on the screen are multiplied by on a map of
/// `pixels_per_point` pixels a point: one on the reference display.
pub fn density_scale(pixels_per_point: f64) -> f64 {
    pixels_per_point.max(0.1) / REFERENCE_PIXELS_PER_POINT
}

/// What the frame's style and counters are to the shader, after the screen matrix.
fn frame_constants(style: &PinStyle, badge: &CountBadgeStyle, beam_color: [f32; 4]) -> [u8; FRAME_BYTES] {
    let mut bytes = [0u8; FRAME_BYTES];
    let m = &style.metrics;
    put(&mut bytes, 16, &[style.size_px, style.size_px]);
    put(&mut bytes, 18, &m.anchor);
    put(&mut bytes, 20, &m.body_center);
    put(&mut bytes, 22, &m.body_half_size);
    put(&mut bytes, 24, &[m.circle_radius, style.outline_width_px, style.content_inset_px, style.distance_range_texels]);
    put(&mut bytes, 28, &style.fill_color);
    put_u32(&mut bytes, 32, u32::from(m.is_frameless));
    put_u32(&mut bytes, 33, u32::from(style.distance_in_alpha));
    put(&mut bytes, 36, &style.body_center_offset_px());
    put(&mut bytes, 38, &[style.circle_radius_px()]);
    put(&mut bytes, 40, &beam_color);
    put(&mut bytes, 44, &[badge.size_px, badge.size_px]);
    put(&mut bytes, 46, &badge.origin_px);
    bytes
}

/// A pin of the frame after the projection and the fades.
struct Projected {
    presented: PresentedPin,
    position: [f32; 2],
    alpha: f32,
}

/// A pin as the frame draws it: where the layout put it.
struct Item {
    /// Its place among the frame's projected pins.
    projected: usize,
    position: [f32; 2],
    alpha: f32,
    display_scale: f32,
    morph: f32,
}

/// A pin's quad on the screen, for a tap: device pixels from the bottom left.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hit {
    id: u64,
    minimum: [f32; 2],
    maximum: [f32; 2],
}

/// What is made of the settings: the style, and what the atlases hold.
/// Its sizes on the screen are the settings' at the map's pixels per point.
struct Look {
    settings: PinSettings,
    fade_seconds: [f64; 2],
    style: PinStyle,
    badge: CountBadgeStyle,
    constants: [u8; FRAME_BYTES],
    parameters: PinSolveParameters,
    shape: Image,
}

impl Look {
    fn new(device: &Arc<Device>, settings: &PinSettings, fade_seconds: [f64; 2], pixels_per_point: f64, images: &dyn PinImages) -> Result<Look, VulkanError> {
        let mut shape_settings = settings.shape.clone();
        // A shape the host cannot draw is the bubble.
        let coverage = if shape_settings.is_baked() { images.shape_coverage(&shape_settings, shape::COVERAGE_SIZE, shape::COVERAGE_MARGIN).filter(|coverage| coverage.len() == (shape::COVERAGE_SIZE * shape::COVERAGE_SIZE) as usize) } else { None };
        if shape_settings.is_baked() && coverage.is_none() {
            log::warn!("the pins' shape could not be drawn: they take the bubble");
            shape_settings = PinShape { kind: PinShapeKind::Bubble, anchor: PinShapePoint { x: 0.5, y: 1.0 }, picture_area: PinShapeRect { x: 0.0, y: 0.0, width: 1.0, height: 1.0 }, paths: Vec::new(), mask_url: None };
        }
        let halves = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|&value| shape::half_float(value).to_le_bytes()).collect() };
        let (shape_image, distance_range_texels, distance_in_alpha) = match shape_settings.kind {
            PinShapeKind::Bubble => {
                let (side, texels) = shape::bubble();
                (Image::sampled(device, "pin shape", vk::Format::R8G8B8A8_UNORM, side, side, Some(&texels))?, shape::BUBBLE_DISTANCE_RANGE_TEXELS, true)
            }
            PinShapeKind::Picture => (Image::sampled(device, "pin shape", vk::Format::R16_SFLOAT, 1, 1, Some(&halves(&[shape::filled()])))?, shape::DISTANCE_RANGE_TEXELS, false),
            PinShapeKind::Paths | PinShapeKind::Mask => {
                let field = shape::field(&coverage.expect("checked above"));
                (Image::sampled(device, "pin shape", vk::Format::R16_SFLOAT, shape::TEXTURE_SIZE, shape::TEXTURE_SIZE, Some(&halves(&field)))?, shape::DISTANCE_RANGE_TEXELS, false)
            }
        };
        let scale = density_scale(pixels_per_point);
        let size_px = (f64::from(settings.size) * settings.size_scale * scale) as f32;
        let style = PinStyle {
            size_px,
            metrics: PinShapeMetrics::new(&shape_settings, shape::BUBBLE_TAIL_HEIGHT),
            outline_width_px: (settings.border_width_px * scale).max(0.0) as f32,
            content_inset_px: (f64::from(size_px) * settings.content_inset).max(0.0) as f32,
            distance_range_texels,
            fill_color: settings.fill_color,
            distance_in_alpha,
        };
        let badge = CountBadgeStyle::new(&style);
        let [offset_x, offset_y] = style.body_center_offset_px();
        let parameters = PinSolveParameters {
            pin_size_px: f64::from(size_px),
            body_radius_px: f64::from(style.body_radius_px()),
            circle_body_radius_px: f64::from(style.circle_radius_px()),
            body_center_offset_x: f64::from(offset_x),
            body_center_offset_y: f64::from(offset_y),
            compressed_scale: settings.compressed_scale,
            collision_padding_px: settings.collision_padding_px * scale,
            grouping_threshold: settings.grouping_threshold,
            max_offset_px: settings.max_offset_px * scale,
            collision_iterations: settings.collision_iterations,
            spring_k: settings.spring_k,
            smoothing: settings.smoothing,
        };
        Ok(Look { settings: settings.clone(), fade_seconds, constants: frame_constants(&style, &badge, settings.beam_color), style, badge, parameters, shape: shape_image })
    }
}

pub struct PinsSubsystem {
    device: Arc<Device>,
    /// The cones, the pins, the counters.
    pipelines: [Pipeline; 3],
    layout: GroupLayout,
    sampler: Sampler,
    frame_buffer: Buffer,
    record_buffer: Buffer,
    /// One texel each, where a map's pins have no atlas yet.
    empty_pages: Image,
    empty_badges: Image,
    group: Option<Group>,
    images: Arc<dyn PinImages>,
    /// The map's, which the look's sizes on the screen follow.
    pixels_per_point: f64,
    look: Look,

    presentation: PinPresentation,
    fades: PinFades,
    solver: PinCollisionSolver,
    cells: PinAtlasCells,
    pages: Option<Image>,
    page_count: u32,
    badge_cells: PinAtlasCells,
    badge_page: Option<Image>,
    /// The pictures the host did not have, not asked for again until the pins change.
    missing: HashSet<u64>,

    presented: Vec<PresentedPin>,
    projected: Vec<Projected>,
    alphas: Vec<Option<f32>>,
    input: Vec<f64>,
    items: Vec<Item>,
    records: Vec<u8>,
    hits: Vec<Hit>,
    pin_count: u32,
    has_beams: bool,
    has_badges: bool,
    is_animating: bool,
}

impl PinsSubsystem {
    /// Pins for a map of `pixels_per_point` pixels a point.
    pub fn new(device: &Arc<Device>, pass: &FramePass, settings: &PinSettings, fade_seconds: [f64; 2], pixels_per_point: f64, images: Arc<dyn PinImages>) -> Result<PinsSubsystem, VulkanError> {
        let source = map_shaders::module("pins/shaders/pin.wgsl").unwrap_or_else(|error| panic!("{error}"));
        // The shader's corner table is named `quad`, a word Metal keeps to itself: under MoltenVK, where the tests
        // run on a Mac, the name would reach Metal as it is.
        let source = source.replace("const quad =", "const pinQuad =").replace("quad[vid]", "pinQuad[vid]");
        let shader = Shader::new("pins", &source)?;
        let layout = GroupLayout::new(device, "pins", &[Binding::Uniform, Binding::Storage, Binding::Image, Binding::Image, Binding::Sampler, Binding::Image])?;
        let groups = [&layout];
        let description = |name: &'static str, vertex: &'static str, fragment: &'static str| PipelineDescription {
            name,
            shader: &shader,
            constants: &[],
            vertex,
            fragment,
            groups: &groups,
            buffers: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::None,
            // Over everything the overlay drew before, in the order of the records.
            depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
            stencil: None,
            color: Color::Blended(Blend::OVER),
            subpass: Subpass::Overlay,
        };
        let descriptions = [description("pin beams", "pinBeamVertex", "pinBeamFragment"), description("pins", "pinVertex", "pinFragment"), description("pin counters", "pinCountBadgeVertex", "pinCountBadgeFragment")];
        let pipelines: [Pipeline; 3] = Pipeline::all(device, pass, &descriptions)?.try_into().unwrap_or_else(|_| unreachable!("three were asked for"));
        let look = Look::new(device, settings, fade_seconds, pixels_per_point, images.as_ref())?;
        let (cells, badge_cells) = Self::cells(&look);
        Ok(PinsSubsystem {
            device: device.clone(),
            pipelines,
            layout,
            sampler: Sampler::linear(device)?,
            frame_buffer: Buffer::per_frame(device, "pin frame", vk::BufferUsageFlags::UNIFORM_BUFFER, FRAME_BYTES as u64)?,
            record_buffer: Self::make_record_buffer(device, 64)?,
            empty_pages: Image::sampled_layers(device, "pin atlas (empty)", vk::Format::R8G8B8A8_UNORM, 1, 1, 1)?,
            empty_badges: Image::sampled(device, "pin counters (empty)", vk::Format::R8G8B8A8_UNORM, 1, 1, None)?,
            group: None,
            images,
            pixels_per_point,
            look,
            presentation: PinPresentation::default(),
            fades: PinFades::default(),
            solver: PinCollisionSolver::new(),
            cells,
            pages: None,
            page_count: 0,
            badge_cells,
            badge_page: None,
            missing: HashSet::new(),
            presented: Vec::new(),
            projected: Vec::new(),
            alphas: Vec::new(),
            input: Vec::new(),
            items: Vec::new(),
            records: Vec::new(),
            hits: Vec::new(),
            pin_count: 0,
            has_beams: false,
            has_badges: false,
            is_animating: false,
        })
    }

    fn cells(look: &Look) -> (PinAtlasCells, PinAtlasCells) {
        let badge_size = (look.badge.size_px.round() as u32).max(1);
        (PinAtlasCells::new(look.settings.atlas_size_px, look.settings.size, look.settings.atlas_pages_max), PinAtlasCells::of_one_page(badge_size * BADGE_CELLS_PER_SIDE, badge_size))
    }

    fn make_record_buffer(device: &Arc<Device>, capacity: usize) -> Result<Buffer, VulkanError> {
        Buffer::per_frame(device, "pin records", vk::BufferUsageFlags::STORAGE_BUFFER, (capacity * RECORD_BYTES) as u64)
    }

    /// The map's pins as they are now, whole: a pin kept from before glides to a new coordinate.
    pub fn set_pins(&mut self, pins: Vec<Pin>, time: f64) {
        self.presentation.apply(pins, time);
        self.missing.clear();
        self.is_animating = self.presentation.is_animating();
        if self.presentation.is_empty() {
            // No frame updates a map without pins.
            self.pin_count = 0;
            self.hits.clear();
        }
    }

    /// Takes the settings: a look that changed is made again, and the atlases with it.
    pub fn set_settings(&mut self, settings: &PinSettings, fade_seconds: [f64; 2]) -> Result<(), VulkanError> {
        if *settings == self.look.settings && fade_seconds == self.look.fade_seconds {
            return Ok(());
        }
        self.look = Look::new(&self.device, settings, fade_seconds, self.pixels_per_point, self.images.as_ref())?;
        (self.cells, self.badge_cells) = Self::cells(&self.look);
        (self.pages, self.page_count, self.badge_page, self.group) = (None, 0, None, None);
        self.missing.clear();
        self.solver.reset();
        Ok(())
    }

    pub fn has_pins(&self) -> bool {
        !self.presentation.is_empty()
    }

    /// Whether a pin moves, breathes, fades, is pushed or waits for its picture: the frames keep coming.
    pub fn is_animating(&self) -> bool {
        self.is_animating
    }

    /// The pins the last frame drew.
    pub fn drawn_count(&self) -> u32 {
        self.pin_count
    }

    /// The pin the last frame drew at a point, device pixels from the top left: the topmost one.
    pub fn pin_at(&self, x: f64, y: f64, draw_height: u32) -> Option<u64> {
        let (x, y) = (x as f32, draw_height as f32 - y as f32);
        self.hits.iter().rev().find(|hit| x >= hit.minimum[0] && x < hit.maximum[0] && y >= hit.minimum[1] && y < hit.maximum[1]).map(|hit| hit.id)
    }

    /// A picture's rows, the bottom one first, as the atlas keeps them.
    fn flipped(texels: &[u8], side: u32) -> Vec<u8> {
        texels.chunks_exact(side as usize * 4).rev().flatten().copied().collect()
    }

    /// Draws a picture into its cell. False for one the host does not have.
    fn draw_picture(&mut self, picture: u64, slot: Slot) -> Result<bool, VulkanError> {
        let size = self.cells.cell_size();
        let Some(texels) = self.images.picture(picture, size).filter(|texels| texels.len() == (size * size * 4) as usize) else { return Ok(false) };
        let pages = self.pages.as_ref().expect("made before a picture is drawn");
        pages.write_layer("pin picture", slot.page, [slot.x * size, slot.y * size], [size, size], &Self::flipped(&texels, size))?;
        Ok(true)
    }

    /// The cell of a picture, drawn into it now if it has none and the
    /// frame may still draw one. `None` for a pin that is not drawn this frame.
    fn picture_slot(&mut self, picture: u64, budget: &mut usize, is_waiting: &mut bool) -> Result<Option<Slot>, VulkanError> {
        if let Some(slot) = self.cells.slot(picture) {
            return Ok(Some(slot));
        }
        if self.missing.contains(&picture) {
            return Ok(None);
        }
        if *budget == 0 {
            *is_waiting = true;
            return Ok(None);
        }
        // No cell means the frame's pictures fill the atlas: more frames would not help.
        let Some(slot) = self.cells.take(picture) else { return Ok(None) };
        if slot.page >= self.page_count {
            self.grow_pages(slot.page + 1, picture)?;
        }
        if !self.draw_picture(picture, slot)? {
            self.cells.give_back(picture);
            self.missing.insert(picture);
            return Ok(None);
        }
        *budget -= 1;
        Ok(Some(slot))
    }

    /// Makes the atlas again with room for `needed` pages, and draws the
    /// pictures it held into it: all but `but`, which its caller draws.
    fn grow_pages(&mut self, needed: u32, but: u64) -> Result<(), VulkanError> {
        let limit = self.cells.pages_max().min(self.device.limits.max_image_array_layers);
        let count = needed.max(self.page_count * 2).min(limit.max(needed));
        let side = self.cells.page_size();
        self.pages = Some(Image::sampled_layers(&self.device, "pin atlas", vk::Format::R8G8B8A8_UNORM, side, side, count)?);
        self.page_count = count;
        self.group = None;
        let held: Vec<(u64, Slot)> = self.cells.pictures().filter(|&(picture, _)| picture != but).collect();
        for (picture, slot) in held {
            if !self.draw_picture(picture, slot)? {
                self.cells.give_back(picture);
            }
        }
        Ok(())
    }

    /// The cell of a counter, drawn now if it has none.
    fn badge_rect(&mut self, count: u32) -> Result<Option<[f32; 4]>, VulkanError> {
        let (key, text) = badges::cell(count);
        if let Some(slot) = self.badge_cells.slot(u64::from(key)) {
            return Ok(Some(self.badge_cells.uv_rect(slot)));
        }
        let Some(slot) = self.badge_cells.take(u64::from(key)) else { return Ok(None) };
        let size = self.badge_cells.cell_size();
        let Some(texels) = self.images.count_badge(&text, size).filter(|texels| texels.len() == (size * size * 4) as usize) else {
            self.badge_cells.give_back(u64::from(key));
            return Ok(None);
        };
        if self.badge_page.is_none() {
            let side = self.badge_cells.page_size();
            self.badge_page = Some(Image::sampled(&self.device, "pin counters", vk::Format::R8G8B8A8_UNORM, side, side, None)?);
            self.group = None;
        }
        self.badge_page.as_ref().expect("made above").write("pin counter", [slot.x * size, slot.y * size], [size, size], &Self::flipped(&texels, size))?;
        Ok(Some(self.badge_cells.uv_rect(slot)))
    }

    /// The frame's pins on the screen, faded, in the order they came.
    fn project(&mut self, context: &FrameContext) {
        self.presentation.presented(context.time_seconds, &mut self.presented);
        self.projected.clear();
        let projection = ScreenProjection::new(context);
        let (width, height) = (context.draw_width as f32, context.draw_height as f32);
        // The cull margin: the farthest a pin is pushed plus twice its size (the body, the flower's ring, the cone to its place).
        let cull_margin = (self.look.parameters.max_offset_px + self.look.parameters.pin_size_px * 2.0) as f32;
        for presented in &self.presented {
            let Some((position, alpha)) = projection.project(&presented.basis) else { continue };
            let margin = cull_margin * self.presentation.pin(presented.index).screen_size_scale.max(1.0);
            if position[0] < -margin || position[0] > width + margin || position[1] < -margin || position[1] > height + margin {
                continue;
            }
            self.projected.push(Projected { presented: *presented, position, alpha });
        }
        let pins: Vec<(u64, f32)> = self.projected.iter().map(|projected| (self.presentation.pin(projected.presented.index).id, projected.alpha)).collect();
        let [fade_in, fade_out] = self.look.fade_seconds;
        self.fades.resolve(&pins, context.time_seconds, fade_in, fade_out, &mut self.alphas);
        let mut alphas = self.alphas.iter();
        self.projected.retain_mut(|projected| match alphas.next().copied().flatten() {
            Some(alpha) => {
                projected.alpha = alpha;
                true
            }
            None => false,
        });
    }

    /// Where each projected pin is drawn: pushed apart by the solver, or where it stands.
    fn lay_out(&mut self, time: f64) -> bool {
        self.items.clear();
        if !self.look.settings.spreads_apart {
            let mut order: Vec<usize> = (0..self.projected.len()).collect();
            order.sort_by_key(|&index| self.projected[index].presented.draw_order);
            self.items.extend(order.into_iter().map(|index| Item { projected: index, position: self.projected[index].position, alpha: self.projected[index].alpha, display_scale: 1.0, morph: 0.0 }));
            return false;
        }
        self.input.clear();
        for projected in &self.projected {
            let pin = self.presentation.pin(projected.presented.index);
            let flags = if pin.is_selected { FLAG_SELECTED } else { 0 } | if pin.is_event { FLAG_EVENT } else { 0 };
            self.input.extend_from_slice(&[
                pin.id as f64,
                f64::from(projected.position[0]),
                f64::from(projected.position[1]),
                f64::from(projected.alpha),
                projected.presented.basis.normalized_world_x,
                projected.presented.basis.mercator_y,
                f64::from(pin.screen_size_scale),
                f64::from(pin.draw_priority),
                f64::from(projected.presented.draw_order),
                f64::from(flags),
            ]);
        }
        debug_assert_eq!(self.input.len(), self.projected.len() * PIN_INPUT_STRIDE);
        let output = self.solver.solve_frame(&self.input, &self.look.parameters, time);
        for index in 0..output.item_count() {
            let item = output.item(index);
            self.items.push(Item { projected: item[0] as usize, position: [item[1] as f32, item[2] as f32], alpha: item[3] as f32, display_scale: item[4] as f32, morph: item[5] as f32 });
        }
        output.has_active_animations()
    }

    /// The frame's records and what a tap finds, from the layout.
    fn record(&mut self) -> Result<bool, VulkanError> {
        self.records.clear();
        self.hits.clear();
        (self.has_beams, self.has_badges) = (false, false);
        if self.items.is_empty() {
            return Ok(false);
        }
        if self.pages.is_none() {
            self.grow_pages(1, u64::MAX)?;
        }
        self.cells.begin_frame();
        self.badge_cells.begin_frame();
        let (mut budget, mut is_waiting) = (UPLOADS_PER_FRAME, false);
        let (size, origin) = (self.look.style.size_px, self.look.style.quad_origin_px());
        for index in 0..self.items.len() {
            let Item { projected, position, alpha, display_scale, morph } = self.items[index];
            let anchor = self.projected[projected].position;
            let squash = self.projected[projected].presented.squash_scale;
            let pin = self.presentation.pin(self.projected[projected].presented.index).clone();
            let Some(slot) = self.picture_slot(pin.image, &mut budget, &mut is_waiting)? else { continue };
            // Only a pin standing on its place has a counter: on a pushed circle it fades out with the morph.
            let content_alpha = collision::badge_content_alpha(f64::from(display_scale)) as f32 * (1.0 - morph);
            let badge = if pin.count > 0 && content_alpha > 0.0 { self.badge_rect(pin.count)? } else { None };

            let start = self.records.len();
            self.records.resize(start + RECORD_BYTES, 0);
            let bytes = &mut self.records[start..];
            let scale = pin.screen_size_scale * display_scale;
            put(bytes, record::POSITION, &position);
            put(bytes, record::VISIBILITY_ALPHA, &[alpha]);
            put_u32(bytes, record::VISIBLE, 1);
            put(bytes, record::UV_RECT, &self.cells.uv_rect(slot));
            put(bytes, record::BORDER_COLOR, &pin.border_color.unwrap_or(self.look.settings.border_color));
            put(bytes, record::SQUASH_SCALE, &[squash[0] * scale, squash[1] * scale]);
            put_u32(bytes, record::ATLAS_INDEX, slot.page);
            put_u32(bytes, record::FLAGS, u32::from(pin.is_selected));
            put(bytes, record::MORPH, &[morph]);
            put(bytes, record::SCREEN_SIZE_SCALE, &[pin.screen_size_scale]);
            if let Some(rect) = badge {
                put(bytes, record::BADGE_UV_RECT, &rect);
                put_u32(bytes, record::BADGE_FLAGS, 1);
                put(bytes, record::BADGE_CONTENT_ALPHA, &[content_alpha]);
                self.has_badges = true;
            }
            // The cone runs from the true place to the pushed circle, and fades with the pin.
            let offset = [position[0] - anchor[0], position[1] - anchor[1]];
            put(bytes, record::BEAM_ANCHOR, &anchor);
            put_u32(bytes, record::BEAM_ANCHOR_VISIBLE, 1);
            put(bytes, record::BEAM_ANCHOR_ALPHA, &[alpha]);
            put(bytes, record::BEAM_OFFSET, &offset);
            put(bytes, record::BEAM_SCALE, &[scale]);
            self.has_beams |= offset[0].hypot(offset[1]) > DISPLACED_START_PX;

            if alpha > ACTIVE_ALPHA_THRESHOLD {
                let shown = display_scale.max(0.0);
                let minimum = [position[0] + origin[0] * shown, position[1] + origin[1] * shown];
                self.hits.push(Hit { id: pin.id, minimum, maximum: [minimum[0] + size * shown, minimum[1] + size * shown] });
            }
        }
        Ok(is_waiting)
    }
}

impl RenderSubsystem for PinsSubsystem {
    fn name(&self) -> &'static str {
        "pins"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::Pins]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        self.pin_count = 0;
        if self.presentation.is_empty() {
            self.hits.clear();
            self.is_animating = false;
            return Ok(());
        }
        self.project(context);
        let is_pushing = self.lay_out(context.time_seconds);
        let is_waiting = self.record()?;
        self.is_animating = self.presentation.is_animating() || self.fades.is_animating() || is_pushing || is_waiting;
        self.pin_count = (self.records.len() / RECORD_BYTES) as u32;
        if self.pin_count == 0 {
            return Ok(());
        }
        if self.records.len() as u64 > self.record_buffer.size() {
            self.record_buffer = Self::make_record_buffer(&self.device, (self.pin_count as usize).next_power_of_two())?;
            self.group = None;
        }
        if self.group.is_none() {
            let pages = self.pages.as_ref().unwrap_or(&self.empty_pages);
            let badges = self.badge_page.as_ref().unwrap_or(&self.empty_badges);
            let resources = [Resource::Buffer(&self.frame_buffer), Resource::Buffer(&self.record_buffer), Resource::Image(pages), Resource::Image(&self.look.shape), Resource::Sampler(&self.sampler), Resource::Image(badges)];
            self.group = Some(Group::new(&self.layout, "pins", &resources)?);
        }
        let mut uniform = self.look.constants;
        let screen: Vec<f32> = context.view.camera.screen.iter().map(|&value| value as f32).collect();
        put(&mut uniform, 0, &screen);
        frame.write(&self.frame_buffer, 0, &uniform);
        frame.write(&self.record_buffer, 0, &self.records);
        Ok(())
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.pins_enabled = self.pin_count > 0;
    }

    fn encode(&self, _layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        let Some(group) = &self.group else { return };
        let draws = [(0, self.has_beams), (1, true), (2, self.has_badges)];
        for (pipeline, _) in draws.into_iter().filter(|&(_, is_drawn)| is_drawn) {
            pass.set_pipeline(&self.pipelines[pipeline]);
            pass.set_group(0, group);
            pass.draw(0..6, 0..self.pin_count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::density_scale;

    #[test]
    fn a_pin_keeps_its_points_on_any_display() {
        // The reference display draws the settings' pixels as they are.
        assert_eq!(density_scale(2.0), 1.0);
        // A denser one draws them larger, a coarser one smaller, as the labels.
        assert_eq!(density_scale(3.0), 1.5);
        assert_eq!(density_scale(1.25), 0.625);
    }
}
