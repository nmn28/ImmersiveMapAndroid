// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's frame, shaped as the web's `render/frame-engine.ts` (the Swift
//! `RenderFrameEngine`): each subsystem updates, says what it has to draw,
//! encodes its GPU work, then draws the layers it owns into the pass that
//! hosts them, in the plan's order (`render_layer`).
//!
//! The web's passes are the shadow map's casters, the ground's shadow mask,
//! the world, the scene depth's resolve, the post-processing and the
//! overlay. This port has the world and the overlay so far, the two halves
//! of one render pass (`vulkan::passes`): the others come with the
//! subsystems that draw into them. The world draws over a depth and a
//! stencil, the overlay over a depth of its own (the labels' halo
//! ordering), and neither leaves the GPU. The road names hidden behind the
//! buildings read the world's depth where the world left it
//! (`FrameContext::scene_depth`).

use map_frame::view::View;

use crate::render_layer::{RenderLayer, RenderPassAvailability, pass_layers};
use crate::vulkan::passes::{FramePass, Targets};
use crate::vulkan::{Device, Frame, Image, Pass, VulkanError};

/// The style's base colours (`BaseColors`) as a frame draws them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameBaseColors {
    pub map: [f32; 4],
    pub north_cap: [f32; 4],
    pub south_cap: [f32; 4],
}

impl FrameBaseColors {
    pub fn resolve(colors: &map_style::style::BaseColors, camera_zoom: f64) -> FrameBaseColors {
        FrameBaseColors { map: colors.map.value(camera_zoom), north_cap: colors.north_cap.value(camera_zoom), south_cap: colors.south_cap.value(camera_zoom) }
    }
}

/// What every subsystem reads of a frame.
pub struct FrameContext<'a> {
    pub frame_number: u64,
    /// The drawable's size, in device pixels.
    pub draw_width: u32,
    pub draw_height: u32,
    pub pixels_per_point: f64,
    /// The camera's planning zoom, the one tiles and style fades answer.
    pub planning_zoom: f64,
    /// The camera's zoom followed over a few frames (`AnimatedZoom`): what the air is dressed by.
    pub animated_zoom: f64,
    /// The frame's view of the shared core: presentation, render camera, coverage.
    pub view: &'a View<'a>,
    /// The projection-view the GPU draws with, its depth in the GPU's range.
    pub projection_view: [f32; 16],
    /// How far the globe's look has been handed over to the plane's
    /// (`PresentationSettings::air_handover` at the geometry's transition).
    pub globe_handover: f64,
    /// The colours of the style's palette as this frame draws them, RGBA a
    /// colour, in the palette's order (`Palette::resolve_frame` at the
    /// planning zoom): what the tiles' shaders read by place and the labels'
    /// records are filled from.
    pub palette: &'a [f32],
    /// What of the map no tile paints, at the planning zoom as the palette.
    pub base_colors: FrameBaseColors,
    /// The frame's clock, seconds: what animates without the camera, such as the stars' twinkle.
    pub time_seconds: f64,
    /// The fog on the flat map's ground, which what stands on it draws with.
    pub ground_fog: crate::ground_fog::GroundFogUniform,
    /// The fog the buildings draw with: the ground's, or none where it does not veil them (`GroundFogSettings::veils_buildings`).
    pub building_fog: crate::ground_fog::GroundFogUniform,
    /// The world's depth, which the overlay may read at its own pixels.
    pub scene_depth: &'a Image,
    /// Whether the road names hide behind what the world drew nearer.
    pub hides_road_names: bool,
    /// The light's windows of a frame with shadows, before the gate: they
    /// are drawn when something casts (`RenderPassAvailability::shadow_casters`).
    pub shadows: Option<&'a crate::shadows::ShadowFrame>,
    /// The windows' depths as the shaders compare with them, and the
    /// ground's shadow mask: one texel each in a map that has had no shadows.
    pub shadow_map: &'a Image,
    pub shadow_mask: &'a Image,
    /// The ground relief as the labels and the layers read it, `None`
    /// without the relief. The flat tiles settle it before the frame is
    /// drawn and add the terrain of their placements as they plan, so what
    /// draws after them reads all of it (`GroundHeights`).
    pub ground: Option<&'a crate::relief::lifts::SharedGroundHeights>,
}

/// A feature's drawing, the web's `RenderSubsystem`.
pub trait RenderSubsystem {
    fn name(&self) -> &'static str;
    /// The layers it draws.
    fn layers(&self) -> &'static [RenderLayer];
    /// The frame's CPU work, and what the GPU reads of it written to the
    /// frame's copies, before anything is recorded.
    fn update(&mut self, _context: &FrameContext, _frame: &Frame) -> Result<(), VulkanError> {
        Ok(())
    }
    /// After `update`: what the subsystem's content turns on in the frame's
    /// passes, such as the tile grid's layer when there are tiles.
    fn contribute_availability(&self, _availability: &mut RenderPassAvailability) {}
    /// Draws, before the frame's passes, what they read of images of its
    /// own, in passes of its own. Recorded only for a frame that is drawn.
    fn prepare(&self, _device: &Device, _frame: &Frame, _context: &FrameContext) {}
    /// Draws one of its layers into the half of the pass that hosts it.
    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, context: &FrameContext);
}

/// The layers a frame draws: whether the shadows' passes, then the world's and the overlay's.
pub struct FrameLayers {
    pub shadows: bool,
    /// The light's windows whose maps the frame draws anew.
    pub shadow_windows: [bool; 2],
    pub world: Vec<RenderLayer>,
    pub overlay: Vec<RenderLayer>,
}

/// Updates the subsystems and says which layers the frame draws, the
/// world's and the overlay's, over what the frame has before them.
pub fn update(base: RenderPassAvailability, context: &FrameContext, frame: &Frame, subsystems: &mut [&mut dyn RenderSubsystem]) -> Result<FrameLayers, VulkanError> {
    for subsystem in subsystems.iter_mut() {
        subsystem.update(context, frame)?;
    }
    let mut availability = base;
    for subsystem in subsystems.iter() {
        subsystem.contribute_availability(&mut availability);
    }
    let (world, overlay) = pass_layers(&availability);
    Ok(FrameLayers { shadows: availability.shadow_casters && context.shadows.is_some(), shadow_windows: availability.shadow_windows, world, overlay })
}

/// The picture a frame draws.
pub struct Picture<'a> {
    pub pass: &'a FramePass,
    pub targets: &'a Targets,
    /// Its place among the targets' pictures.
    pub index: usize,
    pub clear_color: [f32; 4],
    /// What the shadows' passes draw into.
    pub shadows: &'a crate::shadow_pass::ShadowTargets,
}

/// Records the frame's passes: the shadows' where the frame has them (what
/// casts into each window of the light, then the ground's mask), and the
/// frame's own, the world's layers, then the overlay's.
pub fn draw(device: &Device, frame: &Frame, picture: &Picture, layers: &FrameLayers, context: &FrameContext, subsystems: &[&mut dyn RenderSubsystem]) {
    let encode = |layers: &[RenderLayer], pass: &mut Pass<'_>| {
        for &layer in layers {
            for subsystem in subsystems.iter().filter(|subsystem| subsystem.layers().contains(&layer)) {
                subsystem.encode(layer, pass, context);
            }
        }
    };
    for subsystem in subsystems {
        subsystem.prepare(device, frame, context);
    }
    if layers.shadows {
        let targets = picture.shadows;
        // A window whose map holds what the frame reads is not drawn again.
        let windows = [RenderLayer::ShadowCasters, RenderLayer::FarShadowCasters];
        for (window, layer) in windows.into_iter().enumerate().filter(|(window, _)| layers.shadow_windows[*window]) {
            let mut pass = Pass::begin_side(device, frame, targets.caster_pass(), targets.map_targets(), window, [0.0; 4]);
            encode(&[layer], &mut pass);
        }
        // Lit where the mask's triangle leaves a pixel, which it does nowhere.
        let mut pass = Pass::begin_side(device, frame, targets.mask_pass(), targets.mask_targets(), 0, [1.0; 4]);
        encode(&[RenderLayer::GroundShadowMask], &mut pass);
    }
    let mut pass = Pass::begin(device, frame, picture.pass, picture.targets, picture.index, picture.clear_color);
    encode(&layers.world, &mut pass);
    pass.begin_overlay();
    encode(&layers.overlay, &mut pass);
}
