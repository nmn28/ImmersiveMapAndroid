// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The shadows' passes, drawn before the world's: what casts into the
//! light's two windows (the shadow map, a layer a window), then how much
//! light is left on the ground at each pixel (the ground's shadow mask).
//! The web's `shadows/shadow-gpu-resources.ts` and
//! `ground-shadow-mask-subsystem.ts`, the Swift `ShadowSharedResources`.
//!
//! The ground of the flat map lies on one plane, so its shadow is told by
//! the pixel alone: the mask is drawn once a frame, at two fifths of the
//! screen a side, and every layer of the ground reads it with one tap. The
//! trees lay their shadows over it (`tiles/trees.rs`). What stands on the
//! ground compares with the map itself.
//!
//! Each window is drawn whole in every frame that has shadows, by a pass of
//! its own into its layer.

use std::sync::Arc;

use ash::vk;

use crate::frame::{FrameContext, RenderSubsystem};
use crate::render_layer::RenderLayer;
use crate::vulkan::image::{SHADOW_MAP_FORMAT, SHADOW_MASK_FORMAT};
use crate::vulkan::passes::{FramePass, SideTargets, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// The mask's side as a share of the screen's (`GroundShadowMask.resolutionScale`,
/// mirrored by `kGroundShadowMaskScale` in ground-shadow-receiver.wgsl).
const MASK_SCALE: f64 = 0.4;
/// The bytes of the mask pass's uniform (`GroundShadowMaskUniform`).
const MASK_UNIFORM_BYTES: u64 = 80;

/// The passes and what they draw into.
pub struct ShadowTargets {
    device: Arc<Device>,
    caster_pass: FramePass,
    mask_pass: FramePass,
    /// The light's windows and the ground's mask: one texel each until a frame has shadows.
    map: SideTargets,
    mask: SideTargets,
}

impl ShadowTargets {
    pub fn new(device: &Arc<Device>) -> Result<ShadowTargets, VulkanError> {
        let caster_pass = FramePass::side(device, "the shadow casters' pass", SHADOW_MAP_FORMAT)?;
        let mask_pass = FramePass::side(device, "the ground shadow mask's pass", SHADOW_MASK_FORMAT)?;
        let map = SideTargets::new(device, &caster_pass, &Image::shadow_map(device, 1)?)?;
        let mask = SideTargets::new(device, &mask_pass, &Image::shadow_mask(device, 1, 1)?)?;
        Ok(ShadowTargets { device: device.clone(), caster_pass, mask_pass, map, mask })
    }

    /// The pass the casters' pipelines are built for, and the mask's.
    pub fn caster_pass(&self) -> &FramePass {
        &self.caster_pass
    }

    pub fn mask_pass(&self) -> &FramePass {
        &self.mask_pass
    }

    /// The light's windows as the shaders compare with them, and the mask as the ground reads it.
    pub fn map(&self) -> &Image {
        self.map.image()
    }

    pub fn mask(&self) -> &Image {
        self.mask.image()
    }

    pub(crate) fn map_targets(&self) -> &SideTargets {
        &self.map
    }

    pub(crate) fn mask_targets(&self) -> &SideTargets {
        &self.mask
    }

    /// Makes what a frame with shadows draws into: windows of `resolution`
    /// texels a side and a mask for a screen of `draw_size`. What was there
    /// goes when no frame reads it any more.
    pub fn prepare(&mut self, resolution: u32, draw_size: (u32, u32)) -> Result<(), VulkanError> {
        if self.map.width != resolution {
            self.map = SideTargets::new(&self.device, &self.caster_pass, &Image::shadow_map(&self.device, resolution)?)?;
        }
        let side = |pixels: u32| ((f64::from(pixels) * MASK_SCALE).ceil() as u32).max(1);
        let (width, height) = (side(draw_size.0), side(draw_size.1));
        if (self.mask.width, self.mask.height) != (width, height) {
            self.mask = SideTargets::new(&self.device, &self.mask_pass, &Image::shadow_mask(&self.device, width, height)?)?;
        }
        Ok(())
    }
}

/// The ground's shadow mask: one triangle over its picture, which meets
/// each pixel's ray with the ground and compares there with the windows.
pub struct GroundShadowMaskSubsystem {
    pipeline: Pipeline,
    layout: GroupLayout,
    uniform: Buffer,
    /// The frame's `Shadow`, which the tiles write (`FlatTilesSubsystem::shadow_uniform`).
    shadow: Buffer,
    sampler: Sampler,
    /// The group, with the map it reads.
    group: Option<(Image, Group)>,
}

impl GroundShadowMaskSubsystem {
    pub fn new(device: &Arc<Device>, targets: &ShadowTargets, shadow: Buffer) -> Result<GroundShadowMaskSubsystem, VulkanError> {
        let shader = Shader::new("ground shadow mask", &map_shaders::module("shadows/shaders/ground-shadow-mask.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
        let layout = GroupLayout::new(device, "ground shadow mask", &[Binding::Uniform, Binding::Uniform, Binding::Image, Binding::Sampler])?;
        let pipeline = Pipeline::new(
            device,
            targets.mask_pass(),
            &PipelineDescription {
                name: "ground shadow mask",
                shader: &shader,
                constants: &[],
                vertex: "groundShadowMaskVertex",
                fragment: "groundShadowMaskFragment",
                groups: &[&layout],
                buffers: &[],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                // The pass has no depth.
                depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                stencil: None,
                color: Color::Replaced,
                subpass: Subpass::World,
            },
        )?;
        let uniform = Buffer::per_frame(device, "ground shadow mask", vk::BufferUsageFlags::UNIFORM_BUFFER, MASK_UNIFORM_BYTES)?;
        Ok(GroundShadowMaskSubsystem { pipeline, layout, uniform, shadow, sampler: Sampler::comparison(device)?, group: None })
    }
}

impl RenderSubsystem for GroundShadowMaskSubsystem {
    fn name(&self) -> &'static str {
        "ground shadow mask"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::GroundShadowMask]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        if context.shadows.is_none() {
            return Ok(());
        }
        // The camera's matrix as the CPU has it: a pixel's ray is the same whatever the depth's range.
        let Some(inverse) = map_geo::matrix::inverted(&context.view.camera.projection_view) else { return Ok(()) };
        let mut bytes = [0u8; MASK_UNIFORM_BYTES as usize];
        let size = [f64::from(context.shadow_mask.width()), f64::from(context.shadow_mask.height())];
        for (chunk, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(inverse.iter().chain(&size)) {
            chunk.copy_from_slice(&(*value as f32).to_ne_bytes());
        }
        frame.write(&self.uniform, 0, &bytes);
        if self.group.as_ref().is_none_or(|(map, _)| map.raw() != context.shadow_map.raw()) {
            let group = Group::new(&self.layout, "ground shadow mask", &[Resource::Buffer(&self.uniform), Resource::Buffer(&self.shadow), Resource::Image(context.shadow_map), Resource::Sampler(&self.sampler)])?;
            self.group = Some((context.shadow_map.clone(), group));
        }
        Ok(())
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        let (RenderLayer::GroundShadowMask, Some((_, group))) = (layer, &self.group) else { return };
        pass.set_pipeline(&self.pipeline);
        pass.set_group(0, group);
        pass.draw(0..3, 0..1);
    }
}
