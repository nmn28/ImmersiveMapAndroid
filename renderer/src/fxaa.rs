// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! FXAA over the finished frame (`postProcessing.fxaaEnabled`), the port of
//! the Swift `PostProcessingPipeline` and the web's post-processing pass.
//!
//! With it the frame is drawn into a picture of the engine's own in place
//! of the screen's, and a last pass carries it onto the screen's, each
//! pixel smoothed along the edge it lies on (`fxaa.wgsl`). It costs that
//! picture and a pass over every pixel, so it is off in the engine's style
//! files: the map's own lines are smoothed where they are drawn. A map
//! without it has neither the picture nor the pass.
//!
//! The frame lies in its picture turned as it does in the screen's, so the
//! last pass copies pixel to pixel and turns nothing.

use std::sync::Arc;

use ash::vk;

use crate::vulkan::passes::{FramePass, LastTargets, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

pub struct Fxaa {
    pass: FramePass,
    pipeline: Pipeline,
    layout: GroupLayout,
    sampler: Sampler,
    /// The frame as it was drawn, the pictures it is carried onto, and what reads the one for the others.
    scene: Image,
    targets: LastTargets,
    group: Group,
}

impl Fxaa {
    /// The pass onto pictures of `format`, `size` each, left in `left_in`.
    pub fn new(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout, size: (u32, u32), pictures: &[vk::ImageView]) -> Result<Fxaa, VulkanError> {
        let pass = FramePass::last(device, format, left_in)?;
        let shader = Shader::new("fxaa", map_shaders::source("render/post-processing/shaders/fxaa.wgsl").expect("map-shaders has the FXAA shader"))?;
        let layout = GroupLayout::new(device, "fxaa", &[Binding::Image, Binding::Sampler])?;
        let pipeline = Pipeline::new(
            device,
            &pass,
            &PipelineDescription {
                name: "fxaa",
                shader: &shader,
                constants: &[],
                vertex: "postProcessingVertex",
                fragment: "fxaaFragment",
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
        let sampler = Sampler::linear(device)?;
        let (scene, targets, group) = Fxaa::pictures(device, &pass, &layout, &sampler, format, size, pictures)?;
        Ok(Fxaa { pass, pipeline, layout, sampler, scene, targets, group })
    }

    fn pictures(device: &Arc<Device>, pass: &FramePass, layout: &GroupLayout, sampler: &Sampler, format: vk::Format, (width, height): (u32, u32), pictures: &[vk::ImageView]) -> Result<(Image, LastTargets, Group), VulkanError> {
        let scene = Image::scene(device, format, width, height)?;
        let targets = LastTargets::new(device, pass, (width, height), pictures)?;
        let group = Group::new(layout, "fxaa", &[Resource::Image(&scene), Resource::Sampler(sampler)])?;
        Ok((scene, targets, group))
    }

    /// The pictures changed, their size with them.
    pub fn resize(&mut self, device: &Arc<Device>, format: vk::Format, size: (u32, u32), pictures: &[vk::ImageView]) -> Result<(), VulkanError> {
        (self.scene, self.targets, self.group) = Fxaa::pictures(device, &self.pass, &self.layout, &self.sampler, format, size, pictures)?;
        Ok(())
    }

    /// The picture the frame's own pass draws into.
    pub fn scene(&self) -> &Image {
        &self.scene
    }

    /// Records the last pass, onto the picture at `index`. After the frame's own.
    pub fn draw(&self, device: &Device, frame: &Frame, index: usize) {
        let mut pass = Pass::begin_last(device, frame, &self.pass, &self.targets, index);
        pass.set_pipeline(&self.pipeline);
        pass.set_group(0, &self.group);
        pass.draw(0..3, 0..1);
    }
}
