// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The coverage drawn as it is, each tile a square coloured by its zoom,
//! in the overlay's debug layer, over everything: the bands the map is
//! drawn in, to look at. The grid of tiles an app's user picks on is `tile_grid`.

use std::sync::Arc;

use ash::vk;

use crate::frame::{FrameContext, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Pass, Pipeline, PipelineDescription, Resource, VulkanError};

const SHADER: &str = include_str!("coverage_grid.wgsl");
/// Floats per tile instance: the origin's x and y, the size, then the colour.
const INSTANCE_FLOATS: usize = 7;

/// The colour a tile of a zoom is drawn in: a hue a zoom, so the bands of the coverage read apart.
fn zoom_color(zoom: i32) -> [f32; 4] {
    let hue = (zoom as f32 * 0.137).fract() * 6.0;
    let channel = |offset: f32| {
        let k = (offset + hue) % 6.0;
        0.92 - 0.3 * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    [channel(5.0), channel(3.0), channel(1.0), 1.0]
}

pub struct CoverageGridSubsystem {
    device: Arc<Device>,
    pipeline: Pipeline,
    frame_buffer: Buffer,
    group: Group,
    instance_buffer: Buffer,
    instances: Vec<f32>,
    /// The tiles of the last frame's coverage.
    tiles: usize,
}

impl CoverageGridSubsystem {
    pub fn new(device: &Arc<Device>, pass: &FramePass) -> Result<CoverageGridSubsystem, VulkanError> {
        let shader = Shader::new("coverage grid", SHADER)?;
        let layout = GroupLayout::new(device, "coverage grid", &[Binding::Uniform])?;
        let pipeline = Pipeline::new(
            device,
            pass,
            &PipelineDescription {
                name: "coverage grid",
                shader: &shader,
                constants: &[],
                vertex: "vertex",
                fragment: "fragment",
                groups: &[&layout],
                buffers: &[VertexBuffer { stride: (INSTANCE_FLOATS * 4) as u32, is_per_instance: true, attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0), (1, vk::Format::R32G32B32A32_SFLOAT, 12)] }],
                topology: vk::PrimitiveTopology::TRIANGLE_STRIP,
                cull: Cull::None,
                // Neither tested nor written: the squares are drawn in order, finer over coarser.
                depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                stencil: None,
                color: Color::Replaced,
                subpass: Subpass::Overlay,
            },
        )?;
        let frame_buffer = Buffer::per_frame(device, "coverage grid frame", vk::BufferUsageFlags::UNIFORM_BUFFER, 64)?;
        let group = Group::new(&layout, "coverage grid frame", &[Resource::Buffer(&frame_buffer)])?;
        let instance_buffer = Self::make_instance_buffer(device, 256)?;
        Ok(CoverageGridSubsystem { device: device.clone(), pipeline, frame_buffer, group, instance_buffer, instances: Vec::new(), tiles: 0 })
    }

    fn make_instance_buffer(device: &Arc<Device>, capacity: usize) -> Result<Buffer, VulkanError> {
        Buffer::per_frame(device, "coverage grid tiles", vk::BufferUsageFlags::VERTEX_BUFFER, (capacity * INSTANCE_FLOATS * 4) as u64)
    }
}

impl RenderSubsystem for CoverageGridSubsystem {
    fn name(&self) -> &'static str {
        "coverage grid"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::DebugOverlay]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        let view = context.view;
        // The targets come finest first: drawn in reverse, a finer tile covers the coarser one under it.
        self.instances.clear();
        for target in view.content.targets.iter().rev() {
            let tile = target.tile;
            let origin = view.presentation.flat.tile_origin_and_size(tile.x, tile.y, tile.z, tile.wrap);
            self.instances.extend_from_slice(&[origin[0] as f32, origin[1] as f32, origin[2] as f32]);
            self.instances.extend_from_slice(&zoom_color(tile.z));
        }
        self.tiles = view.content.targets.len();
        if self.tiles == 0 {
            return Ok(());
        }
        if (self.instances.len() * 4) as u64 > self.instance_buffer.size() {
            self.instance_buffer = Self::make_instance_buffer(&self.device, self.tiles.next_power_of_two())?;
        }
        let mut uniform = [0u8; 64];
        for (bytes, value) in uniform.as_chunks_mut::<4>().0.iter_mut().zip(context.projection_view) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        frame.write(&self.frame_buffer, 0, &uniform);
        let bytes: Vec<u8> = self.instances.iter().flat_map(|value| value.to_le_bytes()).collect();
        frame.write(&self.instance_buffer, 0, &bytes);
        Ok(())
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.debug_overlay_enabled = self.tiles > 0;
    }

    fn encode(&self, _layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        pass.set_pipeline(&self.pipeline);
        pass.set_group(0, &self.group);
        pass.set_vertex_buffer(0, &self.instance_buffer, 0);
        pass.draw(0..4, 0..self.tiles as u32);
    }
}
