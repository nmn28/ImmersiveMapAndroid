// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The frame's pass as the subsystems draw into it: a pipeline, its groups,
//! its buffers, the draws.

use std::ops::Range;

use ash::vk;

use super::buffer::Buffer;
use super::device::Device;
use super::group::Group;
use super::passes::{FramePass, LastTargets, ReflectionTargets, SideTargets, Targets};
use super::turn::Turn;
use super::pipeline::{Pipeline, TURN_RANGE};
use super::ring::Frame;

/// The groups a pipeline may read, the fewest Vulkan lets a device have.
const GROUPS: usize = 4;

/// The pass being recorded, the world's half first. It ends when it is dropped.
pub struct Pass<'a> {
    device: &'a Device,
    commands: vk::CommandBuffer,
    slot: usize,
    /// What the shaders are told of the picture's turn.
    turn: [f32; 8],
    layout: vk::PipelineLayout,
    /// How many groups the pipeline reads: one set past them is of a pipeline before it.
    group_count: usize,
    /// The group set at each index, with the offset of its moving uniform.
    groups: [Option<(vk::DescriptorSet, Option<u32>)>; GROUPS],
    /// The indices whose group is not bound under the pipeline's layout yet.
    unbound: [bool; GROUPS],
}

impl<'a> Pass<'a> {
    /// Begins the pass into a picture of `targets`, cleared to `clear`.
    pub fn begin(device: &'a Device, frame: &Frame, pass: &FramePass, targets: &Targets, picture: usize, clear: [f32; 4]) -> Pass<'a> {
        let far = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } };
        let color = vk::ClearValue { color: vk::ClearColorValue { float32: clear } };
        // The last two are a smooth world's: its samples and the first of its depth.
        Pass::record(device, frame, pass, targets.framebuffer(picture), (targets.width, targets.height), targets.turn, &[color, far, far, color, far])
    }

    /// Begins a pass beside the frame's into a layer of `targets`: its
    /// depths cleared to the farthest, or its colour to `clear`. The
    /// picture in it is upright whatever the screen's turn.
    pub fn begin_side(device: &'a Device, frame: &Frame, pass: &FramePass, targets: &SideTargets, layer: usize, clear: [f32; 4]) -> Pass<'a> {
        let value = if pass.has_color() { vk::ClearValue { color: vk::ClearColorValue { float32: clear } } } else { vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } } };
        // The second is unread but by a pass that draws into samples first.
        Pass::record(device, frame, pass, targets.framebuffer(layer), (targets.width, targets.height), Turn::None, &[value, value])
    }

    /// Begins the half-res water planar reflection pass (`FramePass::reflection`).
    pub fn begin_reflection(device: &'a Device, frame: &Frame, pass: &FramePass, targets: &ReflectionTargets) -> Pass<'a> {
        let color = vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } };
        let depth = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } };
        Pass::record(device, frame, pass, targets.framebuffer(), (targets.width, targets.height), Turn::None, &[color, depth])
    }

    /// Begins the last pass (`FramePass::last`) onto a picture of
    /// `targets`. What it reads lies turned as the picture does, so it turns nothing.
    pub fn begin_last(device: &'a Device, frame: &Frame, pass: &FramePass, targets: &LastTargets, picture: usize) -> Pass<'a> {
        // Never read: the pass clears nothing.
        let value = vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } };
        Pass::record(device, frame, pass, targets.framebuffer(picture), (targets.width, targets.height), Turn::None, &[value])
    }

    fn record(device: &'a Device, frame: &Frame, pass: &FramePass, framebuffer: vk::Framebuffer, (width, height): (u32, u32), turn: Turn, values: &[vk::ClearValue]) -> Pass<'a> {
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width, height } };
        let commands = frame.commands();
        let raw = device.raw();
        // Safety: the pass and the targets are live until the frame is done.
        unsafe {
            raw.cmd_begin_render_pass(commands, &vk::RenderPassBeginInfo::default().render_pass(pass.raw()).framebuffer(framebuffer).render_area(area).clear_values(values), vk::SubpassContents::INLINE);
            // Upside down, for the shaders' y goes up as on the web and in Metal.
            raw.cmd_set_viewport(commands, 0, &[vk::Viewport { x: 0.0, y: height as f32, width: width as f32, height: -(height as f32), min_depth: 0.0, max_depth: 1.0 }]);
            raw.cmd_set_scissor(commands, 0, &[area]);
        }
        Pass { device, commands, slot: frame.slot(), turn: turn.constants((width, height)), layout: vk::PipelineLayout::null(), group_count: 0, groups: [None; GROUPS], unbound: [false; GROUPS] }
    }

    /// Goes on to the overlay. What was bound stays the world's: the overlay binds its own.
    pub fn begin_overlay(&mut self) {
        // Safety: the pass is being recorded.
        unsafe { self.device.raw().cmd_next_subpass(self.commands, vk::SubpassContents::INLINE) };
    }

    pub fn set_pipeline(&mut self, pipeline: &Pipeline) {
        if self.layout == vk::PipelineLayout::null() {
            let turn: Vec<u8> = self.turn.iter().flat_map(|value| value.to_ne_bytes()).collect();
            // Every layout has this one range, so what is pushed once stays for the whole pass.
            // Safety: the pass is being recorded.
            unsafe { self.device.raw().cmd_push_constants(self.commands, pipeline.layout(), TURN_RANGE.stage_flags, TURN_RANGE.offset, &turn) };
        }
        if pipeline.layout() != self.layout {
            self.layout = pipeline.layout();
            self.group_count = pipeline.group_count();
            self.unbound = self.groups.map(|group| group.is_some());
        }
        // Safety: the pipeline's owner drops it no earlier than the frame, whose last reader the trash waits for.
        unsafe { self.device.raw().cmd_bind_pipeline(self.commands, vk::PipelineBindPoint::GRAPHICS, pipeline.raw()) };
    }

    /// The group the draws that follow read at `index`, whatever the pipeline.
    pub fn set_group(&mut self, index: usize, group: &Group) {
        self.groups[index] = Some((group.set(self.slot), None));
        self.unbound[index] = true;
    }

    /// The same of a group with a moving uniform, read `offset` bytes on.
    pub fn set_group_at(&mut self, index: usize, group: &Group, offset: u32) {
        self.groups[index] = Some((group.set(self.slot), Some(offset)));
        self.unbound[index] = true;
    }

    /// The vertices, or the instances, at `index`, from `offset` on.
    pub fn set_vertex_buffer(&mut self, index: u32, buffer: &Buffer, offset: u64) {
        // Safety: as the pipeline.
        unsafe { self.device.raw().cmd_bind_vertex_buffers(self.commands, index, &[buffer.raw()], &[buffer.offset(self.slot) + offset]) };
    }

    pub fn set_index_buffer(&mut self, buffer: &Buffer, offset: u64, width: vk::IndexType) {
        // Safety: as the pipeline.
        unsafe { self.device.raw().cmd_bind_index_buffer(self.commands, buffer.raw(), buffer.offset(self.slot) + offset, width) };
    }

    pub fn set_stencil_reference(&mut self, reference: u32) {
        // Safety: the pass is being recorded.
        unsafe { self.device.raw().cmd_set_stencil_reference(self.commands, vk::StencilFaceFlags::FRONT_AND_BACK, reference) };
    }

    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.bind_groups();
        // Safety: the pass is being recorded.
        unsafe { self.device.raw().cmd_draw(self.commands, vertices.end - vertices.start, instances.end - instances.start, vertices.start, instances.start) };
    }

    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.bind_groups();
        // Safety: the pass is being recorded.
        unsafe { self.device.raw().cmd_draw_indexed(self.commands, indices.end - indices.start, instances.end - instances.start, indices.start, base_vertex, instances.start) };
    }

    /// Binds the groups set since the last draw.
    fn bind_groups(&mut self) {
        for index in 0..self.group_count {
            let (true, Some((set, offset))) = (self.unbound[index], self.groups[index]) else { continue };
            self.unbound[index] = false;
            // Safety: as the pipeline.
            unsafe { self.device.raw().cmd_bind_descriptor_sets(self.commands, vk::PipelineBindPoint::GRAPHICS, self.layout, index as u32, &[set], offset.as_slice()) };
        }
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        // Safety: the pass is being recorded, in its last subpass.
        unsafe { self.device.raw().cmd_end_render_pass(self.commands) };
    }
}
