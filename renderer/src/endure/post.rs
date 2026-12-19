// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Optional Endure fullscreen post-processing pass (`endure/endure-post.wgsl`):
//! separable 9-tap Gaussian emissive bloom extract/blur + soft-rolloff composite.
//!
//! Only constructed and executed when Endure post-processing is enabled (`bloom_strength > 0.001`
//! or `ssao_strength > 0.001` while Endure is active). When disabled (including all 64 upstream
//! `frames.rs` tests), zero intermediate textures or render passes are created or executed.

use std::sync::Arc;

use ash::vk;

use crate::vulkan::passes::{FramePass, LastTargets, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

use super::types::{ENDURE_ENVIRONMENT_UNIFORM_BYTES, ENDURE_POST_UNIFORM_BYTES, EndureEnvironmentConfig};

const POST_SHADER: &str = "endure/endure-post.wgsl";

fn pack_post_uniform(texel_and_dir: [f32; 4], params: [f32; 4], proj_params: [f32; 4]) -> [u8; ENDURE_POST_UNIFORM_BYTES as usize] {
    let floats = [
        texel_and_dir[0], texel_and_dir[1], texel_and_dir[2], texel_and_dir[3],
        params[0], params[1], params[2], params[3],
        proj_params[0], proj_params[1], proj_params[2], proj_params[3],
    ];
    let mut out = [0u8; ENDURE_POST_UNIFORM_BYTES as usize];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *chunk = v.to_le_bytes();
    }
    out
}

pub struct EndurePost {
    intermediate_pass: FramePass,
    final_pass: FramePass,
    blur_pipeline: Pipeline,
    composite_pipeline: Pipeline,
    layout: GroupLayout,
    sampler: Sampler,
    env_buffer: Buffer,
    post_h_buffer: Buffer,
    post_v_buffer: Buffer,
    post_comp_buffer: Buffer,
    /// Full-resolution scene image that the main frame pass renders into.
    scene: Image,
    /// Horizontal & vertical bloom blur intermediate images.
    bloom_h: Image,
    bloom_v: Image,
    bloom_h_targets: LastTargets,
    bloom_v_targets: LastTargets,
    final_targets: LastTargets,
    group_h: Group,
    group_v: Group,
    group_comp: Group,
    width: u32,
    height: u32,
}

impl EndurePost {
    pub fn new(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout, size: (u32, u32), pictures: &[vk::ImageView]) -> Result<Self, VulkanError> {
        let intermediate_pass = FramePass::last(device, format, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        let final_pass = FramePass::last(device, format, left_in)?;
        let wgsl = map_shaders::module(POST_SHADER).map_err(|e| VulkanError::new(format!("missing shader {POST_SHADER}: {e}")))?;
        let shader = Shader::new("endure post", &wgsl)?;

        let layout = GroupLayout::new(
            device,
            "endure post",
            &[Binding::Uniform, Binding::Uniform, Binding::Image, Binding::Image, Binding::Sampler],
        )?;
        let base_desc = PipelineDescription {
            name: "endure post blur",
            shader: &shader,
            constants: &[],
            vertex: "vs_fullscreen",
            fragment: "fs_bloom_blur",
            groups: &[&layout],
            buffers: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::None,
            depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
            stencil: None,
            color: Color::Replaced,
            subpass: Subpass::World,
        };
        let blur_pipeline = Pipeline::new(device, &intermediate_pass, &base_desc)?;
        let composite_pipeline = Pipeline::new(
            device,
            &final_pass,
            &PipelineDescription { name: "endure post composite", fragment: "fs_bloom_composite", ..base_desc },
        )?;

        let sampler = Sampler::linear(device)?;
        let env_buffer = Buffer::per_frame(device, "endure post env", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_ENVIRONMENT_UNIFORM_BYTES)?;
        let post_h_buffer = Buffer::per_frame(device, "endure post h", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_POST_UNIFORM_BYTES)?;
        let post_v_buffer = Buffer::per_frame(device, "endure post v", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_POST_UNIFORM_BYTES)?;
        let post_comp_buffer = Buffer::per_frame(device, "endure post comp", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_POST_UNIFORM_BYTES)?;

        let (scene, bloom_h, bloom_v, bloom_h_targets, bloom_v_targets, final_targets, group_h, group_v, group_comp) = Self::make_targets(
            device,
            &intermediate_pass,
            &final_pass,
            &layout,
            &sampler,
            &env_buffer,
            &post_h_buffer,
            &post_v_buffer,
            &post_comp_buffer,
            format,
            size,
            pictures,
        )?;

        Ok(Self {
            intermediate_pass,
            final_pass,
            blur_pipeline,
            composite_pipeline,
            layout,
            sampler,
            env_buffer,
            post_h_buffer,
            post_v_buffer,
            post_comp_buffer,
            scene,
            bloom_h,
            bloom_v,
            bloom_h_targets,
            bloom_v_targets,
            final_targets,
            group_h,
            group_v,
            group_comp,
            width: size.0.max(1),
            height: size.1.max(1),
        })
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn make_targets(
        device: &Arc<Device>,
        intermediate_pass: &FramePass,
        final_pass: &FramePass,
        layout: &GroupLayout,
        sampler: &Sampler,
        env_buffer: &Buffer,
        post_h_buffer: &Buffer,
        post_v_buffer: &Buffer,
        post_comp_buffer: &Buffer,
        format: vk::Format,
        (width, height): (u32, u32),
        pictures: &[vk::ImageView],
    ) -> Result<(Image, Image, Image, LastTargets, LastTargets, LastTargets, Group, Group, Group), VulkanError> {
        let w = width.max(1);
        let h = height.max(1);
        let bw = (w / 2).max(1);
        let bh = (h / 2).max(1);
        let scene = Image::scene(device, format, w, h)?;
        let bloom_h = Image::scene(device, format, bw, bh)?;
        let bloom_v = Image::scene(device, format, bw, bh)?;
        let bloom_h_targets = LastTargets::new(device, intermediate_pass, (bw, bh), &[bloom_h.view()])?;
        let bloom_v_targets = LastTargets::new(device, intermediate_pass, (bw, bh), &[bloom_v.view()])?;
        let final_targets = LastTargets::new(device, final_pass, (w, h), pictures)?;

        let group_h = Group::new(
            layout,
            "endure post h",
            &[Resource::Buffer(post_h_buffer), Resource::Buffer(env_buffer), Resource::Image(&scene), Resource::Image(&scene), Resource::Sampler(sampler)],
        )?;
        let group_v = Group::new(
            layout,
            "endure post v",
            &[Resource::Buffer(post_v_buffer), Resource::Buffer(env_buffer), Resource::Image(&bloom_h), Resource::Image(&bloom_h), Resource::Sampler(sampler)],
        )?;
        let group_comp = Group::new(
            layout,
            "endure post comp",
            &[Resource::Buffer(post_comp_buffer), Resource::Buffer(env_buffer), Resource::Image(&scene), Resource::Image(&bloom_v), Resource::Sampler(sampler)],
        )?;
        Ok((scene, bloom_h, bloom_v, bloom_h_targets, bloom_v_targets, final_targets, group_h, group_v, group_comp))
    }

    pub fn resize(&mut self, device: &Arc<Device>, format: vk::Format, size: (u32, u32), pictures: &[vk::ImageView]) -> Result<(), VulkanError> {
        (
            self.scene,
            self.bloom_h,
            self.bloom_v,
            self.bloom_h_targets,
            self.bloom_v_targets,
            self.final_targets,
            self.group_h,
            self.group_v,
            self.group_comp,
        ) = Self::make_targets(
            device,
            &self.intermediate_pass,
            &self.final_pass,
            &self.layout,
            &self.sampler,
            &self.env_buffer,
            &self.post_h_buffer,
            &self.post_v_buffer,
            &self.post_comp_buffer,
            format,
            size,
            pictures,
        )?;
        self.width = size.0.max(1);
        self.height = size.1.max(1);
        Ok(())
    }

    pub fn scene(&self) -> &Image {
        &self.scene
    }

    /// Updates uniforms and records bloom extract+H-blur -> V-blur -> composite onto `pictures[index]`.
    pub fn draw(&self, device: &Device, frame: &Frame, index: usize, env: &EndureEnvironmentConfig, time_seconds: f32) {
        let bw = (self.width / 2).max(1) as f32;
        let bh = (self.height / 2).max(1) as f32;
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let bloom_strength = env.bloom_strength.clamp(0.0, 2.0);
        let ssao_strength = env.ssao_strength.clamp(0.0, 1.0);

        frame.write(&self.env_buffer, 0, &env.to_uniform_bytes(time_seconds, 1.0, aspect));
        // H blur with bright-pass threshold 0.85 so only emissive/bright highlights bloom.
        frame.write(&self.post_h_buffer, 0, &pack_post_uniform([1.0 / bw, 1.0 / bh, 1.0, 0.0], [8.0, ssao_strength, 0.85, bloom_strength], [0.1, 1000.0, 0.05, 0.0]));
        // V blur with threshold 0.0 (already bright-passed).
        frame.write(&self.post_v_buffer, 0, &pack_post_uniform([1.0 / bw, 1.0 / bh, 0.0, 1.0], [8.0, ssao_strength, 0.0, bloom_strength], [0.1, 1000.0, 0.05, 0.0]));
        // Composite onto final output target.
        frame.write(&self.post_comp_buffer, 0, &pack_post_uniform([1.0 / self.width as f32, 1.0 / self.height as f32, 0.0, 0.0], [8.0, ssao_strength, 0.0, bloom_strength], [0.1, 1000.0, 0.05, 0.0]));

        {
            let mut pass = Pass::begin_last(device, frame, &self.intermediate_pass, &self.bloom_h_targets, 0);
            pass.set_pipeline(&self.blur_pipeline);
            pass.set_group(0, &self.group_h);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = Pass::begin_last(device, frame, &self.intermediate_pass, &self.bloom_v_targets, 0);
            pass.set_pipeline(&self.blur_pipeline);
            pass.set_group(0, &self.group_v);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = Pass::begin_last(device, frame, &self.final_pass, &self.final_targets, index);
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_group(0, &self.group_comp);
            pass.draw(0..3, 0..1);
        }
    }
}
