// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The pipelines: a shader's two entry points and the state the GPU draws
//! them under. They are compiled on several threads (`all`), and what the
//! driver made of them is kept between runs (`Device::save_pipelines`).

use std::ffi::CString;
use std::sync::Arc;

use ash::vk;
use naga::ShaderStage;

use super::device::{Device, Garbage, VulkanError};
use super::group::GroupLayout;
use super::passes::{FramePass, Subpass};
use super::shader::Shader;
use super::turn::TURN_BYTES;

/// A buffer the vertices, or the instances, are read from.
#[derive(Debug, Clone, Copy)]
pub struct VertexBuffer<'a> {
    pub stride: u32,
    pub is_per_instance: bool,
    /// The shader's location, the format and the offset of each attribute.
    pub attributes: &'a [(u32, vk::Format, u32)],
}

/// Which triangles are not drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cull {
    None,
    /// The ones that wind clockwise on the screen.
    Clockwise,
    CounterClockwise,
}

/// The depth a fragment is tested against, and whether it leaves its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthTest {
    pub compare: vk::CompareOp,
    pub writes: bool,
    /// How far the depth is moved, by this many of the depth's steps and as
    /// many of its slope: toward the eye below 0, away above, 0 for none.
    pub bias: i32,
}

/// The stencil a fragment is tested against with the draw's reference, and what it leaves where it passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StencilTest {
    pub compare: vk::CompareOp,
    pub pass: vk::StencilOp,
    pub read_mask: u32,
    pub write_mask: u32,
}

/// How a fragment's colour meets the one under it: the factors of the
/// colour's source and destination, then of the alpha's, added.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Blend(pub [vk::BlendFactor; 4]);

impl Blend {
    /// Coverage over what is there: it accumulates on a transparent destination, and over an opaque one the alpha stays.
    pub const OVER: Blend = Blend([vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendFactor::ONE, vk::BlendFactor::ONE_MINUS_SRC_ALPHA]);
    /// The same of a colour multiplied by its alpha already.
    pub const OVER_PREMULTIPLIED: Blend = Blend([vk::BlendFactor::ONE, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendFactor::ONE, vk::BlendFactor::ONE_MINUS_SRC_ALPHA]);
    /// Light added to what is there.
    pub const ADDED: Blend = Blend([vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendFactor::ONE]);
}

/// What a fragment does to the colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    Replaced,
    Blended(Blend),
    /// The smaller of the colour and what is there, each channel on its own.
    Darkest,
    /// Left as it is: the pipeline marks the stencil alone.
    Kept,
}

/// What a pipeline is built of.
#[derive(Clone, Copy)]
pub struct PipelineDescription<'a> {
    pub name: &'a str,
    pub shader: &'a Shader,
    /// The shader's override constants, by name.
    pub constants: &'a [(&'a str, f64)],
    pub vertex: &'a str,
    /// Empty for a pipeline that writes depths alone.
    pub fragment: &'a str,
    /// The groups in the shader's order, from 0.
    pub groups: &'a [&'a GroupLayout],
    pub buffers: &'a [VertexBuffer<'a>],
    pub topology: vk::PrimitiveTopology,
    pub cull: Cull,
    pub depth: DepthTest,
    pub stencil: Option<StencilTest>,
    pub color: Color,
    pub subpass: Subpass,
}

struct Inner {
    device: Arc<Device>,
    raw: vk::Pipeline,
    layout: vk::PipelineLayout,
    /// How many groups it reads, from 0.
    groups: usize,
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.device.discard(Garbage::Pipeline(self.raw));
        self.device.discard(Garbage::PipelineLayout(self.layout));
    }
}

/// The push constant of every pipeline: the picture's turn (`turn`).
pub(super) const TURN_RANGE: vk::PushConstantRange = vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::from_raw(vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw()), offset: 0, size: TURN_BYTES };

/// A handle: its clones are the same pipeline.
#[derive(Clone)]
pub struct Pipeline(Arc<Inner>);

impl Pipeline {
    pub(super) fn raw(&self) -> vk::Pipeline {
        self.0.raw
    }

    pub(super) fn layout(&self) -> vk::PipelineLayout {
        self.0.layout
    }

    pub(super) fn group_count(&self) -> usize {
        self.0.groups
    }

    /// The pipelines of `descriptions`, in their order, compiled on as many
    /// threads as the device has cores: the driver's compiler is the long
    /// part of making the map.
    pub fn all(device: &Arc<Device>, pass: &FramePass, descriptions: &[PipelineDescription<'_>]) -> Result<Vec<Pipeline>, VulkanError> {
        let threads = std::thread::available_parallelism().map_or(1, |cores| cores.get()).min(descriptions.len());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut built: Vec<(usize, Result<Pipeline, VulkanError>)> = std::thread::scope(|scope| {
            let build = || {
                let mut built = Vec::new();
                loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(description) = descriptions.get(index) else { return built };
                    built.push((index, Pipeline::new(device, pass, description)));
                }
            };
            let workers: Vec<_> = (0..threads).map(|_| scope.spawn(build)).collect();
            workers.into_iter().flat_map(|worker| worker.join().expect("a pipeline's thread")).collect()
        });
        built.sort_by_key(|(index, _)| *index);
        built.into_iter().map(|(_, pipeline)| pipeline).collect()
    }

    pub fn new(device: &Arc<Device>, pass: &FramePass, description: &PipelineDescription<'_>) -> Result<Pipeline, VulkanError> {
        let failed = VulkanError::at(description.name);
        let entry = |name: &str| CString::new(name).map_err(|_| VulkanError::new(format!("{name:?} is no name of an entry point")));
        let (vertex_entry, fragment_entry) = (entry(description.vertex)?, entry(description.fragment)?);
        let vertex_code = description.shader.spirv(ShaderStage::Vertex, description.vertex, description.constants)?;
        // A pass of depths alone has pipelines with no fragment stage: the name is empty.
        let has_fragment = !description.fragment.is_empty();
        let fragment_code = if has_fragment { description.shader.spirv(ShaderStage::Fragment, description.fragment, description.constants)? } else { Vec::new() };
        let raw = device.raw();
        let set_layouts: Vec<_> = description.groups.iter().map(|group| group.raw()).collect();
        let bindings: Vec<_> = description
            .buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| vk::VertexInputBindingDescription { binding: binding as u32, stride: buffer.stride, input_rate: if buffer.is_per_instance { vk::VertexInputRate::INSTANCE } else { vk::VertexInputRate::VERTEX } })
            .collect();
        let attributes: Vec<_> = description
            .buffers
            .iter()
            .enumerate()
            .flat_map(|(binding, buffer)| buffer.attributes.iter().map(move |&(location, format, offset)| vk::VertexInputAttributeDescription { location, binding: binding as u32, format, offset }))
            .collect();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&bindings).vertex_attribute_descriptions(&attributes);
        // No strip is drawn by indices, the only ones a restart is told by, and Metal knows no strip without it.
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(description.topology).primitive_restart_enable(description.topology == vk::PrimitiveTopology::TRIANGLE_STRIP);
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let (cull, front) = match description.cull {
            Cull::None => (vk::CullModeFlags::NONE, vk::FrontFace::COUNTER_CLOCKWISE),
            Cull::Clockwise => (vk::CullModeFlags::BACK, vk::FrontFace::COUNTER_CLOCKWISE),
            Cull::CounterClockwise => (vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE),
        };
        let bias = description.depth.bias as f32;
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0).cull_mode(cull).front_face(front).depth_bias_enable(bias != 0.0).depth_bias_constant_factor(bias).depth_bias_slope_factor(bias);
        let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(pass.samples(description.subpass));
        let face = description.stencil.map_or_else(vk::StencilOpState::default, |stencil| vk::StencilOpState {
            fail_op: vk::StencilOp::KEEP,
            pass_op: stencil.pass,
            depth_fail_op: vk::StencilOp::KEEP,
            compare_op: stencil.compare,
            compare_mask: stencil.read_mask,
            write_mask: stencil.write_mask,
            reference: 0,
        });
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(description.depth.writes)
            .depth_compare_op(description.depth.compare)
            .stencil_test_enable(description.stencil.is_some())
            .front(face)
            .back(face);
        let target = vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA);
        let targets = [match description.color {
            Color::Replaced => target,
            Color::Kept => target.color_write_mask(vk::ColorComponentFlags::empty()),
            Color::Darkest => target.blend_enable(true).color_blend_op(vk::BlendOp::MIN).alpha_blend_op(vk::BlendOp::MIN).src_color_blend_factor(vk::BlendFactor::ONE).dst_color_blend_factor(vk::BlendFactor::ONE).src_alpha_blend_factor(vk::BlendFactor::ONE).dst_alpha_blend_factor(vk::BlendFactor::ONE),
            Color::Blended(Blend([color_source, color_under, alpha_source, alpha_under])) => target.blend_enable(true).src_color_blend_factor(color_source).dst_color_blend_factor(color_under).src_alpha_blend_factor(alpha_source).dst_alpha_blend_factor(alpha_under),
        }];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(if pass.has_color() { &targets[..] } else { &[] });
        let mut moving = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        if description.stencil.is_some() {
            moving.push(vk::DynamicState::STENCIL_REFERENCE);
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&moving);
        // Safety: what is described lives through the calls. The modules go once the pipeline is built, and the layout when it is not.
        unsafe {
            let module = |code: &[u32]| raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None).map_err(failed);
            let vertex = module(&vertex_code)?;
            let fragment = match if has_fragment { module(&fragment_code) } else { Ok(vk::ShaderModule::null()) } {
                Ok(fragment) => fragment,
                Err(error) => {
                    raw.destroy_shader_module(vertex, None);
                    return Err(error);
                }
            };
            let layout = raw.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&[TURN_RANGE]), None);
            let built = layout.map_err(failed).and_then(|layout| {
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vertex).name(&vertex_entry),
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fragment).name(&fragment_entry),
                ];
                let info = vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages[..if has_fragment { 2 } else { 1 }])
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .multisample_state(&samples)
                    .depth_stencil_state(&depth_stencil)
                    .color_blend_state(&blend)
                    .dynamic_state(&dynamic)
                    .layout(layout)
                    .render_pass(pass.raw())
                    .subpass(description.subpass as u32);
                match raw.create_graphics_pipelines(device.pipeline_cache(), &[info], None) {
                    Ok(pipelines) => Ok(Pipeline(Arc::new(Inner { device: device.clone(), raw: pipelines[0], layout, groups: set_layouts.len() }))),
                    Err((_, error)) => {
                        raw.destroy_pipeline_layout(layout, None);
                        Err(failed(error))
                    }
                }
            });
            raw.destroy_shader_module(vertex, None);
            raw.destroy_shader_module(fragment, None);
            built
        }
    }
}
