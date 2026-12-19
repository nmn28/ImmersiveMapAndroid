// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Endure volumetric weather renderer (`endure/endure-weather.wgsl`):
//! - GPU procedural precipitation particles (rain, snow, hail, dust)
//! - Upper-hemisphere FBM volumetric cloud dome
//! - Additive branching lightning bolts

use std::sync::Arc;

use ash::vk;
use map_geo::FlatRenderState;

use crate::frame::FrameContext;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Pass, Pipeline, PipelineDescription, Resource, VulkanError};

use super::geometry::{EndureReliefFrame, build_cloud_dome_mesh, geo_to_flat_world_relief};
use super::types::{ENDURE_WEATHER_CAMERA_BYTES, EndureWeatherConfig};

const WEATHER_SHADER: &str = "endure/endure-weather.wgsl";

fn f32_slice_as_bytes(slice: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_slice_as_bytes(slice: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(crate) struct EndureWeatherRenderer {
    device: Arc<Device>,
    precip_pipeline: Pipeline,
    cloud_pipeline: Pipeline,
    lightning_pipeline: Pipeline,
    camera_buffer: Buffer,
    camera_group: Group,
    cloud_dome_vb: Buffer,
    cloud_dome_ib: Buffer,
    cloud_dome_index_count: u32,
    lightning_vb: Option<Buffer>,
    lightning_vertex_count: u32,
    lightning_bytes: u64,
    config: EndureWeatherConfig,
}

impl EndureWeatherRenderer {
    pub fn new(device: &Arc<Device>, pass: &FramePass, env_buffer: &Buffer) -> Result<Self, VulkanError> {
        let wgsl = map_shaders::module(WEATHER_SHADER).map_err(|e| VulkanError::new(format!("missing shader {WEATHER_SHADER}: {e}")))?;
        let shader = Shader::new("endure weather", &wgsl)?;

        let camera_layout = GroupLayout::new(device, "endure weather camera", &[Binding::Uniform, Binding::Uniform])?;
        let depth_read = DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: false, bias: 0 };

        let precip_desc = PipelineDescription {
            name: "endure weather precip",
            shader: &shader,
            constants: &[],
            vertex: "vs_precip",
            fragment: "fs_precip",
            groups: &[&camera_layout],
            buffers: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::None,
            depth: depth_read,
            stencil: None,
            color: Color::Blended(Blend::OVER),
            subpass: Subpass::World,
        };
        let cloud_vb = VertexBuffer {
            stride: 12,
            is_per_instance: false,
            attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0)],
        };
        let cloud_desc = PipelineDescription {
            name: "endure weather clouds",
            vertex: "vs_clouds",
            fragment: "fs_clouds",
            buffers: &[cloud_vb],
            ..precip_desc
        };
        let lightning_vb_layout = VertexBuffer {
            stride: 16,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, vk::Format::R32_SFLOAT, 12),
            ],
        };
        let lightning_desc = PipelineDescription {
            name: "endure weather lightning",
            vertex: "vs_lightning",
            fragment: "fs_lightning",
            buffers: &[lightning_vb_layout],
            topology: vk::PrimitiveTopology::LINE_LIST,
            color: Color::Blended(Blend::ADDED),
            ..precip_desc
        };

        let mut pipelines = Pipeline::all(device, pass, &[precip_desc, cloud_desc, lightning_desc])?.into_iter();
        let precip_pipeline = pipelines.next().expect("precip pipeline");
        let cloud_pipeline = pipelines.next().expect("cloud pipeline");
        let lightning_pipeline = pipelines.next().expect("lightning pipeline");

        let camera_buffer = Buffer::per_frame(device, "endure weather camera", vk::BufferUsageFlags::UNIFORM_BUFFER, ENDURE_WEATHER_CAMERA_BYTES)?;
        let camera_group = Group::new(&camera_layout, "endure weather camera", &[Resource::Buffer(&camera_buffer), Resource::Buffer(env_buffer)])?;

        let (dome_verts, dome_indices) = build_cloud_dome_mesh(16, 32);
        let cloud_dome_vb = Buffer::with_contents(device, "endure cloud dome vb", vk::BufferUsageFlags::VERTEX_BUFFER, &f32_slice_as_bytes(&dome_verts))?;
        let cloud_dome_ib = Buffer::with_contents(device, "endure cloud dome ib", vk::BufferUsageFlags::INDEX_BUFFER, &u32_slice_as_bytes(&dome_indices))?;

        Ok(Self {
            device: device.clone(),
            precip_pipeline,
            cloud_pipeline,
            lightning_pipeline,
            camera_buffer,
            camera_group,
            cloud_dome_vb,
            cloud_dome_ib,
            cloud_dome_index_count: dome_indices.len() as u32,
            lightning_vb: None,
            lightning_vertex_count: 0,
            lightning_bytes: 0,
            config: EndureWeatherConfig::default(),
        })
    }

    pub fn set_weather_state(&mut self, config: EndureWeatherConfig) {
        self.config = config;
        if self.config.lightning_bolts.is_empty() {
            self.lightning_vb = None;
            self.lightning_vertex_count = 0;
            self.lightning_bytes = 0;
        }
    }

    #[allow(dead_code)]
    pub fn config(&self) -> &EndureWeatherConfig {
        &self.config
    }

    pub fn has_ambient_animation(&self) -> bool {
        self.config.is_animating()
    }

    pub fn gpu_bytes(&self) -> u64 {
        self.lightning_bytes
    }

    pub fn clear(&mut self) {
        self.config = EndureWeatherConfig::default();
        self.lightning_vb = None;
        self.lightning_vertex_count = 0;
        self.lightning_bytes = 0;
    }

    pub fn update(
        &mut self,
        context: &FrameContext,
        frame: &Frame,
        flat: &FlatRenderState,
        wupm: f64,
        meters_per_unit: f32,
        relief: EndureReliefFrame,
    ) -> Result<(), VulkanError> {
        if !self.config.is_animating() {
            return Ok(());
        }
        let eye = context.view.camera.eye;
        let bearing = context.view.presentation.camera_state.bearing;
        let right = [bearing.cos() as f32, -bearing.sin() as f32, 0.0f32];
        let up = [0.0f32, 0.0, 1.0];
        let species = self.config.precip_species.shader_species_index().unwrap_or(0) as f32;

        let mut floats = [0.0f32; 32];
        floats[0..16].copy_from_slice(&context.projection_view);
        floats[16..20].copy_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
        floats[20..24].copy_from_slice(&[right[0], right[1], right[2], wupm as f32]);
        floats[24..28].copy_from_slice(&[up[0], up[1], up[2], self.config.particle_count as f32]);
        floats[28..32].copy_from_slice(&[
            species,
            self.config.precip_intensity.clamp(0.0, 1.0),
            self.config.cloud_altitude_m.max(400.0),
            self.config.lightning_flash.clamp(0.0, 2.0),
        ]);
        let mut bytes = [0u8; ENDURE_WEATHER_CAMERA_BYTES as usize];
        for (chunk, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
            *chunk = v.to_le_bytes();
        }
        frame.write(&self.camera_buffer, 0, &bytes);

        if !self.config.lightning_bolts.is_empty() {
            let mut bolt_v = Vec::new();
            for bolt in &self.config.lightning_bolts {
                for &(a, b, intensity) in &bolt.segments {
                    let (pa, _) = geo_to_flat_world_relief(a[0], a[1], a[2], flat, relief);
                    let (pb, _) = geo_to_flat_world_relief(b[0], b[1], b[2], flat, relief);
                    bolt_v.extend_from_slice(&[pa[0] as f32, pa[1] as f32, pa[2] as f32, intensity]);
                    bolt_v.extend_from_slice(&[pb[0] as f32, pb[1] as f32, pb[2] as f32, intensity]);
                }
            }
            if bolt_v.is_empty() {
                self.lightning_vb = None;
                self.lightning_vertex_count = 0;
                self.lightning_bytes = 0;
            } else {
                let raw = f32_slice_as_bytes(&bolt_v);
                self.lightning_bytes = raw.len() as u64;
                self.lightning_vertex_count = (bolt_v.len() / 4) as u32;
                self.lightning_vb = Some(Buffer::with_contents(&self.device, "endure lightning vb", vk::BufferUsageFlags::VERTEX_BUFFER, &raw)?);
            }
        } else {
            self.lightning_vb = None;
            self.lightning_vertex_count = 0;
            self.lightning_bytes = 0;
        }
        Ok(())
    }

    pub fn encode(&self, pass: &mut Pass<'_>) {
        if !self.config.is_animating() {
            return;
        }
        if self.config.cloud_cover > 0.01 {
            pass.set_pipeline(&self.cloud_pipeline);
            pass.set_group(0, &self.camera_group);
            pass.set_vertex_buffer(0, &self.cloud_dome_vb, 0);
            pass.set_index_buffer(&self.cloud_dome_ib, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..self.cloud_dome_index_count, 0, 0..1);
        }
        if self.config.precip_species.shader_species_index().is_some() && self.config.precip_intensity > 0.01 && self.config.particle_count > 0 {
            let count = ((self.config.particle_count as f32 * self.config.precip_intensity.clamp(0.0, 1.0)).ceil() as u32).max(1);
            pass.set_pipeline(&self.precip_pipeline);
            pass.set_group(0, &self.camera_group);
            pass.draw(0..6, 0..count);
        }
        if let Some(vb) = &self.lightning_vb
            && self.lightning_vertex_count > 0
        {
            pass.set_pipeline(&self.lightning_pipeline);
            pass.set_group(0, &self.camera_group);
            pass.set_vertex_buffer(0, vb, 0);
            pass.draw(0..self.lightning_vertex_count, 0..1);
        }
    }
}
