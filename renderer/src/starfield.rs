// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The stars around the globe: the web's `starfield/starfield-model.ts` and
//! `starfield-render-subsystem.ts` (the Swift `StarfieldModel`,
//! `StarfieldRenderer` and `StarfieldRenderSubsystem`).
//!
//! The model is deterministic: the Swift engine's SplitMix64 stream, bit for
//! bit, from a fixed seed, so every port draws the same sky. Its stars are
//! unit directions in three layers (faint dust, mid stars, a few bright
//! accents), gathered about cluster anchors and thinned in a few voids.
//!
//! They are drawn as instanced sprites on a sphere `radius_scale` globe
//! radii wide, turned with the globe's pan, through a projection of their
//! own and forced to the far plane: the planet covers them wherever it is.
//! Space itself is the world pass's clear colour (`scene::frame_clear_color`),
//! not a draw. Only on the sphere, and not when space is transparent or the
//! resting planet fills the view (`globe::is_sky_visible`).

use std::sync::Arc;

use ash::vk;
use map_geo::matrix::{self, Mat4};

use crate::frame::{FrameContext, RenderSubsystem};
use crate::globe::{is_sky_visible, rotation_matrix};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::scene::{SceneSettings, StarfieldSettings};
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Pass, Pipeline, PipelineDescription, Resource, VulkanError};

/// The seed of the stars every port draws.
pub const DEFAULT_SEED: u64 = 0x5a17_f1e1_da7a_ce01;
/// `StarfieldParams` in starfield-stars.wgsl: two matrices, the viewport, the radius, the scale and the clock.
pub const PARAMS_BYTES: u64 = 160;
/// A star in the vertex buffer: position, size, brightness, temperature, twinkle phase and halo.
pub const STAR_FLOATS: usize = 8;
/// The twinkle's clock wraps after this many seconds, so its f32 phase keeps its precision.
const CLOCK_WRAP_SECONDS: f64 = 3600.0;

/// A star of the model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Star {
    /// A unit direction.
    pub position: [f64; 3],
    pub size: f64,
    pub brightness: f64,
    /// 0 warm to 1 cool.
    pub temperature: f64,
    pub twinkle_phase: f64,
    pub halo: f64,
}

/// The Swift engine's SplitMix64.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    /// A float in `lower..upper` from the top 24 bits, rounded to f32 as Swift's `Float` is.
    fn next_float(&mut self, lower: f64, upper: f64) -> f64 {
        let unit = (self.next() >> 40) as f64 / f64::from(1u32 << 24);
        (lower + (upper - lower) * unit) as f32 as f64
    }

    fn unit(&mut self) -> f64 {
        self.next_float(0.0, 1.0)
    }
}

/// How a layer's stars are drawn from the stream.
struct LayerProfile {
    size: (f64, f64),
    brightness: (f64, f64),
    halo: (f64, f64),
    cluster_probability: f64,
    cluster_spread: f64,
    value_bias: f64,
}

const LAYERS: [LayerProfile; 3] = [
    // Dust: many faint stars, mostly in the clusters.
    LayerProfile { size: (0.0, 0.28), brightness: (0.0, 0.22), halo: (0.12, 0.28), cluster_probability: 0.78, cluster_spread: 0.1, value_bias: 1.9 },
    LayerProfile { size: (0.18, 0.62), brightness: (0.2, 0.74), halo: (0.22, 0.48), cluster_probability: 0.66, cluster_spread: 0.16, value_bias: 1.35 },
    // Accents: a few large, bright stars.
    LayerProfile { size: (0.56, 1.0), brightness: (0.68, 1.0), halo: (0.45, 0.95), cluster_probability: 0.48, cluster_spread: 0.24, value_bias: 0.9 },
];

/// The model's stars for `settings`, from `seed` (`DEFAULT_SEED` for the
/// stars every port draws). The same settings and seed give the same stars.
pub fn make_stars(settings: &StarfieldSettings, seed: u64) -> Vec<Star> {
    let star_count = settings.star_count;
    if star_count == 0 {
        return Vec::new();
    }
    let mut random = SplitMix64(seed ^ u64::from(star_count));
    let cluster_anchors: Vec<[f64; 3]> = (0..11).map(|_| uniform_sphere(&mut random)).collect();
    let void_anchors: Vec<[f64; 3]> = (0..3).map(|_| uniform_sphere(&mut random)).collect();
    let size_range = (settings.size_max - settings.size_min).max(0.001);
    let brightness_range = (settings.brightness_max - settings.brightness_min).max(0.001);

    // Each layer's share is held by what remains, so a small count never makes more stars than asked.
    let share = |fraction: f64| ((f64::from(star_count) * fraction) as f32).trunc() as u32;
    let dust = star_count.min(share(0.68).max(1));
    let mid = (star_count - dust).min(share(0.25).max(1));
    let counts = [dust, mid, star_count - dust - mid];

    let mut stars = Vec::with_capacity(star_count as usize);
    for (layer_index, (profile, &count)) in LAYERS.iter().zip(&counts).enumerate() {
        for _ in 0..count {
            let position = make_position(profile, &cluster_anchors, &void_anchors, &mut random);
            let size = settings.size_min + sample_range(profile.size, profile.value_bias, &mut random) * size_range;
            let brightness = settings.brightness_min + sample_range(profile.brightness, (profile.value_bias - 0.2).max(0.7), &mut random) * brightness_range;
            let temperature = temperature_sample(layer_index, &mut random);
            let twinkle_phase = random.next_float(0.0, std::f64::consts::TAU);
            let halo = sample_range(profile.halo, 1.1, &mut random);
            stars.push(Star { position, size, brightness, temperature, twinkle_phase, halo });
        }
    }
    stars
}

/// The stars as the vertex buffer holds them, `STAR_FLOATS` a star.
pub fn vertex_data(stars: &[Star]) -> Vec<f32> {
    stars.iter().flat_map(|star| [star.position[0], star.position[1], star.position[2], star.size, star.brightness, star.temperature, star.twinkle_phase, star.halo].map(|value| value as f32)).collect()
}

fn normalize(v: [f64; 3]) -> [f64; 3] {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / length, v[1] / length, v[2] / length]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn make_position(profile: &LayerProfile, cluster_anchors: &[[f64; 3]], void_anchors: &[[f64; 3]], random: &mut SplitMix64) -> [f64; 3] {
    for _ in 0..8 {
        let candidate = if random.unit() < profile.cluster_probability {
            let anchor = cluster_anchors[(random.next() % cluster_anchors.len() as u64) as usize];
            clustered_direction(anchor, profile.cluster_spread, random)
        } else {
            uniform_sphere(random)
        };
        let inside_void = void_anchors.iter().any(|a| candidate[0] * a[0] + candidate[1] * a[1] + candidate[2] * a[2] > 0.965);
        if !inside_void || random.unit() > 0.82 {
            return candidate;
        }
    }
    uniform_sphere(random)
}

fn clustered_direction(anchor: [f64; 3], spread: f64, random: &mut SplitMix64) -> [f64; 3] {
    let reference_axis = if anchor[1].abs() < 0.92 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let tangent_a = normalize(cross(anchor, reference_axis));
    let tangent_b = normalize(cross(anchor, tangent_a));
    let angle = random.next_float(0.0, std::f64::consts::TAU);
    let radius = spread * random.unit().powf(1.75);
    let (c, s) = (angle.cos() * radius, angle.sin() * radius);
    normalize([anchor[0] + tangent_a[0] * c + tangent_b[0] * s, anchor[1] + tangent_a[1] * c + tangent_b[1] * s, anchor[2] + tangent_a[2] * c + tangent_b[2] * s])
}

fn uniform_sphere(random: &mut SplitMix64) -> [f64; 3] {
    let u = random.unit();
    let v = random.unit();
    let theta = std::f64::consts::TAU * u;
    let z = 2.0 * v - 1.0;
    let radial = (1.0 - z * z).max(0.0).sqrt();
    [radial * theta.cos(), radial * theta.sin(), z]
}

fn sample_range(bounds: (f64, f64), bias: f64, random: &mut SplitMix64) -> f64 {
    let (lower, upper) = (bounds.0.min(bounds.1), bounds.0.max(bounds.1));
    lower + (upper - lower) * random.unit().powf(bias)
}

fn temperature_sample(layer_index: usize, random: &mut SplitMix64) -> f64 {
    let roll = random.unit();
    // Per layer: the share of warm stars, then of neutral ones; the rest are cool.
    let (warm, neutral, warm_upper, neutral_range) = match layer_index {
        0 => (0.12, 0.84, 0.22, (0.34, 0.66)),
        1 => (0.18, 0.76, 0.26, (0.3, 0.7)),
        _ => (0.22, 0.6, 0.32, (0.34, 0.68)),
    };
    if roll < warm {
        random.next_float(0.0, warm_upper)
    } else if roll < neutral {
        random.next_float(neutral_range.0, neutral_range.1)
    } else {
        random.next_float(0.72, 1.0)
    }
}

/// The stars' draw.
pub struct StarfieldSubsystem {
    pipeline: Pipeline,
    params_buffer: Buffer,
    group: Group,
    /// `None` when the model is empty: nothing is drawn, and space still shows.
    star_buffer: Option<Buffer>,
    star_count: u32,
    settings: SceneSettings,
    /// Whether this frame draws the stars, decided in `update`.
    draws: bool,
    /// The star draws encoded since the subsystem was made, for the tests.
    draws_encoded: std::cell::Cell<u64>,
}

impl StarfieldSubsystem {
    pub fn new(device: &Arc<Device>, pass: &FramePass, settings: &SceneSettings) -> Result<StarfieldSubsystem, VulkanError> {
        let shader = Shader::new("starfield", map_shaders::source("starfield/shaders/starfield-stars.wgsl").expect("map-shaders has the starfield shader"))?;
        let layout = GroupLayout::new(device, "starfield", &[Binding::Uniform])?;
        let float = vk::Format::R32_SFLOAT;
        let pipeline = Pipeline::new(
            device,
            pass,
            &PipelineDescription {
                name: "starfield",
                shader: &shader,
                constants: &[],
                vertex: "starfieldVertex",
                fragment: "starfieldFragment",
                groups: &[&layout],
                buffers: &[VertexBuffer {
                    stride: (STAR_FLOATS * 4) as u32,
                    is_per_instance: true,
                    attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0), (1, float, 12), (2, float, 16), (3, float, 20), (4, float, 24), (5, float, 28)],
                }],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                // At the far plane against the cleared depth, never written (the Swift `skyBackdropDepthState`).
                depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: false, bias: 0 },
                stencil: None,
                color: Color::Blended(Blend::ADDED),
                subpass: Subpass::World,
            },
        )?;
        let params_buffer = Buffer::per_frame(device, "starfield", vk::BufferUsageFlags::UNIFORM_BUFFER, PARAMS_BYTES)?;
        let group = Group::new(&layout, "starfield", &[Resource::Buffer(&params_buffer)])?;
        let mut subsystem = StarfieldSubsystem { pipeline, params_buffer, group, star_buffer: None, star_count: 0, settings: settings.clone(), draws: false, draws_encoded: std::cell::Cell::new(0) };
        subsystem.make_stars(device, settings)?;
        Ok(subsystem)
    }

    fn make_stars(&mut self, device: &Arc<Device>, settings: &SceneSettings) -> Result<(), VulkanError> {
        let data = vertex_data(&make_stars(&settings.starfield, DEFAULT_SEED));
        self.star_count = (data.len() / STAR_FLOATS) as u32;
        let bytes: Vec<u8> = data.iter().flat_map(|value| value.to_le_bytes()).collect();
        self.star_buffer = if bytes.is_empty() { None } else { Some(Buffer::with_contents(device, "starfield stars", vk::BufferUsageFlags::VERTEX_BUFFER, &bytes)?) };
        Ok(())
    }

    /// New settings: the stars are made again when theirs changed, and left
    /// as they were where the device has no memory for them.
    pub fn set_settings(&mut self, device: &Arc<Device>, settings: &SceneSettings) {
        if settings.starfield != self.settings.starfield
            && let Err(error) = self.make_stars(device, settings)
        {
            log::error!("the stars were not made again: {error}");
        }
        self.settings = settings.clone();
    }

    /// The star draws encoded so far.
    pub fn draws_encoded(&self) -> u64 {
        self.draws_encoded.get()
    }

    /// Whether the frame shows any sky for the stars: mid-morph always, at
    /// rest only when a corner of the view misses the planet.
    fn frame_shows_sky(context: &FrameContext) -> bool {
        let globe = &context.view.presentation.globe;
        if globe.transition > 0.0 {
            return true;
        }
        let camera = &context.view.camera;
        let Some(inverse) = matrix::inverted(&camera.projection_view) else { return true };
        is_sky_visible(&inverse, camera.eye, globe.radius)
    }
}

/// The bytes of `StarfieldParams`.
fn params_bytes(matrix: &Mat4, rotation: &Mat4, viewport: [f64; 2], globe_radius: f64, radius_scale: f64, time: f64) -> Vec<u8> {
    let mut floats: Vec<f32> = Vec::with_capacity((PARAMS_BYTES / 4) as usize);
    floats.extend(matrix.iter().map(|&value| value as f32));
    floats.extend(rotation.iter().map(|&value| value as f32));
    floats.extend([viewport[0], viewport[1], globe_radius, radius_scale, time.rem_euclid(CLOCK_WRAP_SECONDS)].map(|value| value as f32));
    floats.resize((PARAMS_BYTES / 4) as usize, 0.0);
    floats.iter().flat_map(|value| value.to_le_bytes()).collect()
}

impl RenderSubsystem for StarfieldSubsystem {
    fn name(&self) -> &'static str {
        "starfield"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::Starfield]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        let spherical = context.view.presentation.surface_mode == map_camera::SurfaceMode::Spherical;
        self.draws = self.star_count > 0 && spherical && !self.settings.space.is_transparent && Self::frame_shows_sky(context);
        if !self.draws {
            return Ok(());
        }
        let starfield = &self.settings.starfield;
        let aspect = f64::from(context.draw_width) / f64::from(context.draw_height.max(1));
        let projection = matrix::perspective(std::f64::consts::FRAC_PI_4, aspect, starfield.near, starfield.far);
        // The stars have a projection of their own: a camera padding shifts it as it shifts the planet's.
        let offset = context.view.camera.center_offset_ndc;
        let projection = if offset == [0.0, 0.0] { projection } else { matrix::multiply(&map_camera::CameraFrame::center_shift(offset), &projection) };
        let stars_matrix = matrix::multiply(&projection, &context.view.camera.view);
        let globe = &context.view.presentation.globe;
        let rotation = rotation_matrix(globe.pan_y * map_geo::projection::max_mercator_latitude(), globe.pan_x * std::f64::consts::PI);
        let bytes = params_bytes(&stars_matrix, &rotation, [f64::from(context.draw_width), f64::from(context.draw_height)], globe.radius, starfield.radius_scale, context.time_seconds);
        frame.write(&self.params_buffer, 0, &bytes);
        Ok(())
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.starfield_enabled = self.draws;
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        let Some(stars) = &self.star_buffer else { return };
        if layer != RenderLayer::Starfield || !self.draws {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_group(0, &self.group);
        pass.set_vertex_buffer(0, stars, 0);
        pass.draw(0..6, 0..self.star_count);
        self.draws_encoded.set(self.draws_encoded.get() + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The web's `StarfieldModel.vertexData` for the day's settings and its
    /// seed, written by the web's own model (3,400 stars).
    const WEB_DEFAULT: &[u8] = include_bytes!("../tests/fixtures/starfield-default.f32");

    #[test]
    fn the_default_stars_are_the_webs() {
        let ours = vertex_data(&make_stars(&crate::settings::day().scene.starfield, DEFAULT_SEED));
        let web: Vec<f32> = WEB_DEFAULT.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect();
        assert_eq!(ours.len(), web.len());
        assert_eq!(ours.len(), 3400 * STAR_FLOATS);
        // The same stream draws the same stars: a slip in it scatters them,
        // while the last bit of a sine or a power may differ between maths libraries.
        let mut exact = 0;
        for (index, (a, b)) in ours.iter().zip(&web).enumerate() {
            let difference = (a - b).abs();
            assert!(difference <= 1e-6 * b.abs().max(1.0), "star {} float {}: {a} here, {b} on the web", index / STAR_FLOATS, index % STAR_FLOATS);
            exact += usize::from(a.to_bits() == b.to_bits());
        }
        eprintln!("{exact} of {} floats are the web's bit for bit", ours.len());
        assert!(exact * 1000 >= ours.len() * 999, "only {exact} of {} floats are the web's bit for bit", ours.len());
    }

    #[test]
    fn the_stars_are_unit_directions_in_their_ranges() {
        let settings = crate::settings::day().scene.starfield;
        let stars = make_stars(&settings, DEFAULT_SEED);
        for star in &stars {
            let length = (star.position[0].powi(2) + star.position[1].powi(2) + star.position[2].powi(2)).sqrt();
            assert!((length - 1.0).abs() < 1e-9);
            assert!(star.size >= settings.size_min && star.size <= settings.size_max);
            assert!(star.brightness >= settings.brightness_min && star.brightness <= settings.brightness_max);
            assert!((0.0..=1.0).contains(&star.temperature) && (0.0..=std::f64::consts::TAU).contains(&star.twinkle_phase));
        }
        // A seed of its own makes another sky; the same seed the same one.
        assert_ne!(make_stars(&settings, 1)[0], stars[0]);
        assert_eq!(make_stars(&settings, DEFAULT_SEED), stars);
    }

    #[test]
    fn a_small_count_makes_no_more_stars_than_asked() {
        for count in [0, 1, 2, 3, 7] {
            assert_eq!(make_stars(&StarfieldSettings { star_count: count, ..crate::settings::day().scene.starfield }, DEFAULT_SEED).len(), count as usize);
        }
    }

    #[test]
    fn the_params_are_the_shaders_struct() {
        let bytes = params_bytes(&matrix::IDENTITY, &matrix::IDENTITY, [800.0, 600.0], 2.0, 10.5, 3600.0 + 1.5);
        assert_eq!(bytes.len() as u64, PARAMS_BYTES);
        let float = |index: usize| f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().expect("four bytes"));
        assert_eq!([float(32), float(33), float(34), float(35), float(36)], [800.0, 600.0, 2.0, 10.5, 1.5]);
        assert_eq!(float(0), 1.0);
        assert_eq!(float(16 + 5), 1.0);
    }
}
