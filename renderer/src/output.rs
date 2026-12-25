// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where the frames go: an Android window, whose pictures are taken from
//! the screen and given back to be shown, or a picture of the map's own,
//! for a host with no window, the tests among them. With it are the frames
//! on their way (`ring`) and the pass they are drawn in with its depths.

use std::sync::Arc;

use ash::vk;

use crate::endure::{EndureEnvironmentConfig, EndurePost};
use crate::frame::{self, FrameContext, Picture, RenderSubsystem};
use crate::fxaa::Fxaa;
use crate::render_layer::RenderPassAvailability;
use crate::shadow_pass::ShadowTargets;
use crate::vulkan::passes::{FramePass, Targets};
use crate::vulkan::ring::Ring;
#[cfg(target_os = "android")]
use crate::vulkan::swapchain::Swapchain;
use crate::vulkan::{Device, Image, Turn, VulkanError};

/// The format of a picture of the map's own. Not sRGB, as the window's: the
/// shaders write colours already in sRGB.
const PICTURE_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

enum Target {
    #[cfg(target_os = "android")]
    Window(Box<Swapchain>),
    /// The window is gone and another is waited for: the size and the turn the last one had.
    #[cfg(target_os = "android")]
    Parked((u32, u32), Turn),
    Picture(Image, Turn),
}

impl Target {
    fn views(&self) -> Vec<vk::ImageView> {
        match self {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.views().to_vec(),
            #[cfg(target_os = "android")]
            Target::Parked(..) => Vec::new(),
            Target::Picture(image, _) => vec![image.view()],
        }
    }

    /// The pictures' own size.
    fn size(&self) -> (u32, u32) {
        match self {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => (swapchain.extent().width, swapchain.extent().height),
            #[cfg(target_os = "android")]
            Target::Parked(size, _) => *size,
            Target::Picture(image, _) => (image.width(), image.height()),
        }
    }

    /// How far the map lies turned in the pictures.
    fn turn(&self) -> Turn {
        match self {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.turn(),
            #[cfg(target_os = "android")]
            Target::Parked(_, turn) => *turn,
            Target::Picture(_, turn) => *turn,
        }
    }
}

pub struct Output {
    device: Arc<Device>,
    /// Goes first, waiting for the GPU to be done with what is below.
    ring: Ring,
    pass: FramePass,
    targets: Targets,
    /// The last pass of a frame smoothed after it is drawn, and the picture the frame is drawn into for it.
    fxaa: Option<Fxaa>,
    /// Optional Endure fullscreen bloom/post pass (`endure/endure-post.wgsl`), active only when enabled.
    endure_post: Option<EndurePost>,
    endure_post_env: EndureEnvironmentConfig,
    endure_post_time: f32,
    endure_light_camera: Option<[u8; crate::endure::ENDURE_LIGHT_CAMERA_BYTES as usize]>,
    endure_lamp_instances: Vec<[f32; 8]>,
    target: Target,
    /// The pictures' format and the layout a frame leaves one in, and whether the world's edges are smooth.
    format: vk::Format,
    left_in: vk::ImageLayout,
    smooth: bool,
    /// Whether the frames are smoothed after they are drawn, as last asked: what a window to come is set up by.
    wants_fxaa: bool,
    /// Whether Endure bloom/post-processing is currently requested.
    wants_endure_post: bool,
}

impl Output {
    /// Draws into `window`, `width` by `height`, the world's edges smooth with `smooth` (`FramePass::new`).
    ///
    /// # Safety
    /// `window` is a live native window, and the caller keeps it longer than the output.
    #[cfg(target_os = "android")]
    pub unsafe fn window(device: &Arc<Device>, window: *mut vk::ANativeWindow, width: u32, height: u32, smooth: bool, fxaa: bool) -> Result<Output, VulkanError> {
        // Safety: the caller's word.
        let swapchain = unsafe { Swapchain::new(device, window, width, height)? };
        Output::new(device, swapchain.format(), vk::ImageLayout::PRESENT_SRC_KHR, smooth, fxaa, Target::Window(Box::new(swapchain)))
    }

    /// Draws the map `width` by `height` into a picture, turned in it by `turn`, read back with `read_pixels`.
    pub fn picture(device: &Arc<Device>, width: u32, height: u32, turn: Turn, smooth: bool, fxaa: bool) -> Result<Output, VulkanError> {
        let (width, height) = turn.size((width, height));
        let image = Image::picture(device, PICTURE_FORMAT, width, height)?;
        Output::new(device, PICTURE_FORMAT, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, smooth, fxaa, Target::Picture(image, turn))
    }

    fn new(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout, smooth: bool, fxaa: bool, target: Target) -> Result<Output, VulkanError> {
        let (pass, targets, fxaa, endure_post) = Output::passes(device, format, left_in, smooth, fxaa, false, &target)?;
        let wants_fxaa = fxaa.is_some();
        Ok(Output {
            device: device.clone(),
            ring: Ring::new(device)?,
            pass,
            targets,
            fxaa,
            endure_post,
            endure_post_env: EndureEnvironmentConfig::default(),
            endure_post_time: 0.0,
            endure_light_camera: None,
            endure_lamp_instances: Vec::new(),
            target,
            format,
            left_in,
            smooth,
            wants_fxaa,
            wants_endure_post: false,
        })
    }

    /// The frame's pass and what it draws into: the target's pictures, or
    /// with `fxaa` / `endure_post` a picture of the engine's own, which the last pass then
    /// carries onto them. The two passes of the frame differ in nothing a
    /// pipeline is built by, so the pipelines of the one draw in the other.
    #[allow(clippy::type_complexity)]
    fn passes(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout, smooth: bool, fxaa: bool, endure_post: bool, target: &Target) -> Result<(FramePass, Targets, Option<Fxaa>, Option<EndurePost>), VulkanError> {
        if endure_post {
            let post = EndurePost::new(device, format, left_in, target.size(), &target.views())?;
            let pass = FramePass::new_with_sampled_depth(device, format, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, smooth, true)?;
            let targets = Targets::new_with_sampled_depth(device, &pass, target.size(), target.turn(), &[post.scene().view()], true)?;
            return Ok((pass, targets, None, Some(post)));
        }
        if !fxaa {
            let pass = FramePass::new(device, format, left_in, smooth)?;
            let targets = Targets::new(device, &pass, target.size(), target.turn(), &target.views())?;
            return Ok((pass, targets, None, None));
        }
        let fxaa = Fxaa::new(device, format, left_in, target.size(), &target.views())?;
        let pass = FramePass::new(device, format, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, smooth)?;
        let targets = Targets::new(device, &pass, target.size(), target.turn(), &[fxaa.scene().view()])?;
        Ok((pass, targets, Some(fxaa), None))
    }

    /// Smooths the frames to come after they are drawn (`fxaa`), or no longer does.
    pub fn set_fxaa(&mut self, fxaa: bool) -> Result<(), VulkanError> {
        self.wants_fxaa = fxaa;
        if self.wants_endure_post || fxaa == self.fxaa.is_some() || self.is_parked() {
            return Ok(());
        }
        (self.pass, self.targets, self.fxaa, self.endure_post) = Output::passes(&self.device, self.format, self.left_in, self.smooth, fxaa, false, &self.target)?;
        Ok(())
    }

    /// Enables or disables Endure fullscreen bloom/post-processing (`endure/endure-post.wgsl`).
    pub fn set_endure_post(&mut self, enabled: bool) -> Result<(), VulkanError> {
        self.wants_endure_post = enabled;
        if enabled == self.endure_post.is_some() || self.is_parked() {
            return Ok(());
        }
        self.device.wait_idle();
        (self.pass, self.targets, self.fxaa, self.endure_post) = Output::passes(&self.device, self.format, self.left_in, self.smooth, self.wants_fxaa, enabled, &self.target)?;
        Ok(())
    }

    /// Updates environment/time/lamp-light parameters consumed by `EndurePost` when active.
    pub fn set_endure_post_params(
        &mut self,
        env: EndureEnvironmentConfig,
        time_seconds: f32,
        light_camera: Option<&[u8; crate::endure::ENDURE_LIGHT_CAMERA_BYTES as usize]>,
        lamp_instances: &[[f32; 8]],
    ) {
        self.endure_post_env = env;
        self.endure_post_time = time_seconds;
        self.endure_light_camera = light_camera.copied();
        self.endure_lamp_instances.clear();
        self.endure_lamp_instances.extend_from_slice(lamp_instances);
    }

    pub fn format(&self) -> vk::Format {
        self.format
    }

    /// Whether the window is gone and another is waited for (`leave_window`).
    pub fn is_parked(&self) -> bool {
        #[cfg(target_os = "android")]
        let parked = matches!(self.target, Target::Parked(..));
        #[cfg(not(target_os = "android"))]
        let parked = false;
        parked
    }

    /// Lets go of the window, which is going away: its pictures and its
    /// surface are destroyed, and no frame is drawn until `set_window`.
    /// Everything else the map was drawn with stays.
    #[cfg(target_os = "android")]
    pub fn leave_window(&mut self) {
        if matches!(self.target, Target::Window(_)) {
            self.device.wait_idle();
            self.target = Target::Parked(self.target.size(), self.target.turn());
        }
    }

    /// Draws into another window from now on, `width` by `height`. False,
    /// with nothing changed, when its pictures are of another format than
    /// the pipelines were built for, and for an output that draws a
    /// picture: the map then needs an engine made anew.
    ///
    /// # Safety
    /// `window` is a live native window, and the caller keeps it longer than the output draws to it.
    #[cfg(target_os = "android")]
    pub unsafe fn set_window(&mut self, window: *mut vk::ANativeWindow, width: u32, height: u32) -> Result<bool, VulkanError> {
        if matches!(self.target, Target::Picture(..)) {
            return Ok(false);
        }
        self.device.wait_idle();
        // Safety: the caller's word.
        let swapchain = unsafe { Swapchain::new(&self.device, window, width, height)? };
        if swapchain.format() != self.format {
            return Ok(false);
        }
        self.target = Target::Window(Box::new(swapchain));
        (self.pass, self.targets, self.fxaa, self.endure_post) = Output::passes(&self.device, self.format, self.left_in, self.smooth, self.wants_fxaa, self.wants_endure_post, &self.target)?;
        Ok(true)
    }

    pub fn pass(&self) -> &FramePass {
        &self.pass
    }

    /// The map's size upright, in device pixels.
    pub fn size(&self) -> (u32, u32) {
        self.targets.turn.size((self.targets.width, self.targets.height))
    }

    /// The world's depth, for what the overlay reads of it.
    pub fn world_depth(&self) -> &Image {
        self.targets.scene_depth()
    }

    /// How long the GPU worked on the last frame known to be done, in seconds.
    pub fn last_gpu_seconds(&self) -> Option<f64> {
        self.ring.last_gpu_seconds()
    }

    /// The window changed its size: the pictures and the depths are made again.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), VulkanError> {
        match &mut self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.resize(width, height)?,
            // The window to come brings its own size.
            #[cfg(target_os = "android")]
            Target::Parked(..) => return Ok(()),
            Target::Picture(image, turn) => {
                let (width, height) = turn.size((width, height));
                *image = Image::picture(&self.device, PICTURE_FORMAT, width, height)?;
            }
        }
        let views = self.target.views();
        let pictures = if let Some(post) = &mut self.endure_post {
            post.resize(&self.device, self.format, self.target.size(), &views)?;
            vec![post.scene().view()]
        } else if let Some(fxaa) = &mut self.fxaa {
            fxaa.resize(&self.device, self.format, self.target.size(), &views)?;
            vec![fxaa.scene().view()]
        } else {
            views
        };
        self.targets = Targets::new_with_sampled_depth(&self.device, &self.pass, self.target.size(), self.target.turn(), &pictures, self.endure_post.is_some())?;
        Ok(())
    }

    /// Draws a frame and shows it. False when the window has changed and
    /// shows none until `resize`.
    ///
    /// The picture is asked for last, once the frame's CPU work is done: the
    /// screen may keep the frame waiting for one, and what the frame waits
    /// with is then already resolved, not the next frame's work.
    pub fn draw(&mut self, base: RenderPassAvailability, clear_color: [f32; 4], shadows: &ShadowTargets, context: &FrameContext, subsystems: &mut [&mut dyn RenderSubsystem]) -> Result<bool, VulkanError> {
        if self.is_parked() {
            return Ok(false);
        }
        let frame = self.ring.begin()?;
        let layers = frame::update(base, context, &frame, subsystems)?;
        self.ring.record(&frame)?;
        let index = match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.acquire(&frame)?,
            #[cfg(target_os = "android")]
            Target::Parked(..) => None,
            Target::Picture(..) => Some(0),
        };
        let Some(index) = index else {
            // What came for the images is recorded already, and goes without a picture.
            self.ring.submit(frame, None)?;
            return Ok(false);
        };
        // A frame smoothed or post-processed after it is drawn goes into the one picture of the engine's own.
        let redirected = self.endure_post.is_some() || self.fxaa.is_some();
        let picture = Picture { pass: &self.pass, targets: &self.targets, index: if redirected { 0 } else { index }, clear_color, shadows };
        frame::draw(&self.device, &frame, &picture, &layers, context, subsystems);
        if let Some(post) = &self.endure_post {
            post.draw(
                &self.device,
                &frame,
                index,
                &self.endure_post_env,
                self.endure_post_time,
                self.targets.scene_depth(),
                self.endure_light_camera.as_ref(),
                &self.endure_lamp_instances,
            );
        } else if let Some(fxaa) = &self.fxaa {
            fxaa.draw(&self.device, &frame, index);
        }
        match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => {
                self.ring.submit(frame, Some(swapchain.drawn(index)))?;
                swapchain.present(index)
            }
            #[cfg(target_os = "android")]
            Target::Parked(..) => self.ring.submit(frame, None).map(|()| false),
            Target::Picture(..) => self.ring.submit(frame, None).map(|()| true),
        }
    }

    /// The last frame as the picture's RGBA rows, top first, `None` for a window's.
    pub fn read_pixels(&self) -> Option<Result<Vec<u8>, VulkanError>> {
        match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(_) => None,
            #[cfg(target_os = "android")]
            Target::Parked(..) => None,
            Target::Picture(image, _) => Some(image.read()),
        }
    }
}
