// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The core's WGSL made SPIR-V, which Vulkan reads.

use naga::ShaderStage;
use naga::back::pipeline_constants::process_overrides;
use naga::back::spv;
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};

use super::device::VulkanError;
use super::turn::turn_the_entries;

/// A module read, turned with the picture (`turn`) and checked once, from which each pipeline takes its two
/// entry points under its own constants.
pub struct Shader {
    name: String,
    module: naga::Module,
    info: ModuleInfo,
}

impl Shader {
    pub fn new(name: &str, wgsl: &str) -> Result<Shader, VulkanError> {
        let mut module = naga::front::wgsl::parse_str(wgsl).map_err(|error| VulkanError::new(error.emit_to_string_with_path(wgsl, name)))?;
        turn_the_entries(&mut module);
        let info = Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module).map_err(|error| VulkanError::new(error.emit_to_string_with_path(wgsl, name)))?;
        Ok(Shader { name: name.to_owned(), module, info })
    }

    /// An entry point as SPIR-V 1.3, Vulkan 1.1's, the module's override
    /// constants set to `constants` by name, and to their defaults where it
    /// says nothing. The depth textures it loads from are read as what an
    /// earlier subpass left at the fragment's own pixel
    /// (`read_depth_of_the_pass`), since no pass of the renderer keeps its
    /// depth for a later one.
    pub fn spirv(&self, stage: ShaderStage, entry: &str, constants: &[(&str, f64)]) -> Result<Vec<u32>, VulkanError> {
        let failed = |error: &dyn std::fmt::Display| VulkanError::new(format!("{} {entry}: {error}", self.name));
        // A constant the module does not have is a slip naga would not tell.
        if let Some((name, _)) = constants.iter().find(|(name, _)| !self.module.overrides.iter().any(|(_, constant)| constant.name.as_deref() == Some(name))) {
            return Err(failed(&format!("no constant {name}")));
        }
        let constants = constants.iter().map(|&(name, value)| (name.to_owned(), value)).collect();
        let (module, info) = process_overrides(&self.module, &self.info, Some((stage, entry)), &constants).map_err(|error| failed(&error))?;
        // No loop of these shaders lacks an end, and no index leaves its array.
        let mut options = spv::Options { lang_version: (1, 3), force_loop_bounding: false, ..Default::default() };
        // The viewport turns the picture upright (`pass`), as Vulkan 1.1 can, and not the shader. The depths the shaders write are in range.
        options.flags.remove(spv::WriterFlags::ADJUST_COORDINATE_SPACE | spv::WriterFlags::CLAMP_FRAG_DEPTH);
        let words = spv::write_vec(&module, &info, &options, Some(&spv::PipelineOptions { shader_stage: stage, entry_point: entry.to_owned() })).map_err(|error| failed(&error))?;
        Ok(read_depth_of_the_pass(words))
    }
}

/// SPIR-V's numbers the rewrite below reads and writes.
mod op {
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_IMAGE: u32 = 25;
    pub const LOAD: u32 = 61;
    pub const DECORATE: u32 = 71;
    pub const VARIABLE: u32 = 59;
    pub const TYPE_POINTER: u32 = 32;
    pub const IMAGE_FETCH: u32 = 95;
    pub const IMAGE_READ: u32 = 98;
    pub const CAPABILITY_INPUT_ATTACHMENT: u32 = 40;
    pub const DECORATION_INPUT_ATTACHMENT_INDEX: u32 = 43;
    pub const DIM_2D: u32 = 1;
    pub const DIM_SUBPASS_DATA: u32 = 6;
    /// The image is read without a sampler.
    pub const READ_ALONE: u32 = 2;
}

/// `words` with the 2D depth textures that are fetched from (WGSL's
/// `textureLoad`) made inputs of the pass: what an earlier subpass left at
/// the fragment's own pixel, still in the GPU's tile memory. WGSL has no
/// word for them. The shader must fetch at texel (0, 0), which a pass input
/// counts from the fragment, and only one texture is read so.
fn read_depth_of_the_pass(words: Vec<u32>) -> Vec<u32> {
    const HEADER: usize = 5;
    let instructions = |words: &[u32]| {
        let mut spans = Vec::new();
        let mut at = HEADER;
        while at < words.len() {
            let length = (words[at] >> 16) as usize;
            spans.push((words[at] & 0xffff, at, length));
            at += length.max(1);
        }
        spans
    };
    let spans = instructions(&words);
    // The image type: 2D, of depth, neither an array nor multisampled.
    let image = spans.iter().find(|&&(code, at, _)| code == op::TYPE_IMAGE && words[at + 3..at + 7] == [op::DIM_2D, 1, 0, 0]).map(|&(_, at, _)| (at, words[at + 1]));
    let Some((image_at, image)) = image else { return words };
    let loads: Vec<u32> = spans.iter().filter(|&&(code, at, _)| code == op::LOAD && words[at + 1] == image).map(|&(_, at, _)| words[at + 2]).collect();
    if !spans.iter().any(|&(code, at, _)| code == op::IMAGE_FETCH && loads.contains(&words[at + 3])) {
        return words;
    }
    let pointer = spans.iter().find(|&&(code, at, _)| code == op::TYPE_POINTER && words[at + 3] == image).map(|&(_, at, _)| words[at + 1]);
    let variable = spans.iter().find(|&&(code, at, _)| code == op::VARIABLE && Some(words[at + 1]) == pointer).map(|&(_, at, _)| words[at + 2]);
    let mut out = words[..HEADER].to_vec();
    let mut is_decorated = false;
    for (index, &(code, at, length)) in spans.iter().enumerate() {
        let instruction = &words[at..at + length];
        if index == 0 {
            out.extend([2 << 16 | op::CAPABILITY, op::CAPABILITY_INPUT_ATTACHMENT]);
        }
        if code == op::DECORATE && !is_decorated {
            is_decorated = true;
            if let Some(variable) = variable {
                out.extend([4 << 16 | op::DECORATE, variable, op::DECORATION_INPUT_ATTACHMENT_INDEX, 0]);
            }
        }
        if at == image_at {
            let mut image = instruction.to_vec();
            (image[3], image[4], image[7]) = (op::DIM_SUBPASS_DATA, 0, op::READ_ALONE);
            out.extend(image);
        } else if code == op::IMAGE_FETCH && loads.contains(&instruction[3]) {
            // The result's type and name, the image, the place: the level of detail goes.
            out.push(5 << 16 | op::IMAGE_READ);
            out.extend(&instruction[1..5]);
        } else {
            out.extend(instruction);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every module of the core that needs no feature of its own becomes SPIR-V, each entry point of it.
    #[test]
    fn the_core_shaders_translate() {
        let mut refused = Vec::new();
        for source in map_shaders::modules() {
            let code = map_shaders::module(source.path).expect("a module and what it requires");
            for clip_distances in [false, true] {
                let code = map_shaders::clip_distance_variant(&code, clip_distances);
                match Shader::new(source.path, &code) {
                    Ok(shader) => refused.extend(shader.module.entry_points.iter().filter_map(|entry| shader.spirv(entry.stage, &entry.name, &[]).err())),
                    Err(error) => refused.push(error),
                }
            }
        }
        assert!(refused.is_empty(), "{refused:#?}");
    }

    #[test]
    fn a_depth_that_is_fetched_is_read_of_the_pass() {
        let read = "@group(0) @binding(0) var depth: texture_depth_2d;
            @fragment fn main() -> @location(0) vec4f { return vec4f(textureLoad(depth, vec2i(0, 0), 0)); }";
        let words = Shader::new("read", read).expect("a shader").spirv(ShaderStage::Fragment, "main", &[]).expect("its SPIR-V");
        assert!(words.windows(2).any(|pair| pair == [2 << 16 | op::CAPABILITY, op::CAPABILITY_INPUT_ATTACHMENT]));
        assert!(words.contains(&(5 << 16 | op::IMAGE_READ)));
        assert!(!words.iter().any(|word| word & 0xffff == op::IMAGE_FETCH && word >> 16 == 7));
    }

    #[test]
    fn a_constant_the_shader_lacks_is_told() {
        let shader = Shader::new("none", "@fragment fn main() -> @location(0) vec4f { return vec4f(1.0); }").expect("a shader");
        assert!(shader.spirv(ShaderStage::Fragment, "main", &[("kNothing", 1.0)]).is_err());
    }
}
