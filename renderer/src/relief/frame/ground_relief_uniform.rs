// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Mirror of `GroundReliefUniform` in ground-relief.wgsl (the web's
//! `ground-relief-uniform.ts`, the Swift `GroundReliefUniform`): nine
//! `vec4f`, 144 bytes. The tile's corner and side in the terrain texture its
//! grid rises by and the world units a metre of terrain rises by, then the
//! datum, the frame's strength and the metres the shading's terrain texture
//! spans, then the frame's shading of the slopes and its fade, then the
//! tile's corner and side in the terrain texture its slopes are shaded by,
//! and last the frame's darkening by the occlusion of the sky.

use map_frame::planner::T;

use super::ground_relief_frame::GroundReliefFrameValues;
use crate::relief::lifts::ground_relief::GroundRelief;

/// The uniform's bytes.
pub const GROUND_RELIEF_UNIFORM_BYTES: usize = 144;
/// Its floats.
pub const GROUND_RELIEF_UNIFORM_FLOATS: usize = GROUND_RELIEF_UNIFORM_BYTES / 4;

/// The float offsets of the fields, as the WGSL struct lays them.
pub mod layout {
    pub const PLACEMENT: usize = 0;
    pub const FRAME: usize = 4;
    pub const HILLSHADE_LIGHT: usize = 8;
    pub const HILLSHADE_SHADOW_COLOR: usize = 12;
    pub const HILLSHADE_HIGHLIGHT_COLOR: usize = 16;
    pub const HILLSHADE_EYE: usize = 20;
    pub const HILLSHADE_FADE: usize = 24;
    pub const SHADING: usize = 28;
    pub const OCCLUSION: usize = 32;
}

/// The world units a metre spans at a latitude, by its normalized world mercator y.
pub fn world_units_per_metre(normalized_world_y: f64, render_map_size: f64) -> f64 {
    let latitude = map_geo::projection::latitude_from_normalized_world_y(normalized_world_y);
    f64::from(map_geo::projection::world_units_per_meter(latitude, render_map_size) as f32)
}

/// The ground metres a terrain texture spans a side, in the frame's metres: the tile's side over its share of the texture.
pub fn terrain_side_metres(scale: f32, tile: T, world_units_per_metre: f64, render_map_size: f64) -> f64 {
    let tile_side_world = render_map_size / f64::from(1u32 << tile.z.clamp(0, 31));
    tile_side_world / world_units_per_metre.max(f64::MIN_POSITIVE) / f64::from(scale).max(f64::MIN_POSITIVE)
}

/// The uniform of one tile's draw: `relief` the terrain the grid rises by,
/// `shading` the one the slopes are shaded by (the same where the ring's
/// terrain is no finer than the displacement's), with the frame's datum,
/// rise, shading and darkening.
pub fn uniform<X>(relief: &GroundRelief<'_, X>, shading: &GroundRelief<'_, X>, tile: T, frame: &GroundReliefFrameValues, render_map_size: f64) -> [f32; GROUND_RELIEF_UNIFORM_FLOATS] {
    let mut target = [0.0f32; GROUND_RELIEF_UNIFORM_FLOATS];
    let units_per_metre = frame.world_units_per_metre;
    let mut put = |at: usize, values: [f32; 4]| target[at..at + 4].copy_from_slice(&values);
    put(layout::PLACEMENT, [relief.origin_x, relief.origin_y, relief.scale, units_per_metre as f32]);
    put(layout::FRAME, [frame.datum_metres as f32, relief.strength as f32, terrain_side_metres(shading.scale, tile, units_per_metre, render_map_size) as f32, 0.0]);
    let hillshade = &frame.hillshade;
    put(layout::HILLSHADE_LIGHT, hillshade.light);
    put(layout::HILLSHADE_SHADOW_COLOR, hillshade.shadow_color);
    put(layout::HILLSHADE_HIGHLIGHT_COLOR, hillshade.highlight_color);
    put(layout::HILLSHADE_EYE, hillshade.eye);
    put(layout::HILLSHADE_FADE, hillshade.fade);
    put(layout::SHADING, [shading.origin_x, shading.origin_y, shading.scale, 0.0]);
    put(layout::OCCLUSION, frame.occlusion_uniform);
    target
}

// Ported from the web's ground-relief-uniform.test.ts.
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::relief::frame::ground_relief_hillshade::GroundReliefHillshade;
    use crate::relief::store::{ClosedRange, GroundReliefTile};

    /// The members of a WGSL struct, `(name, type)`, in order.
    fn members(source: &str, name: &str) -> Vec<(String, String)> {
        let start = source.find(&format!("struct {name} {{")).expect("the struct");
        let body = &source[start..];
        let body = &body[body.find('{').expect("its body") + 1..body.find('}').expect("its end")];
        body.lines()
            .filter_map(|line| {
                let line = line.trim().trim_end_matches(',');
                let (member, kind) = line.split_once(':')?;
                (!member.starts_with("//")).then(|| (member.trim().to_owned(), kind.trim().to_owned()))
            })
            .collect()
    }

    #[test]
    fn nine_vec4f_member_for_member_at_the_cpus_float_offsets() {
        let source = map_shaders::source("tile/relief/shaders/ground-relief.wgsl").expect("the relief's shader");
        let list = members(source, "GroundReliefUniform");
        assert!(list.iter().all(|(_, kind)| kind == "vec4f"), "every member a vec4f: {list:?}");
        assert_eq!(list.len() * 16, GROUND_RELIEF_UNIFORM_BYTES);
        let offsets: Vec<usize> = list.iter().enumerate().map(|(index, _)| index * 4).collect();
        assert_eq!(offsets, [layout::PLACEMENT, layout::FRAME, layout::HILLSHADE_LIGHT, layout::HILLSHADE_SHADOW_COLOR, layout::HILLSHADE_HIGHLIGHT_COLOR, layout::HILLSHADE_EYE, layout::HILLSHADE_FADE, layout::SHADING, layout::OCCLUSION]);
        assert!(source.contains("@group(3) @binding(0) var<uniform> relief: GroundReliefUniform;"), "bound where the pipelines bind it");
    }

    #[test]
    fn a_tiles_draw_writes_its_placements_the_frames_values_and_the_shading() {
        let terrain = GroundReliefTile::new(1u32, 2, Arc::new(ground_relief::halves(&[0.0; 4])), ClosedRange::new(0.0, 0.0));
        let raised = GroundRelief { terrain: &terrain, origin_x: 0.25, origin_y: 0.5, scale: 0.25, strength: 2.0, occlusion: None };
        let shading = GroundRelief { origin_x: 0.5, origin_y: 0.75, scale: 0.125, ..raised };
        let hillshade = GroundReliefHillshade { light: [0.0, 0.6, 0.8, 0.5], ..GroundReliefHillshade::NONE };
        let units = world_units_per_metre(0.5, 1000.0);
        let frame = GroundReliefFrameValues { is_active: true, strength: 2.0, standing_share: 1.0, datum_metres: 120.0, world_units_per_metre: units, hillshade, occlusion_uniform: [0.3, 0.0, 0.0, 0.0], casts_shadows: false, from_tile_zoom: 10, collapse_tile_zoom: 13 };
        let tile = T { x: 6, y: 9, z: 4 };
        let target = uniform(&raised, &shading, tile, &frame, 1000.0);
        let at = |field: usize, count: usize| target[field..field + count].to_vec();
        assert_eq!(at(layout::PLACEMENT, 4), [0.25, 0.5, 0.25, units as f32]);
        assert_eq!(at(layout::FRAME, 2), [120.0, 2.0]);
        assert_eq!(target[layout::FRAME + 2], terrain_side_metres(shading.scale, tile, units, 1000.0) as f32, "the metres the shading's terrain spans");
        assert_eq!(at(layout::SHADING, 4), [0.5, 0.75, 0.125, 0.0]);
        assert_eq!(at(layout::HILLSHADE_LIGHT, 4), hillshade.light);
        assert_eq!(at(layout::OCCLUSION, 4), [0.3, 0.0, 0.0, 0.0]);
    }
}
