// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground relief of a map, in the frame's order (the web's
//! `ground-relief-runtime.ts`): the part of the Swift
//! `RenderFrameEngine.collectInput` that sets the relief's state once a
//! frame. The camera reads the terrain it follows off the frame's state
//! between frames (`GroundReliefFrameState::camera_terrain`). The
//! country around the camera, mountains or a plain, is read once the frame
//! is settled (`settle_frame`, the Swift `GroundReliefSurroundings`).

use map_style::style::{Hillshade, TerrainOcclusion};
use map_visibility::rules::FlatRingBand;

use crate::relief::frame::{GroundReliefFrame, GroundReliefFrameState, GroundReliefHillshadeAmounts, GroundReliefHillshadeFade};
use crate::relief::lifts::ground_relief_camera_lift;
use crate::relief::lifts::{GroundReliefSurroundings, TerrainSurroundings};
use crate::relief::settings::{GroundReliefSettings, TerrainSurroundingsSettings};
use crate::relief::store::{ClosedRange, GroundReliefOcclusionKey, GroundReliefStore, GroundReliefTerrainSource, GroundReliefTextures};

/// What the relief reads of a frame before its coverage.
pub struct GroundReliefFrameStart {
    pub planning_zoom: f64,
    pub center_world_mercator: [f64; 2],
    /// Seconds since the last frame, `None` on the first.
    pub delta_time: Option<f64>,
    /// The camera was set outright since the last frame: the rise snaps.
    pub camera_jumped: bool,
    pub render_map_size: f64,
    pub camera_eye: [f64; 3],
    /// Toward the scene's light.
    pub light_direction: [f64; 3],
    /// Whether the frame draws the flat map.
    pub is_flat: bool,
    /// The seconds the store's loads and pauses are timed by.
    pub now: f64,
    /// A debug panel's drags over the style and the settings, none without one.
    pub debug: GroundReliefDebugOverrides,
}

/// What a debug panel drags of the relief over the style and the settings, each `None` for theirs.
#[derive(Default)]
pub struct GroundReliefDebugOverrides {
    pub hillshade_fade: Option<GroundReliefHillshadeFade>,
    pub hillshade_amounts: Option<GroundReliefHillshadeAmounts>,
    pub occlusion: Option<TerrainOcclusion>,
    /// Draws the occlusion of the sky alone, in grey.
    pub occlusion_debug_view: bool,
    pub casts_shadows: Option<bool>,
}

/// What the relief reads of a frame once its coverage is resolved.
pub struct GroundReliefFrameCoverage<'a> {
    pub is_flat: bool,
    /// The zoom of the frame's own tiles (`View::target_zoom`).
    pub tile_zoom: i32,
    pub flat_ring_bands: &'a [FlatRingBand],
    pub center_world_mercator: [f64; 2],
    pub planning_zoom: f64,
}

/// The ground relief of a map, in the frame's order. The map calls
/// `start_frame` before the coverage, which takes `coverage_heights`, then
/// `settle_frame` after it, and every feature of the frame reads `frame`.
pub struct GroundReliefRuntime<X: GroundReliefTextures, S: GroundReliefTerrainSource> {
    pub state: GroundReliefFrameState<X, S>,
    casts_shadows: bool,
    /// The country around the camera across frames, for the smoothing and the hysteresis.
    surroundings: GroundReliefSurroundings,
    surroundings_settings: TerrainSurroundingsSettings,
    /// The frame's seconds since the last, which the surroundings are smoothed over.
    delta_time: f64,
    /// The frame's reading of the country around the camera, `None` off the terrain.
    terrain_surroundings: Option<TerrainSurroundings>,
}

impl<X: GroundReliefTextures, S: GroundReliefTerrainSource> GroundReliefRuntime<X, S> {
    /// `deepest_tile_zoom` is the tileset's deepest zoom.
    pub fn new(relief: &GroundReliefSettings, deepest_tile_zoom: i32, hillshade: &Hillshade, occlusion: &TerrainOcclusion, source: S, textures: X) -> GroundReliefRuntime<X, S> {
        let store = GroundReliefStore::new(relief, source, textures, GroundReliefOcclusionKey::of_style(occlusion));
        GroundReliefRuntime {
            state: GroundReliefFrameState::new(store, relief, deepest_tile_zoom, hillshade, occlusion),
            casts_shadows: relief.casts_shadows,
            surroundings: GroundReliefSurroundings::default(),
            surroundings_settings: relief.surroundings,
            delta_time: 0.0,
            terrain_surroundings: None,
        }
    }

    pub fn store(&self) -> &GroundReliefStore<X, S> {
        &self.state.store
    }

    pub fn store_mut(&mut self) -> &mut GroundReliefStore<X, S> {
        &mut self.state.store
    }

    /// The settings a running map changes in place: the mountains' shadows,
    /// the exaggeration, the collapse, the transition, the camera's
    /// clearance, the surroundings' measure and the style's shading and
    /// occlusion. The rest of the relief is built with it.
    pub fn apply_settings(&mut self, relief: &GroundReliefSettings, hillshade: &Hillshade, occlusion: &TerrainOcclusion) {
        self.casts_shadows = relief.casts_shadows;
        self.surroundings_settings = relief.surroundings;
        self.state.apply(relief);
        self.state.set_style(hillshade, occlusion);
    }

    /// The relief the frame draws by, settled by `settle_frame`.
    pub fn frame(&self) -> GroundReliefFrame<'_, X::Texture> {
        self.state.frame()
    }

    /// The frame's start, before its coverage: the terrain landed since the
    /// last frame taken in, the welds written, the rise and the collapse at
    /// the planning zoom (which a drag over the terrain never moves), the
    /// world scale, the light, the occlusion and the shadows. Whether the
    /// terrain changed, which the frame draws again for.
    pub fn start_frame(&mut self, input: &GroundReliefFrameStart) -> bool {
        // The first frame took no time: its surroundings are what it finds.
        self.delta_time = input.delta_time.unwrap_or(0.0);
        let state = &mut self.state;
        let landed = state.store.take_landed(input.now);
        let welded = state.begin_frame();
        let center = input.is_flat.then_some(input.center_world_mercator);
        state.set_frame(input.planning_zoom, center, input.delta_time, input.camera_jumped);
        // One rise a metre for every tile this frame, the latitude of the point the camera looks at.
        state.set_world_scale(input.center_world_mercator, input.render_map_size);
        let debug = &input.debug;
        state.set_light(input.light_direction, input.camera_eye, debug.hillshade_fade.clone(), debug.hillshade_amounts);
        state.set_occlusion(debug.occlusion.as_ref(), debug.occlusion_debug_view);
        state.set_casts_shadows(self.casts_shadows && debug.casts_shadows != Some(false));
        landed || welded
    }

    /// How far the relief falls and rises about the plane this frame, in
    /// world units from the last frame's datum, at the strength of a
    /// mountain: the coverage reaches the tiles the relief lifts into view
    /// (`ViewInput::relief_heights`). `None` off the terrain and off the flat map.
    pub fn coverage_heights(&self, is_flat: bool) -> Option<(f64, f64)> {
        let relief = self.state.frame();
        if !relief.is_active || !is_flat {
            return None;
        }
        let range: ClosedRange = relief.height_range_metres()?;
        let units = relief.world_units_per_metre * relief.strength;
        Some(((f64::from(range.lower_bound) - relief.datum_metres) * units, (f64::from(range.upper_bound) - relief.datum_metres) * units))
    }

    /// The frame once its coverage is resolved: the rings' terrain, whether
    /// the frame is on the terrain and the datum, read off the terrain as
    /// the frame now draws it, then the country around the point the
    /// camera looks at (`terrain_surroundings`), a few dozen height lookups
    /// on the CPU.
    pub fn settle_frame(&mut self, input: &GroundReliefFrameCoverage<'_>) {
        let state = &mut self.state;
        state.set_bands(if input.is_flat { input.flat_ring_bands } else { &[] });
        if input.is_flat {
            let active = input.tile_zoom >= state.from_tile_zoom && state.is_visible(input.planning_zoom);
            state.set_active(active);
            if let Some(datum) = ground_relief_camera_lift::datum_metres(&state.frame(), input.center_world_mercator, input.tile_zoom) {
                state.set_datum(datum);
            }
        } else {
            state.set_active(false);
            state.set_datum(0.0);
        }
        self.terrain_surroundings = self.surroundings.update(&self.state.frame(), input.center_world_mercator, &self.surroundings_settings, self.delta_time);
    }

    /// Mountains or a plain around the point the camera looks at, as the
    /// last frame read it: `None` off the terrain, and while the terrain
    /// under the point is on its way the first time.
    pub fn terrain_surroundings(&self) -> Option<TerrainSurroundings> {
        self.terrain_surroundings
    }

    /// The view depth the point-locked road widths are stated at on the relief, `None` off it.
    pub fn centre_ground_depth(&self, camera: &[f64; 16], center_world_mercator: [f64; 2], tile_zoom: i32, render_map_size: f64) -> Option<f64> {
        let frame = self.state.frame();
        if !frame.is_active {
            return None;
        }
        ground_relief_camera_lift::centre_ground_depth(&frame, camera, center_world_mercator, tile_zoom, render_map_size)
    }
}
