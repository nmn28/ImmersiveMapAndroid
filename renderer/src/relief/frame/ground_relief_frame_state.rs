// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground relief's state across frames (the web's
//! `ground-relief-frame-state.ts`, the Swift `GroundReliefFrameState`).

use map_style::style::{Hillshade, TerrainOcclusion};
use map_visibility::rules::FlatRingBand;

use super::ground_relief_frame::{GroundReliefFrame, GroundReliefFrameValues};
use super::ground_relief_hillshade::{GroundReliefHillshade, GroundReliefHillshadeAmounts, GroundReliefHillshadeFade, GroundReliefHillshadeInput};
use super::ground_relief_uniform;
use crate::relief::settings::{GroundReliefSettings, ground_relief_tile_zoom};
use crate::relief::store::{GroundReliefDemandFrame, GroundReliefOcclusionKey, GroundReliefStore, GroundReliefTerrainSource, GroundReliefTextures};

/// The ground relief's state across frames, which the frame sets once a
/// frame and reads as a value (`frame`): how far the relief has risen and
/// its rise and collapse over the zooms, the world units a metre rises by,
/// the light the slopes are shaded by, the darkening where the terrain hides
/// the sky, whether the mountains cast shadows, whether the frame is on the
/// terrain and the datum it is drawn from. The terrain tiles are the
/// store's (`store`), which this state tells only the frame's ring bands,
/// what its demand reads of the frame and the key the tiles' occlusion is
/// computed with.
///
/// The frame sets it in order: the frame's start first (`begin_frame`), the
/// zoom (`set_frame`), then the world scale, the light, the occlusion and
/// the shadows, then the bands and whether the frame is on the terrain, and
/// last the datum, read off the terrain as the frame now draws it.
/// Everything after reads `frame`.
pub struct GroundReliefFrameState<X: GroundReliefTextures, S: GroundReliefTerrainSource> {
    pub store: GroundReliefStore<X, S>,
    configured_exaggeration: f64,
    appear_zoom: f64,
    collapse_zoom: f64,
    collapses_where_terrain_is_missing: bool,
    deepest_tile_zoom: i32,
    transition_seconds: f64,
    /// The frame's tile zoom the ground rises from, the tile zoom of
    /// `GroundReliefSettings::appear_zoom`: a frame of coarser tiles, and
    /// whatever stands on them, lies on the plane, and so does the camera.
    pub from_tile_zoom: i32,
    /// The least height the camera keeps over the relief under it.
    pub camera_clearance_metres: f64,
    hillshade_style: Hillshade,
    occlusion_style: TerrainOcclusion,
    occlusion: TerrainOcclusion,
    occlusion_debug_view: bool,
    /// How much of the relief stands: 1 standing, 0 lying in the plane,
    /// between them on its way over `transition_seconds`. Never a function
    /// of the zoom itself: a relief scaled with the zoom breathes with every
    /// drag over the terrain, whose slopes move the zoom.
    standing: f64,
    risen_share: f64,
    strength: f64,
    frame_zoom: f64,
    terrain_is_missing: bool,
    light_direction: [f64; 3],
    camera_eye: [f64; 3],
    hillshade_fade: Option<GroundReliefHillshadeFade>,
    hillshade_amounts: Option<GroundReliefHillshadeAmounts>,
    hillshade: GroundReliefHillshade,
    casts_shadows_enabled: bool,
    world_units_per_metre: f64,
    active: bool,
    datum_metres: f64,
}

impl<X: GroundReliefTextures, S: GroundReliefTerrainSource> GroundReliefFrameState<X, S> {
    /// `deepest_tile_zoom` is the tileset's deepest zoom, which with the
    /// relief's collapse bounds the tiles the relief is drawn on
    /// (`from_tile_zoom`). The store's tiles are computed with the
    /// occlusion's key from here on.
    pub fn new(mut store: GroundReliefStore<X, S>, settings: &GroundReliefSettings, deepest_tile_zoom: i32, hillshade: &Hillshade, occlusion: &TerrainOcclusion) -> GroundReliefFrameState<X, S> {
        store.set_occlusion_key(GroundReliefOcclusionKey::of_style(occlusion));
        let mut state = GroundReliefFrameState {
            store,
            configured_exaggeration: f64::from(settings.exaggeration),
            appear_zoom: settings.appear_zoom,
            collapse_zoom: settings.collapse_zoom,
            collapses_where_terrain_is_missing: settings.collapses_where_terrain_is_missing,
            deepest_tile_zoom,
            transition_seconds: settings.transition_seconds.max(0.0),
            from_tile_zoom: ground_relief_tile_zoom(settings, deepest_tile_zoom),
            camera_clearance_metres: f64::from(settings.camera_clearance_metres.max(0.0)),
            hillshade_style: hillshade.clone(),
            occlusion_style: occlusion.clone(),
            occlusion: occlusion.clone(),
            occlusion_debug_view: false,
            standing: 1.0,
            risen_share: 1.0,
            // Until the first frame: the relief as configured, standing.
            strength: f64::from(settings.exaggeration),
            frame_zoom: 0.0,
            terrain_is_missing: false,
            light_direction: [-0.4, -0.6, 1.0],
            camera_eye: [0.0, 0.0, 1.0],
            hillshade_fade: None,
            hillshade_amounts: None,
            hillshade: GroundReliefHillshade::NONE,
            casts_shadows_enabled: false,
            world_units_per_metre: 0.0,
            active: true,
            datum_metres: 0.0,
        };
        state.resolve_hillshade();
        state.publish_demand_frame();
        state
    }

    /// The settings a running map changes in place: the exaggeration, the
    /// collapse, the transition and the camera's clearance, which the next
    /// frame reads. The rest of the relief is built with it.
    pub fn apply(&mut self, settings: &GroundReliefSettings) {
        self.configured_exaggeration = f64::from(settings.exaggeration);
        self.collapse_zoom = settings.collapse_zoom;
        self.collapses_where_terrain_is_missing = settings.collapses_where_terrain_is_missing;
        self.transition_seconds = settings.transition_seconds.max(0.0);
        self.camera_clearance_metres = f64::from(settings.camera_clearance_metres.max(0.0));
        self.publish_demand_frame();
    }

    /// The values the frame draws the relief by, settled by the setters before it.
    pub fn values(&self) -> GroundReliefFrameValues {
        GroundReliefFrameValues {
            is_active: self.active,
            strength: self.strength,
            standing_share: self.standing,
            datum_metres: self.datum_metres,
            world_units_per_metre: self.world_units_per_metre,
            hillshade: self.hillshade,
            occlusion_uniform: self.occlusion_uniform(),
            casts_shadows: self.casts_shadows_enabled && self.active && self.strength > 0.0,
            from_tile_zoom: self.from_tile_zoom,
            collapse_tile_zoom: self.collapse_tile_zoom(),
        }
    }

    /// The relief as the frame draws it.
    pub fn frame(&self) -> GroundReliefFrame<'_, X::Texture> {
        GroundReliefFrame::new(&self.store, self.values())
    }

    /// How much of the relief stands.
    pub fn standing_share(&self) -> f64 {
        self.standing
    }

    /// Whether the frame is on the terrain (`set_active`).
    pub fn is_active(&self) -> bool {
        self.active
    }

    // The frame's start.

    /// The frame's start, before the frame's commands: the terrain tiles'
    /// edges welded since the last frame are written. Whether any was.
    pub fn begin_frame(&mut self) -> bool {
        self.store.apply_pending_welds()
    }

    // The rise and the collapse.

    /// The frame's zoom, once a frame, before anything of the frame reads
    /// the relief. The relief moves toward standing when the zoom is within
    /// its zooms and toward the plane when it is not, by `delta_time` over
    /// `transition_seconds`, or at once with `snap`. Without a `delta_time`
    /// it is settled where the zoom puts it. `center_world_mercator` is the
    /// point the camera looks at: where the source has no terrain at the
    /// zoom the near ring reads it under that point, the relief moves toward
    /// the plane as past `collapse_zoom`.
    pub fn set_frame(&mut self, zoom: f64, center_world_mercator: Option<[f64; 2]>, delta_time: Option<f64>, snap: bool) {
        self.frame_zoom = zoom;
        self.terrain_is_missing = match center_world_mercator {
            Some(center) if self.collapses_where_terrain_is_missing => {
                let tile_zoom = map_visibility::rule_sets::target_zoom(zoom, self.deepest_tile_zoom);
                self.store.ring_terrain_is_missing(center, tile_zoom)
            }
            _ => false,
        };
        let target = if self.stands(zoom) { 1.0 } else { 0.0 };
        match delta_time {
            Some(delta) if !snap && self.transition_seconds > 0.0 => {
                let step = delta.max(0.0) / self.transition_seconds;
                self.standing = if target > self.standing { (self.standing + step).min(target) } else { (self.standing - step).max(target) };
            }
            _ => self.standing = target,
        }
        let eased = map_geo::ease::smooth(self.standing);
        self.risen_share = eased;
        self.strength = self.configured_exaggeration * eased;
        self.resolve_hillshade();
    }

    /// Whether the rise or the collapse is under way this frame: the frames keep coming while it is.
    pub fn is_transitioning(&self) -> bool {
        self.standing > 0.0 && self.standing < 1.0
    }

    /// Whether the relief stands at a zoom: from `appear_zoom` up to `collapse_zoom`, and not where the source has no terrain for the near ring.
    pub fn stands(&self, zoom: f64) -> bool {
        zoom >= self.appear_zoom && zoom < self.collapse_zoom && !self.terrain_is_missing
    }

    /// Whether anything of the relief stands at a zoom: within its zooms, or still on its way into the plane.
    pub fn is_visible(&self, zoom: f64) -> bool {
        self.stands(zoom) || self.standing > 0.0
    }

    /// The tile zoom of the collapse zoom: the deepest tile zoom whose frames the relief stands on.
    pub fn collapse_tile_zoom(&self) -> i32 {
        if self.collapse_zoom.is_finite() { self.collapse_zoom.max(0.0).floor().min(f64::from(i32::MAX)) as i32 } else { i32::MAX }
    }

    // The frame's world and light.

    /// The frame's world units a metre of terrain rises by, at the latitude
    /// of `center_world_mercator`, on a map `render_map_size` across. One
    /// for every tile and everything on them, so neighbours meet with the
    /// same heights at the same rise.
    pub fn set_world_scale(&mut self, center_world_mercator: [f64; 2], render_map_size: f64) {
        self.world_units_per_metre = ground_relief_uniform::world_units_per_metre(center_world_mercator[1], render_map_size);
        self.resolve_hillshade();
    }

    /// The map style's shading and occlusion, applied live with a new style:
    /// the next `set_light` and `set_occlusion` read them.
    pub fn set_style(&mut self, hillshade: &Hillshade, occlusion: &TerrainOcclusion) {
        self.hillshade_style = hillshade.clone();
        self.occlusion_style = occlusion.clone();
    }

    /// The scene's light this frame (toward the light), which the slopes are shaded by, and the eye they fade with the distance from.
    pub fn set_light(&mut self, direction: [f64; 3], camera_eye: [f64; 3], fade: Option<GroundReliefHillshadeFade>, amounts: Option<GroundReliefHillshadeAmounts>) {
        self.light_direction = direction;
        self.camera_eye = camera_eye;
        self.hillshade_fade = fade;
        self.hillshade_amounts = amounts;
        self.resolve_hillshade();
    }

    fn resolve_hillshade(&mut self) {
        self.hillshade = GroundReliefHillshade::resolve(&GroundReliefHillshadeInput {
            style: &self.hillshade_style,
            light_direction: self.light_direction,
            risen_share: self.risen_share,
            camera_eye: self.camera_eye,
            zoom: self.frame_zoom,
            units_per_metre: self.world_units_per_metre,
            fade: self.hillshade_fade.as_ref(),
            amounts: self.hillshade_amounts,
        });
    }

    /// How the ground is darkened this frame: `style` replaces the map
    /// style's, `None` keeps it. `debug_view` draws the occlusion alone. A
    /// change to what the tiles' occlusion is computed with computes every
    /// tile in again.
    pub fn set_occlusion(&mut self, style: Option<&TerrainOcclusion>, debug_view: bool) {
        self.occlusion_debug_view = debug_view;
        let resolved = style.unwrap_or(&self.occlusion_style);
        if *resolved == self.occlusion {
            return;
        }
        self.occlusion = resolved.clone();
        self.store.set_occlusion_key(GroundReliefOcclusionKey::of_style(&self.occlusion));
    }

    /// The strength the fills darken by this frame and whether they draw the occlusion alone.
    fn occlusion_uniform(&self) -> [f32; 4] {
        let strength = if self.occlusion.is_enabled { self.occlusion.strength.value_f64(self.frame_zoom).clamp(0.0, 1.0) * self.risen_share } else { 0.0 };
        [strength as f32, if self.occlusion_debug_view { 1.0 } else { 0.0 }, 0.0, 0.0]
    }

    /// Whether the mountains may cast their shadows this frame.
    pub fn set_casts_shadows(&mut self, is_enabled: bool) {
        self.casts_shadows_enabled = is_enabled;
    }

    // On the terrain.

    /// The frame's ring bands, which the store reads its rings' terrain by.
    pub fn set_bands(&mut self, bands: &[FlatRingBand]) {
        self.store.set_bands(bands);
    }

    /// Whether the frame is on the terrain: the flat map with tiles of the
    /// relief's zoom or deeper, at a zoom within the relief's zooms or on
    /// its way out of them (`is_visible`).
    pub fn set_active(&mut self, is_active: bool) {
        self.active = is_active;
        self.publish_demand_frame();
    }

    /// The frame's datum (`ground_relief_camera_lift::datum_metres`). The
    /// ground and what stands on it rise by their terrain's height over it,
    /// so the point the camera looks at lies at the world's origin, on the
    /// ground.
    pub fn set_datum(&mut self, metres: f64) {
        self.datum_metres = metres;
    }

    /// What the store's demand reads of the frame (`GroundReliefStore::request`).
    fn publish_demand_frame(&mut self) {
        self.store.demand_frame = GroundReliefDemandFrame { is_active: self.active, from_tile_zoom: self.from_tile_zoom, collapse_tile_zoom: self.collapse_tile_zoom() };
    }

    // The camera.

    /// The camera's terrain (the Swift `makeTerrainFollow`): a pan keeps
    /// the eye's height by the zoom, and the zoom stops at the clearance
    /// over a ridge (`map_camera::terrain`). The terrain is one map at
    /// every zoom, the terrain tiles of `camera_terrain_zoom`, the map the
    /// frame's datum reads too (`ground_relief_camera_lift::datum_metres`).
    /// Read off the map of the frame's own tiles instead, a ray grazing a
    /// ridge answers in a loop: the map of one zoom says ridge, the arm
    /// shortens, the zoom crosses a level, the map of the next zoom says
    /// plain, the arm lengthens, and the camera shakes between the two. The
    /// terrain is read as drawn (`GroundReliefFrame::drawn_metres`), at the
    /// strength of each place, off the last frame's relief. The camera at
    /// `camera_zoom` over tiles coarser than the relief's zoom is over the
    /// plane, like the tiles.
    pub fn camera_terrain(&self, camera_zoom: f64) -> CameraTerrain<'_, X::Texture> {
        let tile_zoom = map_visibility::rule_sets::target_zoom(camera_zoom, self.deepest_tile_zoom);
        let terrain_zoom = self.store.camera_terrain_zoom();
        // One texel of the camera's map: the step the view ray is marched by.
        let texels = f64::from(1u32 << terrain_zoom.clamp(0, 31)) * GroundReliefStore::<X, S>::NOMINAL_TERRAIN_TILE_SIZE as f64;
        CameraTerrain { frame: self.frame(), terrain_zoom, on_plane: tile_zoom < self.from_tile_zoom, clearance_metres: self.camera_clearance_metres, sample_step_world: 1.0 / texels }
    }
}

/// The terrain the camera follows (`GroundReliefFrameState::camera_terrain`):
/// the heights it reads, the clearance it keeps, handed to the camera's
/// controller as a `TerrainFollow`. A value of the moment, made for one
/// move of the camera: nothing of it is kept.
pub struct CameraTerrain<'a, X> {
    frame: GroundReliefFrame<'a, X>,
    terrain_zoom: i32,
    on_plane: bool,
    clearance_metres: f64,
    sample_step_world: f64,
}

impl<X> map_camera::terrain::TerrainHeights for CameraTerrain<'_, X> {
    fn metres(&self, point: [f64; 2]) -> Option<f64> {
        if self.on_plane {
            return Some(0.0);
        }
        self.frame.drawn_metres(point, self.terrain_zoom)
    }
}

impl<X> CameraTerrain<'_, X> {
    /// The terrain as the camera's controller follows it, for a render
    /// world of `globe_radius_scale`.
    pub fn follow(&self, globe_radius_scale: f64) -> map_camera::terrain::TerrainFollow<'_> {
        map_camera::terrain::TerrainFollow { heights: self, clearance_metres: self.clearance_metres, globe_radius_scale, sample_step_world: self.sample_step_world }
    }
}

// Ported from the web's ground-relief-frame-state.test.ts.
#[cfg(test)]
mod tests {
    use map_frame::planner::T;

    use map_camera::terrain::TerrainHeights;

    use super::*;
    use crate::relief::lifts::ground_relief_camera_lift;
    use crate::relief::testing::{FakeAnswer, FakeReliefTextures, FakeTerrainSource, flat_answer, load_until, relief_settings, test_store};
    use crate::relief::tile_parent_at;

    type TestState = GroundReliefFrameState<FakeReliefTextures, FakeTerrainSource>;

    fn close(actual: Option<f64>, expected: f64, accuracy: f64, message: &str) {
        let actual = actual.unwrap_or_else(|| panic!("{message}: none"));
        assert!((actual - expected).abs() <= accuracy, "{message}: {actual} vs {expected}");
    }

    fn state(settings: GroundReliefSettings, answer: impl Fn(T) -> FakeAnswer + Send + 'static, deepest: i32) -> TestState {
        let style = &crate::settings::day().style.theme;
        GroundReliefFrameState::new(test_store(&settings, answer), &settings, deepest, &style.hillshade, &style.terrain_occlusion)
    }

    /// Asks for the tiles' terrain, as frames do, until some terrain over `tile` is in.
    fn wait_for_relief(state: &mut TestState, tiles: &[T], tile: T) -> bool {
        load_until(&mut state.store, tiles, 0.0, |store| store.finest_terrain(tile, tile.z, true).is_some(), 20)
    }

    const TILE: T = T { x: 9647, y: 12321, z: 15 };

    fn middle_of(tile: T, u: f64, v: f64) -> [f64; 2] {
        let count = f64::from(1u32 << tile.z);
        [(f64::from(tile.x) + u) / count, (f64::from(tile.y) + v) / count]
    }

    fn level(metres: f32) -> impl Fn(T) -> FakeAnswer + Send + 'static {
        move |_| flat_answer(metres, 2)
    }

    #[test]
    fn the_elevation_under_a_point_is_read_back_bilinearly() {
        let mut ground = state(relief_settings(|relief| relief.minimum_source_zoom = 15), |_| FakeAnswer::Metres(vec![0.0, 100.0, 0.0, 100.0]), 16);
        assert!(wait_for_relief(&mut ground, &[TILE], TILE));
        close(ground.frame().elevation(middle_of(TILE, 0.625, 0.5), 15), 75.0, 0.01, "bilinear");
        assert_eq!(ground.frame().elevation([0.1, 0.1], 15), None, "terrain not in yet");
    }

    #[test]
    fn the_terrain_under_the_point_looked_at_is_the_datum() {
        let settings = relief_settings(|relief| {
            relief.exaggeration = 2.0;
            relief.minimum_source_zoom = 15;
            relief.camera_terrain_zoom = 15;
        });
        let mut ground = state(settings, level(100.0), 16);
        assert!(wait_for_relief(&mut ground, &[TILE], TILE));
        let datum = ground_relief_camera_lift::datum_metres(&ground.frame(), middle_of(TILE, 0.5, 0.5), 16);
        close(datum, 100.0, 0.01, "the terrain's own metres, before the exaggeration");
        ground.set_datum(datum.unwrap());
        assert_eq!(ground.frame().datum_metres, datum.unwrap());
    }

    #[test]
    fn the_centre_of_the_screen_meets_the_terrain_not_the_plane() {
        let settings = relief_settings(|relief| {
            relief.exaggeration = 2.0;
            relief.minimum_source_zoom = 15;
        });
        let mut ground = state(settings, level(100.0), 16);
        assert!(wait_for_relief(&mut ground, &[TILE], TILE));
        let centre = middle_of(TILE, 0.5, 0.5);
        let render_map_size = 1_000_000.0;
        let units = ground_relief_uniform::world_units_per_metre(centre[1], render_map_size);
        // The camera 1000 m up, looking at the origin at a 60 degree pitch.
        let eye = [0.0, -1000.0 * units * (std::f64::consts::PI / 3.0).tan(), 1000.0 * units];
        let camera = projection_view(eye);
        let plane_depth = camera[15];
        ground.set_world_scale(centre, render_map_size);
        let depth = ground_relief_camera_lift::centre_ground_depth(&ground.frame(), &camera, centre, 16, render_map_size);
        // Along a ray at 60 degrees from the vertical, 200 m of height are 200 / cos(60) = 400 m of depth.
        close(depth, plane_depth - 400.0 * units, units, "on the terrain");
        ground.set_datum(100.0);
        close(ground_relief_camera_lift::centre_ground_depth(&ground.frame(), &camera, centre, 16, render_map_size), plane_depth, units, "from the datum");
        assert_eq!(ground_relief_camera_lift::centre_ground_depth(&ground.frame(), &camera, centre, 9, render_map_size), None, "over tiles below the relief's zoom, the plane's");
    }

    /// A perspective looking from `eye` at the origin, z up, column-major, its w the view depth.
    fn projection_view(eye: [f64; 3]) -> [f64; 16] {
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let normal = |a: [f64; 3]| {
            let length = dot(a, a).sqrt();
            [a[0] / length, a[1] / length, a[2] / length]
        };
        let forward = normal(sub([0.0; 3], eye));
        let right = normal(cross(forward, [0.0, 0.0, 1.0]));
        let up = cross(right, forward);
        let (near, far, f) = (0.01, 100.0, 1.0 / (0.5f64).tan());
        // Rows of the view: right, up, -forward, then the perspective.
        let view_rows = [[right[0], right[1], right[2], -dot(right, eye)], [up[0], up[1], up[2], -dot(up, eye)], [-forward[0], -forward[1], -forward[2], dot(forward, eye)]];
        let a = far / (near - far);
        let b = far * near / (near - far);
        let rows = [
            view_rows[0].map(|value| value * f),
            view_rows[1].map(|value| value * f),
            [0, 1, 2, 3].map(|i| view_rows[2][i] * a + if i == 3 { b } else { 0.0 }),
            [0, 1, 2, 3].map(|i| -view_rows[2][i]),
        ];
        let mut matrix = [0.0; 16];
        for (row, values) in rows.iter().enumerate() {
            for (column, value) in values.iter().enumerate() {
                matrix[column * 4 + row] = *value;
            }
        }
        matrix
    }

    #[test]
    fn a_frame_off_the_terrain_lies_on_the_plane() {
        let settings = relief_settings(|relief| {
            relief.appear_zoom = 12.0;
            relief.minimum_source_zoom = 10;
        });
        let mut ground = state(settings, level(100.0), 16);
        let coarse = T { x: 9647 >> 4, y: 12321 >> 4, z: 11 };
        let centre = middle_of(TILE, 0.5, 0.5);
        assert!(wait_for_relief(&mut ground, &[TILE], TILE));
        assert!(wait_for_relief(&mut ground, &[TILE, coarse], coarse), "on the terrain a coarse far tile rises too");
        assert_eq!(ground.frame().elevation(centre, 15), Some(100.0));
        ground.set_active(false);
        assert!(ground.frame().relief_of_zoom(TILE, TILE.z, true).is_none(), "off the terrain every tile lies on the plane");
        assert!(ground.frame().relief_of_zoom(coarse, coarse.z, true).is_none());
        assert!(ground.frame().relief(TILE, TILE).is_none());
        assert_eq!(ground.frame().elevation(centre, 15), Some(0.0), "the plane under a coarse frame");
        assert_eq!(ground.frame().drawn_metres(centre, 15), Some(0.0));
        ground.set_active(true);
        assert_eq!(ground_relief_camera_lift::datum_metres(&ground.frame(), centre, 11), Some(0.0), "the relief over coarse tiles is drawn from the plane");
        assert_eq!(ground_relief_camera_lift::datum_metres(&ground.frame(), centre, 16), Some(100.0));
    }

    /// The day's camera to zoom 22 and the relief from zoom 12, its terrain and the camera's of zoom 15.
    fn camera_relief() -> (map_camera::CameraSettings, f64, GroundReliefSettings) {
        let day = crate::settings::day();
        let camera = map_camera::CameraSettings { maximum_zoom: 22.0, ..day.camera };
        let settings = relief_settings(|relief| {
            relief.appear_zoom = 12.0;
            relief.minimum_source_zoom = 15;
            relief.camera_terrain_zoom = 15;
        });
        (camera, day.presentation.globe_radius_scale, settings)
    }

    #[test]
    fn a_pan_uphill_through_the_stores_terrain_keeps_the_eyes_altitude() {
        let (camera, globe_radius_scale, settings) = camera_relief();
        // The west column at sea level, the east at 300 m: a slope the eye at this zoom stands well over.
        let mut ground = state(settings, |_| FakeAnswer::Metres(vec![0.0, 300.0, 0.0, 300.0]), 16);
        assert!(wait_for_relief(&mut ground, &[TILE], TILE));
        let (west, east) = (middle_of(TILE, 0.3, 0.5), middle_of(TILE, 0.7, 0.5));
        let mut controller = map_camera::controller::CameraStateController::new(camera);
        controller.set_camera_state(map_camera::CameraState::new(west, 16.5, 0.0, 0.5));
        let terrain = ground.camera_terrain(controller.camera_state().zoom);
        let follow = terrain.follow(globe_radius_scale);
        let (west_metres, east_metres) = (follow.terrain_metres(west).unwrap(), follow.terrain_metres(east).unwrap());
        assert!(east_metres > west_metres + 200.0, "the slope rises eastward");
        let latitude = map_geo::projection::latitude_from_normalized_world_y(west[1]);
        let altitude_before = west_metres + follow.eye_height_metres(16.5, 0.5, latitude);

        let followed = controller.follow_terrain(west, east, &follow);
        assert!(followed.zoom > 16.5, "uphill the arm shortens: a deeper zoom");
        let altitude_after = follow.terrain_metres(followed.center).unwrap() + follow.eye_height_metres(followed.zoom, 0.5, latitude);
        close(Some(altitude_after), altitude_before, 1.0, "the eye keeps its altitude");
        assert_eq!(ground.camera_terrain(11.5).metres(east), Some(0.0), "below the relief's zoom the terrain is the plane");
    }

    #[test]
    fn a_drag_uphill_in_small_steps_keeps_the_eyes_altitude() {
        let (camera, globe_radius_scale, settings) = camera_relief();
        // The north row at 300 m, the south at sea level: a slope rising north. The tiles around it, where the eye stands, are flat.
        let mut ground = state(settings, |asked: T| if asked == TILE { FakeAnswer::Metres(vec![300.0, 300.0, 0.0, 0.0]) } else { flat_answer(0.0, 2) }, 16);
        let below = T { x: 9647, y: 12322, z: 15 };
        assert!(wait_for_relief(&mut ground, &[TILE, below], TILE));
        assert!(wait_for_relief(&mut ground, &[TILE, below], below));
        let south = middle_of(TILE, 0.5, 0.8);
        let mut controller = map_camera::controller::CameraStateController::new(camera);
        controller.set_camera_state(map_camera::CameraState::new(south, 16.5, 0.0, 1.1));
        let terrain = ground.camera_terrain(16.5);
        let follow = terrain.follow(globe_radius_scale);
        let latitude = |state: &map_camera::CameraState| map_geo::projection::latitude_from_normalized_world_y(state.center_world_mercator[1]);
        let altitude = |controller: &map_camera::controller::CameraStateController| {
            let state = controller.camera_state();
            follow.terrain_metres(state.center_world_mercator).unwrap() + follow.eye_height_metres(state.zoom, state.pitch, latitude(&state))
        };
        let eye_ground = |controller: &map_camera::controller::CameraStateController| {
            let state = controller.camera_state();
            follow.eye_ground(state.center_world_mercator, state.zoom, state.pitch, state.bearing, latitude(&state))
        };
        let tiles_count = 32768.0;
        let altitude_before = altitude(&controller);
        let mut steps = Vec::new();
        for _ in 0..40 {
            let before = eye_ground(&controller);
            controller.pan(0.0, 4.0, 1.0, Some(&follow));
            steps.push((before[1] - eye_ground(&controller)[1]) * tiles_count);
            assert!(follow.terrain_metres(controller.camera_state().center_world_mercator).is_some(), "on the terrain");
        }
        let state = controller.camera_state();
        assert!(state.center_world_mercator[1] < south[1] - 0.2 / tiles_count, "the drag went north, uphill");
        let first = steps[0];
        close(steps.last().copied(), first, first * 0.02, &format!("the eye takes the same step over the map up the slope as at its foot: {steps:?}"));
        assert!(state.zoom > 16.5, "uphill the zoom deepens");
        close(Some(altitude(&controller)), altitude_before, 1.0, "the eye keeps its altitude");
    }

    #[test]
    fn the_relief_collapses_at_the_collapse_zoom() {
        let of = |collapse_zoom: f64| {
            relief_settings(move |relief| {
                relief.exaggeration = 2.0;
                relief.collapse_zoom = collapse_zoom;
                relief.transition_seconds = 0.4;
                relief.minimum_source_zoom = 15;
                relief.camera_terrain_zoom = 15;
            })
        };
        assert_eq!(crate::settings::day().ground_relief.collapse_zoom, 13.7, "13.7 in the day's file");
        assert_eq!(crate::settings::day().ground_relief.transition_seconds, 0.3);
        let centre = middle_of(TILE, 0.5, 0.5);
        let mut ground = state(of(14.0), level(100.0), 16);
        assert!(wait_for_relief(&mut ground, &[TILE], TILE));
        let strength = |ground: &TestState| ground.frame().strength_at(centre, 15).unwrap();
        ground.set_frame(13.9, None, Some(1.0 / 60.0), false);
        assert_eq!(strength(&ground), 2.0, "full below the collapse zoom");
        assert!(ground.is_visible(13.9));
        assert!(!ground.is_transitioning());
        ground.set_frame(14.0, None, Some(0.2), false);
        close(Some(ground.standing_share()), 0.5, 1e-6, "halfway down after half the time");
        close(Some(strength(&ground)), 1.0, 1e-6, "eased: half the share is half the strength");
        assert!(ground.is_transitioning());
        assert!(ground.is_visible(14.0), "still on the terrain on the way down");
        close(ground.camera_terrain(16.0).metres(centre), 100.0, 1e-3, "the camera's terrain scales with it");
        ground.set_frame(14.0, None, Some(0.2), false);
        assert_eq!(ground.standing_share(), 0.0);
        assert_eq!(strength(&ground), 0.0, "collapsed");
        assert!(!ground.is_transitioning());
        assert!(!ground.is_visible(14.0), "and the frame is off the terrain once collapsed");
        assert_eq!(ground.camera_terrain(17.0).metres(centre), Some(0.0));
        assert_eq!(ground.frame().elevation(centre, 15), Some(100.0), "the heights themselves are untouched");
        ground.set_frame(13.0, None, Some(0.1), false);
        close(Some(ground.standing_share()), 0.25, 1e-6, "rising back at the same pace");
        assert!(ground.is_visible(13.0), "on the terrain the moment the zoom is back");
        ground.set_frame(13.0, None, None, true);
        assert_eq!(strength(&ground), 2.0, "a snap settles it at once");
        ground.set_frame(16.0, None, None, false);
        assert_eq!(strength(&ground), 0.0, "without a frame time the collapse is settled where the zoom puts it");

        let mut everywhere = state(of(30.0), level(100.0), 16);
        assert!(wait_for_relief(&mut everywhere, &[TILE], TILE));
        everywhere.set_frame(20.0, None, None, false);
        assert_eq!(everywhere.frame().strength_at(centre, 15), Some(2.0), "a collapse zoom past the deepest keeps the relief at every zoom");
        assert!(everywhere.is_visible(20.0));
    }

    #[test]
    fn the_relief_collapses_where_the_source_has_no_terrain_for_the_near_ring() {
        let settings = relief_settings(|relief| {
            relief.appear_zoom = 10.0;
            relief.collapse_zoom = 13.7;
        });
        assert!(crate::settings::day().ground_relief.collapses_where_terrain_is_missing, "on in the day's file");
        // The source stops at zoom 12, as Mapterhorn does without lidar.
        let answer = |asked: T| if asked.z == 13 { FakeAnswer::Missing } else { flat_answer(100.0, 2) };
        let deep = T { x: 4823, y: 6160, z: 13 };
        let point = middle_of(deep, 0.5, 0.5);
        let band = [FlatRingBand { zoom: 13, distance: 1.0, tile_count: 9, terrain_zoom: 13 }];
        let mut ground = state(settings.clone(), answer, 16);
        ground.set_bands(&band);
        ground.set_frame(13.2, Some(point), None, false);
        assert_eq!(ground.standing_share(), 1.0, "stands on the ancestor until the source has answered");
        let parent = tile_parent_at(deep, 12).unwrap();
        assert!(load_until(&mut ground.store, &[deep], 0.0, |store| store.status().missing_count == 1 && store.is_resident(parent), 20), "the source has no zoom 13 here, and its parent is in");
        ground.set_frame(13.2, Some(point), None, false);
        assert_eq!(ground.standing_share(), 0.0, "collapsed: the near ring would draw zoom 12 stretched");
        assert!(!ground.stands(13.2));
        assert!(!ground.is_visible(13.2));
        ground.set_frame(12.9, Some(point), None, false);
        assert_eq!(ground.standing_share(), 1.0, "on zoom 12's own tiles the relief stands again");
        ground.set_frame(13.2, None, None, false);
        assert_eq!(ground.standing_share(), 1.0, "without a point looked at the zoom alone decides");

        let mut on_the_ancestor = state(GroundReliefSettings { collapses_where_terrain_is_missing: false, ..settings }, answer, 16);
        on_the_ancestor.set_bands(&band);
        assert!(load_until(&mut on_the_ancestor.store, &[deep], 0.0, |store| store.status().missing_count == 1, 20));
        on_the_ancestor.set_frame(13.2, Some(point), None, false);
        assert_eq!(on_the_ancestor.standing_share(), 1.0, "off, the relief stands on the ancestor up to the collapse zoom");
    }

    #[test]
    fn the_relief_rises_at_the_appear_zoom() {
        let of = |appear_zoom: f64| {
            relief_settings(move |relief| {
                relief.exaggeration = 2.0;
                relief.appear_zoom = appear_zoom;
                relief.collapse_zoom = 15.0;
                relief.transition_seconds = 0.4;
                relief.minimum_source_zoom = 15;
                relief.camera_terrain_zoom = 15;
            })
        };
        assert_eq!(crate::settings::day().ground_relief.appear_zoom, 10.0, "10 in the day's file");
        let centre = middle_of(TILE, 0.5, 0.5);
        let mut ground = state(of(10.0), level(100.0), 16);
        assert!(wait_for_relief(&mut ground, &[TILE], TILE));
        let strength = |ground: &TestState| ground.frame().strength_at(centre, 15).unwrap();
        ground.set_frame(9.5, None, None, false);
        assert_eq!(strength(&ground), 0.0, "flat below the appear zoom");
        assert!(!ground.is_visible(9.5), "and the frame is off the terrain there");
        assert_eq!(ground.camera_terrain(16.0).metres(centre), Some(0.0), "the camera stands on the plane");
        assert!(ground.is_visible(10.0));
        assert!(ground.is_visible(14.9), "on it up to the collapse");
        ground.set_frame(10.5, None, Some(0.2), false);
        close(Some(ground.standing_share()), 0.5, 1e-6, "halfway up after half the time");
        close(Some(strength(&ground)), 1.0, 1e-6, "eased: half the share is half the strength");
        assert!(ground.is_transitioning());
        close(ground.camera_terrain(16.0).metres(centre), 100.0, 1e-3, "the camera's terrain rises with it");
        ground.set_frame(10.1, None, Some(0.2), false);
        assert_eq!(strength(&ground), 2.0, "full once risen, whatever the zoom within the relief's zooms");
        ground.set_frame(12.7, None, Some(1.0 / 60.0), false);
        assert_eq!(strength(&ground), 2.0, "a zoom's move within them changes nothing: no breathing");
        ground.set_frame(15.0, None, None, false);
        assert_eq!(strength(&ground), 0.0, "the collapse takes it away again on top");

        let mut at_once = state(of(0.0), level(100.0), 16);
        assert!(wait_for_relief(&mut at_once, &[TILE], TILE));
        at_once.set_frame(5.0, None, None, false);
        assert_eq!(at_once.frame().strength_at(centre, 15), Some(2.0), "an appear zoom of 0 draws the relief from the plane's first frame");
    }

    #[test]
    fn the_frame_state_tells_the_stores_demand_where_the_relief_stands() {
        let mut ground = state(
            relief_settings(|relief| {
                relief.appear_zoom = 11.6;
                relief.collapse_zoom = 13.7;
            }),
            level(100.0),
            16,
        );
        assert_eq!(ground.from_tile_zoom, 11, "the tile zoom of the appear zoom");
        assert_eq!(ground.collapse_tile_zoom(), 13);
        assert_eq!(ground.store.demand_frame, GroundReliefDemandFrame { is_active: true, from_tile_zoom: 11, collapse_tile_zoom: 13 });
        ground.set_active(false);
        assert!(!ground.store.demand_frame.is_active);
    }
}
