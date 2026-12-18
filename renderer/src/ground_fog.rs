// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The fog on the flat map's ground (`GroundFogSettings`) as the shaders
//! read it (`GroundFog` in ground-fog.wgsl), its zoom curves resolved at the
//! frame's zoom: the Swift `GroundFogUniform`. It draws nothing of its own:
//! what stands on the map binds it and mixes its colour toward the fog's.
//! The globe has none, and on a map with the globe the fog comes in over a
//! tenth of the unroll's span past the zoom the plane takes over.
//!
//! On the ground relief the fog's heights count from the plane the ground
//! is drawn from (the relief's datum), and with an air over the mountains
//! set (`scene.mountain_ground_fog`) the frame draws the air
//! `mountainousness` of the way from the plain's to it
//! (`TerrainSurroundings::mountainousness`).

use map_camera::{PresentationSettings, SurfaceMode};
use map_style::support::ZoomCurve;

use crate::horizon::SKY_GRADIENT_RADIANS;
use crate::scene::{FogSettings, GroundFogSettings};

/// `GroundFog` in ground-fog.wgsl: five vec4f.
pub const GROUND_FOG_BYTES: u64 = 80;
/// The share of the unroll's span, in zoom, the fog comes in over past the zoom the plane takes over.
pub const MORPH_FADE_SPAN_SHARE: f64 = 0.1;

/// The uniform's values, `GroundFog`'s five vectors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundFogUniform {
    /// The fog's colour at the line and its density at the ground, per meter.
    pub color_and_density: [f64; 4],
    /// The eye in render world units and the meters a unit spans.
    pub eye_and_meters_per_unit: [f64; 4],
    /// The height and the start in meters, the most it veils, the strength.
    pub parameters: [f64; 4],
    /// The sky's colour away from the line and the glow's e-fold, 0 where the fog keeps its own colour.
    pub sky_color_and_gradient: [f64; 4],
    /// The start's softness in meters, the datum, the base altitude, padding.
    pub start_softness: [f64; 4],
}

impl GroundFogUniform {
    /// No fog: strength zero, every colour left as it is.
    pub const DISABLED: GroundFogUniform = GroundFogUniform { color_and_density: [0.0; 4], eye_and_meters_per_unit: [0.0, 0.0, 1.0, 1.0], parameters: [1.0, 0.0, 0.0, 0.0], sky_color_and_gradient: [0.0; 4], start_softness: [0.0; 4] };

    /// The bytes the shaders read.
    pub fn bytes(&self) -> [u8; GROUND_FOG_BYTES as usize] {
        let mut out = [0u8; GROUND_FOG_BYTES as usize];
        let values = self.color_and_density.iter().chain(&self.eye_and_meters_per_unit).chain(&self.parameters).chain(&self.sky_color_and_gradient).chain(&self.start_softness);
        for (bytes, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            bytes.copy_from_slice(&(*value as f32).to_le_bytes());
        }
        out
    }
}

/// What a frame's fog is resolved from.
pub struct GroundFogInput<'a> {
    pub fog: &'a GroundFogSettings,
    /// The air over the mountains, `None` for the plain's everywhere.
    pub mountain_fog: Option<&'a GroundFogSettings>,
    pub sky: &'a FogSettings,
    pub presentation: &'a PresentationSettings,
    pub surface: SurfaceMode,
    /// The CPU camera's eye, in render world units.
    pub eye: [f64; 3],
    /// Render world units a meter spans at the camera's latitude.
    pub world_units_per_meter: f64,
    /// The planning zoom: the air is the same whichever zoom the camera settles on.
    pub zoom: f64,
    /// Whether the frame is on the ground relief.
    pub on_ground_relief: bool,
    /// The altitude of the plane the ground is drawn from, in metres: the
    /// terrain under the point the camera looks at on the relief, 0 off it.
    pub datum_metres: f64,
    /// How mountainous the country around the camera reads, 0 on a plain
    /// and off the terrain (`TerrainSurroundings::mountainousness`).
    pub mountainousness: f64,
    /// The fog the buildings and the models draw with: the frame's, at the
    /// share of it that veils them (`GroundFogSettings::veils_buildings`).
    pub for_buildings: bool,
}

/// How much of the fog is in at a camera zoom: 1 on a map without the
/// globe, else a smoothstep from 0 at the zoom the plane takes over to 1 a
/// `MORPH_FADE_SPAN_SHARE` of the unroll's span on. The sphere's shaders
/// draw no fog, so the plane's first frame would otherwise show it at once.
pub fn morph_fade(presentation: &PresentationSettings, zoom: f64) -> f64 {
    if !presentation.is_globe_enabled {
        return 1.0;
    }
    let span = presentation.automatic_transition_span.max(0.0);
    let plane_zoom = presentation.automatic_transition_start_zoom + span;
    let width = (span * MORPH_FADE_SPAN_SHARE).max(1e-6);
    map_geo::ease::smooth((zoom - plane_zoom) / width)
}

/// The fog a frame draws with. With an air over the mountains both airs
/// are read at the zoom and mixed number by number (`Air`), the switches
/// among them as shares, so a pan from a plain into a range fades one air
/// into the other and an air switched off fades the fog out.
pub fn resolve(input: &GroundFogInput) -> GroundFogUniform {
    let zoom = input.zoom;
    let sky = input.sky;
    let mut air = Air::new(input.fog, sky, zoom, input.on_ground_relief);
    if let Some(mountain_fog) = input.mountain_fog
        && input.mountainousness > 0.0
    {
        air = Air::mix(&air, &Air::new(mountain_fog, sky, zoom, input.on_ground_relief), input.mountainousness.min(1.0));
    }
    let mut strength = morph_fade(input.presentation, zoom) * air.is_on;
    if input.for_buildings {
        strength *= air.veils_buildings;
    }
    let maximum_opacity = air.maximum_opacity.clamp(0.0, 1.0);
    let units_per_meter = input.world_units_per_meter;
    // Not a number counts as none.
    let positive = |value: f64| value > 0.0 && value.is_finite();
    if input.surface != SurfaceMode::Flat || !positive(strength) || !positive(maximum_opacity) || !positive(units_per_meter) {
        return GroundFogUniform::DISABLED;
    }
    let sky_color = sky.sky_color.value_f64(zoom);
    let [r, g, b] = air.color;
    let eye = input.eye;
    GroundFogUniform {
        color_and_density: [r, g, b, air.density_per_meter],
        eye_and_meters_per_unit: [eye[0], eye[1], eye[2], 1.0 / units_per_meter],
        parameters: [air.height_meters.max(1e-3), air.start_distance_meters, maximum_opacity, strength],
        sky_color_and_gradient: [sky_color[0], sky_color[1], sky_color[2], air.sky_gradient],
        // With the heights from sea level the fog's heights are the
        // ground's own altitudes: the plane's plus the datum.
        start_softness: [air.start_softness_meters, air.datum_share * input.datum_metres, air.base_altitude_meters, 0.0],
    }
}

/// One air at a zoom, as numbers: every curve read there and every switch
/// a share, 0 or 1, so two airs mix (`mix`) into the one the uniform is
/// built from.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Air {
    /// 1 with the fog on, 0 off.
    is_on: f64,
    density_per_meter: f64,
    height_meters: f64,
    start_distance_meters: f64,
    start_softness_meters: f64,
    maximum_opacity: f64,
    color: [f64; 3],
    /// The e-fold of the horizon's glow where the fog takes the sky's colour, 0 where it keeps its own.
    sky_gradient: f64,
    /// 1 with the heights from sea level: the datum's share.
    datum_share: f64,
    /// The altitude the density is stated at, 0 with the heights from the plane.
    base_altitude_meters: f64,
    /// 1 where the fog veils the buildings and the models.
    veils_buildings: f64,
}

impl Air {
    /// The air's values at `zoom`. The colour is the fog's own or the
    /// horizon's. Asked to, the fog takes the sky's colour above the line
    /// where the horizon paints a sky. On the ground relief it keeps its own
    /// everywhere: the line is the plane's, not the terrain's, and a hill
    /// crossing it would turn from the fog's colour to the sky's along that
    /// line, a seam across the hill.
    fn new(fog: &GroundFogSettings, sky: &FogSettings, zoom: f64, on_ground_relief: bool) -> Air {
        let length = |curve: &ZoomCurve| curve.value_f64(zoom).max(0.0);
        let share = |on: bool| if on { 1.0 } else { 0.0 };
        let takes_sky = fog.takes_sky_color && sky.is_enabled && !on_ground_relief;
        Air {
            is_on: share(fog.is_enabled),
            // The settings state the density per kilometer, the shader per meter.
            density_per_meter: length(&fog.density_per_kilometer) / 1000.0,
            height_meters: length(&fog.height_meters),
            start_distance_meters: length(&fog.start_distance_meters),
            start_softness_meters: length(&fog.start_softness_meters),
            maximum_opacity: fog.maximum_opacity.value_f64(zoom),
            color: fog.color.as_ref().unwrap_or(&sky.horizon_color).value_f64(zoom),
            sky_gradient: if takes_sky { SKY_GRADIENT_RADIANS } else { 0.0 },
            datum_share: share(fog.heights_from_sea_level),
            base_altitude_meters: if fog.heights_from_sea_level { fog.base_altitude_meters } else { 0.0 },
            veils_buildings: share(fog.veils_buildings),
        }
    }

    /// The air `share` of the way from `a` to `b`, every number alike.
    fn mix(a: &Air, b: &Air, share: f64) -> Air {
        let t = share.clamp(0.0, 1.0);
        let blend = |x: f64, y: f64| x + (y - x) * t;
        Air {
            is_on: blend(a.is_on, b.is_on),
            density_per_meter: blend(a.density_per_meter, b.density_per_meter),
            height_meters: blend(a.height_meters, b.height_meters),
            start_distance_meters: blend(a.start_distance_meters, b.start_distance_meters),
            start_softness_meters: blend(a.start_softness_meters, b.start_softness_meters),
            maximum_opacity: blend(a.maximum_opacity, b.maximum_opacity),
            color: [0, 1, 2].map(|index| blend(a.color[index], b.color[index])),
            sky_gradient: blend(a.sky_gradient, b.sky_gradient),
            datum_share: blend(a.datum_share, b.datum_share),
            base_altitude_meters: blend(a.base_altitude_meters, b.base_altitude_meters),
            veils_buildings: blend(a.veils_buildings, b.veils_buildings),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input<'a>(fog: &'a GroundFogSettings, sky: &'a FogSettings, presentation: &'a PresentationSettings, surface: SurfaceMode, zoom: f64) -> GroundFogInput<'a> {
        GroundFogInput { fog, mountain_fog: None, sky, presentation, surface, eye: [0.1, -0.2, 0.3], world_units_per_meter: 1e-4, zoom, on_ground_relief: false, datum_metres: 0.0, mountainousness: 0.0, for_buildings: false }
    }

    #[test]
    fn the_fog_comes_in_past_the_unroll_and_never_on_the_globe() {
        let presentation = crate::settings::day().presentation;
        assert_eq!(morph_fade(&presentation, 7.0), 0.0);
        assert!((morph_fade(&presentation, 7.05) - 0.5).abs() < 1e-12);
        assert_eq!(morph_fade(&presentation, 7.1), 1.0);
        let (fog, sky) = (crate::settings::day().scene.ground_fog, crate::settings::day().scene.fog);
        assert_eq!(resolve(&input(&fog, &sky, &presentation, SurfaceMode::Spherical, 12.0)), GroundFogUniform::DISABLED);
        // Below zoom 8 its opacity is zero: no fog either.
        assert_eq!(resolve(&input(&fog, &sky, &presentation, SurfaceMode::Flat, 7.5)), GroundFogUniform::DISABLED);
        let off = GroundFogSettings { is_enabled: false, ..crate::settings::day().scene.ground_fog };
        assert_eq!(resolve(&input(&off, &sky, &presentation, SurfaceMode::Flat, 12.0)), GroundFogUniform::DISABLED);
    }

    #[test]
    fn the_fog_reads_its_curves_at_the_zoom_in_the_airs_colour() {
        let presentation = crate::settings::day().presentation;
        let (fog, sky) = (crate::settings::day().scene.ground_fog, crate::settings::day().scene.fog);
        let uniform = resolve(&input(&fog, &sky, &presentation, SurfaceMode::Flat, 12.0));
        // At a stop the curves give the stop's value: 0.06 per kilometer, 8 km, from 40 km, over 150 km.
        assert_eq!(&uniform.color_and_density[..3], &sky.horizon_color.value_f64(12.0));
        assert!((uniform.color_and_density[3] - 0.06e-3).abs() < 1e-9);
        assert!((uniform.parameters[0] - 8000.0).abs() < 1e-3 && (uniform.parameters[1] - 40_000.0).abs() < 1e-3);
        assert_eq!([uniform.parameters[2], uniform.parameters[3]], [1.0, 1.0]);
        assert!((uniform.start_softness[0] - 150_000.0).abs() < 1e-2);
        assert_eq!(uniform.eye_and_meters_per_unit, [0.1, -0.2, 0.3, 1e4]);
        assert_eq!(uniform.sky_color_and_gradient[3], 0.0, "the day's fog keeps its own colour");
        // Between stops the lengths follow the map's scale: halfway in zoom, the geometric mean.
        let between = resolve(&input(&fog, &sky, &presentation, SurfaceMode::Flat, 14.0));
        assert!((between.parameters[0] - (8000.0f64 * 150.0).sqrt()).abs() < 1.0, "{}", between.parameters[0]);
        // A colour of its own, and the sky's above the line when asked.
        let own = GroundFogSettings { color: Some([0.5, 0.4, 0.3].into()), takes_sky_color: true, ..crate::settings::day().scene.ground_fog };
        let uniform = resolve(&input(&own, &sky, &presentation, SurfaceMode::Flat, 12.0));
        assert_eq!(&uniform.color_and_density[..3], &[0.5f32, 0.4, 0.3].map(f64::from));
        assert!((uniform.sky_color_and_gradient[3] - SKY_GRADIENT_RADIANS).abs() < 1e-12);
    }

    #[test]
    fn the_mountains_air_comes_in_with_the_mountainousness_from_the_reliefs_datum() {
        let presentation = crate::settings::day().presentation;
        let scene = crate::settings::day().scene;
        let (plain, sky) = (scene.ground_fog, scene.fog);
        let mountains = GroundFogSettings { color: Some([0.9, 0.2, 0.1].into()), veils_buildings: false, ..scene.mountain_ground_fog.clone().expect("the day's mountain air") };
        let on_relief = |mountainousness: f64, for_buildings: bool| GroundFogInput { mountain_fog: Some(&mountains), on_ground_relief: true, datum_metres: 1200.0, mountainousness, for_buildings, ..input(&plain, &sky, &presentation, SurfaceMode::Flat, 12.0) };
        let plain_air = resolve(&on_relief(0.0, false));
        assert_eq!(plain_air, resolve(&GroundFogInput { mountain_fog: None, ..on_relief(1.0, false) }), "no mountain air, the plain's everywhere");
        assert_eq!(plain_air.start_softness[1], 1200.0, "the heights from sea level count from the datum");
        let mountain_air = resolve(&on_relief(1.0, false));
        assert_eq!(&mountain_air.color_and_density[..3], &[0.9f32, 0.2, 0.1].map(f64::from));
        assert!((mountain_air.start_softness[2] - 1500.0).abs() < 1e-9 && (mountain_air.parameters[0] - 2500.0).abs() < 1e-3, "{mountain_air:?}");
        let half = resolve(&on_relief(0.5, false));
        assert!((half.parameters[0] - (plain_air.parameters[0] + mountain_air.parameters[0]) / 2.0).abs() < 1e-6, "mixed number by number");
        // The buildings stand clear of as much of the fog as the air that does not veil them.
        assert_eq!(resolve(&on_relief(0.0, true)), plain_air);
        assert!((resolve(&on_relief(0.5, true)).parameters[3] - 0.5).abs() < 1e-12);
        assert_eq!(resolve(&on_relief(1.0, true)), GroundFogUniform::DISABLED);
        // On the relief the fog keeps its own colour above the line.
        let skyward = GroundFogSettings { takes_sky_color: true, ..plain.clone() };
        let sky_on = FogSettings { is_enabled: true, ..sky.clone() };
        assert_eq!(resolve(&GroundFogInput { mountain_fog: None, ..on_relief(0.0, false) }.with(&skyward, &sky_on)).sky_color_and_gradient[3], 0.0);
        assert!(resolve(&GroundFogInput { mountain_fog: None, on_ground_relief: false, ..on_relief(0.0, false) }.with(&skyward, &sky_on)).sky_color_and_gradient[3] > 0.0);
    }

    impl<'a> GroundFogInput<'a> {
        fn with(self, fog: &'a GroundFogSettings, sky: &'a FogSettings) -> GroundFogInput<'a> {
            GroundFogInput { fog, sky, ..self }
        }
    }

    #[test]
    fn the_bytes_are_the_shaders_five_vectors() {
        let bytes = GroundFogUniform::DISABLED.bytes();
        let float = |index: usize| f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().expect("four bytes"));
        assert_eq!([float(6), float(7), float(8), float(11)], [1.0, 1.0, 1.0, 0.0], "the strength, parameters.w, is zero");
    }
}
