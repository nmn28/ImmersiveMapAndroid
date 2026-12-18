// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The shading of the ground's slopes this frame (the web's
//! `ground-relief-hillshade.ts`, the Swift `GroundReliefHillshade`).

use map_style::style::Hillshade;
use map_style::support::ZoomCurve;

/// How much the slopes are shaded, the three amounts of a style a debug panel drags live: each 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundReliefHillshadeAmounts {
    pub intensity: f64,
    pub shadow: f64,
    pub highlight: f64,
}

impl GroundReliefHillshadeAmounts {
    /// The amounts, each clamped to 0 to 1.
    pub fn new(intensity: f64, shadow: f64, highlight: f64) -> GroundReliefHillshadeAmounts {
        GroundReliefHillshadeAmounts { intensity: unit(intensity), shadow: unit(shadow), highlight: unit(highlight) }
    }

    /// The amounts a style shades by at a camera zoom.
    pub fn of_style(style: &Hillshade, zoom: f64) -> GroundReliefHillshadeAmounts {
        GroundReliefHillshadeAmounts::new(style.intensity.value_f64(zoom), style.shadow_color.value_f64(zoom)[3], style.highlight_color.value_f64(zoom)[3])
    }
}

/// Where the shading fades, the two curves of a style a debug panel drags live: metres from the eye by the camera zoom.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundReliefHillshadeFade {
    pub start_meters: ZoomCurve,
    pub end_meters: ZoomCurve,
}

/// What the shading is resolved from (`GroundReliefHillshade::resolve`).
pub struct GroundReliefHillshadeInput<'a> {
    pub style: &'a Hillshade,
    /// Toward the light (`SceneLightSettings::direction`), in the flat basis.
    pub light_direction: [f64; 3],
    /// How far the relief has risen, 0 to 1.
    pub risen_share: f64,
    /// The eye in the world, the point it looks at being the world's origin.
    pub camera_eye: [f64; 3],
    /// The camera zoom the style's curves are read at.
    pub zoom: f64,
    pub units_per_metre: f64,
    /// In place of the style's fade.
    pub fade: Option<&'a GroundReliefHillshadeFade>,
    /// In place of the style's amounts.
    pub amounts: Option<GroundReliefHillshadeAmounts>,
}

/// The shading of the ground's slopes this frame (`map_style::style::Hillshade`):
/// the scene's light, the share of the style's intensity the relief's rise
/// leaves, the style's colours, and how it fades with the distance from the
/// eye, as the fills' fragment stages read them (`GroundReliefUniform`,
/// `groundReliefHillshade` in ground-relief.wgsl). Resolved once a frame, so
/// every draw on the relief shades by the same light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundReliefHillshade {
    /// The direction toward the light in the flat basis (+x east, +y north, +z up), unit length, and the amount of shading: zero draws none.
    pub light: [f32; 4],
    pub shadow_color: [f32; 4],
    pub highlight_color: [f32; 4],
    /// The eye in the world, where the fade is measured from.
    pub eye: [f32; 4],
    /// The world distance from the eye the fade starts at, and one over the world distance it takes to fade out.
    pub fade: [f32; 4],
}

fn unit(value: f64) -> f64 {
    value.clamp(0.0, 1.0)
}

impl GroundReliefHillshade {
    /// No shading.
    pub const NONE: GroundReliefHillshade = GroundReliefHillshade { light: [0.0, 0.0, 1.0, 0.0], shadow_color: [0.0; 4], highlight_color: [0.0; 4], eye: [0.0; 4], fade: [0.0; 4] };

    /// The lowest light the slopes are shaded by, the sine of its elevation: about half a degree over the horizon.
    pub const MINIMUM_LIGHT_Z: f32 = 0.01;

    /// The shading of a style under a light with the relief risen by
    /// `risen_share`. A light at or under the horizon shades nothing, and so
    /// does a frame whose rise a metre is not known yet.
    pub fn resolve(input: &GroundReliefHillshadeInput<'_>) -> GroundReliefHillshade {
        let [lx, ly, lz] = input.light_direction;
        let length_squared = lx * lx + ly * ly + lz * lz;
        if length_squared.is_nan() || length_squared <= 1e-12 {
            return GroundReliefHillshade::NONE;
        }
        let style = input.style;
        let mut intensity = style.intensity.value_f64(input.zoom);
        let mut shadow_color = style.shadow_color.value(input.zoom);
        let mut highlight_color = style.highlight_color.value(input.zoom);
        if let Some(amounts) = input.amounts {
            intensity = amounts.intensity;
            shadow_color[3] = amounts.shadow as f32;
            highlight_color[3] = amounts.highlight as f32;
        }
        let (start_curve, end_curve) = match input.fade {
            Some(fade) => (&fade.start_meters, &fade.end_meters),
            None => (&style.fade_start_meters, &style.fade_end_meters),
        };
        let length = length_squared.sqrt();
        let light = [(lx / length) as f32, (ly / length) as f32, (lz / length) as f32];
        let amount = intensity.max(0.0) * unit(input.risen_share);
        let units_per_metre = input.units_per_metre;
        let lit = light[2] > Self::MINIMUM_LIGHT_Z && amount > 0.0 && light.iter().all(|value| value.is_finite());
        if !lit || !units_per_metre.is_finite() || units_per_metre.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return GroundReliefHillshade::NONE;
        }
        // The fade in metres at this zoom, geometric between the stops as a
        // length on the ground runs, then in the world.
        let start_metres = start_curve.value_f64(input.zoom).max(0.0);
        let end_metres = end_curve.value_f64(input.zoom).max(start_metres);
        let start_world = start_metres * units_per_metre;
        let span_world = ((end_metres - start_metres) * units_per_metre).max(start_world.max(units_per_metre) * 1e-3);
        let [ex, ey, ez] = input.camera_eye;
        GroundReliefHillshade {
            light: [light[0], light[1], light[2], amount as f32],
            shadow_color,
            highlight_color,
            eye: [ex as f32, ey as f32, ez as f32, 0.0],
            fade: [start_world as f32, (1.0 / span_world) as f32, 0.0, 0.0],
        }
    }
}

// Ported from the web's ground-relief-hillshade.test.ts.
#[cfg(test)]
mod tests {
    use super::*;
    use map_style::support::RgbaCurve;

    fn close(actual: f64, expected: f64, accuracy: f64, message: &str) {
        assert!((actual - expected).abs() <= accuracy, "{message}: {actual} vs {expected}");
    }

    fn day() -> Hillshade {
        crate::settings::day().style.theme.hillshade.clone()
    }

    fn style(intensity: ZoomCurve, shadow: RgbaCurve) -> Hillshade {
        Hillshade { intensity, shadow_color: shadow, ..day() }
    }

    fn input<'a>(style: &'a Hillshade, light_direction: [f64; 3]) -> GroundReliefHillshadeInput<'a> {
        GroundReliefHillshadeInput { style, light_direction, risen_share: 1.0, camera_eye: [0.0, -30.0, 40.0], zoom: 14.0, units_per_metre: 0.01, fade: None, amounts: None }
    }

    #[test]
    fn the_slopes_are_shaded_by_the_scenes_light_as_the_relief_rises() {
        let style = Hillshade { intensity: ZoomCurve::constant(0.8), ..day() };
        let risen = GroundReliefHillshade::resolve(&input(&style, [0.0, 3.0, 4.0]));
        close(risen.light[0].into(), 0.0, 1e-6, "x");
        close(risen.light[1].into(), 0.6, 1e-6, "y");
        close(risen.light[2].into(), 0.8, 1e-6, "z");
        close(risen.light[3].into(), 0.8, 1e-6, "the style's intensity");
        assert_eq!(risen.shadow_color, style.shadow_color.value(14.0));
        assert_eq!(risen.highlight_color, style.highlight_color.value(14.0));
        let half = GroundReliefHillshade::resolve(&GroundReliefHillshadeInput { risen_share: 0.5, ..input(&style, [0.0, 3.0, 4.0]) });
        close(half.light[3].into(), 0.4, 1e-6, "half risen, half shaded");
        assert_eq!(GroundReliefHillshade::resolve(&input(&style, [1.0, 0.0, -0.1])), GroundReliefHillshade::NONE, "a light under the horizon shades nothing");
        assert_eq!(GroundReliefHillshade::resolve(&input(&Hillshade::none(), [0.0, 3.0, 4.0])), GroundReliefHillshade::NONE);
    }

    #[test]
    fn the_shading_fades_in_metres_by_the_zoom() {
        let style = day();
        let shading = GroundReliefHillshade::resolve(&input(&style, [0.0, 0.0, 1.0]));
        assert_eq!(&shading.eye[..3], &[0.0, -30.0, 40.0]);
        close(shading.fade[0].into(), 40.0, 1e-3, "from 4 km, a hundredth of a unit a metre");
        close(shading.fade[1].into(), 1.0 / 40.0, 1e-6, "out over 4 km more");
        let zoomed_in = GroundReliefHillshade::resolve(&GroundReliefHillshadeInput { zoom: 15.0, ..input(&style, [0.0, 0.0, 1.0]) });
        close(zoomed_in.fade[0].into(), 20.0, 1e-2, "geometric between the stops: half a zoom up");
        let fade = GroundReliefHillshadeFade { start_meters: ZoomCurve::constant(1000.0), end_meters: ZoomCurve::constant(1500.0) };
        let dragged = GroundReliefHillshade::resolve(&GroundReliefHillshadeInput { fade: Some(&fade), ..input(&style, [0.0, 0.0, 1.0]) });
        close(dragged.fade[0].into(), 10.0, 1e-3, "start");
        close(dragged.fade[1].into(), 1.0 / 5.0, 1e-6, "span");
        assert_eq!(GroundReliefHillshade::resolve(&GroundReliefHillshadeInput { units_per_metre: 0.0, ..input(&style, [0.0, 0.0, 1.0]) }), GroundReliefHillshade::NONE, "no rise known, no shading");
    }

    #[test]
    fn the_amounts_replace_the_styles_clamped() {
        let amounts = GroundReliefHillshadeAmounts::new(1.5, -1.0, 0.3);
        assert_eq!(amounts, GroundReliefHillshadeAmounts { intensity: 1.0, shadow: 0.0, highlight: 0.3 });
        let style = day();
        let shaded = GroundReliefHillshade::resolve(&GroundReliefHillshadeInput { amounts: Some(amounts), ..input(&style, [0.0, 0.0, 1.0]) });
        assert_eq!(shaded.light[3], 1.0);
        assert_eq!(shaded.shadow_color[3], 0.0);
        assert_eq!(shaded.highlight_color[3], 0.3);
        let of_style = GroundReliefHillshadeAmounts::of_style(&style, 12.0);
        close(of_style.intensity, 0.76, 1e-6, "the day's intensity");
        close(of_style.shadow, 0.34, 1e-6, "the day's shadow");
        close(of_style.highlight, 0.18, 1e-6, "the day's highlight");
    }

    #[test]
    fn the_shading_follows_the_zoom() {
        let style = style(ZoomCurve::new([(8.0, 0.0), (12.0, 1.0)]), RgbaCurve::new([(8.0, [0.0, 0.0, 0.0, 0.2]), (12.0, [1.0, 0.0, 0.0, 0.6])]));
        let shaded = |zoom: f64| GroundReliefHillshade::resolve(&GroundReliefHillshadeInput { zoom, ..input(&style, [0.0, 0.0, 1.0]) });
        assert_eq!(shaded(8.0).light[3], 0.0);
        close(shaded(10.0).light[3].into(), 0.5, 1e-6, "halfway");
        close(shaded(10.0).shadow_color[3].into(), 0.4, 1e-6, "halfway");
        assert_eq!(shaded(14.0).shadow_color, [1.0, 0.0, 0.0, 0.6]);
    }
}
