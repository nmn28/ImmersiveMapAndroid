// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The sizes of a map's pins on the screen, worked out once from the pin
//! settings and the shape (the web's `pin-types.ts`, the Swift `PinStyle`,
//! `PinCountBadgeStyle` and `PinShapeMetrics`). The numbers are the
//! shader's, single precision, so a pin stands where the other ports put it.

use crate::settings::{PinShape, PinShapeKind};

/// The margin a baked shape is drawn inside, in sides of its texture, so
/// its soft edge is not cut by the quad.
pub const BAKED_MARGIN: f64 = 0.02;

/// Where a shape stands in its quad, in fractions of the quad, origin
/// bottom left, y up, as the shader reads them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PinShapeMetrics {
    /// The point of the quad that stands on the pin's coordinate.
    pub anchor: [f32; 2],
    /// The centre of the picture area, and of the circle a pushed pin turns into.
    pub body_center: [f32; 2],
    /// Half the picture area's width and height.
    pub body_half_size: [f32; 2],
    pub is_frameless: bool,
    /// The radius of the circle a pushed pin turns into.
    pub circle_radius: f32,
}

impl PinShapeMetrics {
    /// The metrics of `shape`. `bubble_tail_height` is the built-in
    /// bubble's tail as its resource states it, in sides of the quad.
    pub fn new(shape: &PinShape, bubble_tail_height: f64) -> PinShapeMetrics {
        // The built-in bubble's texture has a margin of its own, and a bare picture fills the quad.
        let margin = if shape.is_baked() { BAKED_MARGIN } else { 0.0 };
        let scale = 1.0 - 2.0 * margin;
        let mut area = shape.picture_area;
        if shape.kind == PinShapeKind::Bubble {
            area.height = 1.0 - bubble_tail_height;
        }
        let placed = |x: f64, y: f64| [(margin + x * scale) as f32, (1.0 - (margin + y * scale)) as f32];
        let body_half_size = [(area.width * (0.5 * scale)) as f32, (area.height * (0.5 * scale)) as f32];
        PinShapeMetrics {
            anchor: placed(shape.anchor.x, shape.anchor.y),
            body_center: placed(area.x + area.width * 0.5, area.y + area.height * 0.5),
            body_half_size,
            is_frameless: shape.kind == PinShapeKind::Picture,
            circle_radius: body_half_size[0].min(body_half_size[1]),
        }
    }
}

/// What the pin shader reads of the map's style (`PinStyleGPU`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PinStyle {
    /// The side of the pin's quad.
    pub size_px: f32,
    pub metrics: PinShapeMetrics,
    pub outline_width_px: f32,
    pub content_inset_px: f32,
    /// The texels of the shape's texture its encoded distance spans each way.
    pub distance_range_texels: f32,
    pub fill_color: [f32; 4],
    /// The distance is in the texture's alpha, as the built-in bubble's, not in its red, as a baked one's.
    pub distance_in_alpha: bool,
}

impl PinStyle {
    /// The lower left corner of the quad, from the pin's anchor.
    pub fn quad_origin_px(&self) -> [f32; 2] {
        [-self.metrics.anchor[0] * self.size_px, -self.metrics.anchor[1] * self.size_px]
    }

    /// The centre of the picture area, from the pin's anchor.
    pub fn body_center_offset_px(&self) -> [f32; 2] {
        let m = &self.metrics;
        [(m.body_center[0] - m.anchor[0]) * self.size_px, (m.body_center[1] - m.anchor[1]) * self.size_px]
    }

    /// The upper right corner of the picture area, from the pin's anchor.
    pub fn body_top_right_px(&self) -> [f32; 2] {
        let m = &self.metrics;
        [(m.body_center[0] + m.body_half_size[0] - m.anchor[0]) * self.size_px, (m.body_center[1] + m.body_half_size[1] - m.anchor[1]) * self.size_px]
    }

    /// Half the longer side of the picture area.
    pub fn body_radius_px(&self) -> f32 {
        self.metrics.body_half_size[0].max(self.metrics.body_half_size[1]) * self.size_px
    }

    /// The radius of the circle a pushed pin turns into.
    pub fn circle_radius_px(&self) -> f32 {
        self.metrics.circle_radius * self.size_px
    }
}

/// The round counter of a merged pin: on the top right edge of the body,
/// standing out above it (`PinCountBadgeStyle`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CountBadgeStyle {
    /// Its diameter.
    pub size_px: f32,
    /// Its lower left corner, from the pin's anchor.
    pub origin_px: [f32; 2],
}

impl CountBadgeStyle {
    const SIZE_RATIO: f32 = 0.4;
    const MINIMUM_SIZE_PX: f32 = 46.0;
    /// The counter's centre in from the body's right edge, and down from its top, as parts of its diameter.
    const HORIZONTAL_INSET_RATIO: f32 = 0.18;
    const VERTICAL_INSET_RATIO: f32 = 0.15;

    pub fn new(pin: &PinStyle) -> CountBadgeStyle {
        let diameter = (pin.size_px * Self::SIZE_RATIO).max(Self::MINIMUM_SIZE_PX);
        let [right, top] = pin.body_top_right_px();
        let center = [right - diameter * Self::HORIZONTAL_INSET_RATIO, top - diameter * Self::VERTICAL_INSET_RATIO];
        CountBadgeStyle { size_px: diameter, origin_px: [center[0] - diameter * 0.5, center[1] - diameter * 0.5] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{PinShapePoint, PinShapeRect};

    fn shape(kind: PinShapeKind, anchor: (f64, f64), area: (f64, f64, f64, f64)) -> PinShape {
        PinShape { kind, anchor: PinShapePoint { x: anchor.0, y: anchor.1 }, picture_area: PinShapeRect { x: area.0, y: area.1, width: area.2, height: area.3 }, paths: Vec::new(), mask_url: None }
    }

    fn style(metrics: PinShapeMetrics) -> PinStyle {
        PinStyle { size_px: 100.0, metrics, outline_width_px: 3.0, content_inset_px: 6.0, distance_range_texels: 32.0, fill_color: [1.0; 4], distance_in_alpha: true }
    }

    #[test]
    fn the_bubble_stands_on_its_tail() {
        let metrics = PinShapeMetrics::new(&shape(PinShapeKind::Bubble, (0.5, 1.0), (0.0, 0.0, 1.0, 1.0)), 0.046875);
        assert_eq!(metrics.anchor, [0.5, 0.0]);
        // The body is the quad less the tail, its centre half the tail above the middle.
        assert_eq!(metrics.body_half_size, [0.5, 0.476_562_5]);
        assert_eq!(metrics.body_center, [0.5, 0.523_437_5]);
        assert_eq!(metrics.circle_radius, 0.476_562_5);
        let style = style(metrics);
        assert_eq!(style.quad_origin_px(), [-50.0, 0.0]);
        assert_eq!(style.body_center_offset_px(), [0.0, 52.343_75]);
        assert_eq!(style.body_top_right_px(), [50.0, 100.0]);
        assert_eq!(style.body_radius_px(), 50.0);
    }

    #[test]
    fn a_baked_shape_keeps_its_margin() {
        let metrics = PinShapeMetrics::new(&shape(PinShapeKind::Paths, (0.5, 0.5), (0.0, 0.0, 1.0, 1.0)), 0.046875);
        assert_eq!(metrics.anchor, [0.5, 0.5]);
        assert_eq!(metrics.body_half_size, [0.48, 0.48]);
        assert!(!metrics.is_frameless);
        assert!(PinShapeMetrics::new(&shape(PinShapeKind::Picture, (0.5, 0.5), (0.0, 0.0, 1.0, 1.0)), 0.0).is_frameless);
    }

    #[test]
    fn the_counter_stands_out_of_the_bodys_corner() {
        let pin = style(PinShapeMetrics::new(&shape(PinShapeKind::Bubble, (0.5, 1.0), (0.0, 0.0, 1.0, 1.0)), 0.046875));
        let badge = CountBadgeStyle::new(&pin);
        // Never smaller than a number can be read at.
        assert_eq!(badge.size_px, 46.0);
        assert!((badge.origin_px[0] - (50.0 - 46.0 * 0.18 - 23.0)).abs() < 1e-4);
        assert!((badge.origin_px[1] - (100.0 - 46.0 * 0.15 - 23.0)).abs() < 1e-4);
    }
}
