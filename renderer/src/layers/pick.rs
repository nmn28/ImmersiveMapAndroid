// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A tap on the layers of the app's data, the Swift `LayerPickMath` and
//! `LayerSelectionSnapshot`. A tap is first turned into the place on the
//! map under it (`screen::Place`), then tested against the shapes there in
//! the world's own space: a zone by whether it holds the place, a line and
//! a point by how far they are from it on screen. No GPU and no state.
//!
//! The world is the Web-Mercator one of the mesh build: x east and y
//! south, 0 to 1 across the world.

use layer_mesh::content::LayerStyles;
use layer_mesh::mesh;

use super::source::Content;
use crate::screen::{Place, World, coordinate_of};

/// A line thinner than this is hard to aim at: its hit area grows to this half width, in points.
pub const MINIMUM_LINE_REACH_POINTS: f64 = 8.0;
/// A point smaller than this grows to this radius, in points.
pub const MINIMUM_POINT_REACH_POINTS: f64 = 16.0;

/// Whether a ring holds `point`, by the even-odd rule.
pub fn ring_contains(ring: &[World], point: World) -> bool {
    let mut inside = false;
    let mut previous = ring.len().wrapping_sub(1);
    for (index, a) in ring.iter().enumerate() {
        let b = ring[previous];
        if (a[1] > point[1]) != (b[1] > point[1]) && point[0] < (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        previous = index;
    }
    inside
}

/// How far the origin is from the segment `a`-`b`.
pub fn distance_from_origin_to_segment(a: [f64; 2], b: [f64; 2]) -> f64 {
    let (abx, aby) = (b[0] - a[0], b[1] - a[1]);
    let length_squared = abx * abx + aby * aby;
    if length_squared.is_nan() || length_squared <= 0.0 {
        return a[0].hypot(a[1]);
    }
    let t = (-(a[0] * abx + a[1] * aby) / length_squared).clamp(0.0, 1.0);
    (a[0] + abx * t).hypot(a[1] + aby * t)
}

/// Whether a box of degrees round `coordinates` (longitude and latitude,
/// one after the other), widened by `margin`, holds a latitude and a
/// longitude, in whichever copy of the world the longitudes were written.
pub fn box_holds(coordinates: &[f64], [latitude, longitude]: [f64; 2], margin: f64) -> bool {
    if coordinates.len() < 2 {
        return false;
    }
    let (mut minimum, mut maximum) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for pair in coordinates.as_chunks::<2>().0 {
        minimum = [minimum[0].min(pair[0]), minimum[1].min(pair[1])];
        maximum = [maximum[0].max(pair[0]), maximum[1].max(pair[1])];
    }
    if latitude < minimum[1] - margin || latitude > maximum[1] + margin {
        return false;
    }
    // A shape across the 180th meridian written with a jump spans the world in longitude: it is not ruled out here.
    if maximum[0] - minimum[0] > 180.0 {
        return true;
    }
    [-360.0, 0.0, 360.0].iter().any(|turn| longitude + turn >= minimum[0] - margin && longitude + turn <= maximum[0] + margin)
}

/// A ring or a line in the world as the layer draws it
/// (`mesh::unwrapped_world`), in the copy of the world the tap's place lies in.
fn ring_near(coordinates: &[f64], place: &Place) -> Vec<World> {
    let mut world = mesh::unwrapped_world(coordinates, None);
    let (minimum, maximum) = world.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(minimum, maximum), point| (minimum.min(point[0]), maximum.max(point[0])));
    let shift = (place.world[0] - (minimum + maximum) / 2.0).round();
    if shift != 0.0 && shift.is_finite() {
        for point in &mut world {
            point[0] += shift;
        }
    }
    world
}

/// How far the tap is from a line on screen, `None` when farther than `reach` pixels.
fn distance_to_line(coordinates: &[f64], closed: bool, reach: f64, place: &Place, coordinate: [f64; 2]) -> Option<f64> {
    let margin = place.world_reach(reach) * 360.0;
    if !box_holds(coordinates, coordinate, margin) {
        return None;
    }
    let ring = ring_near(coordinates, place);
    let first = place.pixel_offset(*ring.first()?);
    let mut nearest = first[0].hypot(first[1]);
    let mut previous = first;
    for offset in ring[1..].iter().map(|point| place.pixel_offset(*point)).chain(closed.then_some(first)) {
        nearest = nearest.min(distance_from_origin_to_segment(previous, offset));
        previous = offset;
    }
    (nearest <= reach).then_some(nearest)
}

/// The coordinates from `first`, `count` of them: longitude and latitude, one after the other.
fn span(coordinates: &[f64], first: u32, count: u32) -> &[f64] {
    let (first, count) = (first as usize, count as usize);
    coordinates.get(first * 2..(first + count) * 2).unwrap_or(&[])
}

/// The id of the shape of a layer of `styles` at a place on the map: its
/// points first, then its lines, then its zones, as they cover each other
/// on screen.
pub fn hit(content: &Content, styles: &LayerStyles, place: &Place, pixels_per_point: f64) -> Option<u64> {
    let shapes = &content.shapes;
    let coordinate = coordinate_of(place.world);

    // The nearest point whose disc, or its touch target, holds the tap.
    let mut nearest: Option<(u64, f64)> = None;
    for (index, point) in shapes.points.as_chunks::<2>().0.iter().enumerate() {
        let style = styles.point_style(shapes.record(point[1]));
        if style.radius_points + style.stroke_width_points <= 0.0 || (style.color[3] <= 0.0 && style.stroke_color[3] <= 0.0) {
            continue;
        }
        let reach = f64::from(style.radius_points + style.stroke_width_points).max(MINIMUM_POINT_REACH_POINTS) * pixels_per_point;
        let position = span(&shapes.coordinates, point[0], 1);
        if !box_holds(position, coordinate, place.world_reach(reach) * 360.0) {
            continue;
        }
        let mut world = mesh::world(position[0], position[1]);
        world[0] += (place.world[0] - world[0]).round();
        let offset = place.pixel_offset(world);
        let distance = offset[0].hypot(offset[1]);
        if distance <= reach && nearest.is_none_or(|(_, least)| distance < least) {
            nearest = Some((content.point_id(index), distance));
        }
    }
    if let Some((id, _)) = nearest {
        return Some(id);
    }

    // The nearest line within its half width, or its touch target.
    for (index, polyline) in shapes.polylines.as_chunks::<3>().0.iter().enumerate() {
        let style = styles.polyline_style(shapes.record(polyline[2]));
        if style.color[3] <= 0.0 || style.width_points <= 0.0 {
            continue;
        }
        let reach = (f64::from(style.width_points) / 2.0).max(MINIMUM_LINE_REACH_POINTS) * pixels_per_point;
        let Some(distance) = distance_to_line(span(&shapes.coordinates, polyline[0], polyline[1]), false, reach, place, coordinate) else { continue };
        if nearest.is_none_or(|(_, least)| distance < least) {
            nearest = Some((content.polyline_id(index), distance));
        }
    }
    if let Some((id, _)) = nearest {
        return Some(id);
    }

    // The zone drawn last that holds the tap in its fill, or has its outline under it when it has no fill.
    for (index, polygon) in shapes.polygons.as_chunks::<3>().0.iter().enumerate().rev() {
        let (first_ring, ring_count) = (polygon[0] as usize, polygon[1] as usize);
        if ring_count == 0 || (first_ring + ring_count) * 2 > shapes.rings.len() {
            continue;
        }
        let ring = |ring: usize| span(&shapes.coordinates, shapes.rings[(first_ring + ring) * 2], shapes.rings[(first_ring + ring) * 2 + 1]);
        let style = styles.polygon_style(shapes.record(polygon[2]));
        let holds = |coordinates: &[f64]| {
            let ring = ring_near(coordinates, place);
            ring.len() >= 3 && ring_contains(&ring, place.world)
        };
        if style.fill_color[3] > 0.0 {
            if box_holds(ring(0), coordinate, 0.0) && holds(ring(0)) && !(1..ring_count).any(|hole| holds(ring(hole))) {
                return Some(content.polygon_id(index));
            }
        } else if style.stroke_color[3] > 0.0 && style.stroke_width_points > 0.0 {
            let reach = (f64::from(style.stroke_width_points) / 2.0).max(MINIMUM_LINE_REACH_POINTS) * pixels_per_point;
            if (0..ring_count).any(|index| distance_to_line(ring(index), true, reach, place, coordinate).is_some()) {
                return Some(content.polygon_id(index));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screen::world_of;
    use layer_mesh::content::{NO_STYLE, PointStyle, PolygonStyle, ShapesBuilder, StyleRecord};

    /// A place of a screen that shows the world flat, `scale` pixels across it.
    fn place(latitude: f64, longitude: f64, scale: f64) -> Place {
        Place { world: world_of(latitude, longitude), pixels_per_world: [scale, 0.0, 0.0, scale] }
    }

    /// A zone with a hole, a line through it and a point on the line.
    fn content() -> Content {
        let mut builder = ShapesBuilder::new();
        builder.push_polygon(&[&[[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0], [10.0, 10.0]], &[[14.0, 14.0], [16.0, 14.0], [16.0, 16.0], [14.0, 16.0]]], None, NO_STYLE);
        builder.push_polyline(&[[5.0, 12.0], [25.0, 12.0]], None, NO_STYLE);
        builder.push_point([12.0, 12.0], None, NO_STYLE);
        Content::new(builder.finish(), Some(vec![Some(100), Some(200), Some(300)]))
    }

    #[test]
    fn a_ring_holds_a_point_by_the_even_odd_rule() {
        let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        assert!(ring_contains(&square, [0.5, 0.5]));
        assert!(!ring_contains(&square, [1.5, 0.5]));
        assert!(!ring_contains(&[], [0.0, 0.0]));
        assert_eq!(distance_from_origin_to_segment([3.0, -1.0], [3.0, 1.0]), 3.0);
        assert_eq!(distance_from_origin_to_segment([3.0, 4.0], [6.0, 8.0]), 5.0);
        assert_eq!(distance_from_origin_to_segment([3.0, 4.0], [3.0, 4.0]), 5.0);
    }

    #[test]
    fn a_box_holds_a_coordinate_in_any_copy_of_the_world() {
        let line = [170.0, 10.0, 190.0, 20.0];
        assert!(box_holds(&line, [15.0, 180.0], 0.0));
        assert!(box_holds(&line, [15.0, -175.0], 0.0), "the same place written past the meridian");
        assert!(!box_holds(&line, [15.0, 0.0], 0.0));
        assert!(!box_holds(&line, [25.0, 180.0], 0.0) && box_holds(&line, [25.0, 180.0], 6.0));
        assert!(box_holds(&[-179.0, 0.0, 179.0, 1.0], [0.5, 0.0], 0.0), "a shape written with a jump is not ruled out");
        assert!(!box_holds(&[], [0.0, 0.0], 1.0));
    }

    #[test]
    fn a_tap_takes_the_point_then_the_line_then_the_zone() {
        let (content, styles) = (content(), LayerStyles::default());
        // 36 000 pixels across the world: a degree of longitude is a hundred pixels.
        let scale = 36_000.0;
        assert_eq!(hit(&content, &styles, &place(12.0, 12.0, scale), 1.0), Some(300), "on the point");
        assert_eq!(hit(&content, &styles, &place(12.0, 12.1, scale), 1.0), Some(300), "within the point's touch target");
        assert_eq!(hit(&content, &styles, &place(12.0, 13.0, scale), 1.0), Some(200), "on the line, past the point's reach");
        assert_eq!(hit(&content, &styles, &place(12.05, 18.0, scale), 1.0), Some(200), "within the line's touch target");
        assert_eq!(hit(&content, &styles, &place(18.0, 18.0, scale), 1.0), Some(100), "in the zone's fill");
        assert_eq!(hit(&content, &styles, &place(15.0, 15.0, scale), 1.0), None, "in the zone's hole");
        assert_eq!(hit(&content, &styles, &place(30.0, 30.0, scale), 1.0), None);
        assert_eq!(hit(&content, &styles, &place(12.0, 4.5, scale), 1.0), None, "past the line's end and its reach");
        // The touch targets are in points: on a denser screen they are as many more pixels.
        assert_eq!(hit(&content, &styles, &place(12.0, 12.3, scale), 1.0), Some(200));
        assert_eq!(hit(&content, &styles, &place(12.0, 12.3, scale), 2.0), Some(300));
        // In another copy of the world the shapes are the same.
        let mut copy = place(18.0, 18.0, scale);
        copy.world[0] += 1.0;
        assert_eq!(hit(&content, &styles, &copy, 1.0), Some(100));
    }

    #[test]
    fn a_zone_without_a_fill_is_hit_on_its_outline_and_a_shape_that_draws_nothing_is_not_hit() {
        let mut builder = ShapesBuilder::new();
        let outline = builder.push_style(&StyleRecord::Polygon(PolygonStyle { fill_color: [0.0; 4], ..PolygonStyle::default() }));
        builder.push_polygon(&[&[[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]]], None, outline);
        let hidden = builder.push_style(&StyleRecord::Point(PointStyle { color: [0.0; 4], stroke_color: [0.0; 4], ..PointStyle::default() }));
        builder.push_point([15.0, 15.0], None, hidden);
        let content = Content::new(builder.finish(), None);
        let styles = LayerStyles::default();
        let scale = 36_000.0;
        assert_eq!(hit(&content, &styles, &place(15.0, 15.0, scale), 1.0), None, "inside the outline, on the point that does not draw");
        assert_eq!(hit(&content, &styles, &place(15.0, 10.05, scale), 1.0), Some(0), "on the side that closes the ring");
        assert_eq!(hit(&content, &styles, &place(15.0, 20.0, scale), 1.0), Some(0), "on the outline");
    }

    #[test]
    fn a_zone_across_the_180th_meridian_is_hit_on_both_sides() {
        let mut builder = ShapesBuilder::new();
        builder.push_polygon(&[&[[170.0, 0.0], [190.0, 0.0], [190.0, 10.0], [170.0, 10.0]]], Some(5.0), NO_STYLE);
        let content = Content::new(builder.finish(), None);
        let styles = LayerStyles::default();
        assert_eq!(hit(&content, &styles, &place(5.0, 175.0, 36_000.0), 1.0), Some(5));
        assert_eq!(hit(&content, &styles, &place(5.0, -175.0, 36_000.0), 1.0), Some(5));
        assert_eq!(hit(&content, &styles, &place(5.0, -165.0, 36_000.0), 1.0), None);
    }
}
