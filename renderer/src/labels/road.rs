// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The road names of the frame's tiles (the web's `road/road-label-cache.ts`
//! and `road/road-label-near-camera-filter.ts`, the Swift `RoadLabelCache`,
//! `RoadLabelTileRecord` and `RoadLabelNearCameraFilter`): one record per
//! tile in the base labels' winner order, the records' instances (a label at
//! one anchor of its road) packed end to end into one instance set the fades
//! and the collision decisions are index-aligned with. A tile that stays
//! keeps its record, and with it the last placement of its glyphs, so a
//! tile culled from the near set keeps drawing where its names were while
//! they fade out.
//!
//! An instance's key is the FNV-1a 64 of its record's owner, its road's key
//! and its path, the web's, so it is stable across sessions and ports.
//!
//! On the ground relief a label's path is cut where the road's ribbon is,
//! at every line of the grid its tile's ground rises on, when its record is
//! made (`cut_at_grid`), and each point of the path is lifted by the terrain
//! under it, read once per terrain and kept on the record
//! (`RoadLabelTileRecord::update_relief_metres`).

use std::collections::HashMap;
use std::sync::Arc;

use map_frame::planner::Slot;
use map_frame::road_labels::{GLYPH_FLOATS, RoadLabelGeometry, RoadLabelPlacement};
use map_style::style::{ColorId, LabelFontWeight, LabelTextStyle};

use super::cache::LabelSource;
use crate::relief::lifts::TileLift;
use super::tile_labels::TileLabels;
use super::working_set::{LabelBlockMove, LabelWorkingSetChange};

/// The style a tile without one of its own draws its road names in (the web's `roadLabelFallbackStyle`).
pub fn fallback_style() -> LabelTextStyle {
    LabelTextStyle {
        key: 0,
        fill_color: ColorId::TRANSPARENT,
        stroke_color: ColorId::TRANSPARENT,
        halo_em: 0.0,
        size_points: 18.0,
        weight: LabelFontWeight::Thin,
        uppercased: false,
        embolden_points: 0.375,
        letter_spacing_em: 0.0,
        opacity: 1.0,
        halo_softness: 0.0,
        is_point_of_interest: false,
    }
}

/// The 64-bit FNV-1a the web and Swift name road instances by (`StableFNV1aHasher`).
#[derive(Debug, Clone, Copy)]
pub struct StableFnv1a(u64);

impl Default for StableFnv1a {
    fn default() -> Self {
        StableFnv1a(1_469_598_103_934_665_603)
    }
}

impl StableFnv1a {
    /// Mixes in one value as its 64 bits: a negative number as its two's complement, as the web's `BigInt(value) & mask`.
    pub fn combine(mut self, value: u64) -> Self {
        self.0 ^= value;
        self.0 = self.0.wrapping_mul(1_099_511_628_211);
        self
    }

    pub fn finish(self) -> u64 {
        self.0
    }
}

/// A road label's key in its tile: its owner, its road's key and its path (the web's entry key).
pub fn entry_key(owner: Slot, road_key: u64, label_index: usize, path_start: usize, path_count: usize) -> u64 {
    StableFnv1a::default()
        .combine(owner.tile.x as i64 as u64)
        .combine(owner.tile.y as i64 as u64)
        .combine(owner.tile.z as i64 as u64)
        .combine(owner.wrap as i64 as u64)
        .combine(road_key)
        .combine(label_index as u64)
        .combine(path_start as u64)
        .combine(path_count as u64)
        .finish()
}

/// An instance's key: the label's key mixed with its anchor's ordinal (the Swift `makeInstanceKey`).
pub fn instance_key(entry_key: u64, anchor_ordinal: u32) -> u64 {
    entry_key ^ u64::from(anchor_ordinal).wrapping_mul(1_469_598_103_934_665_603)
}

/// One tile's road labels in the working set.
pub struct RoadLabelTileRecord {
    pub owner: Slot,
    pub labels: Arc<TileLabels>,
    /// 0 for a tile in its own slot, 1 for one standing in for another.
    pub source_priority: i32,
    pub style: LabelTextStyle,
    pub geometry: RoadLabelGeometry,
    /// Per glyph, its instance in the record.
    pub glyph_instances: Vec<i32>,
    /// Where the record's instances start in the cache's instance set.
    pub instance_start: usize,
    pub instance_keys: Vec<u64>,
    pub instance_anchor_ordinals: Vec<i32>,
    /// The last placement of the record's glyphs, hidden until the record is first placed.
    pub placement: RoadLabelPlacement,
    /// The terrain's metres under each path point on the relief, and what they were read from.
    pub relief_metres: Vec<f32>,
    relief_key: Option<[u64; 4]>,
}

/// A label's path cut at a grid, and where each segment of the path as it came went.
#[derive(Debug, Clone, PartialEq)]
pub struct CutPath {
    /// The points as tile uv, two numbers a point.
    pub points: Vec<f32>,
    /// For each segment of the path as it came, the index of its first segment in `points`.
    pub first_segments: Vec<usize>,
    /// For each segment of the path as it came, the places along it, 0 to 1, ascending, the grid put points at.
    pub cuts: Vec<Vec<f32>>,
}

impl CutPath {
    /// The segment of the cut path an anchor lies on: the one its place along its own segment falls in.
    pub fn segment(&self, segment_index: usize, t: f32) -> usize {
        let Some(last) = self.first_segments.len().checked_sub(1) else { return 0 };
        let segment = segment_index.min(last);
        self.first_segments[segment] + self.cuts[segment].iter().filter(|&&cut| cut <= t).count()
    }
}

/// Cuts a path in tile uv at every crossing of the lines of a grid of
/// `step` (the web's `cutAtGrid`), as the parse cut the road's ribbon, so
/// the path has a point wherever the ribbon has a row. A point on a grid
/// line is not doubled.
pub fn cut_at_grid(path: &[[f32; 2]], step: f32) -> CutPath {
    let segments = path.len().saturating_sub(1);
    if segments == 0 || step.is_nan() || step <= 0.0 {
        return CutPath { points: path.iter().flatten().copied().collect(), first_segments: (0..segments).collect(), cuts: vec![Vec::new(); segments] };
    }
    // A crossing this close to a segment's end is the end itself.
    const EPSILON: f32 = 1e-4;
    let mut points = vec![path[0][0], path[0][1]];
    let mut first_segments = Vec::with_capacity(segments);
    let mut cuts = Vec::with_capacity(segments);
    let mut along = Vec::new();
    for pair in path.windows(2) {
        let ([sx, sy], [ex, ey]) = (pair[0], pair[1]);
        first_segments.push(points.len() / 2 - 1);
        along.clear();
        for (from, to) in [(sx, ex), (sy, ey)] {
            if (to - from).abs() <= 0.0 {
                continue;
            }
            let upper = from.max(to);
            let mut line = (from.min(to) / step).floor() + 1.0;
            while line * step < upper {
                let t = (line * step - from) / (to - from);
                if t > EPSILON && t < 1.0 - EPSILON {
                    along.push(t);
                }
                line += 1.0;
            }
        }
        along.sort_by(f32::total_cmp);
        let mut kept: Vec<f32> = Vec::with_capacity(along.len());
        for &t in &along {
            if kept.last().is_none_or(|&last| t - last > EPSILON) {
                kept.push(t);
            }
        }
        for &t in &kept {
            points.extend([sx + (ex - sx) * t, sy + (ey - sy) * t]);
        }
        points.extend([ex, ey]);
        cuts.push(kept);
    }
    CutPath { points, first_segments, cuts }
}

impl RoadLabelTileRecord {
    /// `path_step` is the grid the tile's ground rises on, in tile uv, `None` where it stays flat.
    fn new(source: &LabelSource, source_priority: i32, path_step: Option<f64>) -> RoadLabelTileRecord {
        let road = &source.labels.meta.road;
        let tile = source.owner.tile;
        let z_scale = 2f64.powi(tile.z);
        let mut instance_keys = Vec::new();
        let mut instance_anchor_ordinals = Vec::new();
        let mut path_points: Vec<f32> = Vec::new();
        let mut path_ranges = Vec::new();
        let mut path_instance_ranges = Vec::new();
        let mut instance_glyph_ranges = Vec::new();
        let mut glyphs = Vec::new();
        let mut glyph_instances = Vec::new();
        let mut glyph_half_sizes = Vec::new();
        // Every path's points first, then the anchors' own points, so a path's points stay contiguous.
        let mut anchor_points: Vec<f32> = Vec::new();
        let mut pending_anchors: Vec<[i32; 3]> = Vec::new();

        for range in &road.path_ranges {
            let label = range.label_index;
            if label >= road.path_labels.len() || label >= road.glyph_bound_ranges.len() || label >= road.sizes.len() || label >= road.anchor_ranges.len() {
                continue;
            }
            let point_end = range.start + range.count;
            if range.count <= 1 || point_end > road.path_inputs.len() {
                continue;
            }
            let local = &road.path_inputs[range.start..point_end];
            let length: f64 = local.windows(2).map(|pair| ((f64::from(pair[1][0]) - f64::from(pair[0][0])) / z_scale).hypot((f64::from(pair[1][1]) - f64::from(pair[0][1])) / z_scale)).sum();
            let has_length = length > 0.0;
            if !has_length {
                continue;
            }
            let bound_range = road.glyph_bound_ranges[label];
            let bound_end = bound_range.start + bound_range.count;
            if bound_range.count == 0 || bound_end > road.glyph_bounds.len() {
                continue;
            }
            let bounds = &road.glyph_bounds[bound_range.start..bound_end];
            let anchor_range = road.anchor_ranges[label];
            let anchor_end = anchor_range.start + anchor_range.count;
            if anchor_range.count == 0 || anchor_end > road.anchors.len() {
                continue;
            }
            let path_index = (path_ranges.len() / 2) as i32;
            let key = entry_key(source.owner, road.path_labels[label].key, label, range.start, range.count);
            let size = road.sizes[label];
            // On the relief, the path cut at the grid as the road is.
            let cut = path_step.map(|step| cut_at_grid(local, step as f32));
            let path_start = (path_points.len() / 2) as i32;
            match &cut {
                Some(cut) => path_points.extend_from_slice(&cut.points),
                None => path_points.extend(local.iter().flatten()),
            }
            path_ranges.extend([path_start, (path_points.len() / 2) as i32]);
            let (min_y, max_y) = bounds.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), b| (low.min(b[2]), high.max(b[3])));
            let label_center_y = (min_y + max_y) * 0.5;
            let first_instance = instance_keys.len() as i32;
            for anchor in &road.anchors[anchor_range.start..anchor_end] {
                let instance = instance_keys.len() as i32;
                instance_keys.push(instance_key(key, anchor.anchor_ordinal));
                instance_anchor_ordinals.push(anchor.anchor_ordinal as i32);
                // The anchor rides the point stream as its own point, so the placer reads the anchor's true projected position.
                let segment = cut.as_ref().map_or(anchor.segment_index as i32, |cut| cut.segment(anchor.segment_index as usize, anchor.t) as i32);
                pending_anchors.push([path_index, segment, (anchor_points.len() / 2) as i32]);
                let s = (anchor.segment_index as usize).min(range.count - 2);
                let t = anchor.t.clamp(0.0, 1.0);
                let (a, b) = (local[s], local[s + 1]);
                anchor_points.extend([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
                let glyph_start = glyph_instances.len() as i32;
                for b in bounds {
                    glyphs.extend([(b[0] + b[1]) * 0.5, label_center_y, size[0], size[0]]);
                    glyph_instances.push(instance);
                    glyph_half_sizes.extend([(b[1] - b[0]) * 0.5, (b[3] - b[2]) * 0.5]);
                }
                instance_glyph_ranges.extend([glyph_start, glyph_instances.len() as i32]);
            }
            path_instance_ranges.extend([first_instance, instance_keys.len() as i32]);
        }
        let anchor_points_start = (path_points.len() / 2) as i32;
        path_points.extend(anchor_points);
        let anchors = pending_anchors.iter().flat_map(|&[path, segment, offset]| [path, segment, anchor_points_start + offset]).collect();
        let glyph_count = glyph_instances.len();
        debug_assert_eq!(glyphs.len(), glyph_count * GLYPH_FLOATS);
        let geometry = RoadLabelGeometry { path_points, path_ranges, path_instance_ranges, anchors, instance_glyph_ranges, glyphs, glyph_half_sizes, glyph_count };
        let mut placement = RoadLabelPlacement::default();
        placement.resize(glyph_count);
        RoadLabelTileRecord {
            owner: source.owner,
            labels: source.labels.clone(),
            source_priority,
            style: road.label_style.unwrap_or_else(fallback_style),
            geometry,
            glyph_instances,
            instance_start: 0,
            instance_keys,
            instance_anchor_ordinals,
            placement,
            relief_metres: Vec::new(),
            relief_key: None,
        }
    }

    /// The terrain's metres under the record's path points by `lift`, read
    /// again only when the terrain or the tile's place in it changed.
    pub fn update_relief_metres(&mut self, lift: &TileLift) {
        let count = self.geometry.path_points.len() / 2;
        if self.relief_key == Some(lift.key()) && self.relief_metres.len() == count {
            return;
        }
        self.relief_metres.clear();
        self.relief_metres.extend(self.geometry.path_points.as_chunks::<2>().0.iter().map(|&[u, v]| lift.metres(f64::from(u), f64::from(v)) as f32));
        self.relief_key = Some(lift.key());
    }

    pub fn instance_count(&self) -> usize {
        self.instance_keys.len()
    }

    pub fn glyph_count(&self) -> usize {
        self.geometry.glyph_count
    }

    /// Whether the record has glyphs to draw: placed glyphs and their vertices.
    pub fn has_renderable_glyphs(&self) -> bool {
        self.glyph_count() > 0 && self.labels.runs.road_glyphs.vertex_count > 0
    }
}

fn slot_key(slot: Slot) -> (i32, i32, i32, i32) {
    (slot.tile.z, slot.tile.x, slot.tile.y, slot.wrap)
}

/// The road labels of the frame's tiles.
#[derive(Default)]
pub struct RoadLabelCache {
    /// The records in the set's order.
    pub records: Vec<RoadLabelTileRecord>,
    /// The instance set's total.
    pub instance_count: usize,
}

impl RoadLabelCache {
    /// Brings the set up to `sources` (in winner order) and returns the change: the surviving records' runs.
    /// `path_step` is the grid a tile zoom's ground rises on (`GroundHeights::path_step`), which a new record's paths are cut at.
    pub fn synchronize(&mut self, sources: &[LabelSource], path_step: impl Fn(i32) -> Option<f64>) -> LabelWorkingSetChange {
        let mut previous: HashMap<(i32, i32, i32, i32), RoadLabelTileRecord> = self.records.drain(..).map(|record| (slot_key(record.owner), record)).collect();
        let mut moves = Vec::new();
        let mut start = 0;
        for source in sources {
            let priority = i32::from(!source.in_own_slot);
            let mut record = match previous.remove(&slot_key(source.owner)) {
                Some(mut record) if Arc::ptr_eq(&record.labels, &source.labels) => {
                    record.source_priority = priority;
                    if record.instance_count() > 0 {
                        moves.push(LabelBlockMove { old_start: record.instance_start, new_start: start, count: record.instance_count() });
                    }
                    record
                }
                _ => RoadLabelTileRecord::new(source, priority, path_step(source.owner.tile.z)),
            };
            record.instance_start = start;
            start += record.instance_count();
            self.records.push(record);
        }
        // A road instance's key holds its tile, so an instance never outlives
        // its record: the surviving records' runs are all there is to carry.
        self.instance_count = start;
        LabelWorkingSetChange { count: start, moves, ..LabelWorkingSetChange::default() }
    }
}

/// A point in clip space.
type Clip = [f64; 4];

/// Below a 150 by 150 point square a tile takes too little of the screen for its road names to read.
const MINIMUM_VISIBLE_AREA_POINTS: f64 = 150.0 * 150.0;
/// The least visible area per target-zoom tile equivalent (area over
/// 4^underzoom): a coarse parent of a distant strip may take half the
/// screen, but the world in it is compressed 4^N times.
const MINIMUM_VISIBLE_AREA_PER_NATIVE_TILE_POINTS: f64 = 100.0 * 100.0;
/// The least area over the long edge squared: a perspective-flattened ribbon is rejected whatever its area.
const MINIMUM_PROJECTED_COMPRESSION_RATIO: f64 = 0.07;

/// Sutherland-Hodgman in homogeneous coordinates: the near plane first, then the four NDC bounds.
fn clip_to_viewport(polygon: Vec<Clip>) -> Vec<Clip> {
    let planes: [fn(&Clip) -> f64; 5] = [|v| v[3] - 1e-4, |v| v[3] + v[0], |v| v[3] - v[0], |v| v[3] + v[1], |v| v[3] - v[1]];
    let mut clipped = polygon;
    for plane in planes {
        if clipped.len() < 3 {
            return Vec::new();
        }
        let mut next = Vec::with_capacity(clipped.len() + 2);
        for (index, current) in clipped.iter().enumerate() {
            let following = &clipped[(index + 1) % clipped.len()];
            let (current_distance, following_distance) = (plane(current), plane(following));
            if current_distance >= 0.0 {
                next.push(*current);
            }
            if (current_distance >= 0.0) != (following_distance >= 0.0) {
                let t = current_distance / (current_distance - following_distance);
                next.push([0, 1, 2, 3].map(|axis| current[axis] + (following[axis] - current[axis]) * t));
            }
        }
        clipped = next;
    }
    clipped
}

/// Whether a tile deserves road labels by its visible screen area: the tile
/// quad clipped in homogeneous coordinates against the near plane and the
/// viewport, the metrics taken from what is on screen. `clip_corners` are
/// the tile's corners in clip space, the viewport in device pixels,
/// `underzoom_levels` how many zooms coarser than the frame's tile zoom the
/// tile is.
pub fn should_keep_tile(clip_corners: &[Clip; 4], viewport_width: f64, viewport_height: f64, pixels_per_point: f64, underzoom_levels: i32) -> bool {
    if !(viewport_width.is_finite() && viewport_width > 0.0 && viewport_height.is_finite() && viewport_height > 0.0) {
        return false;
    }
    let visible = clip_to_viewport(clip_corners.to_vec());
    if visible.len() < 3 {
        return false;
    }
    let points: Vec<[f64; 2]> = visible.iter().map(|v| [(v[0] / v[3] * 0.5 + 0.5) * viewport_width, (v[1] / v[3] * 0.5 + 0.5) * viewport_height]).collect();
    let mut longest_edge: f64 = 0.0;
    let mut doubled_area = 0.0;
    for (index, current) in points.iter().enumerate() {
        let next = points[(index + 1) % points.len()];
        longest_edge = longest_edge.max((next[0] - current[0]).hypot(next[1] - current[1]));
        doubled_area += current[0] * next[1] - next[0] * current[1];
    }
    // Float32 epsilon, as the Swift `ulpOfOne`.
    let has_extent = longest_edge > 1.192_092_9e-7;
    if !has_extent {
        return false;
    }
    // The polygon is in device pixels, so an area stated in points squared scales by the square of the pixels per point.
    let pixels_per_point_squared = pixels_per_point * pixels_per_point;
    let visible_area = doubled_area.abs() * 0.5;
    let content_scale = 2f64.powi(2 * underzoom_levels.clamp(0, 10));
    let compression_ratio = visible_area / (longest_edge * longest_edge);
    visible_area >= MINIMUM_VISIBLE_AREA_POINTS * pixels_per_point_squared
        && visible_area / content_scale >= MINIMUM_VISIBLE_AREA_PER_NATIVE_TILE_POINTS * pixels_per_point_squared
        && compression_ratio >= MINIMUM_PROJECTED_COMPRESSION_RATIO
}

/// The clip corners of a tile laid at `origin` (x, y, size in render units)
/// on the flat map: north-west, north-east, south-east, south-west, as the
/// tile uv runs (0, 0), (1, 0), (1, 1), (0, 1).
pub fn flat_tile_clip_corners(m: &[f64; 16], origin: [f64; 3]) -> [Clip; 4] {
    let corner = |u: f64, v: f64| {
        let x = origin[0] + u * origin[2];
        let y = origin[1] + (1.0 - v) * origin[2];
        [m[0] * x + m[4] * y + m[12], m[1] * x + m[5] * y + m[13], m[2] * x + m[6] * y + m[14], m[3] * x + m[7] * y + m[15]]
    };
    [corner(0.0, 0.0), corner(1.0, 0.0), corner(1.0, 1.0), corner(0.0, 1.0)]
}

#[cfg(test)]
mod tests {
    use map_frame::planner::T;

    use super::*;

    #[test]
    fn a_path_is_cut_at_the_grid_its_ground_rises_on() {
        // Across two lines of a grid of a quarter, then along one.
        let cut = cut_at_grid(&[[0.1, 0.1], [0.6, 0.1], [0.6, 0.2]], 0.25);
        assert_eq!(cut.points, [0.1, 0.1, 0.25, 0.1, 0.5, 0.1, 0.6, 0.1, 0.6, 0.2]);
        assert_eq!(cut.first_segments, [0, 3]);
        assert_eq!(cut.cuts[0], [0.3, 0.8]);
        // An anchor half way along the first segment lies on its second piece, one on the second segment on its own.
        assert_eq!((cut.segment(0, 0.5), cut.segment(1, 0.5), cut.segment(0, 0.9)), (1, 3, 2));
        let uncut = cut_at_grid(&[[0.1, 0.1], [0.2, 0.1]], 0.25);
        assert_eq!((uncut.points.len(), uncut.first_segments.as_slice()), (4, &[0][..]));
    }

    #[test]
    fn the_keys_are_the_webs() {
        // From the web's own StableFNV1aHasher (dist/utils/fnv1a.js) and road-label-cache.ts's instanceKey.
        let owner = |wrap| Slot { tile: T { z: 15, x: 9650, y: 12319 }, wrap };
        assert_eq!(instance_key(entry_key(owner(0), 77, 0, 0, 3), 0), 12_160_589_061_562_017_291);
        assert_eq!(instance_key(entry_key(owner(-1), 18_446_744_073_709_551_557, 2, 5, 4), 1), 10_625_910_540_585_428_935);
    }

    /// The clip coordinate of a point at screen position (x, y) px at w, on a 1000 by 1000 viewport.
    fn clip_point(x: f64, y: f64, w: f64) -> Clip {
        [((x / 1000.0) * 2.0 - 1.0) * w, ((y / 1000.0) * 2.0 - 1.0) * w, 0.0, w]
    }

    fn quad(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> [Clip; 4] {
        [clip_point(min_x, min_y, 1.0), clip_point(max_x, min_y, 1.0), clip_point(max_x, max_y, 1.0), clip_point(min_x, max_y, 1.0)]
    }

    fn keeps(corners: &[Clip; 4], underzoom: i32, pixels_per_point: f64) -> bool {
        should_keep_tile(corners, 1000.0, 1000.0, pixels_per_point, underzoom)
    }

    #[test]
    fn the_near_camera_filter_keeps_what_the_webs_does() {
        // The web's RoadLabelNearCameraFilter tests, at two pixels a point unless stated.
        assert!(keeps(&quad(100.0, 100.0, 800.0, 800.0), 0, 2.0), "a large fully visible tile");
        assert!(!keeps(&quad(100.0, 100.0, 300.0, 300.0), 0, 2.0), "a small undistorted tile");
        assert!(keeps(&quad(100.0, 100.0, 300.0, 300.0), 0, 1.0), "the area is in points");
        assert!(!keeps(&quad(100.0, 100.0, 800.0, 800.0), 0, 5.0), "the area is in points");
        let ribbon = [clip_point(60.0, 20.0, 1.0), clip_point(980.0, 940.0, 1.0), clip_point(924.0, 996.0, 1.0), clip_point(4.0, 76.0, 1.0)];
        assert!(!keeps(&ribbon, 0, 2.0), "a ribbon flattened by perspective");
        // A near tile crossing the camera plane: its visible half is huge.
        assert!(keeps(&[clip_point(-400.0, 900.0, 1.0), clip_point(1400.0, 900.0, 1.0), [0.4, -0.6, 0.0, -0.5], [-0.4, -0.6, 0.0, -0.5]], 0, 2.0));
        assert!(!keeps(&[[0.2, 0.2, 0.0, -1.0]; 4], 0, 2.0), "a tile fully behind the camera");
        assert!(!should_keep_tile(&quad(100.0, 100.0, 800.0, 800.0), 0.0, 1000.0, 2.0, 0), "no viewport");
        assert!(!should_keep_tile(&quad(100.0, 100.0, 800.0, 800.0), f64::NAN, 1000.0, 2.0, 0), "no viewport");
        // An underzoomed tile needs more visible area per content.
        assert!(keeps(&quad(100.0, 100.0, 800.0, 800.0), 0, 2.0) && !keeps(&quad(100.0, 100.0, 800.0, 800.0), 2, 2.0));
        assert!(keeps(&quad(20.0, 20.0, 980.0, 980.0), 1, 2.0), "a near coarse parent with a large visible area");
        // The visible area is the viewport's part of the quad.
        assert!(keeps(&quad(-8000.0, 400.0, 9000.0, 600.0), 0, 2.0) && !keeps(&quad(-8000.0, 400.0, 9000.0, 600.0), 2, 2.0));
        let keeps_square = |side_points: f64, pixels_per_point: f64| {
            let side_pixels = side_points * pixels_per_point;
            let viewport = (side_pixels * 2.0).max(1000.0);
            let half = side_pixels / viewport;
            should_keep_tile(&[[-half, -half, 0.0, 1.0], [half, -half, 0.0, 1.0], [half, half, 0.0, 1.0], [-half, half, 0.0, 1.0]], viewport, viewport, pixels_per_point, 0)
        };
        assert!(keeps_square(200.0, 2.0) && keeps_square(200.0, 3.0) && !keeps_square(100.0, 2.0) && !keeps_square(100.0, 3.0));
    }

    #[test]
    fn the_tile_corners_run_north_west_north_east_south_east_south_west() {
        // The flat render world is y up: the tile's north edge is its origin's y plus its size.
        assert_eq!(flat_tile_clip_corners(&map_geo::matrix::IDENTITY, [10.0, 20.0, 4.0]), [[10.0, 24.0, 0.0, 1.0], [14.0, 24.0, 0.0, 1.0], [14.0, 20.0, 0.0, 1.0], [10.0, 20.0, 0.0, 1.0]]);
    }
}
