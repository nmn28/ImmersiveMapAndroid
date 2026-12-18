// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The sources an app registered and the ones that are read, the Swift
//! `LayerSourceLibrary` and `LayerSourceContent`. A source costs nothing
//! until its shapes are needed: to build the mesh of a layer that draws
//! it, when the disk holds none, and to test a tap against, when the app
//! listens to taps on its layers. It is then read on a worker's thread,
//! and its shapes are let go as soon as nothing needs them. The shapes
//! held are bounded by the input limit: over it, the source drawn last in
//! the layers' order is refused.
//!
//! The library is the render thread's alone: the reads come back to it
//! through the subsystem (`finish_read`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use layer_mesh::content::{NO_STYLE, PointStyle, PolygonStyle, PolylineStyle, ShapesBuilder, SourceContent, StyleRecord};
use layer_mesh::geojson::{self, GeoJsonError};

/// Data handed over when it is read, and not before: `None` when it is gone.
pub type Provider<T> = Arc<dyn Fn() -> Option<T> + Send + Sync>;

/// Shapes built in code: the flat arrays of `layer_mesh::content`, and the
/// id of each shape, the zones first, then the lines, then the points,
/// `None` for a shape that goes by its place.
pub struct SourceShapes {
    pub shapes: SourceContent,
    pub ids: Vec<Option<u64>>,
}

/// Shapes built in code as a host hands them over, in flat arrays: the
/// zones first, then the lines, then the points, the coordinates of all of
/// them one after the other in that order.
#[derive(Debug, Clone, Default)]
pub struct FlatShapes {
    /// Longitude and latitude, degrees, as little-endian doubles.
    pub coordinates: Vec<u8>,
    /// The rings of each zone, the exterior first.
    pub polygon_ring_counts: Vec<u32>,
    /// The coordinates of each ring.
    pub ring_sizes: Vec<u32>,
    /// The coordinates of each line.
    pub polyline_sizes: Vec<u32>,
    pub point_count: u32,
    /// One a shape, `None` for a shape that goes by its place.
    pub ids: Vec<Option<u64>>,
    /// The styles shapes carry of their own, as `LayerStyles::to_floats`
    /// lays each kind out: nine floats a zone's, five a line's, ten a point's.
    pub polygon_styles: Vec<f32>,
    pub polyline_styles: Vec<f32>,
    pub point_styles: Vec<f32>,
    /// One a shape: the place of its style among its kind's, negative for
    /// a shape that draws in its layer's.
    pub style_of: Vec<i32>,
}

impl FlatShapes {
    const POLYGON_STYLE_FLOATS: usize = 9;
    const POLYLINE_STYLE_FLOATS: usize = 5;
    const POINT_STYLE_FLOATS: usize = 10;

    /// The shapes as the layers keep them, `None` for arrays that do not agree with each other.
    pub fn into_shapes(self) -> Option<SourceShapes> {
        let mut builder = ShapesBuilder::new();
        builder.coordinates = self.coordinates.as_chunks::<8>().0.iter().map(|bytes| f64::from_le_bytes(*bytes)).collect();
        let total = builder.coordinates.len() / 2;
        let rgba = |floats: &[f32]| [floats[0], floats[1], floats[2], floats[3]];
        let width = |value: f32| value.max(0.0);
        // The styles of each kind, then the word of each among all of them.
        let mut first_of_kind = [0u32; 3];
        for (kind, (floats, size)) in [(&self.polygon_styles, Self::POLYGON_STYLE_FLOATS), (&self.polyline_styles, Self::POLYLINE_STYLE_FLOATS), (&self.point_styles, Self::POINT_STYLE_FLOATS)].into_iter().enumerate() {
            first_of_kind[kind] = (builder.styles.len() / layer_mesh::content::STYLE_RECORD_FLOATS) as u32;
            for floats in floats.chunks_exact(size) {
                builder.push_style(&match kind {
                    0 => StyleRecord::Polygon(PolygonStyle { fill_color: rgba(&floats[0..4]), stroke_color: rgba(&floats[4..8]), stroke_width_points: width(floats[8]) }),
                    1 => StyleRecord::Polyline(PolylineStyle { color: rgba(&floats[0..4]), width_points: width(floats[4]) }),
                    _ => StyleRecord::Point(PointStyle { color: rgba(&floats[0..4]), radius_points: width(floats[4]), stroke_color: rgba(&floats[5..9]), stroke_width_points: width(floats[9]) }),
                });
            }
        }
        let counts = [self.polygon_styles.len() / Self::POLYGON_STYLE_FLOATS, self.polyline_styles.len() / Self::POLYLINE_STYLE_FLOATS, self.point_styles.len() / Self::POINT_STYLE_FLOATS];
        let mut shape = 0;
        let mut style = |kind: usize| {
            let word = self.style_of.get(shape).and_then(|&index| usize::try_from(index).ok()).filter(|&index| index < counts[kind]).map_or(NO_STYLE, |index| first_of_kind[kind] + index as u32);
            shape += 1;
            word
        };
        let (mut coordinate, mut ring) = (0u32, 0usize);
        for &ring_count in &self.polygon_ring_counts {
            let sizes = self.ring_sizes.get(ring..ring.checked_add(ring_count as usize)?)?;
            builder.polygons.extend_from_slice(&[ring as u32, ring_count, style(0)]);
            for &size in sizes {
                builder.rings.extend_from_slice(&[coordinate, size]);
                coordinate = coordinate.checked_add(size)?;
            }
            ring += ring_count as usize;
        }
        for &size in &self.polyline_sizes {
            builder.polylines.extend_from_slice(&[coordinate, size, style(1)]);
            coordinate = coordinate.checked_add(size)?;
        }
        for _ in 0..self.point_count {
            builder.points.extend_from_slice(&[coordinate, style(2)]);
            coordinate = coordinate.checked_add(1)?;
        }
        if coordinate as usize != total || ring != self.ring_sizes.len() {
            return None;
        }
        // The builder's own ids are not used: the shapes' are kept whole beside them.
        Some(SourceShapes { shapes: builder.finish(), ids: self.ids })
    }
}

/// What an app registered under a source's name. Each kind states what it
/// is without being read: a file by where it is, data handed over in
/// memory by the identity the app gives it. Nothing here is hashed. Two
/// registrations are the same data when they state the same.
#[derive(Clone)]
pub enum LayerSourceData {
    /// A GeoJSON document in a file, read when its shapes are needed.
    GeoJsonFile(PathBuf),
    /// A GeoJSON document the host holds, asked for when its shapes are needed.
    GeoJson { identity: String, bytes: Provider<Vec<u8>> },
    /// Shapes built in code, asked for when they are needed.
    Shapes { identity: String, shapes: Provider<SourceShapes> },
}

impl LayerSourceData {
    /// What the data is told apart by, on disk and between registrations.
    pub fn identity(&self) -> SourceIdentity {
        match self {
            LayerSourceData::GeoJsonFile(path) => SourceIdentity::File(path.clone()),
            LayerSourceData::GeoJson { identity, .. } | LayerSourceData::Shapes { identity, .. } => SourceIdentity::Named(identity.clone()),
        }
    }

    fn is_same(&self, other: &LayerSourceData) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other) && self.identity() == other.identity()
    }

    /// Reads what was registered.
    pub fn load(&self) -> Result<Content, LayerSourceError> {
        let gone = || LayerSourceError::UnreadableFile("the source's data is no longer held".to_owned());
        match self {
            LayerSourceData::GeoJsonFile(path) => {
                let bytes = std::fs::read(path).map_err(|error| LayerSourceError::UnreadableFile(error.to_string()))?;
                Ok(Content::new(geojson::parse(&bytes).map_err(LayerSourceError::InvalidGeoJson)?, None))
            }
            LayerSourceData::GeoJson { bytes, .. } => {
                let bytes = bytes().ok_or_else(gone)?;
                Ok(Content::new(geojson::parse(&bytes).map_err(LayerSourceError::InvalidGeoJson)?, None))
            }
            LayerSourceData::Shapes { shapes, .. } => {
                let SourceShapes { shapes, ids } = shapes().ok_or_else(gone)?;
                Ok(Content::new(shapes, Some(ids)))
            }
        }
    }
}

/// What a source's data is told apart by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceIdentity {
    /// A file: the file itself, as it is on disk (its path, size and modification date).
    File(PathBuf),
    /// Data handed over in memory: the identity the app gave it.
    Named(String),
}

/// Why a registered source cannot be drawn (the Swift `ImmersiveMapLayerSourceError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerSourceError {
    /// The file could not be read, for the reason given.
    UnreadableFile(String),
    /// The document is not GeoJSON.
    InvalidGeoJson(GeoJsonError),
    /// The source's shapes take `bytes`, and with the other sources being
    /// drawn that is over the input limit of `limit` bytes. The source is
    /// read again when one of the others stops being drawn.
    LimitExceeded { bytes: u64, limit: u64 },
}

/// The shapes of a source, read and ready to be drawn: shared by every
/// layer that draws the source. Every shape has an id here: its own, or
/// its place among the source's shapes, the zones counted first, then the
/// lines, then the points (a GeoJSON feature without one goes by its
/// place among the features, as the core reads it). Never changed once made.
pub struct Content {
    pub shapes: SourceContent,
    pub ids: Vec<u64>,
    /// The memory the shapes take, what the input limit counts.
    pub byte_size: u64,
}

impl Content {
    /// The shapes with their ids: `ids` for shapes built in code, else the
    /// ones the GeoJSON's features stated.
    pub fn new(mut shapes: SourceContent, ids: Option<Vec<Option<u64>>>) -> Content {
        let count = shapes.polygon_count() + shapes.polyline_count() + shapes.point_count();
        let ids: Vec<u64> = match ids {
            Some(ids) => (0..count).map(|index| ids.get(index).copied().flatten().unwrap_or(index as u64)).collect(),
            None => (0..count).map(|index| shapes.ids.get(index).copied().filter(|id| !id.is_nan()).map_or(index as u64, |id| id as u64)).collect(),
        };
        // The ids are kept whole above.
        shapes.ids = Vec::new();
        let byte_size = shapes.coordinates.len() * 8 + (shapes.polygons.len() + shapes.rings.len() + shapes.polylines.len() + shapes.points.len() + shapes.styles.len()) * 4 + ids.len() * 8;
        Content { shapes, ids, byte_size: byte_size as u64 }
    }

    pub fn polygon_id(&self, index: usize) -> u64 {
        self.ids[index]
    }

    pub fn polyline_id(&self, index: usize) -> u64 {
        self.ids[self.shapes.polygon_count() + index]
    }

    pub fn point_id(&self, index: usize) -> u64 {
        self.ids[self.shapes.polygon_count() + self.shapes.polyline_count() + index]
    }
}

/// A source as a frame sees it.
pub struct SourceState<'a> {
    /// Changes when the source is registered with other data.
    pub revision: u64,
    /// The shapes, `None` while they are not read.
    pub content: Option<&'a Arc<Content>>,
    /// Whether the source cannot be drawn: unreadable, or refused for the limit.
    pub is_failed: bool,
    pub data: &'a LayerSourceData,
}

struct Entry {
    data: LayerSourceData,
    revision: u64,
    content: Option<Arc<Content>>,
    is_loading: bool,
    failure: Option<LayerSourceError>,
}

/// A read to start: the source's name, its revision and what to read.
pub type Read = (String, u64, LayerSourceData);

/// The revision the next registered source takes, one count for every
/// library of the process: a mesh of one library's source never passes for
/// another's.
static NEXT_REVISION: AtomicU64 = AtomicU64::new(1);

pub struct SourceLibrary {
    limit_bytes: u64,
    /// Whether the shapes of every drawn source are kept at hand, for a tap to be tested against.
    wants_shapes: bool,
    entries: HashMap<String, Entry>,
    /// The sources whose shapes were needed last, in the order of the layers.
    needed: Vec<String>,
    /// The failures the host has not heard of yet.
    reported: Vec<(String, LayerSourceError)>,
    /// Whether a failure came or went since the host last asked.
    failures_changed: bool,
}

impl SourceLibrary {
    pub fn new(limit_bytes: u64) -> SourceLibrary {
        SourceLibrary { limit_bytes, wants_shapes: false, entries: HashMap::new(), needed: Vec::new(), reported: Vec::new(), failures_changed: false }
    }

    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    pub fn set_limit_bytes(&mut self, limit_bytes: u64) {
        if limit_bytes != self.limit_bytes {
            self.limit_bytes = limit_bytes;
            self.retry_refused();
        }
    }

    pub fn wants_shapes(&self) -> bool {
        self.wants_shapes
    }

    /// Returns whether it changed.
    pub fn set_wants_shapes(&mut self, wants_shapes: bool) -> bool {
        std::mem::replace(&mut self.wants_shapes, wants_shapes) != wants_shapes
    }

    /// Registers `data` under `name`, in the place of what was there.
    /// Nothing changes, and false is returned, when it is the data already registered.
    pub fn register(&mut self, name: &str, data: LayerSourceData) -> bool {
        if self.entries.get(name).is_some_and(|entry| entry.data.is_same(&data)) {
            return false;
        }
        let had_failure = self.entries.get(name).is_some_and(|entry| entry.failure.is_some());
        self.entries.insert(name.to_owned(), Entry { data, revision: NEXT_REVISION.fetch_add(1, Ordering::Relaxed), content: None, is_loading: false, failure: None });
        self.failures_changed |= had_failure;
        self.retry_refused();
        true
    }

    pub fn unregister(&mut self, name: &str) -> bool {
        let Some(entry) = self.entries.remove(name) else { return false };
        self.failures_changed |= entry.failure.is_some();
        self.retry_refused();
        true
    }

    /// The names of the registered sources, in alphabetical order.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.entries.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn failure(&self, name: &str) -> Option<&LayerSourceError> {
        self.entries.get(name)?.failure.as_ref()
    }

    pub fn is_loaded(&self, name: &str) -> bool {
        self.entries.get(name).is_some_and(|entry| entry.content.is_some())
    }

    /// The memory of the shapes that are read, what the limit bounds.
    pub fn loaded_bytes(&self) -> u64 {
        self.entries.values().filter_map(|entry| entry.content.as_ref()).map(|content| content.byte_size).sum()
    }

    /// Whether a source is being read.
    pub fn is_reading(&self) -> bool {
        self.entries.values().any(|entry| entry.is_loading)
    }

    pub fn state(&self, name: &str) -> Option<SourceState<'_>> {
        let entry = self.entries.get(name)?;
        Some(SourceState { revision: entry.revision, content: entry.content.as_ref(), is_failed: entry.failure.is_some(), data: &entry.data })
    }

    /// Says which sources' shapes are needed now, in the order of the
    /// layers that draw them: the shapes nobody needs are let go, and the
    /// reads of the needed ones that are not read are returned, to be started.
    pub fn set_needed(&mut self, needed: Vec<String>) -> Vec<Read> {
        self.needed = needed;
        if self.release_unneeded() {
            // A source refused for the limit may fit in the room that makes.
            self.retry_refused();
        }
        let mut reads = Vec::new();
        for name in &self.needed {
            let Some(entry) = self.entries.get_mut(name) else { continue };
            if entry.content.is_none() && !entry.is_loading && entry.failure.is_none() {
                entry.is_loading = true;
                reads.push((name.clone(), entry.revision, entry.data.clone()));
            }
        }
        reads
    }

    /// Lets go of the shapes of every source that is not needed now. Returns whether any went.
    pub fn release_unneeded(&mut self) -> bool {
        let mut released = false;
        for (name, entry) in &mut self.entries {
            if entry.content.is_some() && !self.needed.contains(name) {
                entry.content = None;
                released = true;
            }
        }
        released
    }

    /// Takes in what a read came to. One of a source registered anew or
    /// removed meanwhile is of no use.
    pub fn finish_read(&mut self, name: &str, revision: u64, outcome: Result<Content, LayerSourceError>) {
        let Some(entry) = self.entries.get_mut(name).filter(|entry| entry.revision == revision) else { return };
        entry.is_loading = false;
        match outcome {
            Ok(content) => {
                entry.content = Some(Arc::new(content));
                self.enforce_limit();
            }
            Err(failure) => {
                entry.failure = Some(failure.clone());
                self.reported.push((name.to_owned(), failure));
                self.failures_changed = true;
            }
        }
    }

    /// The failures as they stand, and the ones among them the host has
    /// not been told of, when either changed since it last asked.
    #[allow(clippy::type_complexity)]
    pub fn take_failures(&mut self) -> Option<(Vec<(String, LayerSourceError)>, Vec<(String, LayerSourceError)>)> {
        if !std::mem::take(&mut self.failures_changed) {
            return None;
        }
        let mut current: Vec<(String, LayerSourceError)> = self.entries.iter().filter_map(|(name, entry)| Some((name.clone(), entry.failure.clone()?))).collect();
        current.sort_by(|a, b| a.0.cmp(&b.0));
        Some((current, std::mem::take(&mut self.reported)))
    }

    /// Brings the shapes held under the limit: those of the sources nothing
    /// needs go first, then the needed sources from the last of the
    /// layers' order are refused.
    fn enforce_limit(&mut self) {
        let mut total = self.loaded_bytes();
        if total <= self.limit_bytes {
            return;
        }
        for name in self.names() {
            if total <= self.limit_bytes {
                break;
            }
            if !self.needed.contains(&name)
                && let Some(content) = self.entries.get_mut(&name).and_then(|entry| entry.content.take())
            {
                total -= content.byte_size;
            }
        }
        for name in self.needed.iter().rev() {
            if total <= self.limit_bytes {
                break;
            }
            let Some(entry) = self.entries.get_mut(name) else { continue };
            let Some(content) = entry.content.take() else { continue };
            let failure = LayerSourceError::LimitExceeded { bytes: content.byte_size, limit: self.limit_bytes };
            total -= content.byte_size;
            entry.failure = Some(failure.clone());
            self.reported.push((name.clone(), failure));
            self.failures_changed = true;
        }
    }

    /// The sources refused for the limit may fit now that the set of
    /// sources changed: the next frame that draws one reads it again.
    fn retry_refused(&mut self) {
        for entry in self.entries.values_mut() {
            if matches!(entry.failure, Some(LayerSourceError::LimitExceeded { .. })) {
                entry.failure = None;
                self.failures_changed = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(points: usize) -> LayerSourceData {
        let coordinates: Vec<String> = (0..points).map(|index| format!("[{index},1]")).collect();
        let text = format!(r#"{{"type":"MultiPoint","coordinates":[{}]}}"#, coordinates.join(","));
        LayerSourceData::GeoJson { identity: format!("{points}"), bytes: Arc::new(move || Some(text.clone().into_bytes())) }
    }

    /// Reads on the caller's thread what the library asks to be read.
    fn read(library: &mut SourceLibrary, reads: Vec<Read>) {
        for (name, revision, data) in reads {
            library.finish_read(&name, revision, data.load());
        }
    }

    fn needed(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    #[test]
    fn a_shape_goes_by_its_own_id_or_its_place_among_the_shapes() {
        let text = br#"{"type":"FeatureCollection","features":[
            {"type":"Feature","id":7,"geometry":{"type":"Point","coordinates":[1,2]}},
            {"type":"Feature","geometry":{"type":"LineString","coordinates":[[0,0],[1,1]]}},
            {"type":"Feature","id":"name","geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1]]]}}]}"#;
        let content = Content::new(geojson::parse(text).unwrap(), None);
        // A feature without a whole number for an id goes by its place among the features.
        assert_eq!((content.polygon_id(0), content.polyline_id(0), content.point_id(0)), (2, 1, 7));
        assert!(content.byte_size > 0);

        let mut builder = layer_mesh::content::ShapesBuilder::new();
        builder.push_point([1.0, 2.0], None, layer_mesh::content::NO_STYLE);
        builder.push_point([3.0, 4.0], None, layer_mesh::content::NO_STYLE);
        let content = Content::new(builder.finish(), Some(vec![Some(u64::MAX), None]));
        assert_eq!(content.ids, [u64::MAX, 1], "an id past what a double holds is kept whole");
    }

    #[test]
    fn a_hosts_flat_arrays_are_the_shapes_they_describe() {
        let doubles = |values: &[f64]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
        let flat = FlatShapes {
            // A zone of a ring of three and a hole of three, a line of two, two points.
            coordinates: doubles(&[0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 10.0, 10.0, 11.0, 11.0, 20.0, 20.0, 21.0, 21.0]),
            polygon_ring_counts: vec![2],
            ring_sizes: vec![3, 3],
            polyline_sizes: vec![2],
            point_count: 2,
            ids: vec![Some(5), None, Some(u64::MAX), None],
            polygon_styles: Vec::new(),
            polyline_styles: vec![1.0, 0.0, 0.0, 1.0, 7.0],
            point_styles: vec![0.0, 1.0, 0.0, 1.0, 6.0, 0.0, 0.0, 0.0, 1.0, -2.0],
            style_of: vec![-1, 0, 0, 9],
        };
        let SourceShapes { shapes, ids } = flat.clone().into_shapes().expect("the arrays agree");
        let content = Content::new(shapes, Some(ids));
        let shapes = &content.shapes;
        assert_eq!((shapes.polygon_count(), shapes.polyline_count(), shapes.point_count()), (1, 1, 2));
        assert_eq!(content.ids, [5, 1, u64::MAX, 3]);
        assert_eq!(shapes.ring_coordinates(1), [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0]]);
        assert_eq!(shapes.point_coordinate(1), [21.0, 21.0]);
        assert_eq!(shapes.polylines, [6, 2, 0]);
        assert_eq!(shapes.record(shapes.polygons[2]), None);
        assert_eq!(shapes.record(shapes.polylines[2]), Some(StyleRecord::Polyline(PolylineStyle { color: [1.0, 0.0, 0.0, 1.0], width_points: 7.0 })));
        // A width is never below zero, and a style that is not there is the layer's.
        assert_eq!(shapes.record(shapes.points[1]), Some(StyleRecord::Point(PointStyle { color: [0.0, 1.0, 0.0, 1.0], radius_points: 6.0, stroke_color: [0.0, 0.0, 0.0, 1.0], stroke_width_points: 0.0 })));
        assert_eq!(shapes.points[3], NO_STYLE);
        assert!(FlatShapes { point_count: 3, ..flat.clone() }.into_shapes().is_none(), "more shapes than coordinates");
        assert!(FlatShapes { ring_sizes: vec![3], ..flat }.into_shapes().is_none(), "a zone without its rings");
        assert!(FlatShapes::default().into_shapes().is_some_and(|empty| empty.shapes.coordinates.is_empty()));
    }

    #[test]
    fn a_source_is_read_when_it_is_needed_and_let_go_when_it_is_not() {
        let mut library = SourceLibrary::new(1 << 20);
        assert!(library.register("a", document(2)));
        assert!(!library.register("a", document(2)), "the same data is not registered twice");
        let revision = library.state("a").unwrap().revision;
        assert!(library.set_needed(Vec::new()).is_empty());
        let reads = library.set_needed(needed(&["a"]));
        assert_eq!(reads.len(), 1);
        assert!(library.is_reading() && library.set_needed(needed(&["a"])).is_empty(), "a read under way is not started again");
        read(&mut library, reads);
        assert!(library.is_loaded("a") && !library.is_reading());
        assert!(library.set_needed(Vec::new()).is_empty());
        assert!(!library.is_loaded("a") && library.loaded_bytes() == 0);

        assert!(library.register("a", document(3)));
        assert_ne!(library.state("a").unwrap().revision, revision);
        // A read of what was registered before is of no use.
        library.finish_read("a", revision, document(2).load());
        assert!(!library.is_loaded("a"));
        assert_eq!(library.names(), ["a"]);
        assert!(library.unregister("a") && !library.unregister("a"));
    }

    #[test]
    fn a_source_that_cannot_be_read_is_reported_once() {
        let mut library = SourceLibrary::new(1 << 20);
        library.register("broken", LayerSourceData::GeoJson { identity: "1".to_owned(), bytes: Arc::new(|| Some(b"{".to_vec())) });
        library.register("missing", LayerSourceData::GeoJsonFile(PathBuf::from("/no/such/file.geojson")));
        assert!(library.take_failures().is_none());
        let reads = library.set_needed(needed(&["broken", "missing"]));
        read(&mut library, reads);
        assert_eq!(library.failure("broken"), Some(&LayerSourceError::InvalidGeoJson(GeoJsonError::InvalidJson)));
        assert!(matches!(library.failure("missing"), Some(LayerSourceError::UnreadableFile(_))));
        let (current, reported) = library.take_failures().expect("two failures");
        assert_eq!((current.len(), reported.len()), (2, 2));
        assert!(library.take_failures().is_none());
        assert!(library.set_needed(needed(&["broken", "missing"])).is_empty(), "a failed source is not read again");
        // Registered anew, it is tried again, and its failure is gone.
        library.register("broken", document(5));
        let (current, reported) = library.take_failures().expect("a failure went");
        assert_eq!((current.len(), reported.len()), (1, 0));
        assert_eq!(library.set_needed(needed(&["broken", "missing"])).len(), 1);
    }

    #[test]
    fn the_source_drawn_last_is_refused_over_the_limit_and_read_again_when_there_is_room() {
        let one = Content::new(geojson::parse(br#"{"type":"MultiPoint","coordinates":[[0,1],[1,1],[2,1],[3,1]]}"#).unwrap(), None).byte_size;
        let mut library = SourceLibrary::new(one * 2 + one / 2);
        for name in ["a", "b", "c"] {
            library.register(name, LayerSourceData::GeoJson { identity: name.to_owned(), bytes: Arc::new(|| Some(br#"{"type":"MultiPoint","coordinates":[[0,1],[1,1],[2,1],[3,1]]}"#.to_vec())) });
        }
        let reads = library.set_needed(needed(&["a", "b", "c"]));
        read(&mut library, reads);
        assert!(library.is_loaded("a") && library.is_loaded("b") && !library.is_loaded("c"));
        assert_eq!(library.failure("c"), Some(&LayerSourceError::LimitExceeded { bytes: one, limit: one * 2 + one / 2 }));
        assert_eq!(library.take_failures().expect("refused").1.len(), 1);
        assert!(library.loaded_bytes() <= library.limit_bytes());
        // The first stops being drawn: its shapes go, and the refused one is read.
        let reads = library.set_needed(needed(&["b", "c"]));
        assert_eq!(reads.len(), 1);
        read(&mut library, reads);
        assert!(!library.is_loaded("a") && library.is_loaded("c") && library.failure("c").is_none());
        assert!(library.take_failures().expect("the failure went").0.is_empty());
    }
}
