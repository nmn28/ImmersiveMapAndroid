// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The tile loader: threads that take the tiles the frame wants, finest
//! need first, read each from the disk cache or the tile source, parse it
//! with the core (`tile_parse`) and write it where the GPU reads it. The web's
//! `tile-loader.ts` with its workers; here the workers are threads that
//! call the core directly. The render thread hands over what it wants with
//! `want` and takes what landed with `landed`; it never waits on a worker.
//!
//! The tiles are parsed in a style (`ProtomapsBasemapMapStyle`) and with the label
//! settings (`LabelSettings`: whether there are labels, their language and
//! fallback), which `set_parse_settings` changes while the workers run:
//! each takes the new ones before its next tile, and every tile lands with
//! the revision of the settings it was parsed with, so the render thread
//! can tell a tile of the old settings from one of the new. The bytes come
//! from the same cache and archive whatever the settings: only the parse
//! is done again.
//!
//! The overview of the globe, when the host ships one, is laid into the
//! tiles of the zooms it covers as they are read (`lay_overview`, the web's
//! `OverviewTileSource`): after the disk cache, which keeps the map's tiles
//! as the archive served them, so a new overview needs no new cache.
//!
//! With labels on, the parse lays each tile's labels out into its arena
//! (`tile_parse::prepared_labels`), the text the atlases can draw, as the
//! web's worker does.
//!
//! The workers run other work beside the map's tiles (`TileJobs`): the
//! ground relief's terrain tiles are fetched and decoded on them
//! (`relief::store::GroundReliefURLTerrainSource`), as the web's workers
//! load terrain beside the tiles, with the same disk cache.

use super::gpu::{GpuTile, TileMaker, label_runs};
use crate::labels::system_glyphs::{GlyphLease, SystemGlyphAtlas};
use std::collections::{HashSet, VecDeque};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;

use map_frame::planner::T;
use map_style::adaptation::{GlyphCoverage, TileLabelDecisions};
use map_style::style::default::ProtomapsBasemapMapStyle;
use map_style::style::{AnyMapStyle, MapStyleRuntime};
use map_style::support::{LabelFallbackPolicy, LabelLanguage};
use tile_loading::pace::Pace;
use tile_parse::options::TileParseOptions;
use tile_parse::parser::{PreparedTile, TileMvtParser};
use text_layout::TextLayout;

use super::archive::{Archive, ArchiveError};
use super::cache::DiskCache;
use super::source::TileSource;

/// A tile as `HashSet`s key it.
pub type TileKey = (i32, i32, i32);

pub fn key(tile: T) -> TileKey {
    (tile.z, tile.x, tile.y)
}

/// A parsed tile, ready to draw.
pub struct Prepared {
    pub tile: GpuTile,
    /// The tile's hold of its names' glyphs in the system's atlas, its
    /// vertices already moved to them (`TileLoader::use_system_glyphs`).
    pub glyphs: Option<GlyphLease>,
    /// The pictures drawn into the atlas for this tile, and the seconds
    /// its glyphs took on the loader's thread, drawing included.
    pub glyphs_drawn: usize,
    pub glyph_seconds: f64,
}

pub enum Outcome {
    Ready(Box<Prepared>),
    /// The source has no such tile.
    Missing,
    Failed(ArchiveError),
}

/// The label settings a tile is parsed with (the npm package's
/// `labels.isEnabled`, `labels.language` and `labels.fallbackPolicy`):
/// baked into the prepared tiles, so a change parses them again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelSettings {
    /// Whether the labels show (`labels.isEnabled`). Off, the label
    /// subsystems are skipped, and the tiles keep their text: on again
    /// shows it with nothing parsed. The loader's own copy is always on,
    /// so the switch is no reason to parse a tile again.
    pub is_enabled: bool,
    /// Whether the tiles carry their text at all (`labels.isPrepared`):
    /// off, the parse lays no text out, which loads a tile for less, and
    /// the map has no labels whatever `is_enabled` says.
    pub is_prepared: bool,
    /// The language the names are shown in: the file's, or the system's
    /// where the file names none.
    pub language: LabelLanguage,
    /// What a name shows when a feature has none in the language.
    pub fallback_policy: LabelFallbackPolicy,
}

/// The flattened ground (`tiles.groundFlattening`, the Swift
/// `GroundFlatteningSettings`): from a tile zoom on, a tile's ground fills
/// are one layer of triangles that overlap nowhere, cut to a grid, in
/// place of the layers a coarser tile stacks. Nothing of such a ground is
/// ordered in depth, which keeps the near ground whole with the camera in
/// the street and the tiles many screens wide.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroundFlatteningSettings {
    pub is_enabled: bool,
    /// The first tile zoom that is flattened, the tileset's deepest without one.
    pub from_tile_zoom: Option<i32>,
    /// The grid's cells a side, and those of the tile zooms that have their own.
    pub grid: i32,
    pub grid_by_tile_zoom: std::collections::BTreeMap<i32, i32>,
}

impl GroundFlatteningSettings {
    /// None of it: every tile keeps its layers.
    pub fn off() -> GroundFlatteningSettings {
        GroundFlatteningSettings { is_enabled: false, from_tile_zoom: None, grid: 16, grid_by_tile_zoom: Default::default() }
    }
}

/// What the workers parse with: the style and the label settings.
#[derive(Debug, Clone, PartialEq)]
pub struct ParseSettings {
    /// The built-in style in the theme of the style file the map draws by.
    pub style: ProtomapsBasemapMapStyle,
    pub labels: LabelSettings,
    /// The most trees a tile stands, 0 for none: trees off, or no tree
    /// model to draw them with.
    pub trees_maximum_per_tile: i32,
    pub ground_flattening: GroundFlatteningSettings,
    /// The tile zoom the ground relief stands from while it is on
    /// (`relief::settings::ground_relief_tile_zoom` of the deepest zoom
    /// there is), `None` off: from there the ground is flattened whatever
    /// the flattening's own settings, and its roads and lines take a vertex
    /// at every crossing of the grid, to rise with the terrain.
    pub ground_relief_tile_zoom: Option<i32>,
}

pub struct Landed {
    pub tile: T,
    pub outcome: Outcome,
    /// The revision of the settings it was parsed with (`TileLoader::style_revision`).
    pub style_revision: u64,
    /// How long the worker spent on it, read and parse, in seconds.
    pub seconds: f64,
}

/// Work for the tile workers beside the map's tiles (`TileJobs::run`),
/// given the disk cache the map's tiles are kept in, when there is one.
pub type TileJob = Box<dyn FnOnce(Option<&DiskCache>) + Send>;

struct Queue {
    /// The tiles wanted and not taken yet, most needed first.
    wanted: VecDeque<T>,
    /// The tiles a worker is on.
    taken: HashSet<TileKey>,
    /// The jobs not taken yet, in the order they were given, and how many a worker is on.
    jobs: VecDeque<TileJob>,
    jobs_running: usize,
    /// Adaptive network concurrency pacing (`2..=24`, Tiltshift `pace.ts`).
    pace: Pace,
    stop: bool,
}

impl Queue {
    fn new() -> Queue {
        Queue { wanted: VecDeque::new(), taken: HashSet::new(), jobs: VecDeque::new(), jobs_running: 0, pace: Pace::new(), stop: false }
    }
}

/// What a worker takes next.
enum Work {
    Tile(T),
    Job(TileJob),
}

struct Shared {
    queue: Mutex<Queue>,
    wake: Condvar,
    source: TileSource,
    /// The overview laid into the tiles of its zooms (`TileSettings::overview_archive`).
    overview: Option<Archive>,
    /// Whether an unreadable overview was logged: once, then the map draws without it.
    overview_warned: std::sync::Once,
    cache: Option<DiskCache>,
    /// Whether the cache was checked against the archive's version, once its header was read.
    cache_checked: std::sync::Once,
    /// The settings the workers parse with, with their revision, bumped at each change.
    settings: Mutex<(u64, ParseSettings)>,
    /// The layout the labels are set with, `None` when they cannot be laid
    /// out: the host shipped no images for them.
    labels: Option<Arc<TextLayout>>,
    /// What the workers touch of the GPU. Taken away when the loader goes,
    /// so a worker still in the middle of a fetch holds nothing of it.
    gpu: RwLock<Option<LoaderGpu>>,
    /// Whether the loader was made with a GPU: one made without one
    /// (`TileLoader::without_gpu`) lands its map tiles as failed.
    has_gpu: bool,
    /// The workers the jobs may take while map tiles wait: half of them, one at least.
    job_workers: usize,
    /// Tiles sent and not taken by `landed` yet: counted before a worker
    /// lets go of its tile, so `is_busy` never misses one in between.
    unclaimed: AtomicUsize,
    started_at: std::time::Instant,
}

struct LoaderGpu {
    /// Writes a parsed tile where the GPU reads it, on the worker's thread.
    maker: TileMaker,
    /// The atlas of the system's glyphs, when the text is drawn with the
    /// host's fonts: a worker has each parsed tile's glyphs drawn into it.
    glyphs: Option<SystemGlyphAtlas>,
}

pub struct TileLoader {
    shared: Arc<Shared>,
    landed: Receiver<Landed>,
    workers: Vec<JoinHandle<()>>,
}

/// The parser a worker parses with: the built-in style in the settings'
/// palette, with the labels `labels` can set (the baked atlases' Latin and
/// Cyrillic, or every script of the system's fonts) in the settings'
/// language when there is a layout and the settings say, the ground
/// flattened as they say, or from the relief's tile zoom with the relief on.
/// The trees stand from `tile_parse::trees::COARSEST_ZOOM`, as many a tile as the settings say,
/// and a tile coarser than `deepest_zoom`, the tileset's deepest, keeps them
/// by quarters. The buildings from zoom 13 on are in no tile of the map's
/// (`building_tiles`).
fn parser(settings: &ParseSettings, text: Option<&Arc<TextLayout>>, deepest_zoom: i32) -> TileMvtParser {
    let text = text.filter(|_| settings.labels.is_prepared);
    let labels = text.is_some();
    let runtime = MapStyleRuntime::new(&AnyMapStyle::new(&settings.style));
    let coverage = text.map_or_else(|| GlyphCoverage::new([]), |text| text.source().glyph_coverage());
    let decisions = TileLabelDecisions::new(runtime.style.as_ref(), coverage, &settings.labels.language, settings.labels.fallback_policy);
    let flattening = &settings.ground_flattening;
    let options = TileParseOptions {
        deepest_source_zoom: Some(deepest_zoom),
        // Without a zoom of its own the flattening is the deepest tiles': the ones the camera stands among.
        // On the relief the ground rises from the relief's zoom, which a tileset stopping short of it flattens from its deepest.
        ground_flattening_from_tile_zoom: match settings.ground_relief_tile_zoom {
            Some(zoom) => Some(zoom.min(deepest_zoom)),
            None => flattening.is_enabled.then(|| flattening.from_tile_zoom.unwrap_or(deepest_zoom)),
        },
        ground_relief_enabled: settings.ground_relief_tile_zoom.is_some(),
        ground_flattening_grid: flattening.grid.clamp(*TileParseOptions::GROUND_FLATTENING_GRID_RANGE.start(), *TileParseOptions::GROUND_FLATTENING_GRID_RANGE.end()),
        ground_flattening_grid_by_tile_zoom: flattening.grid_by_tile_zoom.iter().map(|(&zoom, &grid)| (zoom, grid.clamp(*TileParseOptions::GROUND_FLATTENING_GRID_RANGE.start(), *TileParseOptions::GROUND_FLATTENING_GRID_RANGE.end()))).collect(),
        tree_minimum_source_zoom: (settings.trees_maximum_per_tile > 0).then_some(tile_parse::trees::COARSEST_ZOOM),
        tree_maximum_per_tile: settings.trees_maximum_per_tile.max(0),
        ..TileParseOptions::basic(labels)
    };
    TileMvtParser::with_text_layout(runtime, decisions, options, text.cloned().unwrap_or_else(text_layout::bundled))
}

/// The tileset's deepest zoom: the source's, an archive's once its header is
/// read, the tiles service's until then (a tile read from the disk cache
/// reads no header).
fn deepest_zoom(shared: &Shared) -> i32 {
    shared.source.max_zoom().map_or(super::buildings::PROVISIONAL_DEEPEST_ZOOM, i32::from)
}

/// The style's label opacity by zoom, which the label drawers read at frame time.
pub fn label_opacity(style: &ProtomapsBasemapMapStyle) -> map_style::style::LabelOpacity {
    style.theme.label_opacity.clone()
}

/// The style's colours of each kind of tree, in the kinds' order (`TreeKind::ALL`).
pub fn tree_palettes(style: &ProtomapsBasemapMapStyle) -> [map_style::style::TreePalette; map_style::style::TreeKind::ALL.len()] {
    map_style::style::TreeKind::ALL.map(|kind| style.theme.tree_palette(kind))
}

/// The tile read and parsed, or what became of it instead.
fn parse(shared: &Shared, parser: &TileMvtParser, tile: T) -> Result<PreparedTile, Outcome> {
    let (Ok(z), Ok(x), Ok(y)) = (u8::try_from(tile.z), u32::try_from(tile.x), u32::try_from(tile.y)) else {
        return Err(Outcome::Missing);
    };
    let mvt = match shared.cache.as_ref().and_then(|cache| cache.get(tile)) {
        Some(bytes) => bytes,
        None => {
            let fetch_started = std::time::Instant::now();
            match shared.source.tile(z, x, y) {
                Ok(Some(bytes)) => {
                    let duration_ms = fetch_started.elapsed().as_secs_f64() * 1000.0;
                    let now_ms = shared.started_at.elapsed().as_secs_f64() * 1000.0;
                    if let Ok(mut queue) = shared.queue.lock() {
                        queue.pace.arrived(duration_ms, bytes.len(), now_ms, false, false);
                    }
                    if let Some(cache) = &shared.cache {
                        // The header is read now: a cache of an older upload is emptied before it is written to.
                        shared.cache_checked.call_once(|| cache.check_version(&shared.source.version()));
                    }
                    if let Some(cache) = &shared.cache {
                        cache.put(tile, &bytes);
                    }
                    bytes
                }
                Ok(None) => return Err(Outcome::Missing),
                Err(error) => {
                    if let Ok(mut queue) = shared.queue.lock() {
                        queue.pace.stalled();
                    }
                    return Err(Outcome::Failed(error));
                }
            }
        }
    };
    let mvt = lay_overview(shared, z, x, y, mvt);
    parser.parse(tile_parse::tile::Tile { x: tile.x, y: tile.y, z: tile.z }, &mvt).map_err(|error| Outcome::Failed(ArchiveError::Unreadable(format!("{error:?}"))))
}

/// A parsed tile made one the GPU draws, its glyphs in the atlas.
fn prepare(gpu: &LoaderGpu, mut parsed: PreparedTile) -> Outcome {
    let (mut glyphs, mut glyphs_drawn, mut glyph_seconds) = (None, 0, 0.0);
    if let Some(atlas) = &gpu.glyphs
        && let Ok(runs) = label_runs(&parsed.meta)
    {
        let started = std::time::Instant::now();
        let (lease, drawn) = atlas.place(&mut parsed.arena, &runs);
        glyphs = Some(lease);
        glyphs_drawn = drawn;
        glyph_seconds = started.elapsed().as_secs_f64();
    }
    match gpu.maker.make(&parsed.arena, parsed.meta) {
        Ok(tile) => Outcome::Ready(Box::new(Prepared { tile, glyphs, glyphs_drawn, glyph_seconds })),
        Err(why) => Outcome::Failed(ArchiveError::Unreadable(why.0)),
    }
}

/// The map tile with the overview's layers laid in, when the overview has
/// the tile: the two messages one after the other, which is one tile with
/// both tiles' layers, since an MVT tile is a run of `layer` fields. The
/// map tile alone past the overview's zooms (its archive has none there),
/// where it carries no tile (open ocean), and when it cannot be read,
/// which is logged once. Nothing here knows what a layer means: the style
/// reads them by name.
fn lay_overview(shared: &Shared, z: u8, x: u32, y: u32, mvt: Vec<u8>) -> Vec<u8> {
    let Some(overview) = &shared.overview else {
        return mvt;
    };
    match overview.tile(z, x, y) {
        Ok(Some(bytes)) => merge_tiles(mvt, &bytes),
        Ok(None) => mvt,
        Err(error) => {
            shared.overview_warned.call_once(|| log::warn!("the overview archive cannot be read ({error}): the overview zooms draw the tiles' own land cover"));
            mvt
        }
    }
}

/// Two MVT tiles as one: `map`'s bytes, then `overview`'s.
pub fn merge_tiles(mut map: Vec<u8>, overview: &[u8]) -> Vec<u8> {
    map.extend_from_slice(overview);
    map
}

fn work(shared: Arc<Shared>, landed: Sender<Landed>) {
    let (mut revision, mut settings) = shared.settings.lock().expect("not poisoned").clone();
    let mut deepest = deepest_zoom(&shared);
    let mut parser = parser(&settings, shared.labels.as_ref(), deepest);
    loop {
        let work = {
            let mut queue = shared.queue.lock().expect("not poisoned");
            loop {
                if queue.stop {
                    return;
                }
                // A job while the map's tiles leave it room: they keep half the workers.
                if !queue.jobs.is_empty() && (queue.wanted.is_empty() || queue.jobs_running < shared.job_workers)
                    && let Some(job) = queue.jobs.pop_front()
                {
                    queue.jobs_running += 1;
                    break Work::Job(job);
                }
                if !queue.wanted.is_empty() && queue.taken.len() < queue.pace.window()
                    && let Some(tile) = queue.wanted.pop_front()
                {
                    queue.taken.insert(key(tile));
                    break Work::Tile(tile);
                }
                queue = shared.wake.wait(queue).expect("not poisoned");
            }
        };
        let tile = match work {
            Work::Tile(tile) => tile,
            Work::Job(job) => {
                job(shared.cache.as_ref());
                shared.queue.lock().expect("not poisoned").jobs_running -= 1;
                continue;
            }
        };
        // The settings changed since the last tile, or the archive's header
        // told its deepest zoom: this one is parsed with the new ones.
        let current = shared.settings.lock().expect("not poisoned").0;
        if current != revision || deepest_zoom(&shared) != deepest {
            (revision, settings) = shared.settings.lock().expect("not poisoned").clone();
            deepest = deepest_zoom(&shared);
            parser = self::parser(&settings, shared.labels.as_ref(), deepest);
        }
        let started = std::time::Instant::now();
        let parsed = parse(&shared, &parser, tile);
        // Held until the tile is the loader's: it goes with the loader, not with this thread.
        let gpu = shared.gpu.read().expect("not poisoned");
        let outcome = match (gpu.as_ref(), parsed) {
            (_, Err(outcome)) => outcome,
            (Some(gpu), Ok(parsed)) => prepare(gpu, parsed),
            (None, Ok(_)) if shared.has_gpu => return,
            (None, Ok(_)) => Outcome::Failed(ArchiveError::Unreadable("a loader without a GPU makes no tiles".to_owned())),
        };
        shared.unclaimed.fetch_add(1, Ordering::SeqCst);
        let sent = landed.send(Landed { tile, outcome, style_revision: revision, seconds: started.elapsed().as_secs_f64() });
        {
            let mut queue = shared.queue.lock().expect("not poisoned");
            queue.taken.remove(&key(tile));
            if !queue.wanted.is_empty() {
                shared.wake.notify_all();
            }
        }
        if sent.is_err() {
            return;
        }
    }
}

impl TileLoader {
    /// A loader over a tile source, with the overview laid in and a disk cache
    /// when there are, on `threads` threads, made for the GPU by `maker`, parsing with `settings`, the
    /// labels set with `labels` when there is a layout (their images are
    /// there) and the settings say.
    #[allow(clippy::too_many_arguments)]
    pub fn new(source: TileSource, overview: Option<Archive>, cache: Option<DiskCache>, threads: usize, settings: ParseSettings, labels: Option<Arc<TextLayout>>, maker: TileMaker) -> TileLoader {
        TileLoader::start(source, overview, cache, threads, settings, labels, Some(maker))
    }

    /// A loader with nothing of the GPU, for its jobs (`jobs`) where there
    /// is no device, as in a test of the terrain's loads: a map tile asked
    /// of it is read and parsed, and lands as failed.
    pub fn without_gpu(source: TileSource, cache: Option<DiskCache>, threads: usize, settings: ParseSettings) -> TileLoader {
        TileLoader::start(source, None, cache, threads, settings, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn start(source: TileSource, overview: Option<Archive>, cache: Option<DiskCache>, threads: usize, settings: ParseSettings, labels: Option<Arc<TextLayout>>, maker: Option<TileMaker>) -> TileLoader {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue::new()),
            wake: Condvar::new(),
            source,
            overview,
            overview_warned: std::sync::Once::new(),
            cache,
            cache_checked: std::sync::Once::new(),
            settings: Mutex::new((0, settings)),
            labels,
            has_gpu: maker.is_some(),
            gpu: RwLock::new(maker.map(|maker| LoaderGpu { maker, glyphs: None })),
            job_workers: (threads / 2).max(1),
            unclaimed: AtomicUsize::new(0),
            started_at: std::time::Instant::now(),
        });
        let (sender, landed) = channel();
        let workers = (0..threads)
            .map(|index| {
                let (shared, sender) = (shared.clone(), sender.clone());
                std::thread::Builder::new().name(format!("tile loader {index}")).spawn(move || work(shared, sender)).expect("a thread")
            })
            .collect();
        TileLoader { shared, landed, workers }
    }

    /// Has the workers hold and draw each parsed tile's glyphs in the
    /// system's atlas. Said once, before the first tile is asked for.
    pub fn use_system_glyphs(&self, atlas: SystemGlyphAtlas) {
        if let Some(gpu) = self.shared.gpu.write().expect("not poisoned").as_mut() {
            gpu.glyphs = Some(atlas);
        }
    }

    /// The threads a device's loader runs on, `most` at the most: scaled up to
    /// `Pace::MAX_WINDOW` (24) so adaptive pacing can expand on fast links.
    pub fn default_threads(most: usize) -> usize {
        std::thread::available_parallelism().map_or(4, |cores| cores.get().saturating_sub(1)).clamp(2, most.max(Pace::MAX_WINDOW))
    }

    /// True when adaptive pacing has enough headroom for speculative around/lead prefetch.
    pub fn is_roomy(&self) -> bool {
        self.shared.queue.lock().expect("not poisoned").pace.roomy()
    }

    /// The tiles to load, most needed first. Replaces what was wanted
    /// before: a tile the camera has left is dropped before a worker takes
    /// it. The tiles a worker is on already are left out.
    pub fn want(&self, tiles: impl IntoIterator<Item = T>) {
        let mut queue = self.shared.queue.lock().expect("not poisoned");
        let taken = std::mem::take(&mut queue.taken);
        queue.wanted = tiles.into_iter().filter(|tile| !taken.contains(&key(*tile))).collect();
        queue.taken = taken;
        if !queue.wanted.is_empty() {
            self.shared.wake.notify_all();
        }
    }

    /// Parses from now on with `settings`: a worker takes them before its
    /// next tile, and the tiles on their way land with the old revision.
    /// What was wanted is dropped: the render thread asks again, with the
    /// new settings. Returns the new revision, the same one when the
    /// settings are.
    pub fn set_parse_settings(&self, settings: ParseSettings) -> u64 {
        let mut current = self.shared.settings.lock().expect("not poisoned");
        if current.1 != settings {
            *current = (current.0 + 1, settings);
            self.shared.queue.lock().expect("not poisoned").wanted.clear();
        }
        current.0
    }

    /// The settings the tiles are parsed with now.
    pub fn parse_settings(&self) -> ParseSettings {
        self.shared.settings.lock().expect("not poisoned").1.clone()
    }

    /// The revision of the settings the tiles are parsed with now.
    pub fn style_revision(&self) -> u64 {
        self.shared.settings.lock().expect("not poisoned").0
    }

    /// Whether a worker is on the tile.
    pub fn is_loading(&self, tile: T) -> bool {
        self.shared.queue.lock().expect("not poisoned").taken.contains(&key(tile))
    }

    /// How many tiles are wanted or on their way, and not in yet.
    pub fn pending(&self) -> usize {
        let queue = self.shared.queue.lock().expect("not poisoned");
        queue.wanted.len() + queue.taken.len()
    }

    /// Whether anything is wanted, on its way, or landed and not taken by
    /// `landed` yet: a host that draws again while this says so takes in
    /// every tile, the last one too.
    pub fn is_busy(&self) -> bool {
        {
            let queue = self.shared.queue.lock().expect("not poisoned");
            if !queue.wanted.is_empty() || !queue.taken.is_empty() {
                return true;
            }
        }
        // A worker counts its tile before it lets go of it: with nothing taken, every sent tile is counted here.
        self.shared.unclaimed.load(Ordering::SeqCst) > 0
    }

    /// The tiles that landed since the last call.
    pub fn landed(&self) -> Vec<Landed> {
        let landed: Vec<Landed> = self.landed.try_iter().collect();
        self.shared.unclaimed.fetch_sub(landed.len(), Ordering::SeqCst);
        landed
    }

    /// The source's deepest zoom: an archive's once a worker has read its header.
    pub fn max_zoom(&self) -> Option<u8> {
        self.shared.source.max_zoom()
    }

    /// What hands the workers jobs beside the map's tiles.
    pub fn jobs(&self) -> TileJobs {
        TileJobs { shared: self.shared.clone() }
    }
}

/// Hands the tile workers jobs beside the map's tiles: kept by what runs
/// work on them (the relief's terrain source), apart from the loader. A job
/// given once the loader has gone is never run.
#[derive(Clone)]
pub struct TileJobs {
    shared: Arc<Shared>,
}

impl TileJobs {
    /// Runs `job` on a worker, after the jobs given before it. The jobs
    /// take half the workers while map tiles wait, all of them while none do.
    pub fn run(&self, job: TileJob) {
        let mut queue = self.shared.queue.lock().expect("not poisoned");
        if queue.stop {
            return;
        }
        queue.jobs.push_back(job);
        self.shared.wake.notify_one();
    }

    /// The jobs given and not done yet.
    pub fn pending(&self) -> usize {
        let queue = self.shared.queue.lock().expect("not poisoned");
        queue.jobs.len() + queue.jobs_running
    }
}

impl Drop for TileLoader {
    fn drop(&mut self) {
        {
            let mut queue = self.shared.queue.lock().expect("not poisoned");
            queue.stop = true;
            queue.wanted.clear();
            queue.jobs.clear();
        }
        self.shared.wake.notify_all();
        // Waits for a tile being made, and leaves the ones after it nothing to be made with.
        *self.shared.gpu.write().expect("not poisoned") = None;
        // A worker in the middle of a fetch finishes it first: the threads are let go, not waited for.
        self.workers.clear();
    }
}
