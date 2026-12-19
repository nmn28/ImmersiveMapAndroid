// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Loads the tiles of a layer a frame wants and lets go of the ones it has
//! left (the Swift engine's `VersionedTileStore`).
//!
//! A frame names the tiles it wants (`meshes`). The store
//! answers with the ones on the GPU and starts loading the rest, a few at
//! a time, nearest first, on threads of its own. The render thread never
//! waits on them: it takes what landed at the start of its next frame.
//! A load is two steps, the bytes fetched and the mesh made of them, and
//! only the second touches the GPU: a store that goes takes what makes the
//! meshes with it, so a thread still fetching finds nothing to make one
//! with and never holds the device past the store.
//!
//! The tiles a frame wants are never let go. The ones the camera has left
//! stay, so a return costs nothing, until the total passes the memory
//! budget, and then the longest unused go first.
//!
//! A tile the source does not have is remembered as empty and never asked
//! for again. A zoom the source does not have is remembered too: the frame
//! shows another in its place. A tile that could not be fetched is asked
//! for again after a pause that grows with each failure, or as long as its
//! host asks for (HTTP 429), for as long as a frame wants it.
//!
//! A store that follows another (`following`), as one in a new style or
//! from a new source does, takes over its tiles: each stands in until this
//! store's own is in, and they go once every wanted tile has its answer.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use super::source::{Outcome, TileBytes};
use super::{Kind, Tile};
use crate::tiles::archive::ArchiveError;

/// The pause after a first failure, doubled by each one after it up to the longest.
pub const RETRY_BASE_PAUSE: Duration = Duration::from_secs(5);
pub const RETRY_MAXIMUM_PAUSE: Duration = Duration::from_secs(60);
/// The longest pause a host is taken at its word for.
pub const LONGEST_ASKED_PAUSE: Duration = Duration::from_secs(24 * 3600);
/// The empty tiles remembered before the list starts over.
pub const MAXIMUM_REMEMBERED_EMPTY_TILES: usize = 16_384;

/// How a tile's load ended.
pub enum Loaded<M> {
    /// On the GPU, holding `cost` bytes there.
    Mesh { mesh: M, cost: u64 },
    /// The source has nothing there, or bytes that are no tile.
    Empty,
    /// The source has no tiles of the zoom.
    ZoomMissing,
    /// The source could not answer. Worth asking again, no sooner than the time it named.
    Failed { retry_after: Option<Duration> },
}

/// What the source said of a tile.
pub enum Fetched {
    /// The tile's bytes.
    Tile(Vec<u8>),
    /// The source has nothing there.
    Empty,
    /// The source has no tiles of the zoom.
    ZoomMissing,
    /// The source could not answer. Worth asking again, no sooner than the time it named.
    Failed { retry_after: Option<Duration> },
}

impl Fetched {
    /// A tile's bytes as a thread of the store fetches them. `hint`
    /// tells a reader of the log what to check when the source does not answer.
    pub fn from(bytes: &dyn TileBytes, tile: Tile, kind: Kind, hint: &str) -> Fetched {
        match bytes.tile(tile) {
            Ok(Outcome::Tile(data)) => Fetched::Tile(data),
            Ok(Outcome::Missing) => Fetched::Empty,
            Ok(Outcome::ZoomMissing) => Fetched::ZoomMissing,
            Err(error) => {
                // Every wanted tile carries the same news: said once a while for a layer.
                static LAST: Mutex<Vec<(&str, Instant)>> = Mutex::new(Vec::new());
                let mut last = LAST.lock().expect("the last notices");
                if !last.iter().any(|(name, at)| *name == kind.name && at.elapsed() <= Duration::from_secs(30)) {
                    last.retain(|(name, _)| *name != kind.name);
                    last.push((kind.name, Instant::now()));
                    log::warn!("the source of the {} did not answer for {}/{}/{} ({error}). {hint}", kind.name, tile.z, tile.x, tile.y);
                }
                let retry_after = match error {
                    ArchiveError::Refused { retry_after, .. } => retry_after.and_then(|seconds| Duration::try_from_secs_f64(seconds).ok()),
                    _ => None,
                };
                Fetched::Failed { retry_after }
            }
        }
    }
}

/// What the threads loaded, each load under the name it lands with.
type Results<M> = Arc<Mutex<HashMap<(Tile, u64), Loaded<M>>>>;

/// What fetches a tile's bytes, on a thread of the store's. It may take as long as a request does.
pub type Fetcher = Arc<dyn Fn(Tile) -> Fetched + Send + Sync>;
/// What makes a tile's mesh of its bytes, on the same thread.
pub type Maker<M> = Box<dyn Fn(Tile, &[u8]) -> Loaded<M> + Send + Sync>;

enum State<M> {
    /// On its way. `failures` is how many loads of the tile have failed before this one.
    Loading { failures: u32 },
    Ready { mesh: Arc<M>, cost: u64, last_used: u64 },
    Failed { failures: u32, retry_at: Instant },
}

/// The tiles waiting for a thread, and whether the store is gone.
struct Queue {
    tiles: VecDeque<Tile>,
    closed: bool,
}

struct Workers {
    queue: Arc<(Mutex<Queue>, Condvar)>,
    landed: Receiver<(Tile, u64)>,
}

impl Drop for Workers {
    fn drop(&mut self) {
        let (queue, wake) = &*self.queue;
        queue.lock().expect("the queue").closed = true;
        wake.notify_all();
    }
}

/// The pause after `failures` failures in a row.
pub fn retry_pause(failures: u32) -> Duration {
    RETRY_BASE_PAUSE.saturating_mul(1u32 << failures.saturating_sub(1).min(8)).min(RETRY_MAXIMUM_PAUSE)
}

pub struct VersionedTileStore<M: Send + Sync + 'static> {
    kind: Kind,
    fetcher: Fetcher,
    /// Gone with the store: a thread finds `None` and makes nothing.
    maker: Arc<RwLock<Option<Maker<M>>>>,
    cost_limit: u64,
    states: HashMap<Tile, State<M>>,
    empty: HashSet<Tile>,
    missing_zooms: HashSet<i32>,
    /// The tiles taken over from the store before this one.
    stand_ins: HashMap<Tile, Arc<M>>,
    /// The tiles of the last frame: wanted, or held as stand-ins.
    wanted: HashSet<Tile>,
    workers: Option<Workers>,
    /// What the threads loaded, until the render thread takes it.
    results: Results<M>,
    loading: usize,
    use_clock: u64,
    /// Moves when a tile comes onto the GPU or leaves it.
    resident_version: u64,
}

impl<M: Send + Sync + 'static> VersionedTileStore<M> {
    pub fn new(kind: Kind, fetcher: Fetcher, maker: Maker<M>, cost_limit: u64) -> VersionedTileStore<M> {
        VersionedTileStore { kind, fetcher, maker: Arc::new(RwLock::new(Some(maker))), cost_limit, states: HashMap::new(), empty: HashSet::new(), missing_zooms: HashSet::new(), stand_ins: HashMap::new(), wanted: HashSet::new(), workers: None, results: Arc::default(), loading: 0, use_clock: 0, resident_version: 0 }
    }

    /// This store in the place of `previous`, whose tiles stand in for its own until those are in.
    pub fn following(mut self, mut previous: VersionedTileStore<M>) -> VersionedTileStore<M> {
        self.stand_ins = std::mem::take(&mut previous.stand_ins);
        self.stand_ins.retain(|tile, _| !previous.empty.contains(tile));
        self.stand_ins.extend(std::mem::take(&mut previous.states).into_iter().filter_map(|(tile, state)| if let State::Ready { mesh, .. } = state { Some((tile, mesh)) } else { None }));
        self
    }

    /// The memory the tiles left behind may keep from now on.
    pub fn set_cost_limit(&mut self, cost_limit: u64) {
        self.cost_limit = cost_limit;
    }

    /// The zooms the archive holds no tiles of, as far as the loads so far have found.
    pub fn missing_zooms(&self) -> &HashSet<i32> {
        &self.missing_zooms
    }

    /// The tiles on their way.
    pub fn loading(&self) -> usize {
        self.loading
    }

    /// The bytes the loaded tiles hold on the GPU.
    pub fn resident_cost(&self) -> u64 {
        self.states.values().map(|state| if let State::Ready { cost, .. } = state { *cost } else { 0 }).sum()
    }

    /// Moves when a tile comes onto the GPU or leaves it: what was planned over the tiles there holds while it stays.
    pub fn resident_version(&self) -> u64 {
        self.resident_version
    }

    /// Whether a tile is on the GPU, this store's own or one standing in.
    pub fn is_resident(&self, tile: Tile) -> bool {
        matches!(self.states.get(&tile), Some(State::Ready { .. })) || self.stand_in(tile).is_some()
    }

    /// Whether the source is known to have nothing in a tile.
    pub fn is_known_empty(&self, tile: Tile) -> bool {
        self.empty.contains(&tile)
    }

    fn stand_in(&self, tile: Tile) -> Option<&Arc<M>> {
        self.stand_ins.get(&tile).filter(|_| !self.empty.contains(&tile))
    }

    /// Takes in what the threads loaded since the last frame. Returns whether anything landed.
    pub fn take_landed(&mut self, now: Instant) -> bool {
        let Some(workers) = &self.workers else { return false };
        let mut landed_any = false;
        while let Ok((tile, load)) = workers.landed.try_recv() {
            let Some(loaded) = self.results.lock().expect("the results").remove(&(tile, load)) else { continue };
            let failures = match self.states.get(&tile) {
                Some(State::Loading { failures }) => *failures,
                _ => continue,
            };
            self.loading -= 1;
            landed_any = true;
            self.states.remove(&tile);
            match loaded {
                Loaded::Mesh { mesh, cost } => {
                    self.states.insert(tile, State::Ready { mesh: Arc::new(mesh), cost, last_used: self.use_clock });
                    self.resident_version += 1;
                }
                Loaded::Failed { retry_after } => {
                    let pause = retry_pause(failures + 1).max(retry_after.unwrap_or_default().min(LONGEST_ASKED_PAUSE));
                    self.states.insert(tile, State::Failed { failures: failures + 1, retry_at: now + pause });
                }
                Loaded::Empty | Loaded::ZoomMissing => {
                    if matches!(loaded, Loaded::ZoomMissing) {
                        self.missing_zooms.insert(tile.z);
                    }
                    if self.empty.len() >= MAXIMUM_REMEMBERED_EMPTY_TILES {
                        self.empty.clear();
                    }
                    self.empty.insert(tile);
                }
            }
        }
        landed_any
    }

    /// One call a frame. `wanted` is the tiles the frame wants, nearest
    /// first: the order the missing ones start loading in. The ones on the
    /// GPU go into `ready`, and the ones on their way into `pending`, some of
    /// them with a stand-in among the ready. A tile waiting out its pause
    /// after a failure is not on its way: what waits for it does not wait
    /// forever.
    pub fn meshes(&mut self, wanted: &[Tile], now: Instant, ready: &mut HashMap<Tile, Arc<M>>, pending: &mut HashSet<Tile>) {
        self.use_clock += 1;
        self.wanted.clear();
        self.wanted.extend(wanted);
        let mut is_waiting = false;
        for &tile in wanted {
            if self.empty.contains(&tile) {
                continue;
            }
            if !matches!(self.states.get(&tile), Some(State::Ready { .. })) {
                is_waiting = true;
                if let Some(mesh) = self.stand_ins.get(&tile) {
                    ready.insert(tile, mesh.clone());
                }
            }
            let failures = match self.states.get_mut(&tile) {
                Some(State::Ready { mesh, last_used, .. }) => {
                    *last_used = self.use_clock;
                    ready.insert(tile, mesh.clone());
                    continue;
                }
                Some(State::Loading { .. }) => {
                    pending.insert(tile);
                    continue;
                }
                Some(State::Failed { retry_at, .. }) if now < *retry_at => continue,
                Some(State::Failed { failures, .. }) => *failures,
                None => 0,
            };
            // Past the limit the tile waits for a later frame: a load that ends brings one.
            if pending.insert(tile) && self.loading < self.kind.loads && self.start(tile) {
                self.states.insert(tile, State::Loading { failures });
                self.loading += 1;
            }
        }
        if !is_waiting && !wanted.is_empty() && !self.stand_ins.is_empty() {
            self.stand_ins.clear();
            self.resident_version += 1;
        }
    }

    /// The mesh of a tile the frame did not ask for, if it is on the GPU:
    /// a tile of another zoom, drawn in place of a wanted one still on its
    /// way. Nothing is loaded for it, and it is held like a wanted one until
    /// the next frame.
    pub fn held_mesh(&mut self, tile: Tile) -> Option<Arc<M>> {
        let Some(State::Ready { mesh, last_used, .. }) = self.states.get_mut(&tile) else { return self.stand_in(tile).cloned() };
        *last_used = self.use_clock;
        self.wanted.insert(tile);
        Some(mesh.clone())
    }

    /// Lets go of the longest unused tiles the frame did not want, down to `cost_limit`.
    fn trim_to(&mut self, cost_limit: u64) {
        let mut total = self.resident_cost();
        if total <= cost_limit {
            return;
        }
        let mut left: Vec<(u64, Tile, u64)> = self.states.iter().filter_map(|(tile, state)| if let State::Ready { cost, last_used, .. } = state { (!self.wanted.contains(tile)).then_some((*last_used, *tile, *cost)) } else { None }).collect();
        left.sort_unstable();
        for (_, tile, cost) in left {
            if total <= cost_limit {
                break;
            }
            self.states.remove(&tile);
            total -= cost;
            self.resident_version += 1;
        }
    }

    /// Keeps the tiles left behind within the budget.
    pub fn evict(&mut self) {
        self.trim_to(self.cost_limit);
    }

    /// Lets go of everything the last frame did not want: the system is short of memory.
    pub fn trim(&mut self) {
        self.trim_to(0);
        self.stand_ins.retain(|tile, _| self.wanted.contains(tile));
    }

    /// The network is back after being away: the tiles waiting out a pause
    /// are asked for again by the next frame, their failures forgotten.
    /// Returns whether there were any.
    pub fn network_returned(&mut self) -> bool {
        let before = self.states.len();
        self.states.retain(|_, state| !matches!(state, State::Failed { .. }));
        self.states.len() != before
    }

    /// How long until a wanted tile that could not be fetched may be asked for again.
    pub fn retry_after(&self, now: Instant) -> Option<Duration> {
        let waits = self.states.iter().filter_map(|(tile, state)| match state {
            State::Failed { retry_at, .. } if self.wanted.contains(tile) => Some(retry_at.saturating_duration_since(now)),
            _ => None,
        });
        waits.min()
    }

    fn start(&mut self, tile: Tile) -> bool {
        if self.workers.is_none() {
            self.workers = self.start_workers();
        }
        let Some(workers) = &self.workers else { return false };
        let (queue, wake) = &*workers.queue;
        queue.lock().expect("the queue").tiles.push_back(tile);
        wake.notify_one();
        true
    }

    fn start_workers(&self) -> Option<Workers> {
        let queue = Arc::new((Mutex::new(Queue { tiles: VecDeque::new(), closed: false }), Condvar::new()));
        let (landing, landed): (Sender<(Tile, u64)>, _) = std::sync::mpsc::channel();
        let mut started = 0;
        for index in 0..self.kind.loads {
            let (queue, landing, fetcher, maker, results) = (queue.clone(), landing.clone(), self.fetcher.clone(), self.maker.clone(), self.results.clone());
            let work = move || {
                let mut load = 0u64;
                loop {
                    let tile = {
                        let (queue, wake) = &*queue;
                        let mut queue = queue.lock().expect("the queue");
                        loop {
                            if queue.closed {
                                return;
                            }
                            if let Some(tile) = queue.tiles.pop_front() {
                                break tile;
                            }
                            queue = wake.wait(queue).expect("the queue");
                        }
                    };
                    let fetched = fetcher(tile);
                    // Made and handed over while the store is there to take it.
                    let maker = maker.read().expect("the maker");
                    let Some(make) = maker.as_ref() else { return };
                    let loaded = match fetched {
                        Fetched::Tile(bytes) => make(tile, &bytes),
                        Fetched::Empty => Loaded::Empty,
                        Fetched::ZoomMissing => Loaded::ZoomMissing,
                        Fetched::Failed { retry_after } => Loaded::Failed { retry_after },
                    };
                    // Named by the thread and its count: an answer is found under the name it lands with.
                    load += 1;
                    let name = (tile, (index as u64) << 48 | load);
                    results.lock().expect("the results").insert(name, loaded);
                    if landing.send(name).is_err() {
                        return;
                    }
                }
            };
            match std::thread::Builder::new().name(format!("{} {index}", self.kind.name)).spawn(work) {
                Ok(_) => started += 1,
                Err(error) => log::error!("no thread for the {}: {error}", self.kind.name),
            }
        }
        (started > 0).then_some(Workers { queue, landed })
    }
}

impl<M: Send + Sync + 'static> Drop for VersionedTileStore<M> {
    fn drop(&mut self) {
        // Waits for a mesh being made, and leaves the tiles fetched after it nothing to be made with.
        *self.maker.write().expect("the maker") = None;
        self.results.lock().expect("the results").clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIND: Kind = crate::model_tiles::KIND;

    fn tile(x: i32) -> Tile {
        Tile { z: 14, x, y: 0 }
    }

    /// A store whose tiles load as `answer` says, a mesh being its tile's x.
    fn store(cost_limit: u64, answer: impl Fn(Tile) -> Loaded<i32> + Send + Sync + 'static) -> VersionedTileStore<i32> {
        VersionedTileStore::new(KIND, Arc::new(|_| Fetched::Tile(Vec::new())), Box::new(move |tile, _| answer(tile)), cost_limit)
    }

    /// Runs frames wanting `wanted` until nothing is on its way.
    fn settle(store: &mut VersionedTileStore<i32>, wanted: &[Tile], now: Instant) -> (HashMap<Tile, Arc<i32>>, HashSet<Tile>) {
        for _ in 0..2000 {
            let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
            store.take_landed(now);
            store.meshes(wanted, now, &mut ready, &mut pending);
            store.evict();
            if pending.is_empty() {
                return (ready, pending);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("the tiles never landed");
    }

    #[test]
    fn a_wanted_tile_loads_and_an_empty_one_is_not_asked_for_again() {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let seen = asked.clone();
        let mut store = store(1000, move |tile| {
            seen.lock().expect("asked").push(tile);
            if tile.x == 2 { Loaded::Empty } else { Loaded::Mesh { mesh: tile.x, cost: 10 } }
        });
        let now = Instant::now();
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[tile(1), tile(2)], now, &mut ready, &mut pending);
        assert!(ready.is_empty());
        assert_eq!(pending.len(), 2);
        assert_eq!(store.loading(), 2);
        let (ready, _) = settle(&mut store, &[tile(1), tile(2)], now);
        assert_eq!(ready.keys().copied().collect::<Vec<_>>(), [tile(1)]);
        assert_eq!(store.loading(), 0);
        settle(&mut store, &[tile(1), tile(2)], now);
        assert_eq!(asked.lock().expect("asked").len(), 2, "each asked for once");
        assert_eq!(store.resident_cost(), 10);
    }

    #[test]
    fn no_more_than_a_few_tiles_load_at_a_time() {
        let mut store = store(1000, |tile| Loaded::Mesh { mesh: tile.x, cost: 1 });
        let wanted: Vec<Tile> = (0..10).map(tile).collect();
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&wanted, Instant::now(), &mut ready, &mut pending);
        assert_eq!(pending.len(), 10, "all on their way as far as the frame knows");
        assert_eq!(store.loading(), KIND.loads);
        let (ready, _) = settle(&mut store, &wanted, Instant::now());
        assert_eq!(ready.len(), 10);
    }

    #[test]
    fn a_failed_tile_waits_out_a_pause_that_grows() {
        assert_eq!(retry_pause(1), Duration::from_secs(5));
        assert_eq!(retry_pause(2), Duration::from_secs(10));
        assert_eq!(retry_pause(20), Duration::from_secs(60));
        let mut store = store(1000, |_| Loaded::Failed { retry_after: None });
        let now = Instant::now();
        settle(&mut store, &[tile(1)], now);
        // Waiting out its pause it is not on its way, and the host learns when to draw again.
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[tile(1)], now + Duration::from_secs(4), &mut ready, &mut pending);
        assert!(pending.is_empty());
        assert_eq!(store.retry_after(now + Duration::from_secs(4)), Some(Duration::from_secs(1)));
        // After it the tile is asked for again, and the second failure waits longer.
        store.meshes(&[tile(1)], now + Duration::from_secs(6), &mut ready, &mut pending);
        assert_eq!(pending.len(), 1);
        let later = now + Duration::from_secs(6);
        settle(&mut store, &[tile(1)], later);
        assert_eq!(store.retry_after(later), Some(Duration::from_secs(10)));
        // The network back, the failure is forgotten.
        assert!(store.network_returned());
        assert_eq!(store.retry_after(later), None);
        assert!(!store.network_returned());
    }

    #[test]
    fn a_host_that_names_a_pause_is_not_asked_sooner() {
        let asked = Duration::from_secs(90);
        let mut store = store(1000, move |tile| Loaded::Failed { retry_after: Some(if tile.x == 1 { asked } else { Duration::from_secs(1) }) });
        let now = Instant::now();
        settle(&mut store, &[tile(1)], now);
        assert_eq!(store.retry_after(now), Some(asked));
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[tile(1)], now + Duration::from_secs(89), &mut ready, &mut pending);
        assert!(pending.is_empty());
        // A shorter one does not cut the store's own pause.
        settle(&mut store, &[tile(2)], now);
        assert_eq!(store.retry_after(now), Some(RETRY_BASE_PAUSE));
    }

    /// HTTP 429 as its tiles' source says it reaches the store with its `Retry-After`.
    #[test]
    fn an_answer_of_too_many_requests_carries_its_pause() {
        struct Busy;
        impl TileBytes for Busy {
            fn tile(&self, tile: Tile) -> Result<Outcome, ArchiveError> {
                if tile.x == 1 { Err(ArchiveError::Refused { status: 429, retry_after: Some(30.0), what: "busy".to_owned() }) } else { Err(ArchiveError::Unreachable("offline".to_owned())) }
            }
        }
        assert!(matches!(Fetched::from(&Busy, tile(1), KIND, ""), Fetched::Failed { retry_after: Some(pause) } if pause == Duration::from_secs(30)));
        assert!(matches!(Fetched::from(&Busy, tile(2), KIND, ""), Fetched::Failed { retry_after: None }));
    }

    #[test]
    fn the_store_before_this_one_stands_in_until_the_tiles_are_in() {
        let now = Instant::now();
        let mut old = store(1000, |tile| if tile.x == 3 { Loaded::Empty } else { Loaded::Mesh { mesh: tile.x, cost: 10 } });
        settle(&mut old, &[tile(1), tile(2), tile(3)], now);
        let mut new = store(1000, |tile| if tile.x == 2 { Loaded::Empty } else { Loaded::Mesh { mesh: tile.x + 100, cost: 10 } }).following(old);
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        new.meshes(&[tile(1), tile(2), tile(3)], now, &mut ready, &mut pending);
        assert_eq!((ready.get(&tile(1)).map(|mesh| **mesh), ready.get(&tile(2)).map(|mesh| **mesh), ready.get(&tile(3))), (Some(1), Some(2), None));
        assert_eq!(pending.len(), 3, "asked for all the same");
        assert!(new.is_resident(tile(2)) && new.held_mesh(tile(1)).is_some());
        let (ready, _) = settle(&mut new, &[tile(1), tile(2), tile(3)], now);
        assert_eq!(ready.get(&tile(1)).map(|mesh| **mesh), Some(101));
        // Nothing in this store's tile: the old one is no stand-in any more.
        assert!(!ready.contains_key(&tile(2)) && new.is_known_empty(tile(2)) && !new.is_resident(tile(2)));
        assert_eq!(new.held_mesh(tile(2)), None);
    }

    #[test]
    fn the_tiles_left_behind_go_past_the_budget_the_longest_unused_first() {
        let mut store = store(25, |tile| Loaded::Mesh { mesh: tile.x, cost: 10 });
        let now = Instant::now();
        settle(&mut store, &[tile(1)], now);
        settle(&mut store, &[tile(2)], now);
        settle(&mut store, &[tile(3)], now);
        // Three tiles of ten bytes over a budget of twenty five: the first seen goes.
        assert!(!store.is_resident(tile(1)));
        assert!(store.is_resident(tile(2)) && store.is_resident(tile(3)));
        // What the frame wants stays whatever it costs.
        settle(&mut store, &[tile(1), tile(2), tile(3), tile(4)], now);
        assert_eq!(store.resident_cost(), 40);
        // A stand-in is held as a wanted tile is.
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[tile(4)], now, &mut ready, &mut pending);
        assert_eq!(store.held_mesh(tile(3)).as_deref(), Some(&3));
        assert_eq!(store.held_mesh(tile(9)), None);
        store.evict();
        assert!(store.is_resident(tile(3)) && store.is_resident(tile(4)));
        assert_eq!(store.resident_cost(), 20);
        // Short of memory, everything the frame did not want goes.
        store.meshes(&[tile(4)], now, &mut ready, &mut pending);
        store.trim();
        assert_eq!(store.resident_cost(), 10);
    }

    #[test]
    fn a_zoom_the_archive_lacks_is_remembered() {
        let mut store = store(1000, |tile| if tile.z == 16 { Loaded::ZoomMissing } else { Loaded::Empty });
        settle(&mut store, &[Tile { z: 16, x: 0, y: 0 }], Instant::now());
        assert_eq!(store.missing_zooms().iter().copied().collect::<Vec<_>>(), [16]);
        settle(&mut store, &[tile(0)], Instant::now());
        assert_eq!(store.missing_zooms().len(), 1);
    }
}
