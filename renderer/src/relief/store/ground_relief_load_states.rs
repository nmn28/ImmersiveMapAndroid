// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! How the terrain store's loads go (the web's `ground-relief-load-states.ts`,
//! the Swift `GroundReliefLoadStates`).

use map_frame::planner::T;

use crate::relief::{KeyMap, KeySet, tile_key};

/// A load under way, with the failures behind it, or a failed one waiting out its pause.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GroundReliefLoadState {
    Loading { failed_attempts: u32, started_at: f64 },
    Failed { attempts: u32, retry_at: f64 },
}

/// A failed load's pause, and whether its tile has just turned unavailable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundReliefLoadFailure {
    pub delay: f64,
    pub became_unavailable: bool,
}

/// How the terrain store's loads go: which tiles are on their way and since
/// when, which failed and when they are tried again, which the source does
/// not have, and how many load slots are taken. The bookkeeping alone, so
/// the rules of the retries and the slots are plain values a test reads.
///
/// A tile the source does not have (`missing`) is remembered for good, and
/// its ancestor is wanted in its place. One that could not be fetched is
/// asked again after a pause that grows with each failure, and counts as
/// unavailable (`is_unavailable`) from `UNAVAILABLE_AFTER_ATTEMPTS`
/// failures on, while the retries go on behind. Times are in seconds.
#[derive(Debug)]
pub struct GroundReliefLoadStates {
    pub maximum_concurrent_loads: usize,
    /// By `tile_key`.
    states_by_tile: KeyMap<GroundReliefLoadState>,
    active: usize,
    /// The tiles the source does not have, by `tile_key`.
    missing: KeySet,
}

impl GroundReliefLoadStates {
    pub const RETRY_BASE_DELAY: f64 = 5.0;
    pub const RETRY_MAXIMUM_DELAY: f64 = 60.0;
    /// How many attempts a load fails before its tile counts as
    /// unavailable: the planner then places what rises by it flat instead of
    /// waiting, and the retries go on behind. Two: the first failure may be
    /// a dropped connection, the second one `RETRY_BASE_DELAY` later says
    /// the source is out of reach.
    pub const UNAVAILABLE_AFTER_ATTEMPTS: u32 = 2;

    pub fn new(maximum_concurrent_loads: usize) -> GroundReliefLoadStates {
        GroundReliefLoadStates { maximum_concurrent_loads: maximum_concurrent_loads.max(1), states_by_tile: KeyMap::default(), active: 0, missing: KeySet::default() }
    }

    pub fn active_loads(&self) -> usize {
        self.active
    }

    pub fn missing_count(&self) -> usize {
        self.missing.len()
    }

    pub fn state(&self, tile: T) -> Option<GroundReliefLoadState> {
        self.states_by_tile.get(&tile_key(tile)).copied()
    }

    pub fn is_missing(&self, tile: T) -> bool {
        self.missing.contains(&tile_key(tile))
    }

    /// Whether a tile cannot come for now: the source has no such tile, or
    /// has not answered for it `UNAVAILABLE_AFTER_ATTEMPTS` times.
    pub fn is_unavailable(&self, tile: T) -> bool {
        let key = tile_key(tile);
        self.missing.contains(&key) || matches!(self.states_by_tile.get(&key), Some(GroundReliefLoadState::Failed { attempts, .. }) if *attempts >= Self::UNAVAILABLE_AFTER_ATTEMPTS)
    }

    /// The wanted tiles to load now, nearest first, while slots are free,
    /// each handed to `start`: neither in (`is_loaded`) nor on their way,
    /// and a failed one only once its pause is out. Each is counted as loading from here.
    pub fn start(&mut self, wanted: &[T], is_loaded: impl Fn(T) -> bool, now: f64, mut start: impl FnMut(T)) {
        for &tile in wanted {
            if self.active >= self.maximum_concurrent_loads {
                break;
            }
            if is_loaded(tile) {
                continue;
            }
            let key = tile_key(tile);
            let failed_attempts = match self.states_by_tile.get(&key) {
                None => 0,
                Some(&GroundReliefLoadState::Failed { attempts, retry_at }) if now >= retry_at => attempts,
                Some(_) => continue,
            };
            self.states_by_tile.insert(key, GroundReliefLoadState::Loading { failed_attempts, started_at: now });
            self.active += 1;
            start(tile);
        }
    }

    /// A load that ended with an answer: the heights, or `missing` for a tile the source does not have.
    pub fn finish(&mut self, tile: T, missing: bool) {
        let key = tile_key(tile);
        if let Some(GroundReliefLoadState::Loading { .. }) = self.states_by_tile.remove(&key) {
            self.active -= 1;
        }
        if missing {
            self.missing.insert(key);
        }
    }

    /// A load that failed: its tile waits out a pause that doubles with each
    /// failure, up to `RETRY_MAXIMUM_DELAY`.
    pub fn fail(&mut self, tile: T, now: f64) -> GroundReliefLoadFailure {
        let key = tile_key(tile);
        let attempts = match self.states_by_tile.get(&key) {
            Some(&GroundReliefLoadState::Loading { failed_attempts, .. }) => {
                self.active -= 1;
                failed_attempts + 1
            }
            _ => 1,
        };
        let delay = (Self::RETRY_BASE_DELAY * 2f64.powi(attempts as i32 - 1)).min(Self::RETRY_MAXIMUM_DELAY);
        self.states_by_tile.insert(key, GroundReliefLoadState::Failed { attempts, retry_at: now + delay });
        GroundReliefLoadFailure { delay, became_unavailable: attempts == Self::UNAVAILABLE_AFTER_ATTEMPTS }
    }

    /// The network is back: every failed tile's pause is over, so the next
    /// `start` asks for it. The failures it has behind it stay counted, so a
    /// tile that fails again waits the longer pause, and one that counts as
    /// unavailable stays so until it lands. Whether any tile was waiting.
    pub fn retry_failed_now(&mut self, now: f64) -> bool {
        let mut changed = false;
        for state in self.states_by_tile.values_mut() {
            if let GroundReliefLoadState::Failed { retry_at, .. } = state
                && *retry_at > now
            {
                *retry_at = now;
                changed = true;
            }
        }
        changed
    }

    /// The wanted tiles still to come: on their way or queued, and a failed
    /// one whose retry is due. Not a resident one, not one the source has no
    /// tile for, and not one waiting out its retry.
    pub fn pending_count(&self, wanted: &[T], is_loaded: impl Fn(T) -> bool, now: f64) -> usize {
        wanted
            .iter()
            .filter(|&&tile| {
                let key = tile_key(tile);
                if is_loaded(tile) || self.missing.contains(&key) {
                    return false;
                }
                match self.states_by_tile.get(&key) {
                    None | Some(GroundReliefLoadState::Loading { .. }) => true,
                    Some(&GroundReliefLoadState::Failed { retry_at, .. }) => now >= retry_at,
                }
            })
            .count()
    }

    /// The earliest moment a wanted tile's retry is due, past `now`: when a
    /// frame is to be drawn for it, on-demand rendering would otherwise wait for a gesture.
    pub fn next_retry_at(&self, wanted: &[T], now: f64) -> Option<f64> {
        wanted
            .iter()
            .filter_map(|&tile| match self.states_by_tile.get(&tile_key(tile)) {
                Some(&GroundReliefLoadState::Failed { retry_at, .. }) if retry_at > now => Some(retry_at),
                _ => None,
            })
            .min_by(f64::total_cmp)
    }

    pub fn failed_count(&self) -> usize {
        self.states_by_tile.values().filter(|state| matches!(state, GroundReliefLoadState::Failed { .. })).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: T = T { z: 13, x: 1, y: 1 };
    const B: T = T { z: 13, x: 2, y: 1 };
    const C: T = T { z: 13, x: 3, y: 1 };

    #[test]
    fn the_loads_take_the_slots_in_order_and_a_failure_waits_a_growing_pause() {
        let mut loads = GroundReliefLoadStates::new(0);
        assert_eq!(loads.maximum_concurrent_loads, 1, "one slot at least");
        loads.maximum_concurrent_loads = 2;
        let mut started = Vec::new();
        loads.start(&[A, B, C], |_| false, 100.0, |tile| started.push(tile));
        assert_eq!((started.as_slice(), loads.active_loads()), ([A, B].as_slice(), 2));
        assert_eq!(loads.pending_count(&[A, B, C], |_| false, 100.0), 3);

        loads.finish(B, true);
        assert!(loads.is_missing(B) && loads.is_unavailable(B));
        assert_eq!(loads.pending_count(&[A, B, C], |_| false, 100.0), 2, "a missing tile is not on its way");

        assert_eq!(loads.fail(A, 100.0), GroundReliefLoadFailure { delay: 5.0, became_unavailable: false });
        assert!(!loads.is_unavailable(A), "one failure may be a dropped connection");
        assert_eq!(loads.pending_count(&[A], |_| false, 101.0), 0, "waiting out its pause");
        assert_eq!(loads.next_retry_at(&[A, C], 101.0), Some(105.0));
        started.clear();
        loads.start(&[A, C], |_| false, 101.0, |tile| started.push(tile));
        assert_eq!(started, [C], "no retry before the pause is out");
        loads.finish(C, false);
        loads.start(&[A], |_| false, 105.0, |tile| started.push(tile));
        assert_eq!(loads.fail(A, 105.0), GroundReliefLoadFailure { delay: 10.0, became_unavailable: true });
        assert!(loads.is_unavailable(A));
        assert_eq!(loads.failed_count(), 1);

        assert!(loads.retry_failed_now(106.0), "the network is back");
        assert!(!loads.retry_failed_now(106.0));
        loads.start(&[A], |_| false, 106.0, |_| {});
        assert_eq!(loads.fail(A, 106.0).delay, 20.0, "the failures behind it stay counted");
        for _ in 0..4 {
            loads.retry_failed_now(200.0);
            loads.start(&[A], |_| false, 200.0, |_| {});
            loads.fail(A, 200.0);
        }
        assert!(matches!(loads.state(A), Some(GroundReliefLoadState::Failed { retry_at, .. }) if retry_at == 260.0), "the pause stops growing at a minute");
        loads.retry_failed_now(300.0);
        loads.start(&[A], |_| false, 300.0, |_| {});
        loads.finish(A, false);
        assert!(!loads.is_unavailable(A) && loads.active_loads() == 0, "landed at last");
        assert_eq!(loads.pending_count(&[A], |_| true, 300.0), 0);
    }
}
