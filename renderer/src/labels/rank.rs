// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The rank a base label competes with in the collision solve, lower first:
//! its collision priority, then its sort priority, then its key (the web's
//! `collisions/base-label-rank.ts`, the Swift `BaseLabelRank`). All three
//! come from the label itself, fixed when its tile is parsed, never from the
//! tile set it is in, so a tile's labels are ranked once and a set's order
//! is its tiles' orders merged ([`merge_rank_runs`]).

use std::cmp::Ordering;

/// The rank columns of a set of labels.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BaseLabelRanks {
    pub priority: Vec<i32>,
    pub sort_priority: Vec<i32>,
    pub key: Vec<u64>,
}

impl BaseLabelRanks {
    pub fn with_len(count: usize) -> BaseLabelRanks {
        BaseLabelRanks { priority: vec![0; count], sort_priority: vec![0; count], key: vec![0; count] }
    }

    pub fn len(&self) -> usize {
        self.priority.len()
    }

    pub fn is_empty(&self) -> bool {
        self.priority.is_empty()
    }

    /// How label `a` ranks against label `b`.
    pub fn compare(&self, a: usize, b: usize) -> Ordering {
        self.priority[a].cmp(&self.priority[b]).then(self.sort_priority[a].cmp(&self.sort_priority[b])).then(self.key[a].cmp(&self.key[b]))
    }

    /// Whether label `a` is placed before label `b`.
    pub fn precedes(&self, a: usize, b: usize) -> bool {
        self.compare(a, b) == Ordering::Less
    }
}

/// `value` clamped to 32 bits, as Swift's `Int32(clamping:)`.
pub fn clamp_i32(value: i64) -> i32 {
    value.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// The indices `0..count` of `ranks` in rank order, ties in index order.
pub fn sorted_rank_order(ranks: &BaseLabelRanks) -> Vec<i32> {
    let mut order: Vec<i32> = (0..ranks.len() as i32).collect();
    // A stable sort keeps ties in index order.
    order.sort_by(|&a, &b| ranks.compare(a as usize, b as usize));
    order
}

/// Merges `order`, whose runs (`runs`, start and end pairs) are each in rank
/// order and lie end to end from its start (anything after the last is one
/// more run), into one rank order, in place: adjacent runs are merged
/// pairwise until one is left. `ranks` is read by the indices `order` holds.
/// Ties keep the earlier run first.
pub fn merge_rank_runs(order: &mut [i32], runs: &[usize], ranks: &BaseLabelRanks) {
    let mut bounds = vec![0usize];
    for pair in runs.as_chunks::<2>().0 {
        if pair[1] > pair[0] {
            bounds.push(pair[1]);
        }
    }
    if *bounds.last().expect("a bound") < order.len() {
        bounds.push(order.len());
    }
    if bounds.len() <= 2 {
        return;
    }
    let mut source = order.to_vec();
    let mut target = vec![0i32; order.len()];
    while bounds.len() > 2 {
        let mut next = vec![0usize];
        let mut pair = 0;
        while pair + 1 < bounds.len() {
            let start = bounds[pair];
            // A last run without a partner is copied as it is.
            let middle = bounds[pair + 1];
            let end = if pair + 2 < bounds.len() { bounds[pair + 2] } else { middle };
            let (mut left, mut right, mut out) = (start, middle, start);
            while left < middle && right < end {
                if ranks.precedes(source[right] as usize, source[left] as usize) {
                    target[out] = source[right];
                    right += 1;
                } else {
                    target[out] = source[left];
                    left += 1;
                }
                out += 1;
            }
            target[out..out + (middle - left)].copy_from_slice(&source[left..middle]);
            out += middle - left;
            target[out..out + (end - right)].copy_from_slice(&source[right..end]);
            next.push(end);
            pair += 2;
        }
        std::mem::swap(&mut source, &mut target);
        bounds = next;
    }
    order.copy_from_slice(&source);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranks(priority: &[i32]) -> BaseLabelRanks {
        BaseLabelRanks { priority: priority.to_vec(), sort_priority: vec![0; priority.len()], key: (0..priority.len() as u64).map(|i| 100 - i).collect() }
    }

    #[test]
    fn a_tiles_order_is_by_priority_then_sort_then_key() {
        let r = BaseLabelRanks { priority: vec![2, 1, 1, 1], sort_priority: vec![0, 5, 3, 3], key: vec![0, 0, 9, 4] };
        assert_eq!(sorted_rank_order(&r), vec![3, 2, 1, 0]);
    }

    #[test]
    fn merged_runs_are_one_order_with_ties_from_the_earlier_run() {
        // Three runs, each in rank order: [0,1,2] [3,4] [5].
        let r = BaseLabelRanks { priority: vec![1, 3, 5, 2, 3, 0], sort_priority: vec![0; 6], key: vec![0; 6] };
        let mut order: Vec<i32> = (0..6).collect();
        merge_rank_runs(&mut order, &[0, 3, 3, 5, 5, 6], &r);
        assert_eq!(order, vec![5, 0, 3, 1, 4, 2]);
        let mut order: Vec<i32> = vec![0, 1];
        merge_rank_runs(&mut order, &[0, 2], &ranks(&[1, 2]));
        assert_eq!(order, vec![0, 1], "one run is left alone");
    }
}
