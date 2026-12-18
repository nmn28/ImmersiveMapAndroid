// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The tiles fetched before, kept on disk as their MVT bytes, under a folder
//! of their archive's identity (its URL): a new archive starts a new folder,
//! and a new upload under the same name, told by its version (its ETag),
//! empties it. The folder is named without the network, so the tiles in it
//! are read offline too. The web keeps the prepared arenas
//! instead (`prepared-tile-cache.ts`); keeping the MVT costs a parse on
//! every load and leaves the cache valid across style and format changes.
//!
//! Other files fetched for the map are kept in the same folder under names
//! of their own (`get_named`, `put_named`): the ground relief's terrain
//! tiles, as the images their source served. They share the tiles' budget
//! and time to live, and go with the folder.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use map_frame::planner::T;

pub struct DiskCache {
    folder: PathBuf,
}

impl DiskCache {
    /// The cache of an archive under `root`. The folders of other archives
    /// are removed, the files older than `time_to_live` go, and then this
    /// one's oldest past `byte_budget`. With `clears` the folder starts
    /// empty, once in the life of the process: the style file's clearing
    /// of the disk as the app starts.
    pub fn open(root: &Path, archive_identity: &str, byte_budget: u64, time_to_live: std::time::Duration, clears: bool) -> std::io::Result<DiskCache> {
        static CLEARED: std::sync::Once = std::sync::Once::new();
        let mut hasher = DefaultHasher::new();
        archive_identity.hash(&mut hasher);
        let name = format!("{:016x}", hasher.finish());
        let tiles = root.join("immersivemap-tiles");
        if clears {
            CLEARED.call_once(|| {
                let _ = std::fs::remove_dir_all(&tiles);
            });
        }
        std::fs::create_dir_all(tiles.join(&name))?;
        for entry in std::fs::read_dir(&tiles)?.flatten() {
            if entry.file_name() != name.as_str() {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
        let cache = DiskCache { folder: tiles.join(name) };
        cache.trim(byte_budget, time_to_live);
        Ok(cache)
    }

    /// Empties the folder when the archive's version is not the one its tiles were read from.
    pub fn check_version(&self, version: &str) {
        let marker = self.folder.join("version");
        if std::fs::read_to_string(&marker).ok().as_deref() == Some(version) {
            return;
        }
        if let Ok(entries) = std::fs::read_dir(&self.folder) {
            for entry in entries.flatten() {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        let _ = std::fs::write(marker, version);
    }

    fn path(&self, tile: T) -> PathBuf {
        self.folder.join(format!("{}-{}-{}.mvt", tile.z, tile.x, tile.y))
    }

    pub fn get(&self, tile: T) -> Option<Vec<u8>> {
        std::fs::read(self.path(tile)).ok()
    }

    /// Keeps a tile's bytes. Written aside and renamed in place, so a reader never sees half a file.
    pub fn put(&self, tile: T, bytes: &[u8]) {
        Self::write(&self.path(tile), bytes);
    }

    /// The bytes kept under a name of their own, one that ends in no `.mvt`
    /// and is no `version`: a file of a letter, digit, `-` and `.` only.
    pub fn get_named(&self, name: &str) -> Option<Vec<u8>> {
        std::fs::read(self.named(name)?).ok()
    }

    /// Keeps bytes under a name of their own (`get_named`).
    pub fn put_named(&self, name: &str, bytes: &[u8]) {
        if let Some(path) = self.named(name) {
            Self::write(&path, bytes);
        }
    }

    fn named(&self, name: &str) -> Option<PathBuf> {
        let plain = !name.is_empty() && name != "version" && !name.ends_with(".mvt") && !name.starts_with('.') && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.');
        plain.then(|| self.folder.join(name))
    }

    fn write(path: &Path, bytes: &[u8]) {
        let partial = path.with_extension(format!("partial-{:?}", std::thread::current().id()).replace(['(', ')'], ""));
        if std::fs::write(&partial, bytes).is_ok() && std::fs::rename(&partial, path).is_err() {
            let _ = std::fs::remove_file(&partial);
        }
    }

    /// Removes the files written longer ago than `time_to_live`, and then
    /// the least recently written until the folder fits the budget.
    fn trim(&self, byte_budget: u64, time_to_live: std::time::Duration) {
        let Ok(entries) = std::fs::read_dir(&self.folder) else {
            return;
        };
        let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = entries
            .flatten()
            .filter(|entry| entry.file_name() != "version")
            .filter_map(|entry| {
                let metadata = entry.metadata().ok()?;
                Some((metadata.modified().ok()?, metadata.len(), entry.path()))
            })
            .collect();
        // A clock set back leaves a file in the future: it is not old.
        let now = std::time::SystemTime::now();
        files.retain(|(written, _, path)| {
            let is_old = now.duration_since(*written).is_ok_and(|age| age > time_to_live);
            !(is_old && std::fs::remove_file(path).is_ok())
        });
        let mut total: u64 = files.iter().map(|file| file.1).sum();
        if total <= byte_budget {
            return;
        }
        files.sort();
        for (_, length, path) in files {
            if total <= byte_budget {
                break;
            }
            if std::fs::remove_file(path).is_ok() {
                total -= length;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tile_kept_too_long_or_past_the_budget_goes() {
        let root = std::env::temp_dir().join(format!("immersivemap-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let day = std::time::Duration::from_secs(86_400);
        let tile = |x| T { z: 3, x, y: 1 };
        let cache = DiskCache::open(&root, "an archive", 1 << 20, day, false).expect("a cache");
        cache.put(tile(0), &[1; 600]);
        cache.put(tile(1), &[2; 600]);
        // Written two days ago.
        let old = std::fs::File::options().write(true).open(cache.path(tile(0))).expect("the file");
        old.set_modified(std::time::SystemTime::now() - 2 * day).expect("a time");
        drop(old);

        let cache = DiskCache::open(&root, "an archive", 1 << 20, day, false).expect("a cache");
        assert_eq!(cache.get(tile(0)), None, "older than a day");
        assert_eq!(cache.get(tile(1)).map(|bytes| bytes.len()), Some(600));

        cache.put(tile(2), &[3; 600]);
        let cache = DiskCache::open(&root, "an archive", 1000, day, false).expect("a cache");
        assert_eq!([cache.get(tile(1)).is_some(), cache.get(tile(2)).is_some()].iter().filter(|kept| **kept).count(), 1, "one fits the budget");

        // Another archive's tiles are not this one's.
        let other = DiskCache::open(&root, "another archive", 1 << 20, day, false).expect("a cache");
        assert_eq!(other.get(tile(2)), None);

        // A file of its own name beside the tiles.
        other.put_named("terrain-0a-12-2135-1457", &[4; 10]);
        assert_eq!(other.get_named("terrain-0a-12-2135-1457"), Some(vec![4; 10]));
        assert_eq!(other.get_named("terrain-0a-12-2135-1458"), None);
        for name in ["version", "3-2-1.mvt", "../escape", "a/b", ""] {
            other.put_named(name, &[5]);
            assert_eq!(other.get_named(name), None, "{name} is no name of its own");
        }
        assert_eq!(other.get(T { z: 3, x: 2, y: 1 }), None);
        let _ = std::fs::remove_dir_all(&root);
    }
}
