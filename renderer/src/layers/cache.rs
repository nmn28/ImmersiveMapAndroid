// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The meshes of the layers kept on disk as the GPU takes them
//! (`layer_mesh::mesh_file`), the Swift `LayerMeshDiskCache`. A layer is
//! built from its source once on a device: afterwards its mesh is loaded
//! from here, and the source is neither read nor triangulated. A mesh goes
//! by what it was made of: its source's identity (a file as it is on disk,
//! or the identity the app gave to data it handed over, under the source's
//! name), the styles baked into it and the format's version, so a changed
//! source or a changed style is another entry. The data itself is never
//! hashed. The entries used least recently are deleted over the limit.
//!
//! The files are written and read by the layers' workers, and the trimming
//! is serialized by a lock.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use layer_mesh::content::LayerStyles;
use layer_mesh::{mesh, mesh_file};

use super::source::SourceIdentity;

pub const DIRECTORY_NAME: &str = "MapLayerMeshes";
pub const FILE_EXTENSION: &str = "layermesh";

/// FNV-1a over 64 bits: the same name for the same layer in every launch.
struct StableHasher(u64);

impl StableHasher {
    fn new() -> StableHasher {
        StableHasher(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn number(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    /// A text with its length, so two texts one after the other are not one text cut elsewhere.
    fn text(&mut self, text: &str) {
        self.number(text.len() as u64);
        self.bytes(text.as_bytes());
    }
}

pub struct MeshDiskCache {
    directory: PathBuf,
    limit_bytes: u64,
    lock: Mutex<()>,
}

impl MeshDiskCache {
    /// A cache under `base`, the host's cache folder. A limit of zero keeps nothing.
    pub fn new(base: &Path, limit_bytes: u64) -> MeshDiskCache {
        MeshDiskCache { directory: base.join(DIRECTORY_NAME), limit_bytes, lock: Mutex::new(()) }
    }

    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    pub fn is_enabled(&self) -> bool {
        self.limit_bytes > 0
    }

    /// The entry's file name for a layer of `styles` drawing the source
    /// registered under `source`, `None` for a file that cannot be looked
    /// at. The name is made of the identity and the styles, never of the data.
    pub fn entry_name(identity: &SourceIdentity, source: &str, styles: &LayerStyles) -> Option<String> {
        let mut hasher = StableHasher::new();
        hasher.number(u64::from(mesh_file::VERSION));
        hasher.number(mesh::CHUNK_ZOOM as u64);
        hasher.number(mesh::MAXIMUM_EDGE_LENGTH.to_bits());
        match identity {
            SourceIdentity::File(path) => {
                let attributes = std::fs::metadata(path).ok()?;
                let modified = attributes.modified().ok()?.duration_since(SystemTime::UNIX_EPOCH).ok()?;
                hasher.text("file");
                hasher.text(&std::path::absolute(path).unwrap_or_else(|_| path.clone()).to_string_lossy());
                hasher.number(attributes.len());
                hasher.number(modified.as_nanos() as u64);
            }
            SourceIdentity::Named(name) => {
                hasher.text("named");
                hasher.text(source);
                hasher.text(name);
            }
        }
        for value in styles.to_floats() {
            hasher.number(u64::from(value.to_bits()));
        }
        Some(format!("{:016x}.{FILE_EXTENSION}", hasher.0))
    }

    /// The entry's file when the cache holds it, marked as used now.
    pub fn existing_file(&self, name: &str) -> Option<PathBuf> {
        if !self.is_enabled() {
            return None;
        }
        let path = self.directory.join(name);
        let file = std::fs::File::options().write(true).open(&path).ok()?;
        let _ = file.set_modified(SystemTime::now());
        Some(path)
    }

    /// Keeps `data` under `name`, then deletes the entries used least
    /// recently while the cache is over its limit. A mesh larger than the
    /// limit is not kept. Returns whether it was kept.
    pub fn store(&self, data: &[u8], name: &str) -> bool {
        if !self.is_enabled() || data.len() as u64 > self.limit_bytes {
            return false;
        }
        let _guard = self.lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // Written beside its place and moved into it: a reader never meets half a file.
        let (path, partial) = (self.directory.join(name), self.directory.join(format!("{name}.partial")));
        let written = std::fs::create_dir_all(&self.directory).and_then(|()| std::fs::write(&partial, data)).and_then(|()| std::fs::rename(&partial, &path));
        if written.is_err() {
            let _ = std::fs::remove_file(&partial);
            return false;
        }
        self.trim();
        true
    }

    pub fn remove(&self, name: &str) {
        let _ = std::fs::remove_file(self.directory.join(name));
    }

    /// The entries, the one used longest ago first.
    pub fn entries(&self) -> Vec<(PathBuf, u64, SystemTime)> {
        let Ok(files) = std::fs::read_dir(&self.directory) else { return Vec::new() };
        let mut entries: Vec<_> = files
            .flatten()
            .filter(|file| file.path().extension().is_some_and(|extension| extension == FILE_EXTENSION))
            .filter_map(|file| {
                let attributes = file.metadata().ok()?;
                Some((file.path(), attributes.len(), attributes.modified().ok()?))
            })
            .collect();
        entries.sort_by_key(|entry| entry.2);
        entries
    }

    fn trim(&self) {
        let entries = self.entries();
        let mut total: u64 = entries.iter().map(|entry| entry.1).sum();
        for (path, size, _) in entries {
            if total <= self.limit_bytes {
                break;
            }
            if std::fs::remove_file(path).is_ok() {
                total -= size;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("immersivemap-layer-cache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        folder
    }

    #[test]
    fn an_entry_goes_by_its_sources_identity_and_its_styles() {
        let styles = LayerStyles::default();
        let named = |source: &str, identity: &str, styles: &LayerStyles| MeshDiskCache::entry_name(&SourceIdentity::Named(identity.to_owned()), source, styles).expect("a name");
        let name = named("zones", "v1", &styles);
        assert!(name.ends_with(".layermesh") && name.len() == 16 + 10, "{name}");
        assert_eq!(name, named("zones", "v1", &styles), "the same in every launch");
        assert_ne!(name, named("zones", "v2", &styles));
        assert_ne!(name, named("parks", "v1", &styles));
        assert_ne!(named("a", "bc", &styles), named("ab", "c", &styles));
        let mut other = styles;
        other.polyline.width_points = 5.0;
        assert_ne!(name, named("zones", "v1", &other));
        assert_eq!(MeshDiskCache::entry_name(&SourceIdentity::File(PathBuf::from("/no/such/file.geojson")), "zones", &styles), None);
    }

    #[test]
    fn a_file_is_another_entry_once_it_changes() {
        let folder = folder("file");
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("zones.geojson");
        std::fs::write(&file, b"{}").unwrap();
        let identity = SourceIdentity::File(file.clone());
        let before = MeshDiskCache::entry_name(&identity, "zones", &LayerStyles::default()).expect("the file is there");
        std::fs::write(&file, b"{ }").unwrap();
        assert_ne!(before, MeshDiskCache::entry_name(&identity, "zones", &LayerStyles::default()).unwrap());
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn the_entries_used_least_recently_go_over_the_limit() {
        let folder = folder("trim");
        let cache = MeshDiskCache::new(&folder, 250);
        assert!(cache.store(&[1; 100], "a.layermesh"));
        assert!(cache.store(&[2; 100], "b.layermesh"));
        // The first is used again, so the second is the oldest.
        std::fs::File::options().write(true).open(folder.join(DIRECTORY_NAME).join("b.layermesh")).unwrap().set_modified(SystemTime::now() - std::time::Duration::from_secs(60)).unwrap();
        assert!(cache.existing_file("a.layermesh").is_some());
        assert!(cache.store(&[3; 100], "c.layermesh"));
        let names: Vec<String> = cache.entries().iter().map(|entry| entry.0.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names.len(), 2, "{names:?}");
        assert!(!names.contains(&"b.layermesh".to_owned()), "{names:?}");
        assert!(!cache.store(&[4; 300], "d.layermesh"), "a mesh larger than the limit is not kept");
        cache.remove("a.layermesh");
        assert!(cache.existing_file("a.layermesh").is_none());
        assert!(!MeshDiskCache::new(&folder, 0).store(&[1], "e.layermesh"), "a limit of zero keeps nothing");
        let _ = std::fs::remove_dir_all(&folder);
    }
}
