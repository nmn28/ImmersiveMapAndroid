// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where the tiles of a layer come from: the disk cache, and behind it
//! tiles by address or one PMTiles archive (the Swift engine's
//! `VersionedTileSource`).
//!
//! An archive is read by the same client the map's is: the header and the
//! directory once, then one range request a tile. A tile the directory does
//! not list costs no request, which matters for the models, which most of
//! the map has none of.
//!
//! Tiles by address are ones a CDN keeps close to whoever asks: a tile of a
//! zoom the layer has (`Kind::zooms`) is asked of its address, HTTP 204 is
//! a tile with nothing in it, and each tile is kept on disk with the ETag
//! it came with, under its own zoom, x and y: two tiles may share an ETag.
//! Asked again in a later session it is asked with that ETag
//! (`If-None-Match`), and HTTP 304 serves the copy on disk. A tile asked
//! once in a session is not asked again in it, and with no network the copy
//! on disk serves.
//!
//! The disk keeps a tile inflated, as its source sent it. Nothing of how it
//! is drawn is in it, so another style reads the same copy. The tiles of an
//! archive are kept under the archive's URL and the ETag its host gives it.
//! An archive overwritten under one name changes its ETag: the tiles kept
//! under the old one are removed, and the map shows the new tiles with no
//! cache to clear. With no network the last ETag seen stands, so the tiles
//! on disk still serve.

use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::{Kind, Tile};
use crate::tiles::archive::{Archive, ArchiveError, ArchiveFile, ByteRanges, FileRanges, Held, HttpRanges};
use crate::tiles::source::{Conditional, TileAddresses};

/// Returns `true` when `url` is a per-tile addressed template containing `{z}`, `{x}`, and `{y}`.
pub fn is_addressed_template(url: &str) -> bool {
    url.contains("{z}") && url.contains("{x}") && url.contains("{y}")
}

/// Strips any trailing query string (`?...`) from `url` so rotating signed URL parameters
/// (e.g. CloudFront `?Policy=...&Signature=...&Key-Pair-Id=...`) hash to the same on-disk
/// ETag cache folder and keep `If-None-Match` -> `304` hits across signature refreshes.
pub fn strip_query_for_cache_identity(url: &str) -> &str {
    url.split_once('?').map_or(url, |(base, _)| base)
}
/// The file that remembers the upload last seen, and the folder of a host that sends no ETag.
const CURRENT_FILE: &str = "current";
const UNVERSIONED: &str = "unversioned";
/// The folder of the tiles read by address, each kept with its own ETag.
const ADDRESSED: &str = "addressed";
/// The extension of the file that keeps a tile's ETag, beside the tile.
const ETAG_EXTENSION: &str = "etag";

/// Where a layer's tiles are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Location {
    /// One PMTiles archive: an address, or a `file:` URL or an absolute
    /// path that reads it from disk (`ArchiveFile::of_location`).
    Archive(String),
    /// A tile by its address, a URL with `{z}`, `{x}` and `{y}` in it.
    Addresses(String),
}

/// What the source says of a tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The tile's bytes, inflated.
    Tile(Vec<u8>),
    /// The source has nothing in this tile.
    Missing,
    /// The source holds no tiles of this zoom at all.
    ZoomMissing,
}

/// What reads a tile's bytes: the source, or what a test gives.
pub trait TileBytes: Send + Sync {
    fn tile(&self, tile: Tile) -> Result<Outcome, ArchiveError>;
    /// Drops a kept tile whose bytes turned out not to be a tile.
    fn discard(&self, _tile: Tile) {}
}

pub struct VersionedTileSource {
    kind: Kind,
    /// Makes the archive's client: again when the archive turns out to have been replaced.
    opens: Box<dyn Fn() -> Archive + Send + Sync>,
    archive: Mutex<Arc<Archive>>,
    /// Where the tiles are by address, `None` for an archive the tiles are read out of.
    addressed: Option<TileAddresses>,
    /// The tiles by address the host has answered for in this session: their copies on disk are the host's.
    confirmed: Mutex<HashSet<Tile>>,
    /// The folder of this archive's tiles on disk, a folder for each upload under it. `None` keeps nothing.
    folder: Option<PathBuf>,
    /// The folder's name of the upload in use.
    version: Mutex<String>,
    quota: u64,
    /// Trimmed once, by the first load.
    trims: std::sync::Once,
}

/// The name of an upload's folder: its ETag hashed, since an ETag is no file name.
fn version_name(etag: &str) -> String {
    if etag.is_empty() {
        return UNVERSIONED.to_owned();
    }
    let mut hasher = DefaultHasher::new();
    etag.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

impl VersionedTileSource {
    /// The source of the tiles at `location`, every request carrying
    /// `headers`, keeping up to `quota` bytes of them under `cache_dir`.
    pub fn new(kind: Kind, location: &Location, headers: &[(String, String)], cache_dir: Option<&Path>, quota: u64, clears: bool) -> VersionedTileSource {
        match location {
            Location::Archive(url) => VersionedTileSource::of_archive(kind, url, None, headers, cache_dir, quota, clears),
            Location::Addresses(template) => VersionedTileSource::of_archive(kind, template, Some(template), headers, cache_dir, quota, clears),
        }
    }

    /// The source of the archive at `url`, its tiles read at their own
    /// addresses where a `template` names them (or where `url` itself is a
    /// `{z}/{x}/{y}` addressed template). The cache identity strips any
    /// rotating signed query string so ETag revalidation survives signature
    /// refreshes.
    pub fn of_archive(kind: Kind, url: &str, template: Option<&str>, headers: &[(String, String)], cache_dir: Option<&Path>, quota: u64, clears: bool) -> VersionedTileSource {
        let (location, headers_of) = (url.to_owned(), headers.to_vec());
        let file = ArchiveFile::of_location(url);
        let opens = move || {
            let ranges: Box<dyn ByteRanges> = match &file {
                Some(file) => Box::new(FileRanges::of(file.clone())),
                None => Box::new(HttpRanges::new(location.clone(), headers_of.clone())),
            };
            (kind.archive)(ranges)
        };
        let effective_template = template.or_else(|| is_addressed_template(url).then_some(url));
        let addressed = effective_template.map(|template| TileAddresses::new(template, u8::MAX, headers.to_vec()));
        let cache_identity = strip_query_for_cache_identity(url);
        VersionedTileSource::with(kind, Box::new(opens), cache_identity, addressed, cache_dir, quota, clears)
    }

    /// The same over whatever archive `opens` makes, which a test gives.
    pub fn with(kind: Kind, opens: Box<dyn Fn() -> Archive + Send + Sync>, identity: &str, addressed: Option<TileAddresses>, cache_dir: Option<&Path>, quota: u64, clears: bool) -> VersionedTileSource {
        let root = cache_dir.map(|cache| cache.join(kind.folder));
        // The style file's clearing of the disk as the app starts: once for each folder in the life of the process.
        static CLEARED: Mutex<std::collections::BTreeSet<PathBuf>> = Mutex::new(std::collections::BTreeSet::new());
        if clears
            && let Some(root) = &root
            && CLEARED.lock().expect("the cleared folders").insert(root.clone())
        {
            let _ = std::fs::remove_dir_all(root);
        }
        let mut hasher = DefaultHasher::new();
        identity.hash(&mut hasher);
        let folder = root.filter(|_| quota > 0).map(|root| root.join(kind.layout).join(format!("{:016x}", hasher.finish())));
        let version = if addressed.is_some() {
            // Each tile has its own ETag, so one folder: the uploads' folders of the archive read before are left behind.
            for entry in folder.iter().flat_map(std::fs::read_dir).flatten().flatten() {
                if entry.file_name() != ADDRESSED {
                    let _ = std::fs::remove_dir_all(entry.path()).or_else(|_| std::fs::remove_file(entry.path()));
                }
            }
            ADDRESSED.to_owned()
        } else {
            let remembered = folder.as_ref().and_then(|folder| std::fs::read_to_string(folder.join(CURRENT_FILE)).ok()).filter(|name| !name.is_empty());
            remembered.unwrap_or_else(|| UNVERSIONED.to_owned())
        };
        let archive = Mutex::new(Arc::new(opens()));
        VersionedTileSource { kind, opens, archive, addressed, confirmed: Mutex::new(HashSet::new()), folder, version: Mutex::new(version), quota, trims: std::sync::Once::new() }
    }

    fn archive(&self) -> Arc<Archive> {
        self.archive.lock().expect("the archive").clone()
    }

    /// Reads the header and the directory again with the next tile.
    fn forget_archive(&self) {
        *self.archive.lock().expect("the archive") = Arc::new((self.opens)());
    }

    fn file(&self, tile: Tile) -> Option<PathBuf> {
        let folder = self.folder.as_ref()?;
        Some(folder.join(&*self.version.lock().expect("the version")).join(format!("{}-{}-{}.{}", tile.z, tile.x, tile.y, self.kind.extension)))
    }

    /// Moves to the tiles of the upload `etag` names. On a change the
    /// version is remembered on disk for a session without a network, and
    /// the tiles of every other upload are removed: their archive is gone.
    fn use_version(&self, etag: &str) {
        let name = version_name(etag);
        {
            let mut version = self.version.lock().expect("the version");
            if *version == name {
                return;
            }
            version.clone_from(&name);
        }
        let Some(folder) = &self.folder else { return };
        let _ = std::fs::create_dir_all(folder);
        let _ = std::fs::write(folder.join(CURRENT_FILE), &name);
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            if entry.file_name() != name.as_str() && entry.file_name() != CURRENT_FILE {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }

    /// Removes the least recently read tiles until the upload's folder fits the quota.
    fn trim(&self) {
        let Some(folder) = &self.folder else { return };
        let folder = folder.join(&*self.version.lock().expect("the version"));
        let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = std::fs::read_dir(folder)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                if path.extension().is_some_and(|extension| extension == ETAG_EXTENSION) {
                    return None;
                }
                let metadata = entry.metadata().ok()?;
                Some((metadata.modified().ok()?, metadata.len(), path))
            })
            .collect();
        let mut total: u64 = files.iter().map(|file| file.1).sum();
        files.sort();
        for (_, length, path) in files {
            if total <= self.quota {
                break;
            }
            if std::fs::remove_file(&path).is_ok() {
                // A tile's ETag goes with it.
                let _ = std::fs::remove_file(path.with_extension(ETAG_EXTENSION));
                total -= length;
            }
        }
    }

    fn keep(&self, tile: Tile, bytes: &[u8]) {
        let Some(path) = self.file(tile) else { return };
        Self::write(&path, bytes);
    }

    /// Writes a file whole or not at all.
    fn write(path: &Path, bytes: &[u8]) {
        let Some(parent) = path.parent() else { return };
        // The cache is an optimisation: a tile that could not be kept is asked from the archive again.
        let _ = std::fs::create_dir_all(parent);
        let partial = path.with_extension(format!("partial-{:?}", std::thread::current().id()).replace(['(', ')'], ""));
        if std::fs::write(&partial, bytes).is_ok() && std::fs::rename(&partial, path).is_err() {
            let _ = std::fs::remove_file(&partial);
        }
    }

    /// The bytes kept at `path`, `None` when there are none.
    fn kept(path: &Path) -> Option<Vec<u8>> {
        let kept = std::fs::read(path).ok().filter(|kept| !kept.is_empty())?;
        // The date is what the quota trims by: the least recently read go first.
        if let Ok(file) = std::fs::File::options().append(true).open(path) {
            let _ = file.set_modified(std::time::SystemTime::now());
        }
        Some(kept)
    }

    fn read(&self, tile: Tile) -> Result<Outcome, ArchiveError> {
        let archive = self.archive();
        // The archive's ETag first: it says which upload the tiles on disk
        // must be of. Without an answer (no network) the version remembered
        // stands, and the disk serves what it has.
        let opened = archive.open();
        if opened.is_ok() {
            self.use_version(&archive.version());
        }
        self.trims.call_once(|| self.trim());
        if let Some(kept) = self.file(tile).as_deref().and_then(Self::kept) {
            return Ok(Outcome::Tile(kept));
        }
        opened?;
        match archive.held(tile.z as u8, tile.x as u32, tile.y as u32, true)? {
            Held::Tile(bytes) if bytes.is_empty() => Ok(Outcome::Missing),
            Held::Tile(bytes) => {
                self.keep(tile, &bytes);
                Ok(Outcome::Tile(bytes))
            }
            Held::Missing | Held::Listed => Ok(Outcome::Missing),
            Held::OutsideZooms => Ok(Outcome::ZoomMissing),
        }
    }

    /// The tile from its address, or from the disk when the host says the
    /// copy there is its own, or cannot be asked.
    fn read_addressed(&self, addresses: &TileAddresses, tile: Tile) -> Result<Outcome, ArchiveError> {
        if !self.kind.zooms.contains(&tile.z) {
            return Ok(Outcome::ZoomMissing);
        }
        self.trims.call_once(|| self.trim());
        let path = self.file(tile);
        let kept = path.as_deref().and_then(Self::kept);
        if let Some(kept) = &kept
            && self.confirmed.lock().expect("the confirmed tiles").contains(&tile)
        {
            return Ok(Outcome::Tile(kept.clone()));
        }
        let etag_path = path.as_ref().map(|path| path.with_extension(ETAG_EXTENSION));
        let etag = kept.as_ref().and(etag_path.as_ref()).and_then(|etag_path| std::fs::read_to_string(etag_path).ok()).filter(|etag| !etag.is_empty());
        let answer = match addresses.conditional_tile(tile.z as u8, tile.x as u32, tile.y as u32, etag.as_deref()) {
            Ok(answer) => answer,
            // No network, or a host in trouble: the copy on disk serves until the host answers.
            Err(error) => return kept.map(Outcome::Tile).ok_or(error),
        };
        self.confirmed.lock().expect("the confirmed tiles").insert(tile);
        match answer {
            Conditional::NotModified => kept.map(Outcome::Tile).ok_or_else(|| ArchiveError::Refused { status: 304, retry_after: None, what: "a tile not on disk answered 304".to_owned() }),
            Conditional::Tile(bytes, _) if bytes.is_empty() => {
                self.discard(tile);
                Ok(Outcome::Missing)
            }
            Conditional::Tile(bytes, etag) => {
                if let (Some(path), Some(etag_path)) = (&path, &etag_path) {
                    Self::write(path, &bytes);
                    match etag.filter(|etag| !etag.is_empty()) {
                        Some(etag) => Self::write(etag_path, etag.as_bytes()),
                        None => {
                            let _ = std::fs::remove_file(etag_path);
                        }
                    }
                }
                Ok(Outcome::Tile(bytes))
            }
            Conditional::Missing => {
                self.discard(tile);
                Ok(Outcome::Missing)
            }
        }
    }
}

impl TileBytes for VersionedTileSource {
    fn tile(&self, tile: Tile) -> Result<Outcome, ArchiveError> {
        if let Some(addresses) = &self.addressed {
            return self.read_addressed(addresses, tile);
        }
        self.read(tile).inspect_err(|error| {
            // An archive that is not what its header said may have been
            // replaced under its name: the next try reads it anew.
            if matches!(error, ArchiveError::Unreadable(_)) {
                self.forget_archive();
            }
        })
    }

    fn discard(&self, tile: Tile) {
        if let Some(path) = self.file(tile) {
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(path.with_extension(ETAG_EXTENSION));
        }
        self.confirmed.lock().expect("the confirmed tiles").remove(&tile);
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::tiles::archive::MemoryRanges;

    const KIND: Kind = crate::model_tiles::KIND;

    /// A PMTiles archive of model tiles holding `tiles`.
    pub fn archive_of(tiles: &[(Tile, Vec<u8>)]) -> Vec<u8> {
        let tiles = tiles.iter().map(|(tile, bytes)| pmtiles::WriterTile { z: tile.z as u8, x: tile.x as u32, y: tile.y as u32, data: bytes.clone() }).collect();
        pmtiles::write_archive(tiles, pmtiles::Compression::None, pmtiles::TileType::Unknown).expect("an archive")
    }

    fn source(archive: Vec<u8>, cache: Option<&Path>) -> VersionedTileSource {
        let bytes: Arc<[u8]> = archive.into();
        VersionedTileSource::with(KIND, Box::new(move || Archive::of_model_tiles(Box::new(MemoryRanges::new("models", bytes.clone())))), "memory://models", None, cache, 1 << 20, false)
    }

    const HELD: Tile = Tile { z: 14, x: 9904, y: 5120 };

    #[test]
    fn a_tile_is_read_out_of_the_archive_and_what_it_lacks_costs_nothing() {
        let source = source(archive_of(&[(HELD, b"models".to_vec()), (Tile { z: 14, x: 9905, y: 5120 }, b"more".to_vec())]), None);
        assert_eq!(source.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        assert_eq!(source.tile(Tile { z: 14, x: 9905, y: 5120 }).ok(), Some(Outcome::Tile(b"more".to_vec())));
        assert_eq!(source.tile(Tile { z: 14, x: 1, y: 1 }).ok(), Some(Outcome::Missing));
        assert_eq!(source.tile(Tile { z: 16, x: 1, y: 1 }).ok(), Some(Outcome::ZoomMissing));
    }

    #[test]
    fn what_is_no_archive_of_model_tiles_is_an_error_worth_no_tile() {
        let source = source(b"not an archive".to_vec(), None);
        assert!(matches!(source.tile(HELD), Err(ArchiveError::Unreadable(_))));
    }

    #[test]
    fn a_tile_read_once_comes_back_from_the_disk() {
        let cache = std::env::temp_dir().join(format!("immersivemap-model-source-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let first = source(archive_of(&[(HELD, b"models".to_vec())]), Some(&cache));
        assert_eq!(first.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        let kept = first.file(HELD).expect("a file");
        assert_eq!(std::fs::read(&kept).ok().as_deref(), Some(&b"models"[..]));
        // The disk answers for an archive that no longer does.
        let offline = VersionedTileSource::with(KIND, Box::new(|| Archive::of_model_tiles(Box::new(FileRanges::new("/nonexistent/models.pmtiles")))), "memory://models", None, Some(&cache), 1 << 20, false);
        assert_eq!(offline.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        assert!(offline.tile(Tile { z: 14, x: 1, y: 1 }).is_err(), "what the disk lacks waits for the archive");
        // A tile that turned out unreadable is dropped.
        first.discard(HELD);
        assert!(!kept.exists());
        // Another upload under the same name leaves the old tiles behind.
        first.keep(HELD, b"old");
        first.use_version("\"another\"");
        assert!(!kept.exists());
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// The tile's bytes and ETag, and the requests asked: the URL and the ETag.
    type Shared<T> = Arc<Mutex<T>>;
    type TileAndETag = Option<(Vec<u8>, String)>;
    type Asked = Vec<(String, Option<String>)>;

    /// A host of one tile by address, `None` for a tile with no models, and the ETags it was asked with.
    #[derive(Clone, Default)]
    struct Host {
        tile: Shared<TileAndETag>,
        unreachable: Arc<std::sync::atomic::AtomicBool>,
        asked: Shared<Asked>,
    }

    impl Host {
        fn addresses(&self) -> TileAddresses {
            let host = self.clone();
            TileAddresses::with_fetch("https://tiles.example.com/models/{z}/{x}/{y}.tile", u8::MAX, move |url, etag| {
                host.asked.lock().expect("the log").push((url.to_owned(), etag.map(str::to_owned)));
                if host.unreachable.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err(ArchiveError::Unreachable("unreachable".to_owned()));
                }
                let answer = |status, etag: Option<&String>, body: Vec<u8>| crate::tiles::source::Answer { status, retry_after: None, etag: etag.cloned(), body };
                Ok(match &*host.tile.lock().expect("the tile") {
                    None => answer(204, None, Vec::new()),
                    Some((_, tag)) if etag == Some(tag.as_str()) => answer(304, Some(tag), Vec::new()),
                    Some((bytes, tag)) => answer(200, Some(tag), bytes.clone()),
                })
            })
        }

        fn source(&self, cache: &Path) -> VersionedTileSource {
            VersionedTileSource::with(KIND, Box::new(|| Archive::of_model_tiles(Box::new(FileRanges::new("/nonexistent/models.pmtiles")))), "memory://models", Some(self.addresses()), Some(cache), 1 << 20, false)
        }

        fn set(&self, tile: Option<(&[u8], &str)>) {
            *self.tile.lock().expect("the tile") = tile.map(|(bytes, etag)| (bytes.to_vec(), etag.to_owned()));
        }

        fn etags(&self) -> Vec<Option<String>> {
            self.asked.lock().expect("the log").iter().map(|(_, etag)| etag.clone()).collect()
        }
    }

    fn cache_folder(name: &str) -> PathBuf {
        let cache = std::env::temp_dir().join(format!("immersivemap-model-source-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        cache
    }

    #[test]
    fn a_tile_by_address_is_asked_alone_kept_with_its_etag_and_not_asked_again_in_the_session() {
        let cache = cache_folder("addressed");
        let host = Host::default();
        host.set(Some((b"models", "\"t1\"")));
        let source = host.source(&cache);
        assert_eq!(source.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        assert_eq!(source.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        assert_eq!(*host.asked.lock().expect("the log"), [("https://tiles.example.com/models/14/9904/5120.tile".to_owned(), None)]);
        // Only the zooms the layer has are asked.
        assert_eq!(source.tile(Tile { z: 13, x: 1, y: 1 }).ok(), Some(Outcome::ZoomMissing));
        assert_eq!(source.tile(Tile { z: 17, x: 1, y: 1 }).ok(), Some(Outcome::ZoomMissing));
        assert_eq!(host.asked.lock().expect("the log").len(), 1);
        // 204 is a tile with no models.
        host.set(None);
        assert_eq!(source.tile(Tile { z: 15, x: 1, y: 1 }).ok(), Some(Outcome::Missing));
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn a_kept_tile_is_asked_with_its_etag_and_304_serves_the_disk() {
        let cache = cache_folder("revalidated");
        let host = Host::default();
        host.set(Some((b"first", "\"t1\"")));
        let _ = host.source(&cache).tile(HELD);
        assert_eq!(host.source(&cache).tile(HELD).ok(), Some(Outcome::Tile(b"first".to_vec())));
        assert_eq!(host.etags(), [None, Some("\"t1\"".to_owned())]);
        // Baked again: it comes anew, and its new ETag is kept.
        host.set(Some((b"second", "\"t2\"")));
        assert_eq!(host.source(&cache).tile(HELD).ok(), Some(Outcome::Tile(b"second".to_vec())));
        let _ = host.source(&cache).tile(HELD);
        assert_eq!(host.etags().last(), Some(&Some("\"t2\"".to_owned())));
        // Emptied: dropped from the disk.
        host.set(None);
        let source = host.source(&cache);
        assert_eq!(source.tile(HELD).ok(), Some(Outcome::Missing));
        assert!(!source.file(HELD).expect("a file").exists());
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn without_a_network_the_tiles_by_address_on_disk_serve() {
        let cache = cache_folder("offline");
        let host = Host::default();
        host.set(Some((b"models", "\"t1\"")));
        let _ = host.source(&cache).tile(HELD);
        host.unreachable.store(true, std::sync::atomic::Ordering::Relaxed);
        let offline = host.source(&cache);
        assert_eq!(offline.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        assert!(offline.tile(Tile { z: 14, x: 1, y: 1 }).is_err(), "what the disk lacks waits for the network");
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// Two tiles of one ETag, as a host gives tiles of the same bytes: each is kept as its own.
    #[test]
    fn tiles_that_share_an_etag_are_not_taken_for_one_another() {
        let cache = cache_folder("shared-etag");
        let addresses = || {
            TileAddresses::with_fetch("https://tiles.example.com/buildings/{z}/{x}/{y}.mvt", u8::MAX, |url, etag| {
                let status = if etag == Some("\"one\"") { 304 } else { 200 };
                let body = if status == 304 { Vec::new() } else { url.as_bytes().to_vec() };
                Ok(crate::tiles::source::Answer { status, retry_after: None, etag: Some("\"one\"".to_owned()), body })
            })
        };
        let source = || VersionedTileSource::with(crate::tiles::building_tiles::KIND, Box::new(|| Archive::new(Box::new(FileRanges::new("/nonexistent/buildings.pmtiles")))), "buildings", Some(addresses()), Some(&cache), 1 << 20, false);
        let tiles = [Tile { z: 14, x: 10707, y: 7005 }, Tile { z: 15, x: 21415, y: 14010 }];
        let read = |source: &VersionedTileSource| tiles.map(|tile| match source.tile(tile) {
            Ok(Outcome::Tile(bytes)) => String::from_utf8(bytes).expect("the URL"),
            other => panic!("{other:?}"),
        });
        let first = read(&source());
        assert_eq!(first, ["https://tiles.example.com/buildings/14/10707/7005.mvt", "https://tiles.example.com/buildings/15/21415/14010.mvt"]);
        // A later session: the host answers 304 to both, and each has its own copy.
        assert_eq!(read(&source()), first);
        assert_eq!(source().tile(Tile { z: 12, x: 0, y: 0 }).ok(), Some(Outcome::ZoomMissing));
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn the_uploads_of_the_archive_read_before_are_removed() {
        let cache = cache_folder("uploads");
        let host = Host::default();
        let old = host.source(&cache).file(HELD).expect("a file").parent().expect("the folder").with_file_name("0123456789abcdef");
        std::fs::create_dir_all(&old).expect("a folder");
        let _ = host.source(&cache);
        assert!(!old.exists());
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn custom_addressed_template_preserves_signed_query_and_shares_etag_cache_across_signature_refresh() {
        let cache = cache_folder("signed-addressed");
        let host = Host::default();
        host.set(Some((b"immt-v7", "\"etag-v7\"")));
        let url_sig1 = "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=AAA&Signature=SIG1&Key-Pair-Id=K1";
        let url_sig2 = "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=BBB&Signature=SIG2&Key-Pair-Id=K2";
        assert!(is_addressed_template(url_sig1));
        assert_eq!(strip_query_for_cache_identity(url_sig1), strip_query_for_cache_identity(url_sig2));

        let make_source = |template: &str| {
            let h = host.clone();
            let addresses = TileAddresses::with_fetch(template, u8::MAX, move |url, etag| {
                h.asked.lock().expect("the log").push((url.to_owned(), etag.map(str::to_owned)));
                let answer = |status, etag: Option<&String>, body: Vec<u8>| crate::tiles::source::Answer { status, retry_after: None, etag: etag.cloned(), body };
                Ok(match &*h.tile.lock().expect("the tile") {
                    None => answer(204, None, Vec::new()),
                    Some((_, tag)) if etag == Some(tag.as_str()) => answer(304, Some(tag), Vec::new()),
                    Some((bytes, tag)) => answer(200, Some(tag), bytes.clone()),
                })
            });
            VersionedTileSource::with(
                KIND,
                Box::new(|| Archive::of_model_tiles(Box::new(FileRanges::new("/nonexistent/models.pmtiles")))),
                strip_query_for_cache_identity(template),
                Some(addresses),
                Some(&cache),
                1 << 20,
                false,
            )
        };

        // Session 1 with signature 1: fetches tile with signed query intact and writes ETag.
        assert_eq!(make_source(url_sig1).tile(HELD).ok(), Some(Outcome::Tile(b"immt-v7".to_vec())));
        // Session 2 with refreshed signature 2: hits the SAME cache directory, sends If-None-Match, gets 304 -> serves disk copy!
        assert_eq!(make_source(url_sig2).tile(HELD).ok(), Some(Outcome::Tile(b"immt-v7".to_vec())));
        let asked = host.asked.lock().expect("the log");
        assert_eq!(asked.len(), 2);
        assert_eq!(asked[0], ("https://assets.endure.health/tiles/models/v7/14/9904/5120.tile?Policy=AAA&Signature=SIG1&Key-Pair-Id=K1".to_owned(), None));
        assert_eq!(asked[1], ("https://assets.endure.health/tiles/models/v7/14/9904/5120.tile?Policy=BBB&Signature=SIG2&Key-Pair-Id=K2".to_owned(), Some("\"etag-v7\"".to_owned())));
        let _ = std::fs::remove_dir_all(&cache);
    }
}
