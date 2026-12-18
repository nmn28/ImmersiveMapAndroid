// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A PMTiles archive of vector tiles, read in byte ranges: over HTTP for
//! an archive on a host (the web's `archive-client.ts`), or from a file on
//! disk for the tests and an app that ships its own. The core's `pmtiles`
//! walks the directories; this fetches the ranges it names and inflates them.
//! Every call may come from any loader thread: the directories are shared
//! behind a lock that is never held across a fetch.

use std::io::Read;
use std::sync::Mutex;

use pmtiles::Compression;
use pmtiles::archive::{ArchiveContents, ArchiveDirectories, Located};
use tile_loading::retry::{DownloadFailure, FailureReason};

/// The bytes read with the header, which nearly always hold the root directory too.
const HEAD_BYTES: u64 = 16_384;
/// How many times a tile walks into a leaf before the archive is taken as corrupt.
const MAXIMUM_LEAF_FETCHES: usize = 4;

#[derive(Debug, Clone, PartialEq)]
pub enum ArchiveError {
    /// The bytes could not be read: the network, or the file. Worth another try later.
    Unreachable(String),
    /// A server answered, with a status that is no success. Whether and when
    /// another try is worth it is the status's to say (`failure_reason`).
    Refused {
        status: u16,
        /// The answer's `Retry-After`, in seconds.
        retry_after: Option<f64>,
        what: String,
    },
    /// The archive or a tile in it is not what it should be. Not worth another try.
    Unreadable(String),
}

impl std::fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArchiveError::Unreachable(why) => write!(f, "unreachable: {why}"),
            ArchiveError::Refused { what, .. } => write!(f, "refused: {what}"),
            ArchiveError::Unreadable(why) => write!(f, "unreadable: {why}"),
        }
    }
}

impl std::error::Error for ArchiveError {}

impl ArchiveError {
    /// The error as the retry rules read it (`tile_loading::retry`). A 404
    /// or a 410 here is the archive's own, never a tile's, which is no
    /// error (`TileAddresses::tile`): the archive is not at its URL, and is
    /// asked for again as a server in trouble is.
    pub fn failure_reason(&self) -> FailureReason {
        match self {
            ArchiveError::Unreachable(_) => FailureReason::Download(DownloadFailure::Network),
            ArchiveError::Refused { status: 404 | 410, .. } => FailureReason::Download(DownloadFailure::ArchiveUnavailable),
            ArchiveError::Refused { status, retry_after, .. } => FailureReason::Download(DownloadFailure::of_status(*status, *retry_after)),
            ArchiveError::Unreadable(_) => FailureReason::ParseFailed,
        }
    }

    /// A request that failed: a status the server answered, or a request
    /// that never got an answer.
    pub(super) fn of_request(url: &str, error: ureq::Error) -> ArchiveError {
        match error {
            ureq::Error::StatusCode(status) => ArchiveError::Refused { status, retry_after: None, what: format!("{url} answered {status}") },
            error => ArchiveError::Unreachable(error.to_string()),
        }
    }
}

/// An answer's `Retry-After` in seconds, when it is a number of them.
pub(super) fn retry_after(headers: &ureq::http::HeaderMap) -> Option<f64> {
    headers.get("Retry-After")?.to_str().ok()?.trim().parse::<f64>().ok().filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
}

/// Where an archive's bytes come from.
pub trait ByteRanges: Send + Sync {
    /// `length` bytes from `offset`, fewer only at the end of the archive.
    fn read(&self, offset: u64, length: u64) -> Result<Vec<u8>, ArchiveError>;
    /// What tells this archive apart from another: its URL or its path, the disk cache's namespace.
    fn identity(&self) -> String;
    /// What tells this upload of the archive from an older one under the
    /// same name, once the header is read: its ETag, its file's time.
    fn version(&self) -> String;
}

/// The HTTP client the tiles are fetched with, a connection kept for each of the loader's threads.
pub(crate) fn http_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(30))).max_idle_connections_per_host(4).user_agent("ImmersiveMap-Android").build();
    config.into()
}

/// An archive over HTTP range requests.
pub struct HttpRanges {
    url: String,
    /// What every request carries beside the range.
    headers: Vec<(String, String)>,
    agent: ureq::Agent,
    /// The upload's ETag, read with the header: a range of another upload is refused.
    etag: Mutex<Option<String>>,
}

impl HttpRanges {
    /// The archive at `url`, every request for it carrying `headers`.
    pub fn new(url: impl Into<String>, headers: Vec<(String, String)>) -> HttpRanges {
        HttpRanges { url: url.into(), headers, agent: http_agent(), etag: Mutex::new(None) }
    }
}

impl ByteRanges for HttpRanges {
    fn read(&self, offset: u64, length: u64) -> Result<Vec<u8>, ArchiveError> {
        let range = format!("bytes={}-{}", offset, offset + length.max(1) - 1);
        let request = self.headers.iter().fold(self.agent.get(&self.url), |request, (name, value)| request.header(name, value));
        let mut response = request.header("Range", &range).call().map_err(|error| ArchiveError::of_request(&self.url, error))?;
        let etag = response.headers().get("ETag").and_then(|value| value.to_str().ok()).map(|value| value.trim_start_matches("W/").to_owned());
        {
            let mut known = self.etag.lock().expect("not poisoned");
            match (&*known, &etag) {
                (Some(known), Some(etag)) if known != etag => {
                    return Err(ArchiveError::Unreadable(format!("the archive was replaced ({known} became {etag})")));
                }
                (None, Some(_)) => *known = etag,
                _ => {}
            }
        }
        if response.status() != 206 && offset > 0 {
            return Err(ArchiveError::Unreadable(format!("the server answered a range with {}", response.status())));
        }
        let mut bytes = Vec::with_capacity(length as usize);
        response.body_mut().as_reader().take(length).read_to_end(&mut bytes).map_err(|error| ArchiveError::Unreachable(error.to_string()))?;
        Ok(bytes)
    }

    fn identity(&self) -> String {
        self.url.clone()
    }

    fn version(&self) -> String {
        self.etag.lock().expect("not poisoned").clone().unwrap_or_default()
    }
}

/// An archive on disk: a whole file, or the bytes of one from an offset,
/// which is how an asset kept uncompressed sits in an Android app's package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveFile {
    pub path: std::path::PathBuf,
    /// The archive's offset and length in the file, none for the whole file.
    pub part: Option<(u64, u64)>,
}

impl From<std::path::PathBuf> for ArchiveFile {
    fn from(path: std::path::PathBuf) -> ArchiveFile {
        ArchiveFile { path, part: None }
    }
}

impl ArchiveFile {
    /// The file an archive's location names, as the Swift engine reads a
    /// file URL from disk: a `file:` URL or an absolute path, and none for
    /// an address on a host. A file URL's fragment `offset=N&length=M`
    /// names the part of the file the archive takes, which is how the
    /// library names an asset of the app's package.
    pub fn of_location(location: &str) -> Option<ArchiveFile> {
        if location.starts_with('/') {
            return Some(ArchiveFile { path: location.into(), part: None });
        }
        let rest = location.strip_prefix("file:")?;
        let (rest, fragment) = rest.split_once('#').map_or((rest, None), |(rest, fragment)| (rest, Some(fragment)));
        let path = match rest.strip_prefix("//") {
            // The host of a file URL is empty or the device itself.
            Some(authority) => authority.strip_prefix("localhost").unwrap_or(authority),
            None => rest,
        };
        if !path.starts_with('/') {
            return None;
        }
        let part = fragment.and_then(|fragment| {
            let mut offset = None;
            let mut length = None;
            for pair in fragment.split('&') {
                match pair.split_once('=') {
                    Some(("offset", value)) => offset = value.parse::<u64>().ok(),
                    Some(("length", value)) => length = value.parse::<u64>().ok(),
                    _ => {}
                }
            }
            Some((offset?, length?))
        });
        Some(ArchiveFile { path: percent_decoded(path).into(), part })
    }
}

/// A URL's path with its `%XX` escapes as the bytes they stand for.
fn percent_decoded(path: &str) -> String {
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let escaped = (bytes[index] == b'%').then(|| path.get(index + 1..index + 3)).flatten().and_then(|hex| u8::from_str_radix(hex, 16).ok());
        match escaped {
            Some(byte) => {
                out.push(byte);
                index += 3;
            }
            None => {
                out.push(bytes[index]);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// An archive in a file, or in a part of one.
pub struct FileRanges {
    file: ArchiveFile,
}

impl FileRanges {
    pub fn new(path: impl Into<std::path::PathBuf>) -> FileRanges {
        FileRanges { file: ArchiveFile::from(path.into()) }
    }

    pub fn of(file: ArchiveFile) -> FileRanges {
        FileRanges { file }
    }
}

impl ByteRanges for FileRanges {
    fn read(&self, offset: u64, length: u64) -> Result<Vec<u8>, ArchiveError> {
        use std::io::{Seek, SeekFrom};
        let path = &self.file.path;
        // A file that cannot be opened is worth another try, as an archive out of reach is; one that cannot be read is not (the Swift `makeFileFetcher`).
        let mut file = std::fs::File::open(path).map_err(|error| ArchiveError::Unreachable(format!("{}: {error}", path.display())))?;
        let (start, length) = match self.file.part {
            Some((start, size)) => (start.saturating_add(offset), length.min(size.saturating_sub(offset))),
            None => (offset, length),
        };
        file.seek(SeekFrom::Start(start)).map_err(|error| ArchiveError::Unreadable(format!("{}: {error}", path.display())))?;
        let mut bytes = Vec::with_capacity(length as usize);
        file.take(length).read_to_end(&mut bytes).map_err(|error| ArchiveError::Unreadable(format!("{}: {error}", path.display())))?;
        Ok(bytes)
    }

    fn identity(&self) -> String {
        match self.file.part {
            Some((offset, length)) => format!("{}#offset={offset}&length={length}", self.file.path.display()),
            None => self.file.path.display().to_string(),
        }
    }

    fn version(&self) -> String {
        let modified = std::fs::metadata(&self.file.path).and_then(|metadata| metadata.modified()).ok().and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |since| since.as_secs());
        modified.to_string()
    }
}

/// An archive held in memory: one a host ships with the map, as the
/// overview of the globe (`map_assets::OVERVIEW`), handed over as bytes.
pub struct MemoryRanges {
    name: String,
    bytes: std::sync::Arc<[u8]>,
}

impl MemoryRanges {
    /// The archive `bytes`, told apart from others by `name`.
    pub fn new(name: impl Into<String>, bytes: std::sync::Arc<[u8]>) -> MemoryRanges {
        MemoryRanges { name: name.into(), bytes }
    }
}

impl ByteRanges for MemoryRanges {
    fn read(&self, offset: u64, length: u64) -> Result<Vec<u8>, ArchiveError> {
        let size = self.bytes.len() as u64;
        let start = offset.min(size) as usize;
        let end = offset.saturating_add(length).min(size) as usize;
        Ok(self.bytes[start..end].to_vec())
    }

    fn identity(&self) -> String {
        format!("memory:{}", self.name)
    }

    fn version(&self) -> String {
        self.bytes.len().to_string()
    }
}

/// Inflates a gzip body, or hands back one that is not gzipped.
pub fn inflate(bytes: Vec<u8>) -> Result<Vec<u8>, ArchiveError> {
    if !bytes.starts_with(&[0x1f, 0x8b]) {
        return Ok(bytes);
    }
    let mut out = Vec::with_capacity(bytes.len() * 4);
    flate2::read::GzDecoder::new(bytes.as_slice()).read_to_end(&mut out).map_err(|error| ArchiveError::Unreadable(format!("gzip: {error}")))?;
    Ok(out)
}

fn inflate_as(bytes: Vec<u8>, compression: Compression) -> Result<Vec<u8>, ArchiveError> {
    match compression {
        Compression::Gzip | Compression::Unknown => inflate(bytes),
        _ => Ok(bytes),
    }
}

/// The archive's zooms and directories, once read.
struct Index {
    directories: ArchiveDirectories,
    min_zoom: u8,
    max_zoom: u8,
}

/// A PMTiles archive of vector tiles, or of model tiles.
pub struct Archive {
    ranges: Box<dyn ByteRanges>,
    contents: ArchiveContents,
    index: Mutex<Option<Index>>,
}

/// What an archive says of a tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Held {
    /// The tile's bytes, inflated.
    Tile(Vec<u8>),
    /// The archive lists the tile. Its bytes were not asked for.
    Listed,
    /// The archive has no such tile.
    Missing,
    /// The archive has no tile of this zoom at all.
    OutsideZooms,
}

impl Archive {
    pub fn new(ranges: Box<dyn ByteRanges>) -> Archive {
        Archive { ranges, contents: ArchiveContents::VectorTiles, index: Mutex::new(None) }
    }

    /// An archive of model tiles (`model_tiles`).
    pub fn of_model_tiles(ranges: Box<dyn ByteRanges>) -> Archive {
        Archive { ranges, contents: ArchiveContents::ModelTiles, index: Mutex::new(None) }
    }

    pub fn identity(&self) -> String {
        self.ranges.identity()
    }

    /// The upload's version, once the header is read.
    pub fn version(&self) -> String {
        self.ranges.version()
    }

    /// The deepest zoom the archive has, once its header is read.
    pub fn max_zoom(&self) -> Option<u8> {
        self.index.lock().expect("not poisoned").as_ref().map(|index| index.max_zoom)
    }

    /// Reads the header and the root directory, once.
    pub fn open(&self) -> Result<(), ArchiveError> {
        if self.index.lock().expect("not poisoned").is_some() {
            return Ok(());
        }
        let head = self.ranges.read(0, HEAD_BYTES)?;
        let mut directories = ArchiveDirectories::new(&head, self.contents).map_err(|error| ArchiveError::Unreadable(error.to_string()))?;
        let header = directories.header().clone();
        let (start, length) = (header.root_directory_offset, header.root_directory_length);
        let root = if start + length <= head.len() as u64 { head[start as usize..(start + length) as usize].to_vec() } else { self.ranges.read(start, length)? };
        let root = inflate_as(root, header.internal_compression)?;
        directories.set_root(&root).map_err(|error| ArchiveError::Unreadable(error.to_string()))?;
        let mut index = self.index.lock().expect("not poisoned");
        if index.is_none() {
            *index = Some(Index { directories, min_zoom: header.min_zoom, max_zoom: header.max_zoom });
        }
        Ok(())
    }

    /// A tile's MVT bytes, inflated, `None` for a tile the archive does not have.
    pub fn tile(&self, z: u8, x: u32, y: u32) -> Result<Option<Vec<u8>>, ArchiveError> {
        Ok(match self.held(z, x, y, true)? {
            Held::Tile(bytes) => Some(bytes),
            _ => None,
        })
    }

    /// What the archive says of a tile: with `reads` its bytes, inflated,
    /// and without only whether its directories list it, which costs no
    /// request once they are read.
    pub fn held(&self, z: u8, x: u32, y: u32, reads: bool) -> Result<Held, ArchiveError> {
        self.open()?;
        for _ in 0..=MAXIMUM_LEAF_FETCHES {
            let (located, internal, tiles) = {
                let mut guard = self.index.lock().expect("not poisoned");
                let index = guard.as_mut().expect("opened above");
                if z < index.min_zoom || z > index.max_zoom {
                    return Ok(Held::OutsideZooms);
                }
                let header = index.directories.header();
                let (internal, tiles) = (header.internal_compression, header.tile_compression);
                (index.directories.locate(z, x, y).map_err(|error| ArchiveError::Unreadable(error.to_string()))?, internal, tiles)
            };
            match located {
                Located::Missing => return Ok(Held::Missing),
                Located::Tile { .. } if !reads => return Ok(Held::Listed),
                Located::Tile { offset, length } => {
                    return inflate_as(self.ranges.read(offset, u64::from(length))?, tiles).map(Held::Tile);
                }
                Located::NeedLeaf { offset, length } => {
                    let leaf = inflate_as(self.ranges.read(offset, u64::from(length))?, internal)?;
                    let mut guard = self.index.lock().expect("not poisoned");
                    guard.as_mut().expect("opened above").directories.add_leaf(offset, &leaf).map_err(|error| ArchiveError::Unreadable(error.to_string()))?;
                }
            }
        }
        Err(ArchiveError::Unreadable("leaf directories nest too deep".to_owned()))
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_location_names_a_file_by_its_url_or_its_path() {
        let whole = |path: &str| Some(ArchiveFile { path: path.into(), part: None });
        assert_eq!(ArchiveFile::of_location("file:///sdcard/city.pmtiles"), whole("/sdcard/city.pmtiles"));
        assert_eq!(ArchiveFile::of_location("file://localhost/sdcard/city.pmtiles"), whole("/sdcard/city.pmtiles"));
        assert_eq!(ArchiveFile::of_location("file:/sdcard/my%20city.pmtiles"), whole("/sdcard/my city.pmtiles"));
        assert_eq!(ArchiveFile::of_location("/sdcard/city.pmtiles"), whole("/sdcard/city.pmtiles"));
        assert_eq!(ArchiveFile::of_location("file:///data/app/base.apk#offset=12&length=34"), Some(ArchiveFile { path: "/data/app/base.apk".into(), part: Some((12, 34)) }));
        assert_eq!(ArchiveFile::of_location("https://example.com/planet.pmtiles"), None);
        assert_eq!(ArchiveFile::of_location("file://server/city.pmtiles"), None);
        assert_eq!(ArchiveFile::of_location("city.pmtiles"), None);
    }

    /// The fixtures' archive, none where they are not (CI).
    fn fixture() -> Option<std::path::PathBuf> {
        let root = std::env::var_os("FIXTURES").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ImmersiveMapWeb/fixtures"));
        let path = root.join("fixtures.pmtiles");
        if !path.is_file() {
            eprintln!("no fixtures at {}, the file archive test is skipped", path.display());
            return None;
        }
        Some(path)
    }

    /// The tiles of an archive on disk, read by its file URL, and the same
    /// tiles of the archive laid into a larger file at an offset, as an
    /// uncompressed asset lies in an app's package.
    #[test]
    fn a_file_archive_reads_its_tiles_whole_or_from_a_part_of_a_file() {
        let Some(path) = fixture() else { return };
        let location = format!("file://{}", path.display());
        let whole = Archive::new(Box::new(FileRanges::of(ArchiveFile::of_location(&location).expect("a file URL"))));
        let tile = whole.tile(2, 2, 1).expect("readable").expect("the fixture tile");
        assert!(!tile.is_empty());

        let archive = std::fs::read(&path).expect("the fixture");
        let package = std::env::temp_dir().join(format!("immersivemap-archive-part-{}.bin", std::process::id()));
        let padding = vec![0x5a_u8; 4099];
        std::fs::write(&package, [padding.as_slice(), archive.as_slice(), padding.as_slice()].concat()).expect("written");
        let asset = format!("file://{}#offset={}&length={}", package.display(), padding.len(), archive.len());
        let part = Archive::new(Box::new(FileRanges::of(ArchiveFile::of_location(&asset).expect("a file URL with a part"))));
        let read = part.tile(2, 2, 1);
        let _ = std::fs::remove_file(&package);
        assert_eq!(read.expect("readable").expect("the fixture tile"), tile);
    }
}
