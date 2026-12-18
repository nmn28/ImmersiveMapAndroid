// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A scene model's file read into one mesh the GPU draws, as the web's
//! `scene-model-asset-parser.ts` reads it: glTF 2.0 (`.gltf` with its
//! buffers and pictures beside it or in `data:` URIs, and binary `.glb`)
//! and OBJ with its MTL. The Swift engine reads USDZ and OBJ with Model
//! I/O, which this platform does not have, so USDZ is not read here.
//!
//! What it takes of each format:
//!
//! - glTF: the triangles of the default scene's nodes (lists, strips and
//!   fans), indexed or not, every component type with the normalized
//!   integers, interleaved buffer views, each node's matrix or its
//!   translation, rotation and scale, and a material's base colour factor
//!   and texture. Points, lines, skins, morph targets and sparse accessors
//!   are left out.
//! - OBJ: `v`, `vt`, `vn` and `f` with indices from the end, polygons
//!   fanned into triangles, a part for each `usemtl`, and from the MTL
//!   `Kd`, `map_Kd` and `d` or `Tr`. A `map_Kd` picture stands for the
//!   colour alone, as Model I/O reads it.
//!
//! Every vertex comes out in the mesh's own space with the nodes'
//! transforms applied, 32 bytes: the position, the normal and the texture
//! coordinate, whose origin is the picture's top left (glTF's own, an
//! OBJ's flipped). Normals a file lacks are made as Model I/O's
//! `addNormals` makes them with a crease of 0.5: a corner is smoothed over
//! the faces round its position whose normals agree with its own face's by
//! a cosine of at least 0.5. One unit is one metre and +Y is up.

use std::collections::HashMap;

use serde_json::Value;

use super::math::Bounds;

/// The bytes of a vertex: three floats of position, three of normal, two of texture coordinate.
pub const VERTEX_BYTES: usize = 32;

/// The cosine two faces' normals agree by for a corner to be smoothed over them.
const CREASE_COSINE: f32 = 0.5;

/// What reads a model's files: the model itself and what it names beside
/// it, an OBJ's MTL and the pictures of the materials.
pub trait ModelFiles: Send + Sync {
    /// The bytes at `path`, `None` where there is no such file.
    fn read(&self, path: &str) -> Option<Vec<u8>>;
}

/// The files of the disk, by their paths.
pub struct DiskFiles;

impl ModelFiles for DiskFiles {
    fn read(&self, path: &str) -> Option<Vec<u8>> {
        std::fs::read(path).ok()
    }
}

/// A material's picture: RGBA, the top row first.
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// A run of the mesh's indices drawn with one material.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub first_index: u32,
    pub index_count: u32,
    pub base_color: [f32; 4],
    /// Its place among the asset's pictures, `None` for a plain colour.
    pub picture: Option<usize>,
}

/// A model's mesh, ready for the GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct Asset {
    pub vertices: Vec<u8>,
    pub indices: Vec<u32>,
    pub parts: Vec<Part>,
    pub pictures: Vec<Picture>,
    pub bounds: Bounds,
}

#[derive(Clone, Copy)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

/// A part's triangles before they are joined into the asset.
struct Mesh {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    base_color: [f32; 4],
    picture: Option<usize>,
}

/// The file `name` stands for beside `source`.
fn beside(source: &str, name: &str) -> String {
    if name.starts_with('/') || name.contains("://") {
        return name.to_owned();
    }
    match source.rfind('/') {
        Some(slash) => format!("{}{name}", &source[..=slash]),
        None => name.to_owned(),
    }
}

/// Reads the model at `source` with `files`.
pub fn load(source: &str, files: &dyn ModelFiles) -> Result<Asset, String> {
    let bytes = files.read(source).ok_or_else(|| format!("{source}: no such file"))?;
    let lower = source.to_ascii_lowercase();
    let meshes_and_pictures = if bytes.starts_with(b"glTF") {
        gltf(&bytes, source, files, true)
    } else if lower.ends_with(".gltf") || (!lower.ends_with(".obj") && bytes.iter().find(|byte| !byte.is_ascii_whitespace()) == Some(&b'{')) {
        gltf(&bytes, source, files, false)
    } else if lower.ends_with(".usdz") || lower.ends_with(".usd") || lower.ends_with(".usda") || lower.ends_with(".usdc") {
        Err("USD is not read on Android: give the model as glTF, GLB or OBJ".to_owned())
    } else {
        obj(&bytes, source, files)
    };
    let (meshes, pictures) = meshes_and_pictures.map_err(|why| format!("{source}: {why}"))?;
    assemble(meshes, pictures).ok_or_else(|| format!("{source}: the model has no triangle"))
}

/// Joins the parts into one vertex block and one index block.
fn assemble(meshes: Vec<Mesh>, pictures: Vec<Picture>) -> Option<Asset> {
    let mut asset = Asset { vertices: Vec::new(), indices: Vec::new(), parts: Vec::new(), pictures, bounds: Bounds { minimum: [f32::MAX; 3], maximum: [f32::MIN; 3] } };
    for mesh in meshes.iter().filter(|mesh| mesh.indices.len() >= 3) {
        let base = (asset.vertices.len() / VERTEX_BYTES) as u32;
        for vertex in &mesh.vertices {
            for axis in 0..3 {
                asset.bounds.minimum[axis] = asset.bounds.minimum[axis].min(vertex.position[axis]);
                asset.bounds.maximum[axis] = asset.bounds.maximum[axis].max(vertex.position[axis]);
            }
            for value in vertex.position.iter().chain(&vertex.normal).chain(&vertex.uv) {
                asset.vertices.extend_from_slice(&value.to_le_bytes());
            }
        }
        let count = mesh.indices.len() / 3 * 3;
        asset.parts.push(Part { first_index: asset.indices.len() as u32, index_count: count as u32, base_color: mesh.base_color, picture: mesh.picture });
        asset.indices.extend(mesh.indices[..count].iter().map(|index| index + base));
    }
    (!asset.parts.is_empty() && asset.bounds.minimum.iter().chain(&asset.bounds.maximum).all(|value| value.is_finite())).then_some(asset)
}

fn subtract(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: [f32; 3]) -> [f32; 3] {
    let length = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if length > 0.0 { [a[0] / length, a[1] / length, a[2] / length] } else { [0.0, 1.0, 0.0] }
}

/// Gives a mesh without normals a vertex a corner, each with the normal of
/// the faces round its position that agree with its own (`generateCornerNormals`).
fn with_corner_normals(mesh: &mut Mesh) {
    let corners: Vec<Vertex> = mesh.indices.iter().map(|&index| mesh.vertices[index as usize]).collect();
    let faces: Vec<[f32; 3]> = corners.as_chunks::<3>().0.iter().map(|[a, b, c]| cross(subtract(b.position, a.position), subtract(c.position, a.position))).collect();
    let units: Vec<[f32; 3]> = faces.iter().map(|&normal| unit(normal)).collect();
    // The faces that meet at each position.
    let mut round: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    for (corner, vertex) in corners.iter().enumerate() {
        round.entry(vertex.position.map(f32::to_bits)).or_default().push((corner / 3) as u32);
    }
    mesh.vertices = corners
        .iter()
        .enumerate()
        .map(|(corner, vertex)| {
            let own = units[corner / 3];
            let mut sum = [0.0f32; 3];
            // Weighted by the faces' areas, which the cross products' lengths are twice.
            for &face in &round[&vertex.position.map(f32::to_bits)] {
                let other = units[face as usize];
                if own[0] * other[0] + own[1] * other[1] + own[2] * other[2] >= CREASE_COSINE {
                    sum = [sum[0] + faces[face as usize][0], sum[1] + faces[face as usize][1], sum[2] + faces[face as usize][2]];
                }
            }
            Vertex { normal: if sum == [0.0; 3] { own } else { unit(sum) }, ..*vertex }
        })
        .collect();
    mesh.indices = (0..mesh.vertices.len() as u32).collect();
}

/// A picture's bytes decoded: PNG, JPEG or WebP, told by how they start.
pub fn decode_picture(bytes: &[u8]) -> Result<Picture, String> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info().map_err(|error| error.to_string())?;
        let mut pixels = vec![0u8; reader.output_buffer_size().ok_or("a picture too large")?];
        let info = reader.next_frame(&mut pixels).map_err(|error| error.to_string())?;
        pixels.truncate(info.buffer_size());
        let rgba = match info.color_type {
            png::ColorType::Rgba => pixels,
            png::ColorType::Rgb => pixels.as_chunks::<3>().0.iter().flat_map(|rgb| [rgb[0], rgb[1], rgb[2], u8::MAX]).collect(),
            png::ColorType::Grayscale => pixels.iter().flat_map(|&gray| [gray, gray, gray, u8::MAX]).collect(),
            png::ColorType::GrayscaleAlpha => pixels.as_chunks::<2>().0.iter().flat_map(|pair| [pair[0], pair[0], pair[0], pair[1]]).collect(),
            png::ColorType::Indexed => return Err("a palette the decoder left in place".to_owned()),
        };
        return Ok(Picture { width: info.width, height: info.height, rgba });
    }
    if bytes.starts_with(&[0xff, 0xd8]) {
        use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
        let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
        let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
        let rgba = decoder.decode().map_err(|error| error.to_string())?;
        let info = decoder.info().ok_or("a JPEG with no header")?;
        return Ok(Picture { width: u32::from(info.width), height: u32::from(info.height), rgba });
    }
    if bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let mut decoder = image_webp::WebPDecoder::new(std::io::Cursor::new(bytes)).map_err(|error| error.to_string())?;
        let (width, height) = decoder.dimensions();
        let mut pixels = vec![0u8; decoder.output_buffer_size().ok_or("a picture too large")?];
        decoder.read_image(&mut pixels).map_err(|error| error.to_string())?;
        if !decoder.has_alpha() {
            pixels = pixels.as_chunks::<3>().0.iter().flat_map(|rgb| [rgb[0], rgb[1], rgb[2], u8::MAX]).collect();
        }
        return Ok(Picture { width, height, rgba: pixels });
    }
    Err("a picture that is no PNG, JPEG or WebP".to_owned())
}

/// The pictures a model names, each read and decoded once. One that does
/// not read leaves its material with its colour alone.
#[derive(Default)]
struct Pictures {
    decoded: Vec<Picture>,
    by_name: HashMap<String, Option<usize>>,
}

impl Pictures {
    fn take(&mut self, name: String, bytes: impl FnOnce() -> Option<Vec<u8>>) -> Option<usize> {
        if let Some(known) = self.by_name.get(&name) {
            return *known;
        }
        let picture = match bytes().ok_or_else(|| "it does not read".to_owned()).and_then(|bytes| decode_picture(&bytes)) {
            Ok(picture) if picture.width > 0 && picture.height > 0 && picture.rgba.len() == picture.width as usize * picture.height as usize * 4 => {
                self.decoded.push(picture);
                Some(self.decoded.len() - 1)
            }
            Ok(_) => None,
            Err(why) => {
                log::warn!("a model's picture {name}: {why}");
                None
            }
        };
        self.by_name.insert(name, picture);
        picture
    }
}

// glTF

fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut bits, mut count) = (0u32, 0);
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return None,
        };
        bits = bits << 6 | u32::from(value);
        count += 1;
        if count == 4 {
            out.extend_from_slice(&bits.to_be_bytes()[1..]);
            (bits, count) = (0, 0);
        }
    }
    match count {
        2 => out.push((bits >> 4) as u8),
        3 => out.extend_from_slice(&[(bits >> 10) as u8, (bits >> 2) as u8]),
        _ => {}
    }
    Some(out)
}

/// What a URI of a glTF names: bytes in the URI itself, or a file beside the model.
fn uri_bytes(uri: &str, source: &str, files: &dyn ModelFiles) -> Option<Vec<u8>> {
    match uri.strip_prefix("data:") {
        Some(data) => {
            let (head, body) = data.split_once(',')?;
            if head.ends_with(";base64") { base64(body) } else { Some(body.as_bytes().to_vec()) }
        }
        None => files.read(&beside(source, &uri.replace("%20", " "))),
    }
}

type Matrix = [f32; 16];

const IDENTITY: Matrix = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

fn multiplied(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|at| (0..4).map(|k| a[k * 4 + at % 4] * b[at / 4 * 4 + k]).sum())
}

fn floats<const N: usize>(value: &Value) -> Option<[f32; N]> {
    let array = value.as_array().filter(|array| array.len() == N)?;
    let mut out = [0.0; N];
    for (slot, value) in out.iter_mut().zip(array) {
        *slot = value.as_f64()? as f32;
    }
    Some(out)
}

/// A node's own transform: its matrix, or its scale, then rotation, then translation.
fn node_matrix(node: &Value) -> Matrix {
    if let Some(matrix) = floats::<16>(&node["matrix"]) {
        return matrix;
    }
    let [tx, ty, tz] = floats::<3>(&node["translation"]).unwrap_or([0.0; 3]);
    let [x, y, z, w] = floats::<4>(&node["rotation"]).unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let [sx, sy, sz] = floats::<3>(&node["scale"]).unwrap_or([1.0; 3]);
    [
        (1.0 - 2.0 * (y * y + z * z)) * sx,
        2.0 * (x * y + z * w) * sx,
        2.0 * (x * z - y * w) * sx,
        0.0,
        2.0 * (x * y - z * w) * sy,
        (1.0 - 2.0 * (x * x + z * z)) * sy,
        2.0 * (y * z + x * w) * sy,
        0.0,
        2.0 * (x * z + y * w) * sz,
        2.0 * (y * z - x * w) * sz,
        (1.0 - 2.0 * (x * x + y * y)) * sz,
        0.0,
        tx,
        ty,
        tz,
        1.0,
    ]
}

struct Gltf<'a> {
    document: Value,
    buffers: Vec<Option<Vec<u8>>>,
    source: &'a str,
    files: &'a dyn ModelFiles,
    pictures: Pictures,
    /// The triangles of each mesh's primitives, read once however many nodes draw the mesh.
    meshes: HashMap<usize, Vec<Primitive>>,
}

/// A primitive's triangles: its vertices and indices, whether the file gave it normals, and its material.
type Primitive = (Vec<Vertex>, Vec<u32>, bool, Option<usize>);

impl Gltf<'_> {
    fn index(value: &Value) -> Option<usize> {
        value.as_u64().map(|index| index as usize)
    }

    fn view(&self, view: usize) -> Result<(&[u8], usize), String> {
        let view = &self.document["bufferViews"][view];
        let buffer = Self::index(&view["buffer"]).and_then(|buffer| self.buffers.get(buffer)).and_then(Option::as_ref).ok_or("a buffer that does not read")?;
        let offset = Self::index(&view["byteOffset"]).unwrap_or(0);
        let length = Self::index(&view["byteLength"]).ok_or("a buffer view with no length")?;
        let bytes = buffer.get(offset..offset.checked_add(length).ok_or("a buffer view too long")?).ok_or("a buffer view past its buffer")?;
        Ok((bytes, Self::index(&view["byteStride"]).unwrap_or(0)))
    }

    /// An accessor's elements as floats, `components` each: the integers
    /// as they are, or as shares of their range when normalized.
    fn accessor(&self, accessor: usize, components: usize) -> Result<Vec<f32>, String> {
        let accessor = &self.document["accessors"][accessor];
        if !accessor["sparse"].is_null() {
            return Err("sparse accessors are not read".to_owned());
        }
        let stored = match accessor["type"].as_str() {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            other => return Err(format!("an accessor of {other:?}")),
        };
        if stored < components {
            return Err("an accessor with too few components".to_owned());
        }
        let count = Self::index(&accessor["count"]).ok_or("an accessor with no count")?;
        let kind = accessor["componentType"].as_u64().unwrap_or(0);
        let size = match kind {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            other => return Err(format!("a component of type {other}")),
        };
        let (bytes, stride) = self.view(Self::index(&accessor["bufferView"]).ok_or("an accessor with no buffer view")?)?;
        let stride = if stride == 0 { size * stored } else { stride };
        let offset = Self::index(&accessor["byteOffset"]).unwrap_or(0);
        let normalized = accessor["normalized"].as_bool().unwrap_or(false);
        if count > 0 && offset + (count - 1) * stride + size * components > bytes.len() {
            return Err("an accessor past its buffer view".to_owned());
        }
        let mut out = Vec::with_capacity(count * components);
        for element in 0..count {
            for component in 0..components {
                let at = offset + element * stride + component * size;
                let value = match kind {
                    5120 => {
                        let value = f32::from(bytes[at] as i8);
                        if normalized { (value / 127.0).max(-1.0) } else { value }
                    }
                    5121 => f32::from(bytes[at]) / if normalized { 255.0 } else { 1.0 },
                    5122 => {
                        let value = f32::from(i16::from_le_bytes([bytes[at], bytes[at + 1]]));
                        if normalized { (value / 32767.0).max(-1.0) } else { value }
                    }
                    5123 => f32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])) / if normalized { 65535.0 } else { 1.0 },
                    5125 => u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as f32,
                    _ => f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]),
                };
                out.push(value);
            }
        }
        Ok(out)
    }

    /// An accessor of indices, exact.
    fn indices(&self, accessor: usize) -> Result<Vec<u32>, String> {
        let accessor = &self.document["accessors"][accessor];
        let count = Self::index(&accessor["count"]).ok_or("an accessor with no count")?;
        let size = match accessor["componentType"].as_u64() {
            Some(5121) => 1,
            Some(5123) => 2,
            Some(5125) => 4,
            other => return Err(format!("indices of type {other:?}")),
        };
        let (bytes, stride) = self.view(Self::index(&accessor["bufferView"]).ok_or("indices with no buffer view")?)?;
        let stride = if stride == 0 { size } else { stride };
        let offset = Self::index(&accessor["byteOffset"]).unwrap_or(0);
        if count > 0 && offset + (count - 1) * stride + size > bytes.len() {
            return Err("indices past their buffer view".to_owned());
        }
        Ok((0..count)
            .map(|element| {
                let at = offset + element * stride;
                match size {
                    1 => u32::from(bytes[at]),
                    2 => u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])),
                    _ => u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]),
                }
            })
            .collect())
    }

    /// A material's base colour and its picture, and which texture coordinates the picture reads.
    fn material(&mut self, material: Option<usize>) -> ([f32; 4], Option<usize>, usize) {
        let Some(material) = material else { return ([1.0; 4], None, 0) };
        let pbr = self.document["materials"][material]["pbrMetallicRoughness"].clone();
        let color = floats::<4>(&pbr["baseColorFactor"]).unwrap_or([1.0; 4]);
        let texture = &pbr["baseColorTexture"];
        let coordinates = Self::index(&texture["texCoord"]).unwrap_or(0);
        let Some(texture) = Self::index(&texture["index"]) else { return (color, None, coordinates) };
        let texture = self.document["textures"][texture].clone();
        let Some(image) = Self::index(&texture["source"]).or_else(|| Self::index(&texture["extensions"]["EXT_texture_webp"]["source"])) else { return (color, None, coordinates) };
        let described = self.document["images"][image].clone();
        let bytes = match (described["uri"].as_str(), Self::index(&described["bufferView"])) {
            (Some(uri), _) => uri_bytes(uri, self.source, self.files),
            (None, Some(view)) => self.view(view).ok().map(|(bytes, _)| bytes.to_vec()),
            (None, None) => None,
        };
        (color, self.pictures.take(format!("image {image}"), || bytes), coordinates)
    }

    /// The triangles of a mesh's primitives, in the mesh's own space.
    fn mesh(&mut self, mesh: usize) -> Result<(), String> {
        if self.meshes.contains_key(&mesh) {
            return Ok(());
        }
        let primitives = self.document["meshes"][mesh]["primitives"].as_array().cloned().unwrap_or_default();
        let mut read = Vec::new();
        for primitive in &primitives {
            let mode = primitive["mode"].as_u64().unwrap_or(4);
            if !(4..=6).contains(&mode) {
                continue;
            }
            let attributes = &primitive["attributes"];
            let Some(position) = Self::index(&attributes["POSITION"]) else { continue };
            let material = Self::index(&primitive["material"]);
            let coordinates = Self::index(&self.document["materials"][material.unwrap_or(usize::MAX)]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"]).unwrap_or(0);
            let positions = self.accessor(position, 3)?;
            let normals = Self::index(&attributes["NORMAL"]).map(|accessor| self.accessor(accessor, 3)).transpose()?.filter(|normals| normals.len() == positions.len());
            let uvs = Self::index(&attributes[format!("TEXCOORD_{coordinates}").as_str()]).map(|accessor| self.accessor(accessor, 2)).transpose()?.filter(|uvs| uvs.len() / 2 == positions.len() / 3);
            let count = positions.len() / 3;
            let vertices: Vec<Vertex> = (0..count)
                .map(|at| Vertex {
                    position: [positions[at * 3], positions[at * 3 + 1], positions[at * 3 + 2]],
                    normal: normals.as_ref().map_or([0.0; 3], |normals| [normals[at * 3], normals[at * 3 + 1], normals[at * 3 + 2]]),
                    uv: uvs.as_ref().map_or([0.0; 2], |uvs| [uvs[at * 2], uvs[at * 2 + 1]]),
                })
                .collect();
            let listed = match Self::index(&primitive["indices"]) {
                Some(accessor) => self.indices(accessor)?,
                None => (0..count as u32).collect(),
            };
            if listed.iter().any(|&index| index as usize >= count) {
                return Err("an index past the vertices".to_owned());
            }
            let triangles: Vec<u32> = match mode {
                4 => listed,
                // A strip's every other triangle is wound the other way.
                5 => (2..listed.len()).flat_map(|at| if at % 2 == 0 { [listed[at - 2], listed[at - 1], listed[at]] } else { [listed[at - 1], listed[at - 2], listed[at]] }).collect(),
                _ => (2..listed.len()).flat_map(|at| [listed[0], listed[at - 1], listed[at]]).collect(),
            };
            read.push((vertices, triangles, normals.is_some(), material));
        }
        self.meshes.insert(mesh, read);
        Ok(())
    }

    /// A node and the nodes under it, each mesh placed by the transforms above it.
    fn node(&mut self, node: usize, parent: &Matrix, depth: usize, out: &mut Vec<Mesh>) -> Result<(), String> {
        if depth > 64 {
            return Err("nodes nested too deep".to_owned());
        }
        let described = self.document["nodes"][node].clone();
        let world = multiplied(parent, &node_matrix(&described));
        if let Some(mesh) = Self::index(&described["mesh"]) {
            self.mesh(mesh)?;
            let [c0, c1, c2] = [[world[0], world[1], world[2]], [world[4], world[5], world[6]], [world[8], world[9], world[10]]];
            // The normals go by the cofactors, the inverse transpose times
            // the determinant: right under a scale that is not even.
            let cofactors = [cross(c1, c2), cross(c2, c0), cross(c0, c1)];
            let mirrored = c0[0] * cofactors[0][0] + c0[1] * cofactors[0][1] + c0[2] * cofactors[0][2] < 0.0;
            for at in 0..self.meshes[&mesh].len() {
                let material = self.meshes[&mesh][at].3;
                let (base_color, picture, _) = self.material(material);
                let (vertices, indices, has_normals, _) = &self.meshes[&mesh][at];
                let sign = if mirrored { -1.0 } else { 1.0 };
                let placed = vertices
                    .iter()
                    .map(|vertex| {
                        let [x, y, z] = vertex.position;
                        let [nx, ny, nz] = vertex.normal;
                        Vertex {
                            position: [0, 1, 2].map(|row| world[row] * x + world[4 + row] * y + world[8 + row] * z + world[12 + row]),
                            normal: unit([0, 1, 2].map(|row| (cofactors[0][row] * nx + cofactors[1][row] * ny + cofactors[2][row] * nz) * sign)),
                            uv: vertex.uv,
                        }
                    })
                    .collect();
                // A mirrored node turns its triangles inside out: wound back.
                let indices = if mirrored { indices.as_chunks::<3>().0.iter().flat_map(|[a, b, c]| [*a, *c, *b]).collect() } else { indices.clone() };
                let mut mesh = Mesh { vertices: placed, indices, base_color, picture };
                if !has_normals {
                    with_corner_normals(&mut mesh);
                }
                out.push(mesh);
            }
        }
        for child in described["children"].as_array().cloned().unwrap_or_default() {
            if let Some(child) = Self::index(&child) {
                self.node(child, &world, depth + 1, out)?;
            }
        }
        Ok(())
    }
}

/// The required extensions the reader can honour: they add data it reads, or refine a shading it does not do.
fn is_supported_extension(name: &str) -> bool {
    matches!(name, "KHR_mesh_quantization" | "KHR_lights_punctual" | "EXT_texture_webp" | "KHR_texture_transform") || name.starts_with("KHR_materials_")
}

fn gltf(bytes: &[u8], source: &str, files: &dyn ModelFiles, binary: bool) -> Result<(Vec<Mesh>, Vec<Picture>), String> {
    let (json, chunk) = if binary {
        // The header, then the chunks: the JSON first, the binary after it.
        let word = |at: usize| bytes.get(at..at + 4).map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]) as usize);
        if word(4) != Some(2) {
            return Err("a GLB of another version".to_owned());
        }
        let (mut at, mut json, mut chunk) = (12, None, None);
        while let (Some(length), Some(kind)) = (word(at), word(at + 4)) {
            let body = bytes.get(at + 8..at + 8 + length).ok_or("a GLB chunk past the file")?;
            match kind {
                0x4e4f_534a if json.is_none() => json = Some(body),
                0x004e_4942 if chunk.is_none() => chunk = Some(body.to_vec()),
                _ => {}
            }
            at += 8 + length.next_multiple_of(4);
        }
        (json.ok_or("a GLB with no JSON")?, chunk)
    } else {
        (bytes, None)
    };
    let document: Value = serde_json::from_slice(json).map_err(|error| format!("the glTF's JSON: {error}"))?;
    if let Some(unsupported) = document["extensionsRequired"].as_array().and_then(|required| required.iter().filter_map(Value::as_str).find(|name| !is_supported_extension(name))) {
        return Err(format!("the model needs {unsupported}, which is not read"));
    }
    let mut chunk = chunk;
    let buffers = document["buffers"]
        .as_array()
        .map(|buffers| {
            buffers
                .iter()
                .map(|buffer| match buffer["uri"].as_str() {
                    Some(uri) => uri_bytes(uri, source, files),
                    None => chunk.take(),
                })
                .collect()
        })
        .unwrap_or_default();
    let roots: Vec<usize> = match document["scenes"][document["scene"].as_u64().unwrap_or(0) as usize]["nodes"].as_array() {
        Some(nodes) => nodes.iter().filter_map(Gltf::index).collect(),
        // A file with no scene: every node no other node holds.
        None => {
            let nodes = document["nodes"].as_array().map_or(0, Vec::len);
            let held: Vec<usize> = (0..nodes).flat_map(|node| document["nodes"][node]["children"].as_array().cloned().unwrap_or_default()).filter_map(|child| Gltf::index(&child)).collect();
            (0..nodes).filter(|node| !held.contains(node)).collect()
        }
    };
    let mut reader = Gltf { document, buffers, source, files, pictures: Pictures::default(), meshes: HashMap::new() };
    let mut meshes = Vec::new();
    for root in roots {
        reader.node(root, &IDENTITY, 0, &mut meshes)?;
    }
    Ok((meshes, reader.pictures.decoded))
}

// OBJ

struct ObjMaterial {
    color: [f32; 4],
    picture: Option<usize>,
}

/// The file a `map_Kd` names: the last word, past its options.
fn map_file(words: &[&str]) -> Option<String> {
    words.last().filter(|_| words.len() > 1).map(|name| name.replace('\\', "/"))
}

fn mtl(text: &str, source: &str, files: &dyn ModelFiles, pictures: &mut Pictures, into: &mut HashMap<String, ObjMaterial>) {
    let mut current: Option<String> = None;
    for line in text.lines() {
        let words: Vec<&str> = line.split('#').next().unwrap_or("").split_whitespace().collect();
        let Some(&keyword) = words.first() else { continue };
        if keyword == "newmtl" {
            let name = words[1..].join(" ");
            into.insert(name.clone(), ObjMaterial { color: [1.0; 4], picture: None });
            current = Some(name);
            continue;
        }
        let Some(material) = current.as_ref().and_then(|name| into.get_mut(name)) else { continue };
        let number = |at: usize| words.get(at).and_then(|word| word.parse::<f32>().ok());
        match keyword {
            "Kd" => {
                if let (Some(red), Some(green), Some(blue)) = (number(1), number(2), number(3)) {
                    material.color[..3].copy_from_slice(&[red, green, blue]);
                }
            }
            "d" => material.color[3] = number(words.len() - 1).unwrap_or(1.0),
            "Tr" => material.color[3] = 1.0 - number(words.len() - 1).unwrap_or(0.0),
            "map_Kd" => {
                if let Some(name) = map_file(&words) {
                    let path = beside(source, &name);
                    material.picture = pictures.take(path.clone(), || files.read(&path));
                }
            }
            _ => {}
        }
    }
    // The picture stands for the colour alone.
    for material in into.values_mut().filter(|material| material.picture.is_some()) {
        material.color[..3].copy_from_slice(&[1.0; 3]);
    }
}

fn obj(bytes: &[u8], source: &str, files: &dyn ModelFiles) -> Result<(Vec<Mesh>, Vec<Picture>), String> {
    let text = String::from_utf8_lossy(bytes);
    let (mut positions, mut normals): (Vec<[f32; 3]>, Vec<[f32; 3]>) = (Vec::new(), Vec::new());
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut pictures = Pictures::default();
    let mut materials: HashMap<String, ObjMaterial> = HashMap::new();
    // A part for each material, in the order the file first uses them.
    struct Group {
        material: String,
        mesh: Mesh,
        corners: HashMap<[i64; 3], u32>,
        lacks_normals: bool,
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut current = String::new();
    for (number, line) in text.lines().enumerate() {
        let words: Vec<&str> = line.split('#').next().unwrap_or("").split_whitespace().collect();
        let Some(&keyword) = words.first() else { continue };
        let float = |at: usize| words.get(at).and_then(|word| word.parse::<f32>().ok()).unwrap_or(0.0);
        match keyword {
            "v" => positions.push([float(1), float(2), float(3)]),
            "vt" => uvs.push([float(1), float(2)]),
            "vn" => normals.push([float(1), float(2), float(3)]),
            "usemtl" => current = words[1..].join(" "),
            "mtllib" => {
                let path = beside(source, &words[1..].join(" "));
                match files.read(&path) {
                    Some(library) => mtl(&String::from_utf8_lossy(&library), source, files, &mut pictures, &mut materials),
                    None => log::warn!("a model's materials {path} do not read"),
                }
            }
            "f" => {
                let at = match groups.iter().position(|group| group.material == current) {
                    Some(at) => at,
                    None => {
                        groups.push(Group { material: current.clone(), mesh: Mesh { vertices: Vec::new(), indices: Vec::new(), base_color: [1.0; 4], picture: None }, corners: HashMap::new(), lacks_normals: false });
                        groups.len() - 1
                    }
                };
                let group = &mut groups[at];
                let mut face = Vec::with_capacity(words.len() - 1);
                for corner in &words[1..] {
                    let mut parts = corner.split('/');
                    // An index counts from one, or back from the end.
                    let mut resolved = |count: usize| -> Result<i64, String> {
                        let Some(index) = parts.next().filter(|part| !part.is_empty()).map(str::parse::<i64>) else { return Ok(-1) };
                        let index = index.map_err(|_| format!("line {}: an index that is no number", number + 1))?;
                        let index = if index < 0 { count as i64 + index } else { index - 1 };
                        if index < 0 || index >= count as i64 { Err(format!("line {}: an index past what the file holds", number + 1)) } else { Ok(index) }
                    };
                    let key = [resolved(positions.len())?, resolved(uvs.len())?, resolved(normals.len())?];
                    if key[0] < 0 {
                        return Err(format!("line {}: a corner with no position", number + 1));
                    }
                    group.lacks_normals |= key[2] < 0;
                    let index = *group.corners.entry(key).or_insert_with(|| {
                        // The V of an OBJ runs up from the picture's bottom.
                        let uv = if key[1] < 0 { [0.0, 0.0] } else { [uvs[key[1] as usize][0], 1.0 - uvs[key[1] as usize][1]] };
                        group.mesh.vertices.push(Vertex { position: positions[key[0] as usize], normal: if key[2] < 0 { [0.0; 3] } else { unit(normals[key[2] as usize]) }, uv });
                        group.mesh.vertices.len() as u32 - 1
                    });
                    face.push(index);
                }
                for at in 2..face.len() {
                    group.mesh.indices.extend_from_slice(&[face[0], face[at - 1], face[at]]);
                }
            }
            _ => {}
        }
    }
    let meshes = groups
        .into_iter()
        .map(|mut group| {
            if let Some(material) = materials.get(&group.material) {
                (group.mesh.base_color, group.mesh.picture) = (material.color, material.picture);
            }
            if group.lacks_normals {
                with_corner_normals(&mut group.mesh);
            }
            group.mesh
        })
        .collect();
    Ok((meshes, pictures.decoded))
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Files held in memory, by their paths.
    pub struct Files(pub HashMap<String, Vec<u8>>);

    impl ModelFiles for Files {
        fn read(&self, path: &str) -> Option<Vec<u8>> {
            self.0.get(path).cloned()
        }
    }

    pub fn files(of: &[(&str, &[u8])]) -> Files {
        Files(of.iter().map(|(name, bytes)| ((*name).to_owned(), bytes.to_vec())).collect())
    }

    /// The tower the web's tests draw: a box of 4 by 12 by 4 metres with a 16 texel picture in a data URI.
    pub const TOWER: &str = include_str!("../../tests/data/test-tower.gltf");

    fn vertex(asset: &Asset, index: usize) -> [f32; 8] {
        std::array::from_fn(|at| f32::from_le_bytes(asset.vertices[index * VERTEX_BYTES + at * 4..][..4].try_into().expect("four bytes")))
    }

    #[test]
    fn a_gltf_with_its_buffers_in_data_uris_reads_whole() {
        let asset = load("models/tower.gltf", &files(&[("models/tower.gltf", TOWER.as_bytes())])).expect("the tower");
        assert_eq!((asset.vertices.len() / VERTEX_BYTES, asset.indices.len()), (24, 36));
        assert_eq!((asset.bounds.minimum, asset.bounds.maximum), ([-2.0, 0.0, -2.0], [2.0, 12.0, 2.0]));
        assert_eq!(asset.parts, [Part { first_index: 0, index_count: 36, base_color: [1.0; 4], picture: Some(0) }]);
        assert_eq!((asset.pictures[0].width, asset.pictures[0].height, asset.pictures[0].rgba.len()), (16, 16, 16 * 16 * 4));
        // Every normal is a unit along an axis, and every coordinate a number.
        for index in 0..24 {
            let [_, _, _, x, y, z, u, v] = vertex(&asset, index);
            assert_eq!(x.abs() + y.abs() + z.abs(), 1.0);
            assert!(u.is_finite() && v.is_finite());
        }
    }

    /// One triangle in a GLB, its node scaled by two and moved, with no normals.
    fn glb(node: &str) -> Vec<u8> {
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0,{node}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"material":0}}]}}],"materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[1,0.5,0.25,1]}}}}],"buffers":[{{"byteLength":44}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":6}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}]}}"#
        );
        let mut json = json.into_bytes();
        json.resize(json.len().next_multiple_of(4), b' ');
        let mut binary: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().flat_map(|value| value.to_le_bytes()).collect();
        binary.extend([0u16, 1, 2].iter().flat_map(|index| index.to_le_bytes()));
        binary.resize(44, 0);
        let mut out = b"glTF".to_vec();
        out.extend(2u32.to_le_bytes());
        out.extend((12 + 8 + json.len() as u32 + 8 + binary.len() as u32).to_le_bytes());
        out.extend((json.len() as u32).to_le_bytes());
        out.extend(0x4e4f_534au32.to_le_bytes());
        out.extend(&json);
        out.extend((binary.len() as u32).to_le_bytes());
        out.extend(0x004e_4942u32.to_le_bytes());
        out.extend(&binary);
        out
    }

    #[test]
    fn a_glb_takes_its_nodes_transform_and_makes_the_normals_it_lacks() {
        let bytes = glb(r#""translation":[10,0,0],"scale":[2,2,2]"#);
        let asset = load("triangle.glb", &files(&[("triangle.glb", &bytes)])).expect("a triangle");
        assert_eq!((asset.bounds.minimum, asset.bounds.maximum), ([10.0, 0.0, 0.0], [12.0, 2.0, 0.0]));
        assert_eq!(asset.parts[0].base_color, [1.0, 0.5, 0.25, 1.0]);
        assert_eq!(asset.parts[0].picture, None);
        for corner in 0..3 {
            assert_eq!(vertex(&asset, corner)[3..6], [0.0, 0.0, 1.0], "the face's own normal");
        }
        // A mirrored node keeps its face toward where it looked: wound back, the normal turned with it.
        let mirrored = load("triangle.glb", &files(&[("triangle.glb", &glb(r#""scale":[-1,1,1]"#))])).expect("a triangle");
        let positions: Vec<[f32; 3]> = mirrored.indices.iter().map(|&index| vertex(&mirrored, index as usize)[..3].try_into().expect("three")).collect();
        let facing = cross(subtract(positions[1], positions[0]), subtract(positions[2], positions[0]));
        assert!(facing[2] > 0.0, "still counter-clockwise from +z: {positions:?}");
    }

    #[test]
    fn a_file_that_asks_for_what_is_not_read_says_so() {
        let draco = br#"{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"]}"#;
        let error = load("a.gltf", &files(&[("a.gltf", draco)])).expect_err("not read");
        assert!(error.contains("KHR_draco_mesh_compression"), "{error}");
        assert!(load("a.usdz", &files(&[("a.usdz", b"PK")])).expect_err("not read").contains("USD"));
        assert!(load("gone.obj", &files(&[])).expect_err("no file").contains("no such file"));
        assert!(load("empty.obj", &files(&[("empty.obj", b"v 0 0 0\n")])).expect_err("nothing to draw").contains("no triangle"));
    }

    #[test]
    fn an_obj_reads_its_faces_materials_and_picture() {
        // A red picture of one texel.
        let mut png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png, 1, 1);
            encoder.set_color(png::ColorType::Rgb);
            encoder.write_header().expect("a header").write_image_data(&[255, 0, 0]).expect("a texel");
        }
        let model = b"mtllib look.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl painted\nf 1/1 2/2 3/3 4/4\nusemtl plain\nf -4 -3 -2\n";
        let look = b"newmtl painted\nKd 0.2 0.3 0.4\nmap_Kd -s 1 1 1 red.png\nnewmtl plain\nKd 0.2 0.3 0.4\nd 0.5\n";
        let asset = load("dir/model.obj", &files(&[("dir/model.obj", model), ("dir/look.mtl", look), ("dir/red.png", &png)])).expect("a square");
        assert_eq!(asset.parts.len(), 2);
        // A quad is two triangles, and the picture takes the colour's place.
        assert_eq!((asset.parts[0].index_count, asset.parts[0].base_color, asset.parts[0].picture), (6, [1.0; 4], Some(0)));
        assert_eq!((asset.parts[1].first_index, asset.parts[1].index_count, asset.parts[1].base_color, asset.parts[1].picture), (6, 3, [0.2, 0.3, 0.4, 0.5], None));
        assert_eq!(asset.pictures[0].rgba, [255, 0, 0, 255]);
        // The V is flipped to the picture's top, and the normals are made.
        assert_eq!(vertex(&asset, 0)[3..], [0.0, 0.0, 1.0, 0.0, 1.0]);
        assert!(load("bad.obj", &files(&[("bad.obj", b"v 0 0 0\nf 1 2 3\n")])).is_err(), "an index past the vertices");
    }

    #[test]
    fn a_crease_keeps_its_edge_and_a_gentle_bend_is_smoothed() {
        // Two triangles sharing an edge along y, the second bent about it.
        let bent = |z: f32| {
            let at = |position: [f32; 3]| Vertex { position, normal: [0.0; 3], uv: [0.0; 2] };
            let mut mesh = Mesh { vertices: vec![at([0.0, 0.0, 0.0]), at([0.0, 1.0, 0.0]), at([-1.0, 0.0, 0.0]), at([1.0, 0.0, z])], indices: vec![0, 1, 2, 0, 3, 1], base_color: [1.0; 4], picture: None };
            with_corner_normals(&mut mesh);
            (mesh.vertices[0].normal, mesh.vertices[3].normal)
        };
        let (first, second) = bent(-0.2);
        assert_eq!(first, second, "a shared corner of a gentle bend has one normal");
        let (first, second) = bent(-5.0);
        assert_ne!(first, second, "past sixty degrees the edge stays");
        assert_eq!(first, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn base64_reads_with_and_without_its_padding() {
        assert_eq!(base64("aGVsbG8=").as_deref(), Some(&b"hello"[..]));
        assert_eq!(base64("aGVsbG8").as_deref(), Some(&b"hello"[..]));
        assert_eq!(base64("aGk=").as_deref(), Some(&b"hi"[..]));
        assert_eq!(base64("a*b"), None);
    }
}
