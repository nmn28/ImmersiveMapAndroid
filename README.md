# ImmersiveMap Android

[![CI](https://github.com/artembobkin/ImmersiveMapAndroid/actions/workflows/ci.yml/badge.svg)](https://github.com/artembobkin/ImmersiveMapAndroid/actions/workflows/ci.yml) [![License](https://img.shields.io/github/license/artembobkin/ImmersiveMapAndroid?style=flat-square)](LICENSE)

ImmersiveMap Android is a **Vulkan map** rendering engine for **Android apps**, with a Jetpack Compose entry and a Rust core. It is the Android version of [ImmersiveMap](https://github.com/artembobkin/ImmersiveMap), the Swift and Metal engine for Apple platforms.

<!-- The same views as the Swift engine's README, shot on a Pixel by scripts/readme-screenshots.sh. -->
<p align="center">
  <img src="Assets/readme-globe-europe.avif" width="100%" alt="The globe over Europe: biomes, the road network and the atmosphere">
</p>
<p align="center">
  <img src="Assets/readme-matterhorn.avif" width="49%" alt="The Matterhorn's summit on the terrain relief, with the hillshade and the mountain shadows">
  <img src="Assets/readme-zermatt-valley.avif" width="49%" alt="The valley of Zermatt from above, the relief under the land cover and the mountain air">
</p>
<p align="center">
  <img src="Assets/readme-manhattan.avif" width="49%" alt="Lower Manhattan with extruded buildings, shadows and street names">
  <img src="Assets/readme-rome.avif" width="49%" alt="The Roman Forum from a tilted camera, with the points of interest">
</p>
<p align="center">
  <img src="Assets/readme-moscow-city.avif" width="49%" alt="The towers of Moscow City over the Third Ring Road">
  <img src="Assets/readme-kremlin.avif" width="49%" alt="The Kremlin wall and the Saviour Tower from the model archive">
</p>
<p align="center">
  <img src="Assets/readme-bolshoi.avif" width="49%" alt="The Bolshoi Theatre at street level, a 3D model standing in for the building">
  <img src="Assets/readme-paris-region.avif" width="49%" alt="Paris and its suburbs on the relief, with the route shields">
</p>
<p align="center">
  <img src="Assets/readme-san-francisco.avif" width="49%" alt="San Francisco's hills on the relief, toward the bay">
  <img src="Assets/readme-san-francisco-downtown.avif" width="49%" alt="Downtown San Francisco from above, with the points of interest">
</p>
<p align="center">
  <img src="Assets/readme-berlin-night.avif" width="49%" alt="Berlin Mitte in the dark palette">
  <img src="Assets/readme-avatars-shibuya.avif" width="49%" alt="Pins over Shibuya, making room for each other">
</p>
<p align="center">
  <img src="Assets/readme-scene-models-paris.avif" width="49%" alt="A 3D scene model by the Eiffel Tower">
  <img src="Assets/readme-avatars-globe.avif" width="49%" alt="Pins on the globe">
</p>

## Features

Built-in Protomaps vector tiles, your own tiles by address or from a PMTiles archive, a globe that unrolls into a flat map, terrain relief, map styling and colors, your own data as layers (GeoJSON zones, lines and points), Compose annotations, pins that make room for each other, a tile grid your users pick XYZ tiles on, 3D scene models (glTF, GLB and OBJ), 3D building models from a PMTiles model archive, tour video export, the whole look and every setting of the map in one style file.

## Documentation

The guides are on the website: **[immersivemap.dev/documentation](https://immersivemap.dev/documentation/)**.

## Map Data

The map draws OpenStreetMap data. Out of the box it works online: the map loads the tiles in view from a hosted copy of the whole planet, each tile at an address of its own that Cloudflare's cache keeps. I host it as a public source for this library, so that you can see the map right away. You are free to host the tiles yourself, wherever you like: by address, or as a single [PMTiles](https://docs.protomaps.com/pmtiles/) file with no tile server, on any storage that serves HTTP range requests (R2, S3, a CDN, your own server). The 3D building models come from a PMTiles archive of their own, and the globe's biomes ship inside the library.

## Quick Start

```kotlin
@Composable
fun MapScreen() {
    ImmersiveMap(ImmersiveMapStyleFile.day, Modifier.fillMaxSize())
}
```

## Installation

The library is not on Maven yet. Add the `immersivemap` module of this repository to your Gradle build.

## Requirements

- Android 10 (API 29) or newer
- A 64-bit device with Vulkan

## Attribution

The default map is built from open data, and three of its sources ask to be credited:

1. **OpenStreetMap**: the built-in vector tiles are OpenStreetMap data under ODbL, so "© OpenStreetMap" is required.
2. **RESOLVE Ecoregions 2017**: the biomes the engine paints under the land of the globe are under CC BY 4.0, so "Biomes © RESOLVE" is required while they are on screen.
3. **Mapterhorn**: the terrain the ground relief rises by is Mapterhorn's open elevation data, so "© Mapterhorn" is required while the relief is on screen.

The map's badge shows these credits on its own. The engine is MIT licensed, and its "Powered by ImmersiveMap" credit is not required.

## Contributing

ImmersiveMap is made and maintained by Artem Bobkin, as a single-maintainer project. Pull requests are accepted.

## License

ImmersiveMap Android is © Artem Bobkin, available under the MIT license. See [LICENSE](LICENSE).

## Support

Feel free to open an [issue](https://github.com/artembobkin/ImmersiveMapAndroid/issues/new) with a question, a bug or an idea. I am happy to help.
