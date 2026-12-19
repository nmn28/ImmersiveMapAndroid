// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.viewinterop.AndroidView
import io.github.artembobkin.immersivemap.engine.AttributionBadge
import io.github.artembobkin.immersivemap.engine.DebugPanel
import io.github.artembobkin.immersivemap.engine.FfiCameraSnapshot
import io.github.artembobkin.immersivemap.engine.FfiClusterInputPoint
import io.github.artembobkin.immersivemap.engine.FfiClusterOutput
import io.github.artembobkin.immersivemap.engine.FfiEndureCircle2D
import io.github.artembobkin.immersivemap.engine.FfiEndureDrapedRoute
import io.github.artembobkin.immersivemap.engine.FfiEndureEnvironment
import io.github.artembobkin.immersivemap.engine.FfiEndureInstance
import io.github.artembobkin.immersivemap.engine.FfiEndureKitBuildingPickSpan
import io.github.artembobkin.immersivemap.engine.FfiEndureMvtRouteHit
import io.github.artembobkin.immersivemap.engine.FfiEndureOverlayVolume
import io.github.artembobkin.immersivemap.engine.FfiEndurePickResult
import io.github.artembobkin.immersivemap.engine.FfiEndurePin2D
import io.github.artembobkin.immersivemap.engine.FfiEndurePolygon2D
import io.github.artembobkin.immersivemap.engine.FfiEndurePolyline2D
import io.github.artembobkin.immersivemap.engine.FfiEndureStylePreset
import io.github.artembobkin.immersivemap.engine.FfiEndureVector2DHit
import io.github.artembobkin.immersivemap.engine.FfiEndureWeather
import io.github.artembobkin.immersivemap.engine.FfiGeoPoint2
import io.github.artembobkin.immersivemap.engine.FfiSceneModelBounds
import io.github.artembobkin.immersivemap.engine.FfiScreenPoint
import io.github.artembobkin.immersivemap.engine.FfiTileCoord
import io.github.artembobkin.immersivemap.engine.parseImmkitV2DirectoryJson
import io.github.artembobkin.immersivemap.engine.parseImmkitV2HeaderJson
import kotlin.time.Duration

/**
 * What an app holds to command a map it shows with [ImmersiveMap]. A command
 * given before the map is on screen is kept and applied when it is.
 */
@Stable
class ImmersiveMapState internal constructor() {
    private class PendingSkinnedModel(
        val id: String,
        val glbBytes: ByteArray,
        var longitude: Double,
        var latitude: Double,
        var altitudeM: Float,
        var bearingDeg: Float,
        var scale: Float,
        var jointMatrices: FloatArray? = null,
        val onError: ((String) -> Unit)? = null,
    )

    private class PendingSceneModel(
        val id: Int,
        val glbBytes: ByteArray,
        var longitude: Double,
        var latitude: Double,
        var elevationM: Float,
        var bearingDeg: Float,
        var pitchDeg: Float,
        var rollDeg: Float,
        var scale: Float,
        var visible: Boolean,
        var jointMatrices: FloatArray? = null,
        val onError: ((String) -> Unit)? = null,
    )

    private class PendingBuildingTextures(
        val paletteRgba: ByteArray,
        val palWidth: Int,
        val palHeight: Int,
        val facadeRgba: ByteArray,
        val facWidth: Int,
        val facHeight: Int,
    )

    private class PendingBuildingTile(
        val key: String,
        val tileLat: Double,
        val tileLng: Double,
        val vertices: FloatArray,
        val opaqueIndices: IntArray,
        val contactIndices: IntArray,
        val byteBudgetBytes: Long,
        val buildingAnchors: FloatArray,
        val buildingSpans: List<FfiEndureKitBuildingPickSpan>,
        val onError: ((String) -> Unit)? = null,
    )

    private class PendingWaterTile(
        val key: String,
        val tileLat: Double,
        val tileLng: Double,
        val vertices: FloatArray,
        val indices: IntArray,
    )

    private class PendingInstancedMesh(
        val assetId: String,
        val vertices: FloatArray,
        val indices: IntArray,
        val textureRgba: ByteArray?,
        val texWidth: Int,
        val texHeight: Int,
    )

    private class PendingInstancedBatch(
        val batchKey: String,
        val assetId: String,
        val instances: List<FfiEndureInstance>,
    )

    private class PendingKitPalette(
        val paletteId: String,
        val rgba: ByteArray,
        val width: Int,
        val height: Int,
    )

    private class PendingKitModule(
        val moduleKey: String,
        val paletteId: String,
        val vertices: FloatArray,
        val stdIndices: IntArray,
        val nightIndices: IntArray,
    )

    private class PendingKitImmKitModule(
        val packName: String,
        val moduleId: String,
        val moduleKey: String,
        val paletteId: String,
    )

    private class PendingKitImmKitV2Chunk(
        val moduleKey: String,
        val paletteId: String,
        val vertexCount: Int,
        val stdIndexCount: Int,
        val nightIndexCount: Int,
        val codec: Int,
        val chunkBytes: ByteArray,
    )

    private class PendingKitTileInstances(
        val tileKey: String,
        val tileLat: Double,
        val tileLng: Double,
        val instances: FloatArray,
        val rangesJson: String,
        val buildingSpans: List<FfiEndureKitBuildingPickSpan>,
    )

    private data class PendingUserLocation2D(
        val lng: Double,
        val lat: Double,
        val accuracyM: Float,
        val headingDeg: Float?,
        val visible: Boolean,
    )

    private class PendingVectorLayer2D(
        var polygons: List<FfiEndurePolygon2D>? = null,
        var polylines: List<FfiEndurePolyline2D>? = null,
        var circles: List<FfiEndureCircle2D>? = null,
    )

    private data class PendingRasterOverlay(
        val id: String,
        val urlTemplate: String,
        val minZoom: Int,
        val maxZoom: Int,
        val opacity: Float,
        val fadeStartZoom: Float,
        val fadeEndZoom: Float,
        val visible: Boolean,
    )

    private data class PendingMvtRouteOverlay(
        val id: String,
        val urlTemplate: String,
        val sourceLayer: String,
        val minZoom: Int,
        val maxZoom: Int,
        val visible: Boolean,
        val filterActivityTypes: List<String>,
        val selectedRouteIds: List<String>,
    )

    private data class PendingFitBounds(
        val southLat: Double,
        val westLng: Double,
        val northLat: Double,
        val eastLng: Double,
        val padTop: Float,
        val padLeft: Float,
        val padBottom: Float,
        val padRight: Float,
        val maxZoom: Double,
        val durationSec: Double,
    )

    private var view: ImmersiveMapView? = null
    private var pendingCamera: DoubleArray? = null
    private var pendingFitBounds: PendingFitBounds? = null
    private var pendingLabelsEnabled: Boolean? = null
    private var pendingLabelLanguage: String? = null
    private var pendingTileAddresses: Pair<String, Int>? = null
    private var pendingTerrainSource: Pair<String, Int>? = null
    private var pendingGroundReliefEnabled: Boolean? = null
    private var pendingModelArchiveUrl: String? = null
    private var hasPendingModelArchive = false
    private var pendingLandmarkArchiveUrl: String? = null
    private var hasPendingLandmarkArchive = false
    private var pendingHiddenBuildingIds: List<Long>? = null
    private var pendingProceduralCoveredTiles: List<FfiTileCoord>? = null
    private var pendingShadowsEnabled: Boolean? = null
    private var pendingContinuousRendering: Boolean? = null
    private var pendingEndureEnvironment: FfiEndureEnvironment? = null
    private var pendingBuildingTextures: PendingBuildingTextures? = null
    private var pendingWeatherState: FfiEndureWeather? = null
    private var pendingDrapedRoutes: List<FfiEndureDrapedRoute>? = null
    private var pendingOverlayVolumes: List<FfiEndureOverlayVolume>? = null
    private var pendingHighlightedBuildingSeed: Float? = null
    @Volatile private var lastHighlightedBuildingSeed: Float = 0f
    private var pendingPaused: Boolean = false
    private var pendingGlobeEnabled: Boolean? = null
    private var pendingEndureStylePreset: FfiEndureStylePreset? = null
    private var pendingPins2d: List<FfiEndurePin2D>? = null
    private var pendingUserLocation2d: PendingUserLocation2D? = null
    private val pendingVectorLayers2d = LinkedHashMap<String, PendingVectorLayer2D>()
    private val pendingRasterOverlays = LinkedHashMap<String, PendingRasterOverlay>()
    private val pendingMvtRouteOverlays = LinkedHashMap<String, PendingMvtRouteOverlay>()
    private val pendingSkinnedModels = LinkedHashMap<String, PendingSkinnedModel>()
    private val pendingSceneModels = LinkedHashMap<Int, PendingSceneModel>()
    private val pendingBuildingTiles = LinkedHashMap<String, PendingBuildingTile>()
    private val pendingWaterTiles = LinkedHashMap<String, PendingWaterTile>()
    private val pendingInstancedMeshes = LinkedHashMap<String, PendingInstancedMesh>()
    private val pendingInstancedBatches = LinkedHashMap<String, PendingInstancedBatch>()
    private val pendingKitPalettes = LinkedHashMap<String, PendingKitPalette>()
    private var pendingKitMeshBudgetBytes: Long? = null
    private val pendingKitImmKitPacks = LinkedHashMap<String, ByteArray>()
    private val pendingKitImmKitModules = LinkedHashMap<String, PendingKitImmKitModule>()
    private val pendingKitImmKitV2Chunks = LinkedHashMap<String, PendingKitImmKitV2Chunk>()
    private val pendingKitModules = LinkedHashMap<String, PendingKitModule>()
    private val pendingKitTileInstances = LinkedHashMap<String, PendingKitTileInstances>()

    /** Whether a label command is kept: null is itself a command, leaving the labels to the file. */
    private var hasPendingLabelsEnabled = false
    private var hasPendingLabelLanguage = false

    /**
     * Called on the main thread whenever new 3D ground relief tiles finish loading
     * (when `engine.reliefRevision()` increases after a frame).
     */
    var onReliefLoaded: (() -> Unit)? = null

    /**
     * Called on the render thread right before each frame renders, with elapsed
     * seconds since engine creation.
     */
    @Volatile
    var onBeforeFrame: ((frameTimeSeconds: Double) -> Unit)? = null

    /**
     * Called on the main thread on a confirmed single tap with view pixel coordinates `(screenX, screenY)`.
     */
    var onTap: ((screenX: Float, screenY: Float) -> Unit)? = null

    /**
     * Called on the main thread on a long press with geographic `(lng, lat)` in degrees
     * and view pixel coordinates `(screenX, screenY)`.
     */
    var onLongPress: ((lng: Double, lat: Double, screenX: Float, screenY: Float) -> Unit)? = null

    /** Asks for a frame at the next vsync. */
    fun requestFrame() {
        view?.requestFrame()
    }

    /**
     * Enables or disables continuous vsync rendering even while no camera animation,
     * label fade, or dynamic Endure weather/water effect is active.
     */
    fun setContinuousRendering(enabled: Boolean) {
        val current = view
        if (current == null) {
            pendingContinuousRendering = enabled
        } else {
            current.continuousRendering = enabled
        }
    }

    /** Puts the camera at a latitude and longitude in degrees, the bearing and the pitch in radians. */
    fun setCameraPosition(latitude: Double, longitude: Double, zoom: Double, bearing: Double = 0.0, pitch: Double = 0.0) {
        val current = view
        if (current == null) {
            pendingFitBounds = null
            pendingCamera = doubleArrayOf(latitude, longitude, zoom, bearing, pitch)
        } else {
            current.setCameraPosition(latitude, longitude, zoom, bearing, pitch)
        }
    }

    /**
     * Starts a smooth camera flight to `(latitude, longitude)` in degrees, [zoom],
     * [bearing] (radians), [pitch] (radians), over [durationSec] seconds.
     */
    fun flyTo(
        latitude: Double,
        longitude: Double,
        zoom: Double,
        bearing: Double = 0.0,
        pitch: Double = 0.0,
        durationSec: Double = 1.0,
    ) {
        val current = view
        if (current == null) {
            pendingFitBounds = null
            pendingCamera = doubleArrayOf(latitude, longitude, zoom, bearing, pitch)
        } else {
            current.flyTo(latitude, longitude, zoom, bearing, pitch, durationSec)
        }
    }

    /**
     * Shows the labels, or hides them, over what the style file says: null
     * leaves it to the file. The map stays on screen while its tiles are
     * made again.
     */
    fun setLabelsEnabled(enabled: Boolean?) {
        val current = view
        if (current == null) {
            pendingLabelsEnabled = enabled
            hasPendingLabelsEnabled = true
        } else {
            current.setLabelsEnabled(enabled)
        }
    }

    /**
     * Writes the names in a language by its code (`"en"`, `"ru"`), over
     * what the style file says: null leaves it to the file, which names a
     * language or takes the device's.
     */
    fun setLabelLanguage(code: String?) {
        val current = view
        if (current == null) {
            pendingLabelLanguage = code
            hasPendingLabelLanguage = true
        } else {
            current.setLabelLanguage(code)
        }
    }

    /** Tilts the camera by an angle in radians. */
    fun tiltBy(radians: Double) {
        view?.tiltBy(radians)
    }

    /** Overrides the vector tile URL template (`{z}`, `{x}`, `{y}`) and its maximum zoom. */
    fun setTileAddresses(template: String, maxZoom: Int) {
        val current = view
        if (current == null) {
            pendingTileAddresses = template to maxZoom
        } else {
            current.setTileAddresses(template, maxZoom)
        }
    }

    /** Configures and enables a Terrarium terrain tile source (`{z}`, `{x}`, `{y}`) for 3D ground relief. */
    fun setTerrainSource(template: String, maxZoom: Int) {
        val current = view
        if (current == null) {
            pendingTerrainSource = template to maxZoom
            pendingGroundReliefEnabled = true
        } else {
            current.setTerrainSource(template, maxZoom)
        }
    }

    /** Enables or disables 3D ground relief rendering. */
    fun setGroundReliefEnabled(enabled: Boolean) {
        val current = view
        if (current == null) {
            pendingGroundReliefEnabled = enabled
        } else {
            current.setGroundReliefEnabled(enabled)
        }
    }

    /** Configures the PMTiles 3D model archive URL (HTTP(S) or `file://`), or null to disable. */
    fun setModelArchive(url: String?) {
        val current = view
        if (current == null) {
            pendingModelArchiveUrl = url
            hasPendingModelArchive = true
        } else {
            current.setModelArchive(url)
        }
    }

    /** Configures the dedicated PMTiles landmark horizon archive URL (HTTP(S) or `file://`), or null to disable. */
    fun setLandmarkArchive(url: String?) {
        val current = view
        if (current == null) {
            pendingLandmarkArchiveUrl = url
            hasPendingLandmarkArchive = true
        } else {
            current.setLandmarkArchive(url)
        }
    }

    /** Number of 3D model tiles drawn in the most recent frame. */
    fun modelTileDrawnCount(): Int = view?.modelTileDrawnCount() ?: 0

    /** Total Endure instanced prop/tree instances actively scheduled for drawing in the last frame. */
    fun endureDrawnInstancedPropCount(): Int = view?.endureDrawnInstancedPropCount() ?: 0

    /** Suppresses plain extruded buildings for the given OSM IDs (raw 44-bit or Protomaps feature IDs). */
    fun setHiddenBuildingIds(ids: List<Long>) {
        val current = view
        if (current == null) {
            pendingHiddenBuildingIds = ids.toList()
        } else {
            current.setHiddenBuildingIds(ids)
        }
    }

    /** Suppresses plain extruded buildings atomically for every `(z, x, y)` tile covered by procedural Endure buildings. */
    fun setProceduralCoveredTiles(tiles: List<FfiTileCoord>) {
        val current = view
        if (current == null) {
            pendingProceduralCoveredTiles = tiles.toList()
        } else {
            current.setProceduralCoveredTiles(tiles)
        }
    }

    /** Returns the sorted, deduplicated 44-bit OSM IDs currently replaced by drawn 3D model tiles. */
    fun modelArchiveReplacedOsmIds(): List<Long> = view?.modelArchiveReplacedOsmIds() ?: emptyList()

    /** Enables or disables directional shadow mapping. */
    fun setShadowsEnabled(enabled: Boolean) {
        val current = view
        if (current == null) {
            pendingShadowsEnabled = enabled
        } else {
            current.setShadowsEnabled(enabled)
        }
    }

    /** Whether directional shadow mapping is enabled. */
    fun shadowsEnabled(): Boolean = view?.shadowsEnabled() ?: (pendingShadowsEnabled ?: false)

    /** Bilinearly samples terrain elevation in metres at `(longitude, latitude)`. */
    fun elevation(longitude: Double, latitude: Double): Double? = view?.elevation(longitude, latitude)

    /** Registers or replaces a skinned GLB 3D scene model anchored at `(longitude, latitude, altitudeM)`. */
    fun setSkinnedModelFromGlb(
        id: String,
        glbBytes: ByteArray,
        longitude: Double,
        latitude: Double,
        altitudeM: Float,
        bearingDeg: Float,
        scale: Float,
        onError: ((String) -> Unit)? = null,
    ) {
        val current = view
        if (current == null) {
            pendingSkinnedModels[id] = PendingSkinnedModel(
                id = id,
                glbBytes = glbBytes.copyOf(),
                longitude = longitude,
                latitude = latitude,
                altitudeM = altitudeM,
                bearingDeg = bearingDeg,
                scale = scale,
                onError = onError,
            )
        } else {
            current.setSkinnedModelFromGlb(id, glbBytes, longitude, latitude, altitudeM, bearingDeg, scale, onError)
        }
    }

    /** Updates a registered skinned 3D model's placement and skeletal joint matrices (`16 * N` column-major floats). */
    fun updateSkinnedModelPose(
        id: String,
        longitude: Double,
        latitude: Double,
        altitudeM: Float,
        bearingDeg: Float,
        scale: Float,
        jointMatrices: FloatArray,
    ) {
        val current = view
        if (current == null) {
            pendingSkinnedModels[id]?.let { pending ->
                pending.longitude = longitude
                pending.latitude = latitude
                pending.altitudeM = altitudeM
                pending.bearingDeg = bearingDeg
                pending.scale = scale
                pending.jointMatrices = jointMatrices.copyOf()
            }
        } else {
            current.updateSkinnedModelPose(id, longitude, latitude, altitudeM, bearingDeg, scale, jointMatrices)
        }
    }

    /** Removes a registered skinned 3D scene model by ID. */
    fun removeSkinnedModel(id: String) {
        val current = view
        if (current == null) {
            pendingSkinnedModels.remove(id)
        } else {
            current.removeSkinnedModel(id)
        }
    }

    /** Registers or replaces a static or skinned GLB scene model by numeric [id]. */
    fun setSceneModelFromGlb(
        id: Int,
        glbBytes: ByteArray,
        longitude: Double,
        latitude: Double,
        elevationM: Float = 0f,
        bearingDeg: Float = 0f,
        pitchDeg: Float = 0f,
        rollDeg: Float = 0f,
        scale: Float = 1f,
        visible: Boolean = true,
        onError: ((String) -> Unit)? = null,
    ) {
        val current = view
        if (current == null) {
            pendingSceneModels[id] = PendingSceneModel(
                id = id,
                glbBytes = glbBytes.copyOf(),
                longitude = longitude,
                latitude = latitude,
                elevationM = elevationM,
                bearingDeg = bearingDeg,
                pitchDeg = pitchDeg,
                rollDeg = rollDeg,
                scale = scale,
                visible = visible,
                onError = onError,
            )
        } else {
            current.setSceneModelFromGlb(
                id,
                glbBytes,
                longitude,
                latitude,
                elevationM,
                bearingDeg,
                pitchDeg,
                rollDeg,
                scale,
                visible,
                onError,
            )
        }
    }

    /** Updates a numeric-ID static or skinned scene model's pose, visibility, and optional joint matrices. */
    fun updateSceneModel(
        id: Int,
        longitude: Double,
        latitude: Double,
        elevationM: Float = 0f,
        bearingDeg: Float = 0f,
        pitchDeg: Float = 0f,
        rollDeg: Float = 0f,
        scale: Float = 1f,
        visible: Boolean = true,
        jointMatrices: FloatArray? = null,
    ) {
        val current = view
        if (current == null) {
            pendingSceneModels[id]?.let { pending ->
                pending.longitude = longitude
                pending.latitude = latitude
                pending.elevationM = elevationM
                pending.bearingDeg = bearingDeg
                pending.pitchDeg = pitchDeg
                pending.rollDeg = rollDeg
                pending.scale = scale
                pending.visible = visible
                if (jointMatrices != null) pending.jointMatrices = jointMatrices.copyOf()
            }
        } else {
            current.updateSceneModel(
                id,
                longitude,
                latitude,
                elevationM,
                bearingDeg,
                pitchDeg,
                rollDeg,
                scale,
                visible,
                jointMatrices,
            )
        }
    }

    /** Toggles visibility of a numeric-ID scene model. */
    fun setSceneModelVisible(id: Int, visible: Boolean) {
        val current = view
        if (current == null) {
            pendingSceneModels[id]?.visible = visible
        } else {
            current.setSceneModelVisible(id, visible)
        }
    }

    /** Removes a numeric-ID scene model. */
    fun removeSceneModel(id: Int) {
        val current = view
        if (current == null) {
            pendingSceneModels.remove(id)
        } else {
            current.removeSceneModel(id)
        }
    }

    /** Returns the local scene-space AABB in glTF metres for a loaded numeric-ID scene model. */
    fun sceneModelLocalBounds(id: Int): FfiSceneModelBounds? =
        view?.sceneModelLocalBounds(id)

    /** Returns the local scene-space AABB in glTF metres for a loaded numeric-ID scene model. */
    fun sceneModelLocalBounds(id: Long): FfiSceneModelBounds? =
        view?.sceneModelLocalBounds(id)

    // ---- Endure World (T1-T7) ----

    /** Updates the Endure environment uniform. */
    fun setEndureEnvironment(env: FfiEndureEnvironment) {
        val current = view
        if (current == null) {
            pendingEndureEnvironment = env.copy()
        } else {
            current.setEndureEnvironment(env)
        }
    }

    /** Uploads the procedural building palette texture and facade atlas v2 texture (RGBA8). */
    fun setProceduralBuildingTextures(
        paletteRgba: ByteArray,
        palWidth: Int,
        palHeight: Int,
        facadeRgba: ByteArray,
        facWidth: Int,
        facHeight: Int,
    ) {
        val current = view
        if (current == null) {
            pendingBuildingTextures = PendingBuildingTextures(
                paletteRgba = paletteRgba.copyOf(),
                palWidth = palWidth,
                palHeight = palHeight,
                facadeRgba = facadeRgba.copyOf(),
                facWidth = facWidth,
                facHeight = facHeight,
            )
        } else {
            current.setProceduralBuildingTextures(paletteRgba, palWidth, palHeight, facadeRgba, facWidth, facHeight)
        }
    }

    /** Uploads or replaces a strict v2 14-float procedural building tile and enforces [byteBudgetBytes] via LRU eviction. */
    fun upsertProceduralBuildingTile(
        key: String,
        tileLat: Double,
        tileLng: Double,
        vertices: FloatArray,
        opaqueIndices: IntArray,
        contactIndices: IntArray = IntArray(0),
        byteBudgetBytes: Long = 128L * 1024L * 1024L,
        buildingAnchors: FloatArray = FloatArray(0),
        buildingSpans: List<FfiEndureKitBuildingPickSpan> = emptyList(),
        onError: ((String) -> Unit)? = null,
    ) {
        val current = view
        if (current == null) {
            pendingBuildingTiles[key] = PendingBuildingTile(
                key = key,
                tileLat = tileLat,
                tileLng = tileLng,
                vertices = vertices.copyOf(),
                opaqueIndices = opaqueIndices.copyOf(),
                contactIndices = contactIndices.copyOf(),
                byteBudgetBytes = byteBudgetBytes,
                buildingAnchors = buildingAnchors.copyOf(),
                buildingSpans = buildingSpans.toList(),
                onError = onError,
            )
        } else {
            current.upsertProceduralBuildingTile(
                key,
                tileLat,
                tileLng,
                vertices,
                opaqueIndices,
                contactIndices,
                byteBudgetBytes,
                buildingAnchors,
                buildingSpans,
                onError,
            )
        }
    }

    /** Removes a procedural building tile by key. */
    fun removeProceduralBuildingTile(key: String) {
        val current = view
        if (current == null) {
            pendingBuildingTiles.remove(key)
        } else {
            current.removeProceduralBuildingTile(key)
        }
    }

    /** Uploads or replaces a ground water tile. */
    fun upsertGroundWaterTile(
        key: String,
        tileLat: Double,
        tileLng: Double,
        vertices: FloatArray,
        indices: IntArray,
    ) {
        val current = view
        if (current == null) {
            pendingWaterTiles[key] = PendingWaterTile(
                key = key,
                tileLat = tileLat,
                tileLng = tileLng,
                vertices = vertices.copyOf(),
                indices = indices.copyOf(),
            )
        } else {
            current.upsertGroundWaterTile(key, tileLat, tileLng, vertices, indices)
        }
    }

    /** Removes a ground water tile by key. */
    fun removeGroundWaterTile(key: String) {
        val current = view
        if (current == null) {
            pendingWaterTiles.remove(key)
        } else {
            current.removeGroundWaterTile(key)
        }
    }

    /** Registers an instanced mesh asset for T1 kits & T3 props. */
    fun registerInstancedMesh(
        assetId: String,
        vertices: FloatArray,
        indices: IntArray,
        textureRgba: ByteArray? = null,
        texWidth: Int = 0,
        texHeight: Int = 0,
    ) {
        val current = view
        if (current == null) {
            pendingInstancedMeshes[assetId] = PendingInstancedMesh(
                assetId = assetId,
                vertices = vertices.copyOf(),
                indices = indices.copyOf(),
                textureRgba = textureRgba?.copyOf(),
                texWidth = texWidth,
                texHeight = texHeight,
            )
        } else {
            current.registerInstancedMesh(assetId, vertices, indices, textureRgba, texWidth, texHeight)
        }
    }

    /** Sets or replaces an instanced placement batch for [assetId]. */
    fun setInstancedBatch(
        batchKey: String,
        assetId: String,
        instances: List<FfiEndureInstance>,
    ) {
        val current = view
        if (current == null) {
            pendingInstancedBatches[batchKey] = PendingInstancedBatch(batchKey, assetId, instances.toList())
        } else {
            current.setInstancedBatch(batchKey, assetId, instances)
        }
    }

    /** Removes an instanced placement batch by key. */
    fun removeInstancedBatch(batchKey: String) {
        val current = view
        if (current == null) {
            pendingInstancedBatches.remove(batchKey)
        } else {
            current.removeInstancedBatch(batchKey)
        }
    }

    // ---- Tree-Pattern Pack-Building Kit Instancing ----

    /** Uploads or replaces a shared sRGB pack palette texture referenced by pack-building kit modules. */
    fun setKitPaletteRgba(paletteId: String, rgba: ByteArray, width: Int, height: Int) {
        val current = view
        if (current == null) {
            pendingKitPalettes[paletteId] = PendingKitPalette(
                paletteId = paletteId,
                rgba = rgba.copyOf(),
                width = width,
                height = height,
            )
        } else {
            current.setKitPaletteRgba(paletteId, rgba, width, height)
        }
    }

    /** Lazily registers or replaces a pack-building kit module mesh (`pos3 + normal3 + uv2`). */
    fun registerKitModule(
        moduleKey: String,
        paletteId: String,
        vertices: FloatArray,
        stdIndices: IntArray,
        nightIndices: IntArray = IntArray(0),
    ) {
        val current = view
        if (current == null) {
            pendingKitImmKitModules.remove(moduleKey)
            pendingKitImmKitV2Chunks.remove(moduleKey)
            pendingKitModules[moduleKey] = PendingKitModule(
                moduleKey = moduleKey,
                paletteId = paletteId,
                vertices = vertices.copyOf(),
                stdIndices = stdIndices.copyOf(),
                nightIndices = nightIndices.copyOf(),
            )
        } else {
            current.registerKitModule(moduleKey, paletteId, vertices, stdIndices, nightIndices)
        }
    }

    /** Returns `true` if [moduleKey] is currently cached on the GPU (or queued for upload). */
    fun hasKitModule(moduleKey: String): Boolean =
        view?.hasKitModule(moduleKey)
            ?: (
                pendingKitModules.containsKey(moduleKey) ||
                    pendingKitImmKitModules.containsKey(moduleKey) ||
                    pendingKitImmKitV2Chunks.containsKey(moduleKey)
                )

    /** Validates and retains a raw `.immkit` v1 binary pack in CPU memory without uploading unused geometry. */
    fun loadKitPackImmKit(packName: String, bytes: ByteArray): Int {
        val current = view
        return if (current == null) {
            val copy = bytes.copyOf()
            val count = parseImmKitHeaderModuleCount(copy)
            if (count > 0) pendingKitImmKitPacks[packName] = copy
            count
        } else {
            current.loadKitPackImmKit(packName, bytes)
        }
    }

    /** Returns `true` if the `.immkit` pack [packName] is currently loaded (or queued for load). */
    fun hasKitPackImmKit(packName: String): Boolean =
        view?.hasKitPackImmKit(packName) ?: pendingKitImmKitPacks.containsKey(packName)

    /** Uploads one module from a loaded `.immkit` pack directly into GPU buffers. */
    fun registerKitModuleFromImmKit(
        packName: String,
        moduleId: String,
        moduleKey: String,
        paletteId: String,
    ): Boolean {
        val current = view
        return if (current == null) {
            if (pendingKitImmKitPacks.containsKey(packName)) {
                pendingKitModules.remove(moduleKey)
                pendingKitImmKitV2Chunks.remove(moduleKey)
                pendingKitImmKitModules[moduleKey] = PendingKitImmKitModule(
                    packName = packName,
                    moduleId = moduleId,
                    moduleKey = moduleKey,
                    paletteId = paletteId,
                )
                true
            } else {
                false
            }
        } else {
            current.registerKitModuleFromImmKit(packName, moduleId, moduleKey, paletteId)
        }
    }

    /** Releases the retained `.immkit` pack bytes for [packName] from CPU memory. */
    fun unloadKitPackImmKit(packName: String) {
        val current = view
        if (current == null) {
            pendingKitImmKitPacks.remove(packName)
            pendingKitImmKitModules.entries.removeAll { it.value.packName == packName }
        } else {
            current.unloadKitPackImmKit(packName)
        }
    }

    /** Parses the 32-byte IMKT v2 header and returns lightweight camelCase JSON metadata, or `""` on error. */
    fun parseImmKitV2HeaderJson(bytes: ByteArray): String = parseImmkitV2HeaderJson(bytes)

    /** Parses the IMKT v2 directory block from a prefix slice and returns lightweight camelCase JSON metadata, or `""` on error. */
    fun parseImmKitV2DirectoryJson(bytes: ByteArray): String = parseImmkitV2DirectoryJson(bytes)

    /** Decodes a single IMKT v2 module chunk (raw or RFC 1951 deflate-raw) and uploads its GPU buffers. */
    fun registerKitModuleImmKitV2Chunk(
        moduleKey: String,
        paletteId: String,
        vertexCount: Int,
        stdIndexCount: Int,
        nightIndexCount: Int,
        codec: Int,
        chunkBytes: ByteArray,
    ): Boolean {
        if (vertexCount <= 0 || chunkBytes.isEmpty()) return false
        val current = view
        return if (current == null) {
            pendingKitModules.remove(moduleKey)
            pendingKitImmKitModules.remove(moduleKey)
            pendingKitImmKitV2Chunks[moduleKey] = PendingKitImmKitV2Chunk(
                moduleKey = moduleKey,
                paletteId = paletteId,
                vertexCount = vertexCount,
                stdIndexCount = stdIndexCount,
                nightIndexCount = nightIndexCount,
                codec = codec,
                chunkBytes = chunkBytes.copyOf(),
            )
            true
        } else {
            current.registerKitModuleImmKitV2Chunk(
                moduleKey,
                paletteId,
                vertexCount,
                stdIndexCount,
                nightIndexCount,
                codec,
                chunkBytes,
            )
        }
    }

    /** Configures the LRU GPU memory cap for cached pack-building kit module meshes. */
    fun setKitMeshBudgetBytes(budgetBytes: Long) {
        val current = view
        if (current == null) {
            pendingKitMeshBudgetBytes = budgetBytes
        } else {
            current.setKitMeshBudgetBytes(budgetBytes)
        }
    }

    /** Uploads or replaces a single tile's pack-building kit instances and optional per-building pick spans. */
    fun upsertKitTileInstances(
        tileKey: String,
        tileLat: Double,
        tileLng: Double,
        instances: FloatArray,
        rangesJson: String,
        buildingSpans: List<FfiEndureKitBuildingPickSpan> = emptyList(),
    ) {
        val current = view
        if (current == null) {
            pendingKitTileInstances[tileKey] = PendingKitTileInstances(
                tileKey = tileKey,
                tileLat = tileLat,
                tileLng = tileLng,
                instances = instances.copyOf(),
                rangesJson = rangesJson,
                buildingSpans = buildingSpans.toList(),
            )
        } else {
            current.upsertKitTileInstances(tileKey, tileLat, tileLng, instances, rangesJson, buildingSpans)
        }
    }

    /** Removes a single tile's pack-building kit instance buffer by key. */
    fun removeKitTileInstances(tileKey: String) {
        val current = view
        if (current == null) {
            pendingKitTileInstances.remove(tileKey)
        } else {
            current.removeKitTileInstances(tileKey)
        }
    }

    /** Clears all per-tile pack-building kit instance buffers. */
    fun clearKitTileInstances() {
        val current = view
        if (current == null) {
            pendingKitTileInstances.clear()
        } else {
            current.clearKitTileInstances()
        }
    }

    /** Registers per-building kit pick spans for nearest-hit ray picking. */
    fun upsertKitPickSpans(key: String, tileLat: Double, tileLng: Double, buildingSpans: List<EndureBuildingPickSpan>) {
        view?.upsertKitPickSpans(key, tileLat, tileLng, buildingSpans)
    }

    /** Removes kit pick spans for a tile. */
    fun removeKitPickSpans(key: String) {
        view?.removeKitPickSpans(key)
    }

    /** Resident GPU memory used exclusively by procedural building and ground water tiles (bytes). */
    fun getBuildingAndWaterGpuBytes(): Long = view?.getBuildingAndWaterGpuBytes() ?: 0L

    /** Separate-category resident GPU memory stats across Endure world & 2D subsystems as camelCase JSON. */
    fun getEndureGpuStatsJson(): String = view?.getEndureGpuStatsJson() ?: "{}"

    /** Updates volumetric precipitation, clouds, and lightning bolt state. */
    fun setWeatherState(weather: FfiEndureWeather) {
        val current = view
        if (current == null) {
            pendingWeatherState = weather.copy()
        } else {
            current.setWeatherState(weather)
        }
    }

    /** Sets terrain-draped 3D route ribbons. */
    fun setDrapedRoutes(routes: List<FfiEndureDrapedRoute>) {
        val current = view
        if (current == null) {
            pendingDrapedRoutes = routes.toList()
        } else {
            current.setDrapedRoutes(routes)
        }
    }

    /** Sets 3D extruded hazard/AQI/smoke overlay volumes. */
    fun setOverlayVolumes(volumes: List<FfiEndureOverlayVolume>) {
        val current = view
        if (current == null) {
            pendingOverlayVolumes = volumes.toList()
        } else {
            current.setOverlayVolumes(volumes)
        }
    }

    /** Nearest-hit ray pick at device pixel coordinates `(screenX, screenY)`. */
    fun pick(screenX: Float, screenY: Float): FfiEndurePickResult? = view?.pick(screenX, screenY)

    /** Last highlighted procedural building seed applied via [setHighlightedBuildingSeed] (`0f` = none). */
    val highlightedBuildingSeed: Float
        get() = lastHighlightedBuildingSeed

    /** Sets the highlighted procedural building seed (`0f` clears highlight). */
    fun setHighlightedBuildingSeed(seed: Float) {
        lastHighlightedBuildingSeed = seed
        val current = view
        if (current == null) {
            pendingHighlightedBuildingSeed = seed
        } else {
            current.setHighlightedBuildingSeed(seed)
        }
    }

    /** Pauses rendering immediately and detaches the Vulkan window so ZERO GPU submissions occur while paused. */
    fun onPause() {
        pendingPaused = true
        view?.onPause()
    }

    /** Resumes rendering, re-attaches the Vulkan window, and requests a fresh frame. */
    fun onResume() {
        pendingPaused = false
        view?.onResume()
    }

    /** Total GPU memory currently used by the Endure world subsystem (bytes). */
    fun endureGpuBytes(): Long = view?.endureGpuBytes() ?: 0L

    /** Releases all dynamic Endure GPU resources. */
    fun clearEndureResources() {
        view?.clearEndureResources()
    }

    /** Returns true when dynamic weather, water, wind sway, active routes, or label fades require continuous redraws. */
    fun needsContinuousRedraw(): Boolean = view?.needsContinuousRedraw() ?: false

    /** Returns true when ambient animated effects (water, clouds, wind, routes, location pulse) exist. */
    fun hasAmbientAnimation(): Boolean = view?.hasAmbientAnimation() ?: false

    /** Total GPU frames rendered on this engine instance. */
    fun frameCount(): Long = view?.frameCount() ?: 0L

    /** Current 3-tier render-on-demand pacing state. */
    fun renderTier(): ImmersiveMapView.RenderDemandTier =
        view?.renderTier() ?: ImmersiveMapView.RenderDemandTier.PAUSED

    /** Whether a live Vulkan window surface is currently attached to the engine. */
    fun isSurfaceAttached(): Boolean = view?.isSurfaceAttached() ?: false

    /** Returns the active GPU backend identifier (`"vulkan"`), or `""` before engine init. */
    fun backendName(): String = view?.backendName() ?: ""

    // ---- Phase 3B: 2D GPU Pins, Clustering, User Location, App Vector Layers, Raster & MVT Overlays, Camera & Presets ----

    /** Replaces the active set of GPU-rendered 2D screen-space pins & clusters. */
    fun setPins2d(pins: List<FfiEndurePin2D>) {
        val current = view
        if (current == null) {
            pendingPins2d = pins.toList()
        } else {
            current.setPins2d(pins)
        }
    }

    /** Clusters geographic points deterministically using Mercator pixel-grid greedy clustering. */
    fun clusterPoints2d(
        points: List<FfiClusterInputPoint>,
        zoom: Double,
        radiusPx: Double = 50.0,
        maxZoom: Double = 14.0,
    ): List<FfiClusterOutput> =
        view?.clusterPoints2d(points, zoom, radiusPx, maxZoom) ?: emptyList()

    /** Hit-tests GPU 2D pins at `(screenX, screenY)` in device pixels. */
    fun pickPin2d(screenX: Float, screenY: Float): FfiEndurePin2D? =
        view?.pickPin2d(screenX, screenY)

    /** Updates the live user-location blue dot, pulsing accuracy ring, and compass heading cone. */
    fun setUserLocation(
        lng: Double,
        lat: Double,
        accuracyM: Float,
        headingDeg: Float? = null,
        visible: Boolean = true,
    ) {
        val current = view
        if (current == null) {
            pendingUserLocation2d = PendingUserLocation2D(lng, lat, accuracyM, headingDeg, visible)
        } else {
            current.setUserLocation(lng, lat, accuracyM, headingDeg, visible)
        }
    }

    /** Sets GeoJSON polygons (exterior + holes) for [layerId]. */
    fun setGeojsonPolygons2d(layerId: String, polygons: List<FfiEndurePolygon2D>) {
        val current = view
        if (current == null) {
            pendingVectorLayers2d.getOrPut(layerId) { PendingVectorLayer2D() }.polygons = polygons.toList()
        } else {
            current.setGeojsonPolygons2d(layerId, polygons)
        }
    }

    /** Sets mitered 2D polylines (with optional casing) for [layerId]. */
    fun setPolylines2d(layerId: String, polylines: List<FfiEndurePolyline2D>) {
        val current = view
        if (current == null) {
            pendingVectorLayers2d.getOrPut(layerId) { PendingVectorLayer2D() }.polylines = polylines.toList()
        } else {
            current.setPolylines2d(layerId, polylines)
        }
    }

    /** Sets 2D circles/discs (screen-pixel or ground-metre radius) for [layerId]. */
    fun setCircles2d(layerId: String, circles: List<FfiEndureCircle2D>) {
        val current = view
        if (current == null) {
            pendingVectorLayers2d.getOrPut(layerId) { PendingVectorLayer2D() }.circles = circles.toList()
        } else {
            current.setCircles2d(layerId, circles)
        }
    }

    /** Removes a 2D vector overlay layer by ID. */
    fun removeVectorLayer2d(layerId: String) {
        val current = view
        if (current == null) {
            pendingVectorLayers2d.remove(layerId)
        } else {
            current.removeVectorLayer2d(layerId)
        }
    }

    /** Hit-tests 2D app vector layers (circles -> polylines -> polygons) at `(screenX, screenY)`. */
    fun pickVectorLayer2d(
        screenX: Float,
        screenY: Float,
        radiusPx: Float = 22f,
    ): FfiEndureVector2DHit? =
        view?.pickVectorLayer2d(screenX, screenY, radiusPx)

    /** Configures or updates an external `{z}/{x}/{y}` raster tile overlay. */
    fun setRasterOverlay(
        id: String,
        urlTemplate: String,
        minZoom: Int,
        maxZoom: Int,
        opacity: Float = 1f,
        fadeStartZoom: Float = 0f,
        fadeEndZoom: Float = 0f,
        visible: Boolean = true,
    ) {
        val current = view
        if (current == null) {
            pendingRasterOverlays[id] = PendingRasterOverlay(
                id = id,
                urlTemplate = urlTemplate,
                minZoom = minZoom,
                maxZoom = maxZoom,
                opacity = opacity,
                fadeStartZoom = fadeStartZoom,
                fadeEndZoom = fadeEndZoom,
                visible = visible,
            )
        } else {
            current.setRasterOverlay(
                id,
                urlTemplate,
                minZoom,
                maxZoom,
                opacity,
                fadeStartZoom,
                fadeEndZoom,
                visible,
            )
        }
    }

    /** Removes an external raster tile overlay and releases its cached GPU tiles. */
    fun removeRasterOverlay(id: String) {
        val current = view
        if (current == null) {
            pendingRasterOverlays.remove(id)
        } else {
            current.removeRasterOverlay(id)
        }
    }

    /** Uploads a decoded RGBA8 tile directly into an external raster tile overlay. */
    fun upsertRasterOverlayTileRgba(
        overlayId: String,
        z: Int,
        x: Int,
        y: Int,
        width: Int,
        height: Int,
        rgba: ByteArray,
    ) {
        view?.upsertRasterOverlayTileRgba(overlayId, z, x, y, width, height, rgba)
    }

    /** Configures or updates a secondary MVT route vector tile overlay. */
    fun setMvtRouteOverlay(
        id: String,
        urlTemplate: String,
        sourceLayer: String,
        minZoom: Int,
        maxZoom: Int,
        visible: Boolean = true,
        filterActivityTypes: List<String> = emptyList(),
        selectedRouteIds: List<String> = emptyList(),
    ) {
        val current = view
        if (current == null) {
            pendingMvtRouteOverlays[id] = PendingMvtRouteOverlay(
                id = id,
                urlTemplate = urlTemplate,
                sourceLayer = sourceLayer,
                minZoom = minZoom,
                maxZoom = maxZoom,
                visible = visible,
                filterActivityTypes = filterActivityTypes.toList(),
                selectedRouteIds = selectedRouteIds.toList(),
            )
        } else {
            current.setMvtRouteOverlay(
                id,
                urlTemplate,
                sourceLayer,
                minZoom,
                maxZoom,
                visible,
                filterActivityTypes,
                selectedRouteIds,
            )
        }
    }

    /** Clears cached tiles for an MVT route overlay so it re-fetches fresh tiles on next frame. */
    fun refreshMvtRouteOverlay(id: String) {
        view?.refreshMvtRouteOverlay(id)
    }

    /** Removes a secondary MVT route overlay by ID. */
    fun removeMvtRouteOverlay(id: String) {
        val current = view
        if (current == null) {
            pendingMvtRouteOverlays.remove(id)
        } else {
            current.removeMvtRouteOverlay(id)
        }
    }

    /** Tap hit-tests secondary MVT routes within [radiusPx] (device pixels). */
    fun pickMvtRoutes(
        screenX: Float,
        screenY: Float,
        radiusPx: Float = 22f,
    ): List<FfiEndureMvtRouteHit> =
        view?.pickMvtRoutes(screenX, screenY, radiusPx) ?: emptyList()

    /** Returns the current camera snapshot `(latitude, longitude, zoom, bearing, pitch)`, or null before init. */
    fun cameraStateSnapshot(): FfiCameraSnapshot? = view?.cameraStateSnapshot()

    /** Smoothly flies (or snaps when [durationSec] <= 0) to frame the geographic bounding box within the padded viewport. */
    fun fitBounds(
        southLat: Double,
        westLng: Double,
        northLat: Double,
        eastLng: Double,
        padTop: Float = 0f,
        padLeft: Float = 0f,
        padBottom: Float = 0f,
        padRight: Float = 0f,
        maxZoom: Double = 18.0,
        durationSec: Double = 0.6,
    ) {
        val current = view
        if (current == null) {
            pendingCamera = null
            pendingFitBounds = PendingFitBounds(
                southLat = southLat,
                westLng = westLng,
                northLat = northLat,
                eastLng = eastLng,
                padTop = padTop,
                padLeft = padLeft,
                padBottom = padBottom,
                padRight = padRight,
                maxZoom = maxZoom,
                durationSec = durationSec,
            )
        } else {
            current.fitBounds(
                southLat,
                westLng,
                northLat,
                eastLng,
                padTop,
                padLeft,
                padBottom,
                padRight,
                maxZoom,
                durationSec,
            )
        }
    }

    /** Projects geographic `(lng, lat)` in degrees to device screen pixels `(x, y)`. */
    fun projectCoordinate(lng: Double, lat: Double): FfiScreenPoint? =
        view?.projectCoordinate(lng, lat)

    /** Projects geographic `(lng, lat)` in degrees at [altitudeMeters] above local ground to device screen pixels `(x, y)`. */
    fun projectCoordinateAtAltitude(lng: Double, lat: Double, altitudeMeters: Double): FfiScreenPoint? =
        view?.projectCoordinateAtAltitude(lng, lat, altitudeMeters)

    /** Unprojects device screen pixels `(screenX, screenY)` back to geographic `(lng, lat)` in degrees. */
    fun unprojectPoint(screenX: Float, screenY: Float): FfiGeoPoint2? =
        view?.unprojectPoint(screenX, screenY)

    /** Enables or disables the automatic low-zoom 3D globe presentation. */
    fun setGlobeEnabled(enabled: Boolean) {
        val current = view
        if (current == null) {
            pendingGlobeEnabled = enabled
        } else {
            current.setGlobeEnabled(enabled)
        }
    }

    /** Hot-swaps the active map style, scene colors, and label visibility to a built-in Endure preset. */
    fun setEndureStylePreset(preset: FfiEndureStylePreset) {
        val current = view
        if (current == null) {
            pendingEndureStylePreset = preset
        } else {
            current.setEndureStylePreset(preset)
        }
    }

    internal fun attach(view: ImmersiveMapView) {
        this.view = view
        if (pendingPaused) {
            view.onPause()
        } else {
            view.onResume()
        }
        pendingContinuousRendering?.let { view.continuousRendering = it }
        pendingContinuousRendering = null
        pendingTileAddresses?.let { (template, maxZoom) -> view.setTileAddresses(template, maxZoom) }
        pendingTileAddresses = null
        val terrain = pendingTerrainSource
        pendingTerrainSource = null
        terrain?.let { (template, maxZoom) -> view.setTerrainSource(template, maxZoom) }
        val reliefEnabled = pendingGroundReliefEnabled
        pendingGroundReliefEnabled = null
        if (reliefEnabled != null && (terrain == null || !reliefEnabled)) {
            view.setGroundReliefEnabled(reliefEnabled)
        }
        if (hasPendingModelArchive) {
            view.setModelArchive(pendingModelArchiveUrl)
            hasPendingModelArchive = false
            pendingModelArchiveUrl = null
        }
        if (hasPendingLandmarkArchive) {
            view.setLandmarkArchive(pendingLandmarkArchiveUrl)
            hasPendingLandmarkArchive = false
            pendingLandmarkArchiveUrl = null
        }
        pendingHiddenBuildingIds?.let { view.setHiddenBuildingIds(it) }
        pendingHiddenBuildingIds = null
        pendingProceduralCoveredTiles?.let { view.setProceduralCoveredTiles(it) }
        pendingProceduralCoveredTiles = null
        pendingShadowsEnabled?.let { view.setShadowsEnabled(it) }
        pendingShadowsEnabled = null
        pendingEndureEnvironment?.let { view.setEndureEnvironment(it) }
        pendingEndureEnvironment = null
        pendingBuildingTextures?.let { tex ->
            view.setProceduralBuildingTextures(
                tex.paletteRgba,
                tex.palWidth,
                tex.palHeight,
                tex.facadeRgba,
                tex.facWidth,
                tex.facHeight,
            )
        }
        pendingBuildingTextures = null
        pendingWeatherState?.let { view.setWeatherState(it) }
        pendingWeatherState = null
        pendingDrapedRoutes?.let { view.setDrapedRoutes(it) }
        pendingDrapedRoutes = null
        pendingOverlayVolumes?.let { view.setOverlayVolumes(it) }
        pendingOverlayVolumes = null
        pendingHighlightedBuildingSeed?.let { view.setHighlightedBuildingSeed(it) }
        pendingHighlightedBuildingSeed = null
        pendingGlobeEnabled?.let { view.setGlobeEnabled(it) }
        pendingGlobeEnabled = null
        pendingEndureStylePreset?.let { view.setEndureStylePreset(it) }
        pendingEndureStylePreset = null
        pendingPins2d?.let { view.setPins2d(it) }
        pendingPins2d = null
        pendingUserLocation2d?.let { u ->
            view.setUserLocation(u.lng, u.lat, u.accuracyM, u.headingDeg, u.visible)
        }
        pendingUserLocation2d = null
        if (pendingVectorLayers2d.isNotEmpty()) {
            val layers = pendingVectorLayers2d.entries.toList()
            pendingVectorLayers2d.clear()
            for ((layerId, layer) in layers) {
                layer.polygons?.let { view.setGeojsonPolygons2d(layerId, it) }
                layer.polylines?.let { view.setPolylines2d(layerId, it) }
                layer.circles?.let { view.setCircles2d(layerId, it) }
            }
        }
        if (pendingRasterOverlays.isNotEmpty()) {
            val overlays = pendingRasterOverlays.values.toList()
            pendingRasterOverlays.clear()
            for (overlay in overlays) {
                view.setRasterOverlay(
                    overlay.id,
                    overlay.urlTemplate,
                    overlay.minZoom,
                    overlay.maxZoom,
                    overlay.opacity,
                    overlay.fadeStartZoom,
                    overlay.fadeEndZoom,
                    overlay.visible,
                )
            }
        }
        if (pendingMvtRouteOverlays.isNotEmpty()) {
            val overlays = pendingMvtRouteOverlays.values.toList()
            pendingMvtRouteOverlays.clear()
            for (overlay in overlays) {
                view.setMvtRouteOverlay(
                    overlay.id,
                    overlay.urlTemplate,
                    overlay.sourceLayer,
                    overlay.minZoom,
                    overlay.maxZoom,
                    overlay.visible,
                    overlay.filterActivityTypes,
                    overlay.selectedRouteIds,
                )
            }
        }
        pendingCamera?.let { view.setCameraPosition(it[0], it[1], it[2], it[3], it[4]) }
        pendingCamera = null
        pendingFitBounds?.let { b ->
            view.fitBounds(
                b.southLat,
                b.westLng,
                b.northLat,
                b.eastLng,
                b.padTop,
                b.padLeft,
                b.padBottom,
                b.padRight,
                b.maxZoom,
                b.durationSec,
            )
        }
        pendingFitBounds = null
        if (hasPendingLabelsEnabled) view.setLabelsEnabled(pendingLabelsEnabled)
        hasPendingLabelsEnabled = false
        pendingLabelsEnabled = null
        if (hasPendingLabelLanguage) view.setLabelLanguage(pendingLabelLanguage)
        hasPendingLabelLanguage = false
        pendingLabelLanguage = null
        if (pendingSkinnedModels.isNotEmpty()) {
            val models = pendingSkinnedModels.values.toList()
            pendingSkinnedModels.clear()
            for (model in models) {
                view.setSkinnedModelFromGlb(
                    model.id,
                    model.glbBytes,
                    model.longitude,
                    model.latitude,
                    model.altitudeM,
                    model.bearingDeg,
                    model.scale,
                    model.onError,
                )
                model.jointMatrices?.let { matrices ->
                    view.updateSkinnedModelPose(
                        model.id,
                        model.longitude,
                        model.latitude,
                        model.altitudeM,
                        model.bearingDeg,
                        model.scale,
                        matrices,
                    )
                }
            }
        }
        if (pendingSceneModels.isNotEmpty()) {
            val models = pendingSceneModels.values.toList()
            pendingSceneModels.clear()
            for (model in models) {
                view.setSceneModelFromGlb(
                    model.id,
                    model.glbBytes,
                    model.longitude,
                    model.latitude,
                    model.elevationM,
                    model.bearingDeg,
                    model.pitchDeg,
                    model.rollDeg,
                    model.scale,
                    model.visible,
                    model.onError,
                )
                model.jointMatrices?.let { matrices ->
                    view.updateSceneModel(
                        model.id,
                        model.longitude,
                        model.latitude,
                        model.elevationM,
                        model.bearingDeg,
                        model.pitchDeg,
                        model.rollDeg,
                        model.scale,
                        model.visible,
                        matrices,
                    )
                }
            }
        }
        if (pendingBuildingTiles.isNotEmpty()) {
            val tiles = pendingBuildingTiles.values.toList()
            pendingBuildingTiles.clear()
            for (tile in tiles) {
                view.upsertProceduralBuildingTile(
                    tile.key,
                    tile.tileLat,
                    tile.tileLng,
                    tile.vertices,
                    tile.opaqueIndices,
                    tile.contactIndices,
                    tile.byteBudgetBytes,
                    tile.buildingAnchors,
                    tile.buildingSpans,
                    tile.onError,
                )
            }
        }
        if (pendingWaterTiles.isNotEmpty()) {
            val tiles = pendingWaterTiles.values.toList()
            pendingWaterTiles.clear()
            for (tile in tiles) {
                view.upsertGroundWaterTile(
                    tile.key,
                    tile.tileLat,
                    tile.tileLng,
                    tile.vertices,
                    tile.indices,
                )
            }
        }
        if (pendingInstancedMeshes.isNotEmpty()) {
            val meshes = pendingInstancedMeshes.values.toList()
            pendingInstancedMeshes.clear()
            for (mesh in meshes) {
                view.registerInstancedMesh(
                    mesh.assetId,
                    mesh.vertices,
                    mesh.indices,
                    mesh.textureRgba,
                    mesh.texWidth,
                    mesh.texHeight,
                )
            }
        }
        if (pendingInstancedBatches.isNotEmpty()) {
            val batches = pendingInstancedBatches.values.toList()
            pendingInstancedBatches.clear()
            for (batch in batches) {
                view.setInstancedBatch(batch.batchKey, batch.assetId, batch.instances)
            }
        }
        if (pendingKitPalettes.isNotEmpty()) {
            val palettes = pendingKitPalettes.values.toList()
            pendingKitPalettes.clear()
            for (palette in palettes) {
                view.setKitPaletteRgba(palette.paletteId, palette.rgba, palette.width, palette.height)
            }
        }
        pendingKitMeshBudgetBytes?.let { view.setKitMeshBudgetBytes(it) }
        pendingKitMeshBudgetBytes = null
        if (pendingKitImmKitPacks.isNotEmpty()) {
            val packs = pendingKitImmKitPacks.entries.toList()
            pendingKitImmKitPacks.clear()
            for ((packName, bytes) in packs) {
                view.loadKitPackImmKit(packName, bytes)
            }
        }
        if (pendingKitImmKitModules.isNotEmpty()) {
            val modules = pendingKitImmKitModules.values.toList()
            pendingKitImmKitModules.clear()
            for (module in modules) {
                view.registerKitModuleFromImmKit(
                    module.packName,
                    module.moduleId,
                    module.moduleKey,
                    module.paletteId,
                )
            }
        }
        if (pendingKitImmKitV2Chunks.isNotEmpty()) {
            val chunks = pendingKitImmKitV2Chunks.values.toList()
            pendingKitImmKitV2Chunks.clear()
            for (chunk in chunks) {
                view.registerKitModuleImmKitV2Chunk(
                    chunk.moduleKey,
                    chunk.paletteId,
                    chunk.vertexCount,
                    chunk.stdIndexCount,
                    chunk.nightIndexCount,
                    chunk.codec,
                    chunk.chunkBytes,
                )
            }
        }
        if (pendingKitModules.isNotEmpty()) {
            val modules = pendingKitModules.values.toList()
            pendingKitModules.clear()
            for (module in modules) {
                view.registerKitModule(
                    module.moduleKey,
                    module.paletteId,
                    module.vertices,
                    module.stdIndices,
                    module.nightIndices,
                )
            }
        }
        if (pendingKitTileInstances.isNotEmpty()) {
            val tiles = pendingKitTileInstances.values.toList()
            pendingKitTileInstances.clear()
            for (tile in tiles) {
                view.upsertKitTileInstances(
                    tile.tileKey,
                    tile.tileLat,
                    tile.tileLng,
                    tile.instances,
                    tile.rangesJson,
                    tile.buildingSpans,
                )
            }
        }
    }

    internal fun detach() {
        view = null
    }
}

@Composable
fun rememberImmersiveMapState(): ImmersiveMapState = remember { ImmersiveMapState() }

/**
 * One frame the map drew, handed to `onFrameRendered` after the frame's
 * commands were given to the GPU.
 */
data class ImmersiveMapRenderedFrame(
    /** Counts the frames drawn since the map's view was made. */
    val frameIndex: Long,
    val cpuDuration: Duration,
    val targetPresentationNanos: Long,
    val visibleTileCount: Int,
    val pendingTileCount: Int,
    val pendingTerrainTileCount: Int = 0,
    val pendingSceneModelMeshCount: Int = 0,
    val modelTileCount: Int = 0,
    val pendingModelTileCount: Int = 0,
    val pendingLayerMeshCount: Int = 0,
) {
    /** Whether anything the frame wants is still on its way. */
    val hasPendingWork: Boolean
        get() = pendingTileCount > 0 || pendingTerrainTileCount > 0 ||
            pendingSceneModelMeshCount > 0 || pendingModelTileCount > 0 ||
            pendingLayerMeshCount > 0
}

/**
 * The map, drawn by [settings], with its data's credits in a badge along
 * its edge, which opens the data's licence when tapped.
 */
@Composable
fun ImmersiveMap(
    settings: ImmersiveMapSettings,
    modifier: Modifier = Modifier,
    state: ImmersiveMapState = rememberImmersiveMapState(),
    pins: ImmersiveMapPinsController? = null,
    onPinTap: ((ImmersiveMapPinTapEvent) -> Unit)? = null,
    camera: ImmersiveMapCameraController? = null,
    selection: ImmersiveMapSelectionController? = null,
    cameraPosition: ImmersiveMapCameraPosition? = null,
    cameraControls: Boolean = false,
    cameraControlsMaximumPitch: Float? = null,
    annotations: ImmersiveMapAnnotations<*>? = null,
    tileGrid: ImmersiveMapTileGridController? = null,
    tourVideoRecorder: ImmersiveMapTourVideoRecorder? = null,
    layers: ImmersiveMapLayersController? = null,
    onLayerTap: ((ImmersiveMapLayerTapEvent) -> Unit)? = null,
    sceneModels: ImmersiveMapSceneModelsController? = null,
    onSceneModelTap: ((ImmersiveMapSceneModelTapEvent) -> Unit)? = null,
    onTerrainSurroundingsChange: ((ImmersiveMapTerrainSurroundings?) -> Unit)? = null,
    onFrameRendered: ((ImmersiveMapRenderedFrame) -> Unit)? = null,
    onFrame: ((tiles: Int) -> Unit)? = null,
    onError: ((Throwable) -> Unit)? = null,
    onReliefLoaded: (() -> Unit)? = null,
    onBeforeFrame: ((frameTimeSeconds: Double) -> Unit)? = null,
    onTap: ((screenX: Float, screenY: Float) -> Unit)? = null,
    onLongPress: ((lng: Double, lat: Double, screenX: Float, screenY: Float) -> Unit)? = null,
) {
    var annotationPoints by remember { mutableStateOf<AnnotationPoints?>(null) }
    val annotationCapture = remember { AnnotationCapture() }
    var debugPanel by remember { mutableStateOf<DebugPanel?>(null) }
    var debugFrame by remember { mutableStateOf<DebugFrame?>(null) }
    var credits by remember { mutableStateOf(emptyList<String>()) }
    var badge by remember { mutableStateOf<AttributionBadge?>(null) }
    var controlsHidden by remember { mutableStateOf(false) }
    // The controls need no controller of the app's: with none they drive one of the map's own.
    val ownCamera = remember { ImmersiveMapCameraController() }
    val camera = camera ?: ownCamera.takeIf { cameraControls }
    Box(modifier) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { context ->
                // A map whose screen just went away is taken over warm, with the camera it had (`viewReuse`).
                val adopted = ParkedMapViews.adopt(context)
                (adopted ?: ImmersiveMapView(context)).also { view ->
                    view.settings = settings
                    cameraPosition?.let(view::jump)
                    view.onCredits = { credits = it }
                    view.onControlsHidden = { controlsHidden = it }
                    view.onAnnotationPoints = { annotationPoints = it }
                    view.onDebugPanel = { debugPanel = it }
                    view.onDebugFrame = { debugFrame = it }
                    view.onAttribution = {
                        badge = it
                        AttributionHiddenNotice.warnIfWarranted(it)
                    }
                    view.onEngineError = onError
                    view.onBeforeFrame = { nowSeconds ->
                        onBeforeFrame?.invoke(nowSeconds)
                        state.onBeforeFrame?.invoke(nowSeconds)
                    }
                    view.onReliefLoaded = {
                        onReliefLoaded?.invoke()
                        state.onReliefLoaded?.invoke()
                    }
                    view.onTap = { sx, sy ->
                        onTap?.invoke(sx, sy)
                        state.onTap?.invoke(sx, sy)
                    }
                    view.onLongPress = { lng, lat, sx, sy ->
                        onLongPress?.invoke(lng, lat, sx, sy)
                        state.onLongPress?.invoke(lng, lat, sx, sy)
                    }
                    state.attach(view)
                    if (adopted != null) view.reportAnew()
                }
            },
            update = { view ->
                view.onFrame = onFrame
                view.onFrameRendered = onFrameRendered
                view.onEngineError = onError
                view.onBeforeFrame = { nowSeconds ->
                    onBeforeFrame?.invoke(nowSeconds)
                    state.onBeforeFrame?.invoke(nowSeconds)
                }
                view.onReliefLoaded = {
                    onReliefLoaded?.invoke()
                    state.onReliefLoaded?.invoke()
                }
                view.onTap = { sx, sy ->
                    onTap?.invoke(sx, sy)
                    state.onTap?.invoke(sx, sy)
                }
                view.onLongPress = { lng, lat, sx, sy ->
                    onLongPress?.invoke(lng, lat, sx, sy)
                    state.onLongPress?.invoke(lng, lat, sx, sy)
                }
                view.annotations = annotations?.coordinates
                view.onPinTap = onPinTap
                view.pins = pins
                view.onSceneModelTap = onSceneModelTap
                view.onTerrainSurroundingsChange = onTerrainSurroundingsChange
                view.sceneModels = sceneModels
                view.cameraController = camera
                view.selection = selection
                view.tileGrid = tileGrid
                view.annotationPictures = annotationCapture::pictures
                view.tourVideoRecorder = tourVideoRecorder
                view.onLayerTap = onLayerTap
                view.layers = layers
                view.settings = settings
            },
            onRelease = { view ->
                state.detach()
                view.cameraController = null
                view.selection = null
                view.tileGrid = null
                view.tourVideoRecorder = null
                view.layers = null
                view.onLayerTap = null
                view.pins = null
                view.sceneModels = null
                view.onSceneModelTap = null
                view.onTerrainSurroundingsChange = null
                view.annotations = null
                view.onFrame = null
                view.onFrameRendered = null
                view.onEngineError = null
                view.onBeforeFrame = null
                view.onReliefLoaded = null
                view.onTap = null
                view.onLongPress = null
                view.onUserInteraction = null
                view.onPinTap = null
                view.onCredits = null
                view.onControlsHidden = null
                view.onAnnotationPoints = null
                view.onDebugPanel = null
                view.onDebugFrame = null
                view.onAttribution = null
                view.annotationPictures = null
                ParkedMapViews.park(view)
            },
        )
        // Under the credits and the controls, over the map.
        debugPanel?.let { ImmersiveMapDebugOverlay(it, debugFrame) }
        annotations?.let { ImmersiveMapAnnotationsOverlay(it, annotationCapture.takeIf { tourVideoRecorder != null }) { annotationPoints } }
        badge?.let { ImmersiveMapAttributionBadge(credits, it) }
        if (cameraControls && camera != null && !controlsHidden) ImmersiveMapCameraControlsOverlay(camera, cameraControlsMaximumPitch)
    }
}

/** The map drawn by a style file with nothing set over it: [ImmersiveMap] with the file's [ImmersiveMapSettings]. */
@Composable
fun ImmersiveMap(
    styleFile: ImmersiveMapStyleFile,
    modifier: Modifier = Modifier,
    state: ImmersiveMapState = rememberImmersiveMapState(),
    pins: ImmersiveMapPinsController? = null,
    onPinTap: ((ImmersiveMapPinTapEvent) -> Unit)? = null,
    camera: ImmersiveMapCameraController? = null,
    selection: ImmersiveMapSelectionController? = null,
    cameraPosition: ImmersiveMapCameraPosition? = null,
    cameraControls: Boolean = false,
    cameraControlsMaximumPitch: Float? = null,
    annotations: ImmersiveMapAnnotations<*>? = null,
    tileGrid: ImmersiveMapTileGridController? = null,
    tourVideoRecorder: ImmersiveMapTourVideoRecorder? = null,
    layers: ImmersiveMapLayersController? = null,
    onLayerTap: ((ImmersiveMapLayerTapEvent) -> Unit)? = null,
    sceneModels: ImmersiveMapSceneModelsController? = null,
    onSceneModelTap: ((ImmersiveMapSceneModelTapEvent) -> Unit)? = null,
    onTerrainSurroundingsChange: ((ImmersiveMapTerrainSurroundings?) -> Unit)? = null,
    onFrameRendered: ((ImmersiveMapRenderedFrame) -> Unit)? = null,
    onFrame: ((tiles: Int) -> Unit)? = null,
    onError: ((Throwable) -> Unit)? = null,
    onReliefLoaded: (() -> Unit)? = null,
    onBeforeFrame: ((frameTimeSeconds: Double) -> Unit)? = null,
    onTap: ((screenX: Float, screenY: Float) -> Unit)? = null,
    onLongPress: ((lng: Double, lat: Double, screenX: Float, screenY: Float) -> Unit)? = null,
) = ImmersiveMap(
    remember(styleFile) { ImmersiveMapSettings(styleFile) }, modifier, state, pins, onPinTap, camera, selection,
    cameraPosition, cameraControls, cameraControlsMaximumPitch, annotations, tileGrid, tourVideoRecorder, layers, onLayerTap,
    sceneModels, onSceneModelTap, onTerrainSurroundingsChange, onFrameRendered, onFrame,
    onError, onReliefLoaded, onBeforeFrame, onTap, onLongPress,
)
