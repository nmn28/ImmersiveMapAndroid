// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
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

    /**
     * Overrides the vector tile URL template (`{z}`, `{x}`, `{y}`) and its maximum zoom.
     * Applied on engine creation if called before the view/surface is ready, or immediately if live.
     */
    fun setTileAddresses(template: String, maxZoom: Int) {
        val current = view
        if (current == null) {
            pendingTileAddresses = template to maxZoom
        } else {
            current.setTileAddresses(template, maxZoom)
        }
    }

    /**
     * Configures and enables a Terrarium terrain tile source (`{z}`, `{x}`, `{y}`) for 3D ground relief.
     * Applied on engine creation if called before the view/surface is ready, or immediately if live.
     */
    fun setTerrainSource(template: String, maxZoom: Int) {
        val current = view
        if (current == null) {
            pendingTerrainSource = template to maxZoom
            pendingGroundReliefEnabled = true
        } else {
            current.setTerrainSource(template, maxZoom)
        }
    }

    /**
     * Enables or disables 3D ground relief rendering.
     * Applied on engine creation if called before the view/surface is ready, or immediately if live.
     */
    fun setGroundReliefEnabled(enabled: Boolean) {
        val current = view
        if (current == null) {
            pendingGroundReliefEnabled = enabled
        } else {
            current.setGroundReliefEnabled(enabled)
        }
    }

    /**
     * Configures the PMTiles 3D model archive URL (HTTP(S) or `file://`), or null to disable.
     * Applied on engine creation if called before the view/surface is ready, or immediately if live.
     */
    fun setModelArchive(url: String?) {
        val current = view
        if (current == null) {
            pendingModelArchiveUrl = url
            hasPendingModelArchive = true
        } else {
            current.setModelArchive(url)
        }
    }

    /**
     * Configures the dedicated PMTiles landmark horizon archive URL (HTTP(S) or `file://`), or null to disable.
     * Applied on engine creation if called before the view/surface is ready, or immediately if live.
     */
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

    /**
     * Total Endure instanced prop/tree instances actively scheduled for drawing in the last frame
     * (after distance culling and archive-model footprint suppression).
     */
    fun endureDrawnInstancedPropCount(): Int = view?.endureDrawnInstancedPropCount() ?: 0

    /**
     * Suppresses plain extruded buildings for the given OSM IDs (raw 44-bit or Protomaps feature IDs).
     */
    fun setHiddenBuildingIds(ids: List<Long>) {
        val current = view
        if (current == null) {
            pendingHiddenBuildingIds = ids.toList()
        } else {
            current.setHiddenBuildingIds(ids)
        }
    }

    /**
     * Suppresses plain extruded buildings atomically for every `(z, x, y)` tile covered by
     * procedural Endure buildings (including z15 children of z14 quartered tiles).
     */
    fun setProceduralCoveredTiles(tiles: List<FfiTileCoord>) {
        val current = view
        if (current == null) {
            pendingProceduralCoveredTiles = tiles.toList()
        } else {
            current.setProceduralCoveredTiles(tiles)
        }
    }

    /**
     * Returns the sorted, deduplicated 44-bit OSM IDs currently replaced by drawn 3D model tiles.
     */
    fun modelArchiveReplacedOsmIds(): List<Long> = view?.modelArchiveReplacedOsmIds() ?: emptyList()

    /** Enables or disables 2-cascade directional CSM shadows. */
    fun setShadowsEnabled(enabled: Boolean) {
        val current = view
        if (current == null) {
            pendingShadowsEnabled = enabled
        } else {
            current.setShadowsEnabled(enabled)
        }
    }

    /** Whether 2-cascade directional CSM shadows are enabled. */
    fun shadowsEnabled(): Boolean = view?.shadowsEnabled() ?: (pendingShadowsEnabled ?: false)

    /**
     * Bilinearly samples terrain elevation in metres at `(longitude, latitude)`
     * from the finest loaded relief tile, or null if no relief tile covers the point yet.
     */
    fun elevation(longitude: Double, latitude: Double): Double? = view?.elevation(longitude, latitude)

    /**
     * Registers or replaces a skinned GLB 3D scene model anchored at `(longitude, latitude, altitudeM)`.
     */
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

    /**
     * Updates a registered skinned 3D model's placement and skeletal joint matrices (`16 * N` column-major floats).
     */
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

    /**
     * Registers or replaces a static or skinned GLB scene model by numeric [id]
     * with full geographic placement, orientation, uniform [scale], and [visible] flag.
     */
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

    /**
     * Updates a numeric-ID static or skinned scene model's pose, visibility, and optional joint matrices.
     */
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

    /**
     * Returns the local scene-space AABB in glTF metres for a loaded numeric-ID scene model,
     * or `null` before load or after removal.
     */
    fun sceneModelLocalBounds(id: Int): FfiSceneModelBounds? =
        view?.sceneModelLocalBounds(id)

    /**
     * Returns the local scene-space AABB in glTF metres for a loaded numeric-ID scene model,
     * or `null` before load or after removal.
     */
    fun sceneModelLocalBounds(id: Long): FfiSceneModelBounds? =
        view?.sceneModelLocalBounds(id)

    // Endure World (T1-T7)

    /**
     * Updates the Endure environment uniform and syncs the map's sun direction,
     * ground fog / replay haze, and horizon sky/stars settings.
     */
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

    /**
     * Uploads or replaces a procedural building tile (strictly v2 14-float vertex layout, with
     * optional per-building footprint anchors and pick spans for non-zero `osmId` ray picking)
     * and enforces [byteBudgetBytes] via LRU eviction.
     */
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

    // Tree-Pattern Pack-Building Kit Instancing

    /**
     * Uploads or replaces a shared sRGB pack palette texture (`Nearest` + `ClampToEdge`)
     * referenced by pack-building kit modules via [paletteId].
     */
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

    /**
     * Lazily registers or replaces a pack-building kit module mesh (`pos3 + normal3 + uv2`)
     * with standard and night-lit submesh index lists referencing [paletteId].
     */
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

    /**
     * Validates and retains a raw `.immkit` binary pack in CPU memory without uploading unused
     * module geometry to the GPU. Returns the number of modules in the pack, or `0` on error.
     */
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

    /**
     * Uploads one module from a loaded `.immkit` pack directly into GPU buffers (zero per-vertex loop).
     * Returns `true` if uploaded (or queued while the map view is attaching).
     */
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

    /**
     * Parses the 32-byte IMKT v2 header and returns lightweight camelCase JSON metadata without
     * retaining bytes, or `""` on error. Safe to call from any thread before view attachment.
     */
    fun parseImmKitV2HeaderJson(bytes: ByteArray): String = parseImmkitV2HeaderJson(bytes)

    /**
     * Parses the IMKT v2 directory block from a prefix slice and returns lightweight camelCase JSON
     * metadata without retaining bytes, or `""` on error. Safe to call from any thread before view attachment.
     */
    fun parseImmKitV2DirectoryJson(bytes: ByteArray): String = parseImmkitV2DirectoryJson(bytes)

    /**
     * Decodes a single IMKT v2 module chunk (raw or RFC 1951 deflate-raw), uploads its GPU
     * buffers, and immediately drops any temporary CPU buffer so zero whole-pack CPU memory is retained.
     */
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

    /**
     * Uploads or replaces a single tile's pack-building kit instances (`16 floats` / 64 bytes per instance)
     * grouped by `moduleKey` matching [rangesJson], together with optional per-building pick spans for
     * relief-lifted ray picking.
     */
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

    /**
     * Unprojects `(screenX, screenY)` in device pixels and tests instanced props ->
     * procedural buildings -> ground water -> terrain heightfield raymarch.
     */
    fun pick(screenX: Float, screenY: Float): FfiEndurePickResult? = view?.pick(screenX, screenY)

    /** Sets the highlighted procedural building seed (`0f` clears highlight). */
    fun setHighlightedBuildingSeed(seed: Float) {
        val current = view
        if (current == null) {
            pendingHighlightedBuildingSeed = seed
        } else {
            current.setHighlightedBuildingSeed(seed)
        }
    }

    /** Total GPU memory currently used by the Endure world subsystem (bytes). */
    fun endureGpuBytes(): Long = view?.endureGpuBytes() ?: 0L

    /** Returns true when dynamic weather, water, wind sway, active routes, or label fades require continuous redraws. */
    fun needsContinuousRedraw(): Boolean = view?.needsContinuousRedraw() ?: false

    /** Returns true when ambient animated effects (water, clouds, wind, routes, location pulse) exist. */
    fun hasAmbientAnimation(): Boolean = view?.hasAmbientAnimation() ?: false

    /** Total GPU frames rendered on this engine instance. */
    fun frameCount(): Long = view?.frameCount() ?: 0L

    /** Current 3-tier render-on-demand pacing state. */
    fun renderTier(): ImmersiveMapView.RenderDemandTier =
        view?.renderTier() ?: ImmersiveMapView.RenderDemandTier.PAUSED

    /** Whether a live `wgpu::Surface` is currently attached to the engine. */
    fun isSurfaceAttached(): Boolean = view?.isSurfaceAttached() ?: false

    /**
     * Pauses rendering immediately: stops the Choreographer render loop and detaches/drops the
     * `wgpu::Surface` synchronously so ZERO GPU submissions occur while paused.
     */
    fun onPause() {
        view?.onPause()
    }

    /**
     * Resumes rendering: rebuilds the `wgpu::Surface` from the live Android `Surface` if present
     * and requests a fresh frame.
     */
    fun onResume() {
        view?.onResume()
    }

    /** Returns the active GPU backend identifier (`"vulkan"`, `"gl"`, etc.), or `""` before engine init. */
    fun backendName(): String = view?.backendName() ?: ""

    // Phase 3B: 2D GPU Pins, Clustering, User Location, App Vector Layers, Raster & MVT Overlays, Camera & Presets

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

    /**
     * Smoothly flies (or snaps when [durationSec] <= 0) to frame the geographic bounding box
     * within the padded viewport, capped at [maxZoom].
     */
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

    /**
     * Projects geographic `(lng, lat)` in degrees at [altitudeMeters] above local ground
     * to device screen pixels `(x, y)`.
     */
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

    /**
     * Hot-swaps the active map style, scene colors, and label visibility to one of the
     * 4 built-in Endure presets (`LIGHT`, `DARK`, `ANCIENT_LIGHT`, `ANCIENT_DARK`).
     */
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
 * Where a tap on the credits leads: the licence of the map's tiles,
 * OpenStreetMap data under the ODbL (the web's `ImmersiveMapTilesService.attribution`).
 */
private const val ATTRIBUTION_URL = "https://www.openstreetmap.org/copyright"

/** The credits' separator on the line, as the web's badge. */
private const val CREDIT_SEPARATOR = " · "

/**
 * The map, drawn by [styleFile], with its data's credits in the bottom
 * right corner, which open the tiles' licence when tapped. Every setting of
 * the map is the file's: [ImmersiveMapStyleFile.day] and
 * [ImmersiveMapStyleFile.night] are the two the library ships, and another
 * file given later is taken with the map kept on screen. A file that cannot
 * be read shows why in the map's place.
 *
 * The engine says which credits show at the zoom: the tiles' OpenStreetMap
 * credit always, the overview's biomes below the zoom the file names.
 * [onFrame] is called after every frame with the number of tiles it drew:
 * frames are drawn on demand, so it is quiet while nothing moves.
 * [onError] is called on the main thread if Vulkan/engine initialization or
 * style loading fails so callers can fall back cleanly.
 * [onReliefLoaded] is called on the main thread whenever new 3D ground relief
 * tiles finish loading.
 * [onBeforeFrame] is called on the render thread right before each frame renders.
 */
@Composable
fun ImmersiveMap(
    styleFile: ImmersiveMapStyleFile,
    modifier: Modifier = Modifier,
    state: ImmersiveMapState = rememberImmersiveMapState(),
    onFrame: ((tiles: Int) -> Unit)? = null,
    onError: ((Throwable) -> Unit)? = null,
    onReliefLoaded: (() -> Unit)? = null,
    onBeforeFrame: ((frameTimeSeconds: Double) -> Unit)? = null,
    onTap: ((screenX: Float, screenY: Float) -> Unit)? = null,
    onLongPress: ((lng: Double, lat: Double, screenX: Float, screenY: Float) -> Unit)? = null,
) {
    val uriHandler = LocalUriHandler.current
    val lifecycleOwner = LocalLifecycleOwner.current
    var credits by remember { mutableStateOf(emptyList<String>()) }
    DisposableEffect(lifecycleOwner, state) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_PAUSE -> state.onPause()
                Lifecycle.Event.ON_RESUME -> state.onResume()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
        }
    }
    Box(modifier) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { context ->
                ImmersiveMapView(context).also { view ->
                    view.onCredits = { credits = it }
                    view.onFrame = onFrame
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
                    view.styleFile = styleFile
                }
            },
            update = { view ->
                view.onFrame = onFrame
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
                view.styleFile = styleFile
            },
            onRelease = { state.detach() },
        )
        if (credits.isNotEmpty()) BasicText(
            credits.joinToString(CREDIT_SEPARATOR),
            Modifier
                .align(Alignment.BottomEnd)
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .background(Color(0xB3FFFFFF))
                .clickable { uriHandler.openUri(ATTRIBUTION_URL) }
                .padding(horizontal = 6.dp, vertical = 2.dp),
            style = TextStyle(color = Color(0xFF333333), fontSize = 11.sp),
        )
    }
}
