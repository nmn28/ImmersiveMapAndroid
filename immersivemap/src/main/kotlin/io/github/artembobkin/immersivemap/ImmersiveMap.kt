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

    private var view: ImmersiveMapView? = null
    private var pendingCamera: DoubleArray? = null
    private var pendingLabelsEnabled: Boolean? = null
    private var pendingLabelLanguage: String? = null
    private var pendingTileAddresses: Pair<String, Int>? = null
    private var pendingTerrainSource: Pair<String, Int>? = null
    private var pendingGroundReliefEnabled: Boolean? = null
    private var pendingModelArchiveUrl: String? = null
    private var hasPendingModelArchive = false
    private val pendingSkinnedModels = LinkedHashMap<String, PendingSkinnedModel>()

    /** Whether a label command is kept: null is itself a command, leaving the labels to the file. */
    private var hasPendingLabelsEnabled = false
    private var hasPendingLabelLanguage = false

    /**
     * Called on the main thread whenever new 3D ground relief tiles finish loading
     * (when `engine.reliefRevision()` increases after a frame).
     */
    var onReliefLoaded: (() -> Unit)? = null

    /** Puts the camera at a latitude and longitude in degrees, the bearing and the pitch in radians. */
    fun setCameraPosition(latitude: Double, longitude: Double, zoom: Double, bearing: Double = 0.0, pitch: Double = 0.0) {
        val current = view
        if (current == null) {
            pendingCamera = doubleArrayOf(latitude, longitude, zoom, bearing, pitch)
        } else {
            current.setCameraPosition(latitude, longitude, zoom, bearing, pitch)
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
                glbBytes = glbBytes,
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

    internal fun attach(view: ImmersiveMapView) {
        this.view = view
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
        pendingCamera?.let { view.setCameraPosition(it[0], it[1], it[2], it[3], it[4]) }
        pendingCamera = null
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
 */
@Composable
fun ImmersiveMap(
    styleFile: ImmersiveMapStyleFile,
    modifier: Modifier = Modifier,
    state: ImmersiveMapState = rememberImmersiveMapState(),
    onFrame: ((tiles: Int) -> Unit)? = null,
    onError: ((Throwable) -> Unit)? = null,
    onReliefLoaded: (() -> Unit)? = null,
) {
    val uriHandler = LocalUriHandler.current
    var credits by remember { mutableStateOf(emptyList<String>()) }
    Box(modifier) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { context ->
                ImmersiveMapView(context).also { view ->
                    view.onCredits = { credits = it }
                    view.onFrame = onFrame
                    view.onEngineError = onError
                    view.onReliefLoaded = {
                        onReliefLoaded?.invoke()
                        state.onReliefLoaded?.invoke()
                    }
                    state.attach(view)
                    view.styleFile = styleFile
                }
            },
            update = { view ->
                view.onFrame = onFrame
                view.onEngineError = onError
                view.onReliefLoaded = {
                    onReliefLoaded?.invoke()
                    state.onReliefLoaded?.invoke()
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
