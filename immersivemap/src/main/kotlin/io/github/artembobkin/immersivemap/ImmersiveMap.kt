// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import io.github.artembobkin.immersivemap.engine.DebugPanel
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
import kotlin.time.Duration

/**
 * What an app holds to command a map it shows with [ImmersiveMap]. A command
 * given before the map is on screen is kept and applied when it is.
 */
@Stable
class ImmersiveMapState internal constructor() {
    private var view: ImmersiveMapView? = null
    private var pendingCamera: DoubleArray? = null
    private var pendingLabelsEnabled: Boolean? = null
    private var pendingLabelLanguage: String? = null

    /** Whether a label command is kept: null is itself a command, leaving the labels to the file. */
    private var hasPendingLabelsEnabled = false
    private var hasPendingLabelLanguage = false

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

    internal fun attach(view: ImmersiveMapView) {
        this.view = view
        pendingCamera?.let { view.setCameraPosition(it[0], it[1], it[2], it[3], it[4]) }
        pendingCamera = null
        if (hasPendingLabelsEnabled) view.setLabelsEnabled(pendingLabelsEnabled)
        hasPendingLabelsEnabled = false
        pendingLabelsEnabled = null
        if (hasPendingLabelLanguage) view.setLabelLanguage(pendingLabelLanguage)
        hasPendingLabelLanguage = false
        pendingLabelLanguage = null
    }

    internal fun detach() {
        view = null
    }
}

@Composable
fun rememberImmersiveMapState(): ImmersiveMapState = remember { ImmersiveMapState() }

/**
 * One frame the map drew, handed to `onFrameRendered` after the frame's
 * commands were given to the GPU: the GPU has not necessarily finished
 * it, and [targetPresentationNanos] says when it is expected on the
 * display, on the clock of `System.nanoTime()`. [cpuDuration] is the
 * render thread's time from the frame's wakeup to that hand-over.
 * [visibleTileCount] is the tiles the frame draws, zero before the first
 * are asked for, and [pendingTileCount] those asked for and not in yet.
 * [pendingTerrainTileCount] is the terrain tiles the frame wants that have
 * not arrived: on the relief a tile is placed with its terrain or not at
 * all, so the ground is empty where terrain waits.
 * [pendingSceneModelMeshCount] is the scene models whose mesh has not
 * finished loading: the models the app placed itself
 * ([ImmersiveMapSceneModelsController]). The tiles of a model archive are
 * counted apart: [modelTileCount] is the archive's tiles the frame wants,
 * those under the map tiles in view at the level of detail the frame
 * shows (zero on a map without an archive, on the globe and below the
 * zoom the models appear at), and [pendingModelTileCount] those of them
 * not loaded yet. The buildings their models stand in for are drawn until
 * they are, so the frame has no hole there, but the city is not yet the
 * one the archive holds. [pendingLayerMeshCount] is the app's layers
 * whose mesh is not built yet.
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
    /**
     * Whether anything the frame wants is still on its way: map tiles,
     * terrain, scene model meshes, model tiles or layer meshes. A frame
     * with no tiles yet is not a drawn map either: check [visibleTileCount] too.
     */
    val hasPendingWork: Boolean
        get() = pendingTileCount > 0 || pendingTerrainTileCount > 0 ||
            pendingSceneModelMeshCount > 0 || pendingModelTileCount > 0 ||
            pendingLayerMeshCount > 0
}

/**
 * The map, drawn by [settings], with its data's credits in a badge along
 * its edge, which opens the data's licence when tapped
 * ([ImmersiveMapSettings.attributionSettings]). Every setting of
 * the map is a style file's, with what the app's code sets over it by the
 * modifiers of [ImmersiveMapSettings]. [ImmersiveMapStyleFile.day] and
 * [ImmersiveMapStyleFile.night] are the two files the library ships.
 * Other settings given later are taken with the map kept on screen.
 * Settings that cannot be read show why in the map's place.
 *
 * The engine says which credits show at the zoom: the tiles' OpenStreetMap
 * credit always, the overview's biomes below the zoom the file names.
 * [onFrame] is called after every frame with the number of tiles it drew:
 * frames are drawn on demand, so it is quiet while nothing moves.
 *
 * [pins] are the pins the map shows, changed through their controller, and
 * [onPinTap] is called for a tap on one. [camera] moves the camera from
 * the app's code, flights among its moves, and hears where it stands.
 * [selection] is what the map has selected: a tap on a pin selects it.
 * [sceneModels] are the 3D models the map shows, changed through their
 * controller ([ImmersiveMapSceneModelsController]), and [onSceneModelTap]
 * is called for a tap on one. [onTerrainSurroundingsChange] is called when
 * the country around the point the camera looks at changes between
 * mountains and a plain, or in how mountainous it reads
 * ([ImmersiveMapView.onTerrainSurroundingsChange]).
 *
 * [cameraPosition] is where the camera stands when the map appears, and
 * null starts it where the style file's map starts. [cameraControls]
 * shows the on-screen camera controls, the bearing and the pitch, on
 * their own or beside a [camera] of the app's, which they then drive.
 * [cameraControlsMaximumPitch] is how far their pitch goes, in radians
 * from straight down, and null is the camera's own ceiling.
 * [annotations] are composables of the app's own kept over places of the
 * map, moved with every frame ([ImmersiveMapAnnotations]): remember them,
 * so the same list is not handed to the engine again. [tourVideoRecorder]
 * exports camera tours of this map to a video file
 * ([ImmersiveMapTourVideoRecorder]). [tileGrid] shows
 * the grid of tiles the app's user picks tiles on, and holds the ones
 * picked ([ImmersiveMapTileGridController]). [layers] are the layers of
 * the app's own data the map draws, zones, lines and points registered
 * with their controller ([ImmersiveMapLayersController]), and
 * [onLayerTap] is called for a tap on a shape of one.
 * [ImmersiveMapSettings.controlsHidden] hides the controls, and the drag zones,
 * for a clean frame. [onFrameRendered] is called on the main thread once
 * for every frame drawn, with what the frame still waits for: keep it to
 * bookkeeping.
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
                    state.attach(view)
                    if (adopted != null) view.reportAnew()
                }
            },
            update = { view ->
                view.onFrame = onFrame
                view.onFrameRendered = onFrameRendered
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
) = ImmersiveMap(
    remember(styleFile) { ImmersiveMapSettings(styleFile) }, modifier, state, pins, onPinTap, camera, selection,
    cameraPosition, cameraControls, cameraControlsMaximumPitch, annotations, tileGrid, tourVideoRecorder, layers, onLayerTap, sceneModels, onSceneModelTap, onTerrainSurroundingsChange, onFrameRendered, onFrame,
)
