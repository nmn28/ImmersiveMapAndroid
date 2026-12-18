// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap.demo

import androidx.core.util.Consumer
import androidx.compose.runtime.DisposableEffect
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.res.Configuration
import android.graphics.BitmapFactory
import android.os.SystemClock
import android.view.ContextThemeWrapper
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.net.URL
import kotlin.math.roundToInt
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Typeface
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.lazy.LazyColumn
import android.util.Log
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Text
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.sp
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.Density
import androidx.compose.ui.platform.LocalDensity
import io.github.artembobkin.immersivemap.GeoCoordinate
import io.github.artembobkin.immersivemap.ImmersiveMap
import io.github.artembobkin.immersivemap.ImmersiveMapAnnotationAnchor
import io.github.artembobkin.immersivemap.ImmersiveMapAnnotations
import io.github.artembobkin.immersivemap.ImmersiveMapCameraController
import io.github.artembobkin.immersivemap.ImmersiveMapCameraFlightAltitudeStyle
import io.github.artembobkin.immersivemap.ImmersiveMapCameraFlightOptions
import io.github.artembobkin.immersivemap.ImmersiveMapCameraFollowOptions
import io.github.artembobkin.immersivemap.ImmersiveMapCameraPadding
import io.github.artembobkin.immersivemap.ImmersiveMapCameraPosition
import io.github.artembobkin.immersivemap.ImmersiveMapGeoPath
import io.github.artembobkin.immersivemap.ImmersiveMapLayer
import io.github.artembobkin.immersivemap.ImmersiveMapLayersController
import io.github.artembobkin.immersivemap.ImmersiveMapTerrainSurroundings
import io.github.artembobkin.immersivemap.ImmersiveMapNotices
import io.github.artembobkin.immersivemap.ImmersiveMapPathAnimationCurve
import io.github.artembobkin.immersivemap.ImmersiveMapPin
import io.github.artembobkin.immersivemap.ImmersiveMapPinsController
import io.github.artembobkin.immersivemap.ImmersiveMapSceneModel
import io.github.artembobkin.immersivemap.ImmersiveMapSceneModelsController
import io.github.artembobkin.immersivemap.ImmersiveMapSelectionController
import io.github.artembobkin.immersivemap.ImmersiveMapSettings
import io.github.artembobkin.immersivemap.ImmersiveMapFrameFormat
import io.github.artembobkin.immersivemap.ImmersiveMapStillCaptureException
import io.github.artembobkin.immersivemap.ImmersiveMapStillConfiguration
import io.github.artembobkin.immersivemap.ImmersiveMapStillRecorder
import io.github.artembobkin.immersivemap.ImmersiveMapStyleFile
import io.github.artembobkin.immersivemap.ImmersiveMapCameraTourController
import io.github.artembobkin.immersivemap.ImmersiveMapCameraTourShot
import io.github.artembobkin.immersivemap.ImmersiveMapTourVideoRecorder
import io.github.artembobkin.immersivemap.ImmersiveMapVideoExportConfiguration
import io.github.artembobkin.immersivemap.ImmersiveMapVideoExportException
import java.io.File
import io.github.artembobkin.immersivemap.ImmersiveMapTileArchive
import io.github.artembobkin.immersivemap.ImmersiveMapTileGridController
import io.github.artembobkin.immersivemap.rememberImmersiveMapState
import kotlin.random.Random
import kotlin.time.Duration.Companion.seconds
import android.graphics.Color as AndroidColor

/**
 * The app the work in progress is run in: the map full screen, with the
 * frame's tile count, the tilt, New York, the globe, a flight to Paris, night or day, the
 * labels on or off, the edges smooth or not, pins or none, a grid of tiles to pick or none, layers of the app's own data or none, 3D models or none, the space round the
 * globe painted or not, and the open source notices over it.
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // The README's pictures (scripts/readme-screenshots.sh): `clean` hides the buttons, the
        // annotations and the system's bars, `landscape` turns the screen, `aspect` (width over
        // height) shapes the map in the middle of the screen, and `mapHeightPoints` draws it at the
        // density that makes its height that many points, as tall as the Swift engine's frames.
        val clean = intent.getBooleanExtra("clean", false)
        if (intent.getBooleanExtra("landscape", false)) requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
        if (clean) WindowCompat.getInsetsController(window, window.decorView).run {
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            hide(WindowInsetsCompat.Type.systemBars())
        }
        val aspect = intent.getFloatExtra("aspect", 0f)
        val mapContext = intent.getFloatExtra("mapHeightPoints", 0f).takeIf { it > 0f }?.let { points ->
            val shortSide = minOf(resources.displayMetrics.widthPixels, resources.displayMetrics.heightPixels)
            ContextThemeWrapper(this, theme).apply { applyOverrideConfiguration(Configuration().apply { densityDpi = (shortSide / points * 160).roundToInt() }) }
        }
        setContent {
            val map = rememberImmersiveMapState()
            var tiles by remember { mutableIntStateOf(0) }
            var pending by remember { mutableIntStateOf(0) }
            var night by remember { mutableStateOf(false) }
            var labels by remember { mutableStateOf(true) }
            var smooth by remember { mutableStateOf(false) }
            var clearSpace by remember { mutableStateOf(false) }
            var fxaa by remember { mutableStateOf(false) }
            var notices by remember { mutableStateOf(false) }
            var controls by remember { mutableStateOf(false) }
            var sheet by remember { mutableStateOf(false) }
            var debug by remember { mutableStateOf(false) }
            var mounted by remember { mutableStateOf(true) }
            val scope = rememberCoroutineScope()
            val context = LocalContext.current
            val recorder = remember { ImmersiveMapStillRecorder(context) }
            var still by remember { mutableStateOf<Bitmap?>(null) }
            val video = remember { ImmersiveMapTourVideoRecorder() }
            var videoState by remember { mutableStateOf("Video") }
            val tourStart = ImmersiveMapCameraPosition(55.7520, 37.6175, zoom = 13.0)
            val tourShots = remember {
                listOf(
                    ImmersiveMapCameraTourShot(ImmersiveMapCameraPosition(55.7520, 37.6175, zoom = 16.0, bearing = 0.6f, pitch = 1.0f), ImmersiveMapCameraFlightOptions(3.seconds), holdAfter = 1.seconds),
                    ImmersiveMapCameraTourShot(ImmersiveMapCameraPosition(48.8584, 2.2945, zoom = 15.0, pitch = 0.8f), ImmersiveMapCameraFlightOptions(5.seconds, altitudeStyle = ImmersiveMapCameraFlightAltitudeStyle.OVERVIEW_FIRST), holdAfter = 1.seconds),
                )
            }
            val screen = LocalConfiguration.current
            val pins = remember { ImmersiveMapPinsController() }
            var pinned by remember { mutableStateOf(false) }
            val camera = remember { ImmersiveMapCameraController() }
            val selection = remember { ImmersiveMapSelectionController() }
            val tour = remember { ImmersiveMapCameraTourController(camera) }
            var dropped by remember { mutableIntStateOf(0) }
            // Two towers of the app's assets near the Kremlin, shown while the button has them on.
            val models = remember { ImmersiveMapSceneModelsController() }
            var modelled by remember { mutableStateOf(false) }
            // The grid of tiles a tap picks, shown while the button has it on, and how many are picked.
            val grid = remember { ImmersiveMapTileGridController() }
            var gridded by remember { mutableStateOf(false) }
            var picked by remember { mutableIntStateOf(0) }
            grid.onSelectionChanged = { picked = it.selectedTiles.size }
            // The app's own data over Moscow, drawn while the button has it on, and the shape tapped last.
            val layers = remember { ImmersiveMapLayersController().apply { register("moscow", DEMO_SHAPES, identity = "1") } }
            var layered by remember { mutableStateOf(false) }
            var tappedShape by remember { mutableStateOf<Long?>(null) }
            // The ground relief on the style file's own terrain, and what the country around the camera reads as.
            var relief by remember { mutableStateOf(false) }
            // The map's tiles from an archive on the device, from an intent: a file's path, or `asset:` and an asset's name.
            var archive by remember { mutableStateOf<String?>(null) }
            // When the map last drew, whether that frame still waited for anything (1) and how many tiles it drew. Then the pictures the pins still wait for.
            val settle = remember { longArrayOf(0, 1, 0) }
            var awaitedPictures by remember { mutableIntStateOf(0) }
            var settledLogged by remember { mutableStateOf(false) }
            var mapBounds by remember { mutableStateOf("") }
            // A place, the relief, the debug panel, the night, pins and the spot model from an intent, for scripted runs:
            // adb shell am start -n …/.MainActivity --es camera 35.68,139.76,15,0.4,1.0 --ez relief true --ez debug true
            //   --ez night true --es pins "1,35.66,139.70,https://…;2,…" --es spot 48.857,2.2952,210,160
            //   --es archive /data/user/0/…/files/city.pmtiles (or asset:city.pmtiles)
            DisposableEffect(Unit) {
                val take = { intent: Intent ->
                    intent.getStringExtra("camera")?.split(',')?.mapNotNull(String::toDoubleOrNull)?.takeIf { it.size == 5 }?.let { (latitude, longitude, zoom, bearing, pitch) ->
                        camera.jump(ImmersiveMapCameraPosition(latitude, longitude, zoom, bearing.toFloat(), pitch.toFloat()))
                    }
                    if (intent.hasExtra("relief")) relief = intent.getBooleanExtra("relief", false)
                    if (intent.hasExtra("debug")) debug = intent.getBooleanExtra("debug", false)
                    if (intent.hasExtra("night")) night = intent.getBooleanExtra("night", false)
                    intent.getStringExtra("archive")?.let { archive = it }
                    // Pins with remote pictures (id, latitude, longitude, URL), each downloaded by the app.
                    intent.getStringExtra("pins")?.split(';')?.mapNotNull { it.split(',', limit = 4).takeIf { parts -> parts.size == 4 } }?.let { list ->
                        awaitedPictures = list.size
                        list.forEach { (id, latitude, longitude, url) ->
                            scope.launch {
                                val picture = withContext(Dispatchers.IO) { runCatching { URL(url).openStream().use(BitmapFactory::decodeStream) }.getOrNull() }
                                if (picture == null) Log.w("ImmersiveMapDemo", "no pin picture from $url")
                                pins.add(ImmersiveMapPin(id.toLong(), GeoCoordinate(latitude.toDouble(), longitude.toDouble()), picture ?: numberPicture(id.toInt())))
                                awaitedPictures -= 1
                            }
                        }
                    }
                    // The spot model of the app's assets (latitude, longitude, heading in degrees, the diameter it is fitted to in metres).
                    intent.getStringExtra("spot")?.split(',')?.mapNotNull(String::toDoubleOrNull)?.takeIf { it.size == 4 }?.let { (latitude, longitude, heading, diameter) ->
                        models.set(listOf(ImmersiveMapSceneModel(9001, ImmersiveMapSceneModel.Source.asset("models/spot.obj"), GeoCoordinate(latitude, longitude), headingDegrees = heading, fitDiameterMeters = diameter)))
                    }
                    settle[1] = 1
                    settledLogged = false
                }
                take(intent)
                val listener = Consumer<Intent> { take(it) }
                addOnNewIntentListener(listener)
                onDispose { removeOnNewIntentListener(listener) }
            }
            // One line once the view is settled: tiles drawn, nothing on its way in the last frame (tiles, terrain, model
            // meshes, model tiles, layer meshes), every pin's picture in, and a short quiet after it. The frame says nothing
            // of the fades and the rises, but the map draws while one runs: the quiet is their end.
            LaunchedEffect(Unit) {
                while (true) {
                    delay(100)
                    val now = SystemClock.uptimeMillis()
                    if (!settledLogged && awaitedPictures == 0 && settle[2] > 0 && settle[1] == 0L && now - settle[0] > 500) {
                        settledLogged = true
                        Log.i("ImmersiveMapDemo", "settled $mapBounds")
                    }
                }
            }
            var surroundings by remember { mutableStateOf<ImmersiveMapTerrainSurroundings?>(null) }
            selection.onMapBackgroundTap = { x, y ->
                val coordinate = camera.coordinateAt(x, y)
                if (pinned && coordinate != null) pins.add(ImmersiveMapPin(1000L + dropped, coordinate, numberPicture(++dropped)))
            }
            // What shows round the globe with the space left unpainted.
            Box(Modifier.fillMaxSize().background(Brush.verticalGradient(listOf(Color(0xFF2B1055), Color(0xFFD76D77))))) {
                // The map is drawn by a style file, the day's or the night's the library ships,
                // with what the buttons set over it.
                val settings = remember(debug, night, smooth, clearSpace, fxaa, relief, archive) {
                    ImmersiveMapSettings(if (night) ImmersiveMapStyleFile.night else ImmersiveMapStyleFile.day).debugPanel(debug).msaa(smooth).fxaa(fxaa).transparentSpace(clearSpace)
                        .groundRelief(isEnabled = relief)
                        // The grid, when it is on, is the tiles of one zoom.
                        .tileGridSettings(zoomRange = 14..14)
                        // The Swift engine's README frames: the buildings risen at once from zoom 14, the names in English, the hosted model archive.
                        .let { settings -> archive?.let { settings.tileArchive(if (it.startsWith("asset:")) ImmersiveMapTileArchive.asset(it.removePrefix("asset:")) else ImmersiveMapTileArchive.file(File(it))) } ?: settings }
                        .let { if (clean) it.mapTheme { flag("features.buildingExtrusion", true) }.buildingExtrusion(buildingsMinimumZoom = 14.0, riseSeconds = 0.0).labelSettings(language = "en").modelArchive(HOSTED_MODEL_ARCHIVE) else it }
                }
                // Composables of the app's own over places of the map: each counts its taps.
                val annotations = remember {
                    val places = listOf("Eiffel" to GeoCoordinate(48.8584, 2.2945), "Kremlin" to GeoCoordinate(55.7520, 37.6175), "Liberty" to GeoCoordinate(40.6892, -74.0445))
                    ImmersiveMapAnnotations(places, key = { it.first }, coordinate = { it.second }, anchor = ImmersiveMapAnnotationAnchor.Bottom) { (name, _) ->
                        var taps by remember { mutableIntStateOf(0) }
                        Text(
                            if (taps > 0) "$name $taps" else name,
                            Modifier.clickable { taps++ }.background(Color(0xFF1B5E20), RoundedCornerShape(12.dp)).padding(horizontal = 10.dp, vertical = 4.dp),
                            color = Color.White,
                        )
                    }
                }
                // A tap on a pin selects it, and one on the bare map lets it go and, with the pins on, drops a pin there.
                // Off the screen and back: the map that left is taken over warm (`viewReuse`).
                val mapModifier = (if (aspect > 0f) Modifier.align(Alignment.Center).fillMaxHeight().aspectRatio(aspect) else Modifier.fillMaxSize())
                    .onGloballyPositioned { it.boundsInWindow().run { mapBounds = "${left.roundToInt()} ${top.roundToInt()} ${width.roundToInt()} ${height.roundToInt()}" } }
                // The map's density, its badge's included, is the one the intent asked for.
                if (mounted) CompositionLocalProvider(LocalContext provides (mapContext ?: context), LocalDensity provides (mapContext?.let(::Density) ?: LocalDensity.current)) {
                    ImmersiveMap(settings, mapModifier, map, pins, camera = camera, selection = selection, cameraControls = controls, annotations = annotations.takeUnless { clean }, tourVideoRecorder = video, tileGrid = grid.takeIf { gridded }, layers = layers, onLayerTap = { tappedShape = it.shapeId }, sceneModels = models, onSceneModelTap = { tap -> models.setOrientation(tap.model.id, headingDegrees = tap.model.headingDegrees + 90.0) }, onTerrainSurroundingsChange = { surroundings = it }, onFrameRendered = {
                        tiles = it.visibleTileCount
                        pending = it.pendingTileCount
                        val now = SystemClock.uptimeMillis()
                        settle[0] = now
                        settle[2] = it.visibleTileCount.toLong()
                        settle[1] = if (it.hasPendingWork || it.visibleTileCount == 0) 1 else 0
                    })
                }
                if (!clean) Row(
                    Modifier
                        .align(Alignment.BottomCenter)
                        .safeDrawingPadding()
                        .padding(16.dp)
                        .background(Color(0xCCFFFFFF), RoundedCornerShape(16.dp))
                        // More buttons than a phone held upright is wide.
                        .horizontalScroll(rememberScrollState())
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(if (pending > 0) "$tiles tiles, $pending to come" else "$tiles tiles")
                    FilledTonalButton(onClick = { map.tiltBy(0.15) }) { Text("Tilt") }
                    FilledTonalButton(onClick = { map.tiltBy(-0.15) }) { Text("Level") }
                    FilledTonalButton(onClick = { map.setCameraPosition(40.7128, -74.0060, 14.0, 0.4, 1.0) }) { Text("New York") }
                    FilledTonalButton(onClick = { map.setCameraPosition(48.0, 10.0, 2.0) }) { Text("Globe") }
                    // Up over the Earth and down to the Eiffel Tower.
                    FilledTonalButton(onClick = {
                        camera.fly(ImmersiveMapCameraPosition(48.8584, 2.2945, zoom = 15.5, bearing = -0.5f, pitch = 1.0f), options = ImmersiveMapCameraFlightOptions(4.seconds, altitudeStyle = ImmersiveMapCameraFlightAltitudeStyle.OVERVIEW_FIRST))
                    }) { Text("Fly to Paris") }
                    // Along the Seine from the tower to the cathedral, the river's course up the screen.
                    FilledTonalButton(onClick = {
                        val seine = listOf(
                            GeoCoordinate(48.8600, 2.2920), GeoCoordinate(48.8632, 2.3020), GeoCoordinate(48.8635, 2.3190),
                            GeoCoordinate(48.8600, 2.3330), GeoCoordinate(48.8570, 2.3420), GeoCoordinate(48.8530, 2.3500),
                        )
                        camera.jump(ImmersiveMapCameraPosition(48.8600, 2.2920, zoom = 15.0))
                        camera.follow(ImmersiveMapGeoPath(seine), 14.seconds, ImmersiveMapPathAnimationCurve.LINEAR, ImmersiveMapCameraFollowOptions(zoom = 16.0, pitch = 1.0f))
                    }) { Text("Route") }
                    // Manhattan in the view, between the bars at its top and its bottom.
                    FilledTonalButton(onClick = {
                        val scale = camera.currentCameraSnapshot()?.globeRadiusScale ?: return@FilledTonalButton
                        ImmersiveMapCameraPosition.fitting(
                            GeoCoordinate(40.700, -74.020), GeoCoordinate(40.880, -73.907),
                            screen.screenWidthDp.toDouble(), screen.screenHeightDp.toDouble(),
                            ImmersiveMapCameraPadding(top = 40.0, bottom = 96.0), globeRadiusScale = scale,
                        )?.let { camera.fly(it) }
                    }) { Text("Fit") }
                    // A sheet over the bottom third of the map: the camera's centre eases up to the middle of what is left.
                    FilledTonalButton(onClick = {
                        val position = camera.currentCameraPosition() ?: return@FilledTonalButton
                        sheet = !sheet
                        camera.fly(position, ImmersiveMapCameraPadding(bottom = if (sheet) screen.screenHeightDp / 3.0 else 0.0))
                    }) { Text(if (sheet) "No sheet" else "Sheet") }
                    FilledTonalButton(onClick = { controls = !controls }) { Text(if (controls) "No controls" else "Controls") }
                    // A picture of the place the camera is over, drawn with no view by an engine of its own.
                    FilledTonalButton(onClick = {
                        val position = camera.currentCameraPosition() ?: return@FilledTonalButton
                        scope.launch {
                            still = try {
                                recorder.capture(settings, position, configuration = ImmersiveMapStillConfiguration(ImmersiveMapFrameFormat.instagramFeed))
                            } catch (failure: ImmersiveMapStillCaptureException) {
                                Log.e("ImmersiveMapDemo", "no still: ${failure.message}")
                                null
                            }
                        }
                    }) { Text(if (recorder.isCapturing) "..." else "Still") }
                    // The same tour on the screen, and as a video file drawn off it.
                    FilledTonalButton(onClick = {
                        mounted = false
                        scope.launch {
                            delay(700)
                            mounted = true
                        }
                    }) { Text("Remount") }
                    FilledTonalButton(onClick = { debug = !debug }) { Text(if (debug) "No debug" else "Debug") }
                    FilledTonalButton(onClick = {
                        if (tour.isRunning) tour.stop() else tour.start(tourShots, establish = tourStart)
                    }) { Text("Tour") }
                    FilledTonalButton(onClick = {
                        if (video.isExporting) {
                            video.cancel()
                            return@FilledTonalButton
                        }
                        video.onProgress = { videoState = "${(it.fractionCompleted * 100).toInt()}%" }
                        scope.launch {
                            val file = File(context.cacheDir, "tour.mp4")
                            videoState = try {
                                video.export(tourShots, establish = tourStart, configuration = ImmersiveMapVideoExportConfiguration(ImmersiveMapFrameFormat.instagramReels, framesPerSecond = 30), file = file)
                                Log.i("ImmersiveMapDemo", "video: ${file.length()} bytes at ${file.path}")
                                "Video ok"
                            } catch (failure: ImmersiveMapVideoExportException) {
                                Log.e("ImmersiveMapDemo", "no video: ${failure.message}")
                                "Video failed"
                            }
                        }
                    }) { Text(videoState) }
                    FilledTonalButton(onClick = { night = !night }) { Text(if (night) "Day" else "Night") }
                    FilledTonalButton(onClick = { smooth = !smooth }) { Text(if (smooth) "Sharp" else "Smooth") }
                    FilledTonalButton(onClick = {
                        labels = !labels
                        map.setLabelsEnabled(labels)
                    }) { Text(if (labels) "No labels" else "Labels") }
                    FilledTonalButton(onClick = {
                        pinned = !pinned
                        if (pinned) pins.set(demoPins()) else pins.clear()
                    }) { Text(if (pinned) "No pins" else "Pins") }
                    FilledTonalButton(onClick = {
                        modelled = !modelled
                        if (modelled) {
                            val tower = ImmersiveMapSceneModel.Source.asset("models/tower.gltf")
                            // One standing, and a larger one flown in along an arc. A tap turns a tower a quarter.
                            models.set(listOf(ImmersiveMapSceneModel(1, tower, GeoCoordinate(55.7500, 37.6200), scale = 3.0), ImmersiveMapSceneModel(2, tower, GeoCoordinate(55.7490, 37.6170), scale = 5.0)))
                            models.animate(2, ImmersiveMapGeoPath(GeoCoordinate(55.7490, 37.6170), GeoCoordinate(55.7506, 37.6212), peakAltitudeMeters = 80.0), duration = 6.0, appliesPitch = false)
                            map.setCameraPosition(55.7500, 37.6200, 16.5, 0.3, 1.0)
                        } else {
                            models.clear()
                        }
                    }) { Text(if (modelled) "No models" else "Models") }
                    FilledTonalButton(onClick = { gridded = !gridded }) { Text(if (gridded) "No grid ($picked)" else "Grid") }
                    FilledTonalButton(onClick = {
                        layered = !layered
                        tappedShape = null
                        if (layered) {
                            layers.set(listOf(ImmersiveMapLayer("moscow")))
                            map.setCameraPosition(55.755, 37.62, 9.5)
                        } else {
                            layers.clear()
                        }
                    }) { Text(if (!layered) "Layers" else tappedShape?.let { "No layers (shape $it)" } ?: "No layers") }
                    FilledTonalButton(onClick = {
                        relief = !relief
                        // The Matterhorn from the Zermatt side, its camera looking southwest at the peak.
                        if (relief) camera.fly(ImmersiveMapCameraPosition(45.976, 7.658, zoom = 12.5, bearing = 2.4f, pitch = 1.1f), options = ImmersiveMapCameraFlightOptions(4.seconds, altitudeStyle = ImmersiveMapCameraFlightAltitudeStyle.OVERVIEW_FIRST))
                    }) { Text(if (!relief) "Terrain" else surroundings?.let { "No terrain (${it.kind.name.lowercase()})" } ?: "No terrain") }
                    FilledTonalButton(onClick = { clearSpace = !clearSpace }) { Text(if (clearSpace) "Space" else "Clear space") }
                    FilledTonalButton(onClick = { fxaa = !fxaa }) { Text(if (fxaa) "No FXAA" else "FXAA") }
                    FilledTonalButton(onClick = { notices = true }) { Text("Notices") }
                }
                if (notices) Notices(onClose = { notices = false })
                still?.let { picture ->
                    Image(
                        picture.asImageBitmap(), "A still of the map",
                        Modifier.align(Alignment.Center).fillMaxWidth(0.8f).border(2.dp, Color.White).clickable { still = null },
                    )
                }
            }
        }
    }
}

/** The hosted archive of building models, which the README's frames of the Swift engine read. */
private const val HOSTED_MODEL_ARCHIVE = "https://tiles.immersivemap.dev/models.pmtiles"

/**
 * Data of the app's own to try the layers with: a zone over the middle of
 * Moscow, a line across it and three points, each with an id a tap tells.
 * The second point carries a colour of its own.
 */
private const val DEMO_SHAPES = """{"type":"FeatureCollection","features":[
    {"type":"Feature","id":1,"geometry":{"type":"Polygon","coordinates":[[[37.58,55.73],[37.66,55.73],[37.67,55.77],[37.60,55.78],[37.58,55.73]]]}},
    {"type":"Feature","id":2,"geometry":{"type":"LineString","coordinates":[[37.54,55.74],[37.60,55.75],[37.64,55.76],[37.70,55.75]]}},
    {"type":"Feature","id":3,"geometry":{"type":"Point","coordinates":[37.6175,55.7520]}},
    {"type":"Feature","id":4,"properties":{"marker-color":"#d81b60"},"geometry":{"type":"Point","coordinates":[37.6400,55.7450]}},
    {"type":"Feature","id":5,"geometry":{"type":"Point","coordinates":[37.5900,55.7650]}}]}"""

/** A numbered square, a pin's picture where the app has none of its own. */
private fun numberPicture(number: Int): Bitmap {
    val side = 128
    val bitmap = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(bitmap)
    canvas.drawColor(AndroidColor.HSVToColor(floatArrayOf(number * 47f % 360f, 0.55f, 0.75f)))
    val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = AndroidColor.WHITE
        typeface = Typeface.DEFAULT_BOLD
        textAlign = Paint.Align.CENTER
        textSize = side * 0.5f
    }
    canvas.drawText(number.toString(), side / 2f, side / 2f - (paint.ascent() + paint.descent()) / 2, paint)
    return bitmap
}

/**
 * Pins to try the map's with: a crowd in lower Manhattan, where the New
 * York button looks, that pushes apart and gathers as the map zooms, and
 * one in each of a few cities for the globe, one of them with a counter.
 */
private fun demoPins(): List<ImmersiveMapPin> {
    val random = Random(7)
    val crowd = List(40) { index ->
        ImmersiveMapPin(index.toLong(), GeoCoordinate(40.7128 + random.nextDouble(-0.003, 0.003), -74.0060 + random.nextDouble(-0.003, 0.003)), numberPicture(index + 1))
    }
    val cities = listOf(48.8584 to 2.2945, 55.7539 to 37.6208, 35.6762 to 139.6503, -33.8688 to 151.2093, -22.9068 to -43.1729, 30.0444 to 31.2357)
    return crowd + cities.mapIndexed { index, (latitude, longitude) ->
        ImmersiveMapPin(100L + index, GeoCoordinate(latitude, longitude), numberPicture(41 + index), count = if (index == 0) 12 else null)
    }
}

/** The library's open source notices, full screen, a line at a time (they are long), closed by the button at the top. */
@androidx.compose.runtime.Composable
private fun Notices(onClose: () -> Unit) {
    val context = LocalContext.current
    val lines = remember { ImmersiveMapNotices.text(context).lines() }
    Box(
        Modifier
            .fillMaxSize()
            .background(Color.White)
            .safeDrawingPadding()
            .padding(16.dp),
    ) {
        LazyColumn(
            Modifier
                .fillMaxSize()
                .padding(top = 56.dp),
        ) {
            items(lines) { line -> Text(line, fontFamily = FontFamily.Monospace, fontSize = 11.sp) }
        }
        FilledTonalButton(onClick = onClose, Modifier.align(Alignment.TopEnd)) { Text("Close") }
    }
}
