// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import io.github.artembobkin.immersivemap.engine.FlightAltitudeStyle
import io.github.artembobkin.immersivemap.engine.FlightRouteStyle
import io.github.artembobkin.immersivemap.engine.FramePicture
import io.github.artembobkin.immersivemap.engine.ImmersiveMapEngine
import io.github.artembobkin.immersivemap.engine.MapEngineException
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.coroutineContext
import kotlin.math.ceil
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

/**
 * How a camera tour is exported to a video file: the frame's size, the
 * frame rate, the codec, and how long a frame waits for its tiles. The
 * file is an MP4, which carries both codecs.
 */
data class ImmersiveMapVideoExportConfiguration(
    /** The frame's width in pixels: even, within 64..8192. */
    val width: Int = 1920,
    /** The frame's height in pixels: even, within 64..8192. */
    val height: Int = 1080,
    /** Frames a second, within 1..120. */
    val framesPerSecond: Int = 60,
    val codec: Codec = Codec.HEVC,
    /**
     * The mean bit rate, bits a second. Null takes one from the frame:
     * 0.10 bits a pixel for HEVC and 0.20 for H.264, about 12 and 25
     * Mbit/s at 1080p60.
     */
    val averageBitRate: Int? = null,
    /**
     * How long one frame may wait for the tiles on their way before it is
     * taken with what has come. Also the longest the scene is settled
     * for before the first frame.
     */
    val tileReadinessTimeout: Duration = 10.seconds,
    /** Whether the pins are in the video: as they were when the export started. */
    val includesPins: Boolean = true,
    /**
     * Whether the app's annotations are in the video: each as it was
     * drawn when the export started, laid over every frame at its place
     * and faded at the globe's horizon as on the screen, at the size it
     * has beside the labels there.
     */
    val includesAnnotations: Boolean = true,
) {
    enum class Codec(internal val mime: String, internal val bitsPerPixel: Double) {
        /** HEVC (H.265): smaller files at the same quality. */
        HEVC(MediaFormat.MIMETYPE_VIDEO_HEVC, 0.10),

        /** H.264: plays everywhere, larger files. */
        H264(MediaFormat.MIMETYPE_VIDEO_AVC, 0.20),
    }

    /**
     * A video of [format]'s size, [ImmersiveMapFrameFormat.instagramReels]
     * for 1080 x 1920. An encoder takes even sides only, so an odd side
     * is a pixel smaller: 1200 x 627 is exported at 1200 x 626.
     */
    constructor(
        format: ImmersiveMapFrameFormat,
        framesPerSecond: Int = 60,
        codec: Codec = Codec.HEVC,
        averageBitRate: Int? = null,
        tileReadinessTimeout: Duration = 10.seconds,
        includesPins: Boolean = true,
        includesAnnotations: Boolean = true,
    ) : this(format.pixelWidth and 1.inv(), format.pixelHeight and 1.inv(), framesPerSecond, codec, averageBitRate, tileReadinessTimeout, includesPins, includesAnnotations)

    /** The frame's size as a frame format. */
    val format: ImmersiveMapFrameFormat get() = ImmersiveMapFrameFormat(width, height)

    internal val resolvedAverageBitRate: Int
        get() = averageBitRate ?: (width.toDouble() * height * framesPerSecond * codec.bitsPerPixel).toInt()

    /** Throws [ImmersiveMapVideoExportException.InvalidConfiguration] naming the first value out of range. */
    fun validate() {
        fun invalid(reason: String): Nothing = throw ImmersiveMapVideoExportException.InvalidConfiguration(reason)
        if (width !in SIDES || height !in SIDES) invalid("width and height must be within $SIDES, got $width x $height")
        if (width % 2 != 0 || height % 2 != 0) invalid("width and height must be even, got $width x $height")
        if (framesPerSecond !in 1..120) invalid("framesPerSecond must be within 1..120, got $framesPerSecond")
        if (averageBitRate != null && averageBitRate <= 0) invalid("averageBitRate must be positive, got $averageBitRate")
        if (!tileReadinessTimeout.isPositive()) invalid("tileReadinessTimeout must be positive, got $tileReadinessTimeout")
    }

    companion object {
        private val SIDES = 64..8192
        val default = ImmersiveMapVideoExportConfiguration()
    }
}

/** How far an export has got ([ImmersiveMapTourVideoRecorder.onProgress]). */
data class ImmersiveMapVideoExportProgress(val phase: Phase, val framesCompleted: Int, val totalFrames: Int) {
    enum class Phase {
        /** The scene is being settled before the first frame. */
        PREPARING,
        RENDERING,

        /** The file is being closed. */
        FINISHING,
    }

    /** The share of the frames done, 0 to 1. */
    val fractionCompleted: Double get() = if (totalFrames > 0) min(1.0, framesCompleted.toDouble() / totalFrames) else 0.0
}

/** Why an export made no video. */
sealed class ImmersiveMapVideoExportException(message: String, cause: Throwable? = null) : Exception(message, cause) {
    /** The recorder is on no map: give it to [ImmersiveMap]'s `tourVideoRecorder`. */
    class NotAttached : ImmersiveMapVideoExportException("The recorder is not attached to a map")

    class ExportAlreadyInProgress : ImmersiveMapVideoExportException("An export is already running on this recorder")

    class InvalidConfiguration(val reason: String) : ImmersiveMapVideoExportException("Invalid video export configuration: $reason")

    class EmptyShots : ImmersiveMapVideoExportException("A tour needs at least one shot")

    /** The device has no Vulkan the engine can draw a picture with. */
    class GraphicsUnavailable(val reason: String) : ImmersiveMapVideoExportException("The map cannot be drawn on this device: $reason")

    /** The map has no settings, or its style file could not be read. */
    class ResourcesUnavailable(val reason: String) : ImmersiveMapVideoExportException("The map's resources could not be loaded: $reason")

    /** The encoder or the file refused: the device has no encoder for the codec at this size, or the file cannot be written. */
    class VideoWriterFailure(cause: Throwable?) : ImmersiveMapVideoExportException("The video could not be written: ${cause?.message ?: "no encoder"}", cause)

    class RenderFrameFailure : ImmersiveMapVideoExportException("A frame of the map could not be rendered")

    /** [ImmersiveMapTourVideoRecorder.cancel] ended the export. */
    class Cancelled : ImmersiveMapVideoExportException("The export was cancelled")
}

/** The annotations as the screen drew them, for a video to carry: a picture for each place, null for one that drew nothing. */
internal class AnnotationPictures(val coordinates: List<Double>, val anchor: ImmersiveMapAnnotationAnchor, val bitmaps: List<Bitmap?>, val density: Float)

/**
 * Exports a camera tour to a video file by rendering it off the screen.
 *
 * Give the recorder to a map ([ImmersiveMap]'s `tourVideoRecorder`,
 * [ImmersiveMapView.tourVideoRecorder]), which lends it the map's settings,
 * pins, annotations and layers of the app's data as they are when an
 * export starts, and call [export] with the shots an
 * [ImmersiveMapCameraTourController] would take.
 *
 * The frames are drawn one by one at a fixed step by a second engine with
 * no window: each waits for its tiles, the frame rate is exact, and the map
 * on the screen stays interactive. The attribution badge is not in the
 * video: add the attribution before publishing it.
 */
class ImmersiveMapTourVideoRecorder {
    /** Called on the main thread as the export goes on. */
    var onProgress: ((ImmersiveMapVideoExportProgress) -> Unit)? = null

    private val exporting = AtomicBoolean(false)
    private val cancelRequested = AtomicBoolean(false)
    private val main = Handler(Looper.getMainLooper())

    @Volatile
    private var view: ImmersiveMapView? = null

    /** Whether an export is running. */
    val isExporting: Boolean get() = exporting.get()

    internal fun attach(view: ImmersiveMapView) {
        this.view = view
    }

    /** A view that was replaced leaves the recorder with the one that took its place. */
    internal fun detach(view: ImmersiveMapView) {
        if (this.view === view) this.view = null
    }

    /**
     * Renders the tour into an MP4 file at [file], in the place of a file
     * already there. The tour is the one
     * [ImmersiveMapCameraTourController.start] flies: at once to
     * [establish] when given, then a flight and a hold for each shot,
     * once through. Safe to call from the main thread: the work is done
     * off it. Throws [ImmersiveMapVideoExportException], and an export
     * that failed or was cancelled leaves no file.
     */
    suspend fun export(
        shots: List<ImmersiveMapCameraTourShot>,
        establish: ImmersiveMapCameraPosition? = null,
        configuration: ImmersiveMapVideoExportConfiguration = ImmersiveMapVideoExportConfiguration.default,
        file: File,
    ) {
        if (!exporting.compareAndSet(false, true)) throw ImmersiveMapVideoExportException.ExportAlreadyInProgress()
        cancelRequested.set(false)
        try {
            val view = view ?: throw ImmersiveMapVideoExportException.NotAttached()
            if (shots.isEmpty()) throw ImmersiveMapVideoExportException.EmptyShots()
            configuration.validate()
            // The map as it is now: what changes on the screen later is not the export's.
            val scene = withContext(Dispatchers.Main.immediate) {
                val settings = view.settings ?: throw ImmersiveMapVideoExportException.ResourcesUnavailable("the map has no settings")
                Scene(
                    settings,
                    establish ?: view.currentCameraPosition(),
                    if (configuration.includesPins) view.pins?.shownPins().orEmpty() else emptyList(),
                    view.sceneModels?.models().orEmpty(),
                    if (configuration.includesAnnotations) view.annotationPictures?.invoke() else null,
                    view.layers?.let(::FixedLayers),
                )
            }
            withContext(Dispatchers.Default) {
                try {
                    run(view, scene, shots.toList(), configuration, file)
                } catch (failure: Throwable) {
                    file.delete()
                    throw failure
                }
            }
        } finally {
            exporting.set(false)
        }
    }

    /** Ends the running export: [export] throws [ImmersiveMapVideoExportException.Cancelled] and leaves no file. */
    fun cancel() {
        if (isExporting) cancelRequested.set(true)
    }

    private class Scene(val settings: ImmersiveMapSettings, val start: ImmersiveMapCameraPosition?, val pins: List<ImmersiveMapPin>, val models: List<ImmersiveMapSceneModel>, val annotations: AnnotationPictures?, val layers: FixedLayers?)

    /** The layers of the app's data as they are when the export starts: later changes to the controller do not reach it. */
    private class FixedLayers(controller: ImmersiveMapLayersController) {
        val inputLimitBytes = controller.inputLimitBytes
        val cacheLimitBytes = controller.cacheLimitBytes
        val registrations = controller.registrations()
        val layers = controller.engineLayers()
    }

    /** A shot on the export's own time: when its flight starts, how long it flies, how long it holds. */
    private class Segment(val shot: ImmersiveMapCameraTourShot, val start: Double, val flight: Double, val hold: Double) {
        val flightEnd get() = start + flight
        val end get() = start + flight + hold
    }

    private suspend fun checkCancelled() {
        coroutineContext.ensureActive()
        if (cancelRequested.get()) throw ImmersiveMapVideoExportException.Cancelled()
    }

    private fun report(phase: ImmersiveMapVideoExportProgress.Phase, done: Int, total: Int) {
        val progress = ImmersiveMapVideoExportProgress(phase, done, total)
        main.post { onProgress?.invoke(progress) }
    }

    private suspend fun run(view: ImmersiveMapView, scene: Scene, shots: List<ImmersiveMapCameraTourShot>, configuration: ImmersiveMapVideoExportConfiguration, file: File) {
        val context = view.context.applicationContext
        val bytes = try {
            scene.settings.read(context)
        } catch (failure: IOException) {
            throw ImmersiveMapVideoExportException.ResourcesUnavailable(failure.message ?: "the style file could not be opened")
        } catch (failure: MapEngineException) {
            throw ImmersiveMapVideoExportException.ResourcesUnavailable(failure.message ?: "the style file could not be read")
        }
        // The canvas a display keeps: a larger frame is the same picture drawn sharper, 1080p at two pixels a dp.
        val density = (min(configuration.width, configuration.height) / REFERENCE_SHORT_SIDE_DP).coerceIn(1f, 8f)
        val engine = try {
            ImmersiveMapEngine.offscreen(
                context.cacheDir.absolutePath, configuration.width, configuration.height, density, bytes, Locale.getDefault().toLanguageTag(),
                OverviewArchive.read(context), LabelImages.of(context), SystemFonts, TreeModels.read(context),
            )
        } catch (failure: MapEngineException.StyleFile) {
            throw ImmersiveMapVideoExportException.ResourcesUnavailable(failure.message ?: "the style file could not be read")
        } catch (failure: MapEngineException) {
            throw ImmersiveMapVideoExportException.GraphicsUnavailable(failure.message ?: "no engine")
        }
        var encoder: VideoEncoder? = null
        try {
            if (scene.pins.isNotEmpty()) {
                // A controller of the export's own: the pins of the screen go on changing.
                val controller = ImmersiveMapPinsController()
                controller.set(scene.pins)
                engine.setPinImages(controller.pictures)
                engine.setPins(controller.snapshot())
            }
            scene.layers?.takeIf { it.layers.isNotEmpty() }?.let { fixed ->
                engine.setLayerLimits(fixed.inputLimitBytes.coerceAtLeast(0L).toULong(), fixed.cacheLimitBytes.coerceAtLeast(0L).toULong())
                for ((name, registration) in fixed.registrations) registration.giveTo(engine, name)
                engine.setLayers(fixed.layers)
            }
            if (scene.models.isNotEmpty()) {
                // The models stand where the controller has them: a flight of one on the screen is not the export's.
                engine.setModelFiles(SceneModelFiles(view.context))
                engine.setSceneModels(scene.models.map { it.engineModel() }, emptyList(), emptyList(), emptyList())
            }
            scene.annotations?.let { annotations ->
                engine.setAnnotations(annotations.coordinates)
                engine.setFramePictures(framePictures(annotations, density))
            }
            scene.start?.let { engine.place(it) }
            val segments = plan(engine, shots)
            scene.start?.let { engine.place(it) } ?: engine.cameraPosition().let { engine.setCameraPosition(it[0], it[1], it[2], it[3], it[4]) }
            val total = segments.lastOrNull()?.end ?: 0.0
            val frameCount = (ceil(total * configuration.framesPerSecond).toInt() + 1).coerceAtLeast(1)
            report(ImmersiveMapVideoExportProgress.Phase.PREPARING, 0, frameCount)
            encoder = try {
                file.parentFile?.mkdirs()
                file.delete()
                VideoEncoder(file, configuration)
            } catch (failure: Exception) {
                throw ImmersiveMapVideoExportException.VideoWriterFailure(failure)
            }
            val step = 1.0 / configuration.framesPerSecond
            var sceneTime = preroll(engine, configuration.tileReadinessTimeout)
            val tour = Tour(engine, segments)
            for (frame in 0 until frameCount) {
                checkCancelled()
                tour.advance(frame * step)
                sceneTime += step
                engine.setFrameTime(sceneTime)
                renderSettled(engine, configuration.tileReadinessTimeout)
                try {
                    encoder.encode(frame * 1_000_000L / configuration.framesPerSecond) { engine.readVideoFrame(false) ?: throw ImmersiveMapVideoExportException.RenderFrameFailure() }
                } catch (failure: ImmersiveMapVideoExportException) {
                    throw failure
                } catch (failure: Exception) {
                    throw ImmersiveMapVideoExportException.VideoWriterFailure(failure)
                }
                report(ImmersiveMapVideoExportProgress.Phase.RENDERING, frame + 1, frameCount)
            }
            report(ImmersiveMapVideoExportProgress.Phase.FINISHING, frameCount, frameCount)
            try {
                encoder.finish(frameCount * 1_000_000L / configuration.framesPerSecond)
            } catch (failure: Exception) {
                throw ImmersiveMapVideoExportException.VideoWriterFailure(failure)
            }
        } finally {
            encoder?.release()
            engine.close()
        }
    }

    /**
     * When each shot flies and holds. A flight lands on its shot exactly,
     * so each starts where the one before it ended, and the engine itself
     * says which of them fly at all: a shot the camera is at already, or
     * one of no duration, takes no time, as in a tour on the screen.
     */
    private fun plan(engine: ImmersiveMapEngine, shots: List<ImmersiveMapCameraTourShot>): List<Segment> {
        var cursor = 0.0
        return shots.map { shot ->
            val duration = shot.options.seconds()
            val flies = duration > 0.0 && engine.fly(shot, duration, 0.0)
            engine.cancelAnimations()
            engine.place(shot.position)
            val hold = shot.holdAfter.takeIf { it.isFinite() && it.isPositive() }?.let { it.inWholeMilliseconds / 1000.0 } ?: 0.0
            Segment(shot, cursor, if (flies) duration else 0.0, hold).also { cursor = it.end }
        }
    }

    /** The tour on the export's own time, a frame after a frame. */
    private class Tour(private val engine: ImmersiveMapEngine, private val segments: List<Segment>) {
        private var current = 0
        private var flying = -1
        private var landed = -1

        /** Puts the camera where the tour has it at [time], seconds. The times only grow. */
        fun advance(time: Double) {
            while (current < segments.size) {
                val segment = segments[current]
                if (time >= segment.end) {
                    land(segment)
                    current += 1
                    continue
                }
                if (time < segment.flightEnd && segment.flight > 0.0) {
                    if (flying != current) {
                        flying = current
                        // From the segment's own start, so the flight is the same whatever the frame rate.
                        if (!engine.fly(segment.shot, segment.flight, segment.start)) {
                            land(segment)
                            return
                        }
                    }
                    if (!engine.advanceAnimations(time)) land(segment)
                } else {
                    land(segment)
                }
                return
            }
        }

        /** The camera exactly on a shot, once. */
        private fun land(segment: Segment) {
            if (landed >= current) return
            landed = current
            engine.cancelAnimations()
            engine.place(segment.shot.position)
        }
    }

    /**
     * Settles the scene before the first frame: draws frames that are not
     * kept, the scene's time going on so the fades end, until no tile,
     * terrain tile or model is on its way and nothing fades or moves, or the time is up. The
     * scene's time it ended at.
     */
    private suspend fun preroll(engine: ImmersiveMapEngine, timeout: Duration): Double {
        val deadline = SystemClock.elapsedRealtime() + timeout.inWholeMilliseconds
        var sceneTime = 0.0
        while (true) {
            checkCancelled()
            sceneTime += PREROLL_SCENE_STEP
            engine.setFrameTime(sceneTime)
            if (engine.render() < 0) throw ImmersiveMapVideoExportException.RenderFrameFailure()
            val waits = waitsForTiles(engine)
            if (!waits && !engine.isFading()) break
            if (SystemClock.elapsedRealtime() >= deadline) break
            if (waits) delay(TILE_WAIT_MILLIS)
        }
        return sceneTime
    }

    /** Draws the frame, and again as its tiles land, the scene's time held, until none is on its way or the time is up. */
    private suspend fun renderSettled(engine: ImmersiveMapEngine, timeout: Duration) {
        if (engine.render() < 0) throw ImmersiveMapVideoExportException.RenderFrameFailure()
        if (!waitsForTiles(engine)) return
        val deadline = SystemClock.elapsedRealtime() + timeout.inWholeMilliseconds
        while (waitsForTiles(engine) && SystemClock.elapsedRealtime() < deadline) {
            checkCancelled()
            delay(TILE_WAIT_MILLIS)
            if (engine.render() < 0) throw ImmersiveMapVideoExportException.RenderFrameFailure()
        }
    }

    /**
     * Whether a tile of the map, of the relief's terrain or of the models
     * is still on its way. On the relief a tile is placed with its terrain
     * or not at all, so a frame taken before the terrain is in has its
     * ground missing there.
     */
    private fun waitsForTiles(engine: ImmersiveMapEngine): Boolean =
        engine.pendingTileCount() > 0u || engine.pendingTerrainTileCount() > 0u || engine.pendingModelCount() > 0u

    /** The annotations' pictures at the video's scale, each with its corner's place from its coordinate. */
    private fun framePictures(annotations: AnnotationPictures, density: Float): List<FramePicture> {
        val scale = density / annotations.density
        return annotations.bitmaps.map { bitmap ->
            if (bitmap == null) return@map FramePicture(ByteArray(0), 0u, 0.0, 0.0)
            val width = (bitmap.width * scale).roundToInt().coerceAtLeast(1)
            val height = (bitmap.height * scale).roundToInt().coerceAtLeast(1)
            val scaled = if (width == bitmap.width && height == bitmap.height) bitmap else Bitmap.createScaledBitmap(bitmap, width, height, true)
            // The bitmap's bytes are premultiplied RGBA rows, as the engine lays them.
            val pixels = ByteBuffer.allocate(width * height * 4)
            scaled.copyPixelsToBuffer(pixels)
            FramePicture(pixels.array(), width.toUInt(), -width * annotations.anchor.x.toDouble(), -height * annotations.anchor.y.toDouble())
        }
    }

    private companion object {
        /** The short side of the canvas an export is composed for, dp: 1080p is drawn at two pixels a dp. */
        const val REFERENCE_SHORT_SIDE_DP = 540f
        const val PREROLL_SCENE_STEP = 0.1
        const val TILE_WAIT_MILLIS = 30L
    }
}

private fun ImmersiveMapEngine.place(position: ImmersiveMapCameraPosition) {
    setCameraPosition(position.latitudeDegrees, position.longitudeDegrees, position.zoom, position.bearing.toDouble(), position.pitch.toDouble())
}

/** A flight's duration in seconds, none for one that is not a time. */
private fun ImmersiveMapCameraFlightOptions.seconds() = if (duration.isFinite() && duration.isPositive()) duration.inWholeMilliseconds / 1000.0 else 0.0

private fun ImmersiveMapEngine.fly(shot: ImmersiveMapCameraTourShot, duration: Double, now: Double): Boolean {
    val position = shot.position
    return flyTo(
        position.latitudeDegrees, position.longitudeDegrees, position.zoom, position.bearing.toDouble(), position.pitch.toDouble(), duration,
        when (shot.options.routeStyle) {
            ImmersiveMapCameraFlightRouteStyle.AUTOMATIC -> FlightRouteStyle.AUTOMATIC
            ImmersiveMapCameraFlightRouteStyle.MERCATOR_SHORTEST_PATH -> FlightRouteStyle.MERCATOR_SHORTEST_PATH
            ImmersiveMapCameraFlightRouteStyle.GREAT_CIRCLE -> FlightRouteStyle.GREAT_CIRCLE
        },
        when (shot.options.altitudeStyle) {
            ImmersiveMapCameraFlightAltitudeStyle.DIRECT -> FlightAltitudeStyle.DIRECT
            ImmersiveMapCameraFlightAltitudeStyle.OVERVIEW_FIRST -> FlightAltitudeStyle.OVERVIEW_FIRST
        },
        now,
    )
}

/**
 * The device's encoder and the MP4 it fills. A frame is handed over as
 * 4:2:0 planes, BT.709 in the limited range, with its own time, so the
 * file's frame rate is exact however long a frame took to draw.
 */
private class VideoEncoder(file: File, private val configuration: ImmersiveMapVideoExportConfiguration) {
    private val codec: MediaCodec
    private val muxer: MediaMuxer
    private val info = MediaCodec.BufferInfo()
    private var track = -1
    private var muxing = false
    private var released = false

    init {
        val format = MediaFormat.createVideoFormat(configuration.codec.mime, configuration.width, configuration.height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            setInteger(MediaFormat.KEY_BIT_RATE, configuration.resolvedAverageBitRate)
            setInteger(MediaFormat.KEY_FRAME_RATE, configuration.framesPerSecond)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT709)
            setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED)
            setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_SDR_VIDEO)
        }
        codec = MediaCodec.createEncoderByType(configuration.codec.mime)
        try {
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()
            muxer = MediaMuxer(file.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        } catch (failure: Exception) {
            codec.release()
            throw failure
        }
    }

    /** Encodes the frame [frame] gives, the luma plane and then the two chroma planes, at [timeMicros]. */
    fun encode(timeMicros: Long, frame: () -> ByteArray) {
        val index = input()
        val size = codec.getInputBuffer(index)?.capacity() ?: 0
        val image = codec.getInputImage(index) ?: throw IOException("the encoder gives no image to fill")
        val bytes = frame()
        val (width, height) = configuration.width to configuration.height
        val (chromaWidth, chromaHeight) = width / 2 to height / 2
        val planes = image.planes
        fill(planes[0].buffer, planes[0].rowStride, planes[0].pixelStride, bytes, 0, width, height)
        fill(planes[1].buffer, planes[1].rowStride, planes[1].pixelStride, bytes, width * height, chromaWidth, chromaHeight)
        fill(planes[2].buffer, planes[2].rowStride, planes[2].pixelStride, bytes, width * height + chromaWidth * chromaHeight, chromaWidth, chromaHeight)
        codec.queueInputBuffer(index, 0, size, timeMicros, 0)
        drain(end = false)
    }

    /** One plane into the encoder's, which has its own length of a row and, where the chroma is in pairs, its own step. */
    private fun fill(target: ByteBuffer, rowStride: Int, pixelStride: Int, source: ByteArray, offset: Int, width: Int, height: Int) {
        if (pixelStride == 1) {
            for (row in 0 until height) {
                target.position(row * rowStride)
                target.put(source, offset + row * width, width)
            }
            return
        }
        for (row in 0 until height) {
            var at = row * rowStride
            var from = offset + row * width
            for (column in 0 until width) {
                target.put(at, source[from++])
                at += pixelStride
            }
        }
    }

    /** An input buffer of the encoder's, what it has encoded written out while it has none free. */
    private fun input(): Int {
        val deadline = SystemClock.elapsedRealtime() + STALL_MILLIS
        while (true) {
            val index = codec.dequeueInputBuffer(WAIT_MICROS)
            if (index >= 0) return index
            drain(end = false)
            if (SystemClock.elapsedRealtime() > deadline) throw IOException("the encoder takes no more frames")
        }
    }

    /** Writes what the encoder has ready to the file, and with [end] all of it to the stream's end. */
    private fun drain(end: Boolean) {
        val deadline = SystemClock.elapsedRealtime() + STALL_MILLIS
        while (true) {
            val index = codec.dequeueOutputBuffer(info, if (end) WAIT_MICROS else 0)
            when {
                index == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!end) return
                    if (SystemClock.elapsedRealtime() > deadline) throw IOException("the encoder did not finish")
                }
                index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    track = muxer.addTrack(codec.outputFormat)
                    muxer.start()
                    muxing = true
                }
                index >= 0 -> {
                    val data = codec.getOutputBuffer(index)
                    // The stream's parameters are in the track's format already.
                    val isSample = info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0
                    if (isSample && data != null && muxing) muxer.writeSampleData(track, data, info)
                    codec.releaseOutputBuffer(index, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return
                }
            }
        }
    }

    /** Ends the stream at [timeMicros] and closes the file. */
    fun finish(timeMicros: Long) {
        codec.queueInputBuffer(input(), 0, 0, timeMicros, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
        drain(end = true)
        codec.stop()
        if (muxing) muxer.stop()
        muxing = false
        release()
    }

    /** Lets go of the encoder and the file, finished or not. */
    fun release() {
        if (released) return
        released = true
        runCatching { codec.release() }
        runCatching { muxer.release() }
    }

    private companion object {
        const val WAIT_MICROS = 10_000L
        const val STALL_MILLIS = 10_000L
    }
}
