// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import android.graphics.Bitmap
import io.github.artembobkin.immersivemap.engine.ImmersiveMapEngine
import io.github.artembobkin.immersivemap.engine.MapEngineException
import java.io.IOException
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.coroutineContext
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

/**
 * A size of the map's frame in pixels: the size a platform asks for an
 * image or a video, so a frame of the map is ready to post there. A
 * picture takes it with [ImmersiveMapStillConfiguration]. The presets are
 * each platform's recommended upload size. A side below one pixel is taken
 * as one.
 */
class ImmersiveMapFrameFormat(pixelWidth: Int, pixelHeight: Int) {
    /** The frame's width in pixels. */
    val pixelWidth = pixelWidth.coerceAtLeast(1)

    /** The frame's height in pixels. */
    val pixelHeight = pixelHeight.coerceAtLeast(1)

    /** The width over the height: 0.8 for a 4:5 portrait, 1.78 for 16:9. */
    val aspectRatio: Double get() = pixelWidth.toDouble() / pixelHeight

    override fun equals(other: Any?) = other is ImmersiveMapFrameFormat && other.pixelWidth == pixelWidth && other.pixelHeight == pixelHeight

    override fun hashCode() = 31 * pixelWidth + pixelHeight

    override fun toString() = "ImmersiveMapFrameFormat($pixelWidth x $pixelHeight)"

    companion object {
        /** A Threads post: 4:5, 1080 x 1350. */
        val threadsPost = ImmersiveMapFrameFormat(1080, 1350)

        /** A square Threads post: 1:1, 1080 x 1080. */
        val threadsSquare = ImmersiveMapFrameFormat(1080, 1080)

        /** A Threads video: 9:16, 1080 x 1920. */
        val threadsVideo = ImmersiveMapFrameFormat(1080, 1920)

        /** An X image in landscape: 16:9, 1600 x 900. */
        val xLandscape = ImmersiveMapFrameFormat(1600, 900)

        /** A square X image: 1:1, 1080 x 1080. */
        val xSquare = ImmersiveMapFrameFormat(1080, 1080)

        /** An X video: 16:9, 1920 x 1080. */
        val xVideo = ImmersiveMapFrameFormat(1920, 1080)

        /** An Instagram feed post: 4:5, 1080 x 1350. */
        val instagramFeed = ImmersiveMapFrameFormat(1080, 1350)

        /** An Instagram post as the profile grid shows it: 3:4, 1080 x 1440. */
        val instagramGrid = ImmersiveMapFrameFormat(1080, 1440)

        /** Instagram Reels and Stories: 9:16, 1080 x 1920. */
        val instagramReels = ImmersiveMapFrameFormat(1080, 1920)

        /** A TikTok video: 9:16, 1080 x 1920. */
        val tikTokVideo = ImmersiveMapFrameFormat(1080, 1920)

        /** A YouTube video: 16:9, 1920 x 1080. */
        val youTubeVideo = ImmersiveMapFrameFormat(1920, 1080)

        /** A YouTube Short: 9:16, 1080 x 1920. */
        val youTubeShorts = ImmersiveMapFrameFormat(1080, 1920)

        /** A LinkedIn post in portrait: 4:5, 1080 x 1350. */
        val linkedInPortrait = ImmersiveMapFrameFormat(1080, 1350)

        /** A LinkedIn link preview: 1.91:1, 1200 x 627. */
        val linkedInLink = ImmersiveMapFrameFormat(1200, 627)

        /** A Facebook feed post: 4:5, 1080 x 1350. */
        val facebookFeed = ImmersiveMapFrameFormat(1080, 1350)

        /** A Facebook link preview: 1.91:1, 1200 x 630. */
        val facebookLink = ImmersiveMapFrameFormat(1200, 630)

        /** A GitHub repository's social preview: 2:1, 1280 x 640. */
        val gitHubSocialPreview = ImmersiveMapFrameFormat(1280, 640)

        /** Full HD: 16:9, 1920 x 1080. */
        val fullHD = ImmersiveMapFrameFormat(1920, 1080)

        /** 4K UHD: 16:9, 3840 x 2160. */
        val uhd4K = ImmersiveMapFrameFormat(3840, 2160)
    }
}

/** How one still of the map is rendered ([ImmersiveMapStillRecorder]). */
data class ImmersiveMapStillConfiguration(
    /** The picture's width in pixels, within 1..16384. */
    val width: Int = 1920,
    /** The picture's height in pixels, within 1..16384. */
    val height: Int = 1080,
    /**
     * The picture's pixels per dp, the number a screen reports as its
     * density. It is not a size multiplier: [width] and [height] are the
     * pixels already. It says how large a dp is, which the label sizes
     * and the pins are measured in: at 1 a 1024 pixel picture has the
     * labels of a 1024 dp view, at 2 those of a 512 dp one.
     */
    val pixelsPerDp: Float = 2f,
    /**
     * How long the capture may wait for the scene to arrive before the
     * frame is taken with what is there: the tiles over the network and
     * the fades of the labels. A still has no next frame to correct
     * itself in. At zero the capture takes what a handful of frames made,
     * which with nothing cached is an empty map.
     */
    val settleTimeout: Duration = 10.seconds,
) {
    /** A still of [format]'s size, [ImmersiveMapFrameFormat.threadsPost] for 1080 x 1350. */
    constructor(format: ImmersiveMapFrameFormat, pixelsPerDp: Float = 2f, settleTimeout: Duration = 10.seconds) :
        this(format.pixelWidth, format.pixelHeight, pixelsPerDp, settleTimeout)

    /** The picture's size as a frame format. */
    val format: ImmersiveMapFrameFormat get() = ImmersiveMapFrameFormat(width, height)

    /** Throws [ImmersiveMapStillCaptureException.InvalidConfiguration] naming the first value out of range. */
    fun validate() {
        if (width !in 1..MAXIMUM_SIDE) throw ImmersiveMapStillCaptureException.InvalidConfiguration("width must be within 1..$MAXIMUM_SIDE")
        if (height !in 1..MAXIMUM_SIDE) throw ImmersiveMapStillCaptureException.InvalidConfiguration("height must be within 1..$MAXIMUM_SIDE")
        if (!(pixelsPerDp > 0f && pixelsPerDp <= 8f)) throw ImmersiveMapStillCaptureException.InvalidConfiguration("pixelsPerDp must be greater than 0 and at most 8")
        if (settleTimeout.isNegative()) throw ImmersiveMapStillCaptureException.InvalidConfiguration("settleTimeout must not be negative")
    }

    companion object {
        private const val MAXIMUM_SIDE = 16384
        val default = ImmersiveMapStillConfiguration()
    }
}

/** Why a still capture could not make its picture. A cancelled capture throws the coroutine's own CancellationException. */
sealed class ImmersiveMapStillCaptureException(message: String) : Exception(message) {
    /** Another capture on the recorder has not finished. */
    class CaptureAlreadyInProgress : ImmersiveMapStillCaptureException("A capture is already running on this recorder")

    /** A value of the configuration is out of range: [field] says which. */
    class InvalidConfiguration(val field: String) : ImmersiveMapStillCaptureException("Invalid still capture configuration: $field")

    /** The device has no Vulkan the engine can draw a picture with: [reason] is the engine's. */
    class GraphicsUnavailable(val reason: String) : ImmersiveMapStillCaptureException("The map cannot be drawn on this device: $reason")

    /** The style file could not be read, or a modifier set what it may not hold. */
    class ResourcesUnavailable(val reason: String) : ImmersiveMapStillCaptureException("The map's resources could not be loaded: $reason")

    /** The engine did not draw the frame. */
    class RenderFrameFailure : ImmersiveMapStillCaptureException("The map frame could not be rendered")

    /** The drawn pixels could not be made a bitmap. */
    class ImageCreationFailure : ImmersiveMapStillCaptureException("The rendered frame could not be converted into an image")
}

/**
 * Renders one frame of the map with no view and hands it back as a bitmap:
 * a thumbnail, a picture to share, a batch of reference renders.
 *
 * It takes the settings, the camera, the pins and the 3D models as
 * values, and draws them with an engine of its own, so a map on the screen
 * keeps its state and stays interactive. The two share the tiles kept on
 * the device. The capture settles the scene before it takes the frame: it
 * waits for the tiles and the models its camera needs and lets the labels'
 * fades end.
 *
 * ```
 * val bitmap = ImmersiveMapStillRecorder(context).capture(
 *     settings = ImmersiveMapSettings(ImmersiveMapStyleFile.day),
 *     camera = ImmersiveMapCameraPosition(55.75, 37.61, zoom = 14.0),
 *     configuration = ImmersiveMapStillConfiguration(width = 1280, height = 720),
 * )
 * ```
 *
 * Annotations are the app's composables over the map and are not in the
 * picture, and neither is the attribution badge: add the attribution
 * before publishing a captured picture.
 *
 * The frame handed back is always drawn at one scene time, so nothing the
 * clock animates lands on another phase between two captures. Rasterization
 * is not the same to the bit on every GPU: compare captures with a small
 * tolerance.
 */
class ImmersiveMapStillRecorder(context: Context) {
    private val context = context.applicationContext
    private val capturing = AtomicBoolean(false)

    /** Whether a capture is running. */
    val isCapturing: Boolean get() = capturing.get()

    /**
     * Renders one frame and returns it. [camera] is where to look from,
     * and null is where an untouched map starts. [layers] is the
     * controller whose layers of the app's own data to draw, as they are
     * when the capture starts: the capture waits for their sources to be
     * read and for them to be prepared. Safe to call from the
     * main thread: the work is done off it. Throws
     * [ImmersiveMapStillCaptureException].
     */
    suspend fun capture(
        settings: ImmersiveMapSettings,
        camera: ImmersiveMapCameraPosition? = null,
        pins: List<ImmersiveMapPin> = emptyList(),
        layers: ImmersiveMapLayersController? = null,
        sceneModels: List<ImmersiveMapSceneModel> = emptyList(),
        configuration: ImmersiveMapStillConfiguration = ImmersiveMapStillConfiguration.default,
    ): Bitmap {
        if (!capturing.compareAndSet(false, true)) throw ImmersiveMapStillCaptureException.CaptureAlreadyInProgress()
        try {
            configuration.validate()
            return withContext(Dispatchers.Default) { captured(settings, camera, pins, layers, sceneModels, configuration) }
        } finally {
            capturing.set(false)
        }
    }

    private suspend fun captured(settings: ImmersiveMapSettings, camera: ImmersiveMapCameraPosition?, pins: List<ImmersiveMapPin>, layers: ImmersiveMapLayersController?, sceneModels: List<ImmersiveMapSceneModel>, configuration: ImmersiveMapStillConfiguration): Bitmap {
        val bytes = try {
            settings.read(context)
        } catch (failure: IOException) {
            throw ImmersiveMapStillCaptureException.ResourcesUnavailable(failure.message ?: "the style file could not be opened")
        } catch (failure: MapEngineException) {
            throw ImmersiveMapStillCaptureException.ResourcesUnavailable(failure.message ?: "the style file could not be read")
        }
        val engine = try {
            ImmersiveMapEngine.offscreen(
                context.cacheDir.absolutePath, configuration.width, configuration.height, configuration.pixelsPerDp, bytes, Locale.getDefault().toLanguageTag(),
                OverviewArchive.read(context), LabelImages.of(context), SystemFonts, TreeModels.read(context),
            )
        } catch (failure: MapEngineException.StyleFile) {
            throw ImmersiveMapStillCaptureException.ResourcesUnavailable(failure.message ?: "the style file could not be read")
        } catch (failure: MapEngineException) {
            throw ImmersiveMapStillCaptureException.GraphicsUnavailable(failure.message ?: "no engine")
        }
        // The engine lives for one capture.
        try {
            camera?.let { engine.setCameraPosition(it.latitudeDegrees, it.longitudeDegrees, it.zoom, it.bearing.toDouble(), it.pitch.toDouble()) }
            if (pins.isNotEmpty()) {
                // A controller of the capture's own: one of a live map's would hand its pictures to two engines.
                val controller = ImmersiveMapPinsController()
                controller.set(pins)
                engine.setPinImages(controller.pictures)
                engine.setPins(controller.snapshot())
            }
            layers?.takeIf { it.layers.isNotEmpty() }?.let { controller ->
                engine.setLayerLimits(controller.inputLimitBytes.coerceAtLeast(0L).toULong(), controller.cacheLimitBytes.coerceAtLeast(0L).toULong())
                for ((name, registration) in controller.registrations()) registration.giveTo(engine, name)
                engine.setLayers(controller.engineLayers())
            }
            if (sceneModels.isNotEmpty()) {
                engine.setModelFiles(SceneModelFiles(context))
                engine.setSceneModels(sceneModels.map { it.engineModel() }, emptyList(), emptyList(), emptyList())
            }
            settle(engine, configuration.settleTimeout)
            // The frame that is read back, at a time that does not depend on how long the settling took.
            engine.setFrameTime(FINAL_SCENE_TIME)
            if (engine.render() < 0) throw ImmersiveMapStillCaptureException.RenderFrameFailure()
            val pixels = engine.readPixels() ?: throw ImmersiveMapStillCaptureException.RenderFrameFailure()
            if (pixels.size != configuration.width * configuration.height * 4) throw ImmersiveMapStillCaptureException.ImageCreationFailure()
            return try {
                // The engine's rows are RGBA bytes, top first: the bitmap's own layout.
                Bitmap.createBitmap(configuration.width, configuration.height, Bitmap.Config.ARGB_8888).apply { copyPixelsFromBuffer(ByteBuffer.wrap(pixels)) }
            } catch (failure: RuntimeException) {
                throw ImmersiveMapStillCaptureException.ImageCreationFailure()
            } catch (failure: OutOfMemoryError) {
                throw ImmersiveMapStillCaptureException.ImageCreationFailure()
            }
        } finally {
            engine.close()
        }
    }

    /**
     * Draws until the scene has stopped changing: no tile, terrain tile,
     * model mesh, model tile or layer mesh on its way and no fade, rise or
     * move going on. The scene's time goes on by a step with every pass, so
     * the fades end in a handful of frames.
     */
    private suspend fun settle(engine: ImmersiveMapEngine, timeout: Duration) {
        val started = TimeSource.Monotonic.markNow()
        var passes = 0
        while (true) {
            coroutineContext.ensureActive()
            engine.setFrameTime(passes * SCENE_TIME_STEP)
            if (engine.render() < 0) throw ImmersiveMapStillCaptureException.RenderFrameFailure()
            passes += 1
            val waits = engine.pendingTileCount() > 0u || engine.pendingTerrainTileCount() > 0u || engine.pendingLayerMeshes() > 0u || engine.pendingModelCount() > 0u
            if (!waits && !engine.isFading()) return
            if (passes >= MINIMUM_SETTLE_PASSES && started.elapsedNow() >= timeout) return
            if (passes >= MAXIMUM_SETTLE_PASSES) return
            if (waits) delay(TILE_WAIT_MILLIS)
        }
    }

    private companion object {
        /** How much scene time a settle pass covers: larger than a frame, as the fades are being ended and not watched. */
        const val SCENE_TIME_STEP = 0.25

        /** Passes drawn whatever the timeout says: two seconds of scene time, past any fade a style sets. */
        const val MINIMUM_SETTLE_PASSES = 8

        /** The most passes, so the scene's time stays before [FINAL_SCENE_TIME]. */
        const val MAXIMUM_SETTLE_PASSES = 200

        /** The scene time the captured frame is taken at. */
        const val FINAL_SCENE_TIME = 60.0

        const val TILE_WAIT_MILLIS = 50L
    }
}
