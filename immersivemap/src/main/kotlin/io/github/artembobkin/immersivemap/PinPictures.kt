// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.util.Base64
import android.util.Log
import androidx.compose.ui.graphics.asAndroidPath
import androidx.compose.ui.graphics.vector.PathParser
import io.github.artembobkin.immersivemap.engine.EnginePinImages
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.max

/**
 * The pictures of a controller's pins, drawn for the engine with
 * `android.graphics` when it asks: a pin's bitmap at the size of its place
 * in the atlas, a counter, and the coverage of a shape of the app's own.
 * The engine asks on the thread that draws the map, a few pictures a
 * frame, and only for pins that came into view.
 */
internal class PinPictures : EnginePinImages {
    /** A bitmap as it was drawn last: one an app draws into again is another picture. */
    private class Drawn(val bitmap: Bitmap) {
        val generation = bitmap.generationId

        override fun equals(other: Any?) = other is Drawn && other.bitmap === bitmap && other.generation == generation

        override fun hashCode() = 31 * System.identityHashCode(bitmap) + generation
    }

    /** The names the engine knows the shown bitmaps by. Under the controller's lock. */
    private var names = HashMap<Drawn, Long>()
    private var nextName = 1L

    /** The shown bitmaps by name, read when the engine asks for one. */
    private val bitmaps = ConcurrentHashMap<Long, Bitmap>()

    /** The name of each of the bitmaps the pins show now, in their order. The others are let go of. */
    fun names(shown: List<Bitmap>): LongArray {
        val kept = HashMap<Drawn, Long>()
        val result = LongArray(shown.size) { index ->
            val drawn = Drawn(shown[index])
            kept.getOrPut(drawn) { names[drawn] ?: nextName++ }.also { bitmaps[it] = drawn.bitmap }
        }
        names = kept
        bitmaps.keys.retainAll(kept.values.toSet())
        return result
    }

    override fun picture(image: ULong, size: UInt): ByteArray? {
        val source = bitmaps[image.toLong()]?.takeUnless { it.isRecycled } ?: return null
        val side = size.toInt()
        // A canvas of the CPU draws no bitmap that lives on the GPU.
        var scaled = if (source.config == Bitmap.Config.HARDWARE) source.copy(Bitmap.Config.ARGB_8888, false) ?: return null else source
        // By halves down to the size: each step averages four pixels, where one step would skip most of a large picture.
        while (scaled.width >= side * 2 && scaled.height >= side * 2) {
            val half = Bitmap.createScaledBitmap(scaled, max(scaled.width / 2, side), max(scaled.height / 2, side), true)
            if (scaled !== source) scaled.recycle()
            scaled = half
        }
        val last = scaled
        return rgba(side) { canvas -> canvas.drawBitmap(last, null, RectF(0f, 0f, side.toFloat(), side.toFloat()), FILTERED) }.also {
            if (last !== source) last.recycle()
        }
    }

    /** A white circle with a faint ring and the number in near black, three digits and more squeezed to fit (the web's `drawPinCountBadge`). */
    override fun countBadge(text: String, size: UInt): ByteArray? {
        val side = size.toInt()
        val middle = side / 2f
        val radius = middle - max(side * 0.05f, 1.5f)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        return rgba(side) { canvas ->
            paint.color = Color.WHITE
            canvas.drawCircle(middle, middle, radius, paint)
            paint.style = Paint.Style.STROKE
            paint.strokeWidth = max(side * 0.03f, 1f)
            paint.color = 0x1A000000
            canvas.drawCircle(middle, middle, radius, paint)
            paint.style = Paint.Style.FILL
            paint.color = Color.rgb(20, 20, 20)
            paint.typeface = Typeface.DEFAULT_BOLD
            paint.textAlign = Paint.Align.CENTER
            paint.textSize = side * 0.44f * when {
                text.length <= 2 -> 1f
                text.length == 3 -> 0.82f
                else -> 0.66f
            }
            canvas.drawText(text, middle, middle - (paint.ascent() + paint.descent()) / 2, paint)
        }
    }

    override fun shapeCoverage(paths: List<String>, maskUrl: String?, side: UInt, margin: Double): ByteArray? = try {
        val size = side.toInt()
        val inset = (size * margin).toFloat()
        val square = RectF(inset, inset, size - inset, size - inset)
        if (maskUrl != null) maskCoverage(maskUrl, size, square) else pathCoverage(paths, size, square)
    } catch (failure: IllegalArgumentException) {
        Log.w("ImmersiveMap", "the pins' shape could not be drawn", failure)
        null
    }

    /** The outlines, SVG path data in a unit square, filled into [square]. */
    private fun pathCoverage(paths: List<String>, size: Int, square: RectF): ByteArray {
        val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ALPHA_8)
        val canvas = Canvas(bitmap)
        canvas.clipRect(square)
        val toSquare = Matrix().apply { setRectToRect(RectF(0f, 0f, 1f, 1f), square, Matrix.ScaleToFit.FILL) }
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        for (data in paths) {
            val path = Path(PathParser().parsePathString(data).toPath().asAndroidPath())
            path.transform(toSquare)
            canvas.drawPath(path, paint)
        }
        return ByteBuffer.allocate(size * size).also(bitmap::copyPixelsToBuffer).array().also { bitmap.recycle() }
    }

    /** The picture of a shape, the shape where it is light and opaque, stretched into [square]. */
    private fun maskCoverage(url: String, size: Int, square: RectF): ByteArray? {
        val mask = ImmersiveMapPinShape.pictureOf(url)
        if (mask == null) {
            Log.w("ImmersiveMap", "the pins' mask is no picture of a data: URL")
            return null
        }
        val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        // Over black, a transparent part of the mask and a black one read the same.
        bitmap.eraseColor(Color.BLACK)
        Canvas(bitmap).drawBitmap(mask, null, square, FILTERED)
        val pixels = IntArray(size * size).also { bitmap.getPixels(it, 0, size, 0, 0, size, size) }
        bitmap.recycle()
        return ByteArray(pixels.size) { index ->
            val pixel = pixels[index]
            val luminance = 0.299 * Color.red(pixel) + 0.587 * Color.green(pixel) + 0.114 * Color.blue(pixel)
            if (luminance >= 128) -1 else 0
        }
    }

    private companion object {
        val FILTERED = Paint(Paint.FILTER_BITMAP_FLAG)

        /** What [draw] leaves on a clear square of [side] pixels: red, green, blue and alpha, the colour multiplied by the alpha, the top row first. */
        inline fun rgba(side: Int, draw: (Canvas) -> Unit): ByteArray {
            val bitmap = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
            draw(Canvas(bitmap))
            return ByteBuffer.allocate(side * side * 4).also(bitmap::copyPixelsToBuffer).array().also { bitmap.recycle() }
        }
    }
}

/**
 * The shape every pin of a map is drawn in (the Swift engine's `PinShape`),
 * for [ImmersiveMapSettings.pinSettings]. A shape is described in a unit
 * square with its origin in the top left corner and y down.
 */
class ImmersiveMapPinShape private constructor(
    /** The shape as the style file holds it. */
    internal val json: String,
) {
    override fun equals(other: Any?) = other is ImmersiveMapPinShape && other.json == json

    override fun hashCode() = json.hashCode()

    companion object {
        /** The height of a rounded rectangle's tail, half its width where it leaves the body, and how deep its wedge reaches into the body. */
        private const val TAIL_HEIGHT = 0.06f
        private const val TAIL_HALF_WIDTH = 0.09f
        private const val TAIL_DEPTH = 0.1f

        /** The height of the bubble's tail. */
        private const val BUBBLE_TAIL_HEIGHT = 0.046875f

        private val UNIT = RectF(0f, 0f, 1f, 1f)

        private fun shape(kind: String, anchorX: Float, anchorY: Float, pictureArea: RectF, more: String = "") = ImmersiveMapPinShape(
            """{"kind":"$kind","anchor":{"x":${anchorX.coerceIn(0f, 1f)},"y":${anchorY.coerceIn(0f, 1f)}},""" +
                """"pictureArea":{"x":${pictureArea.left},"y":${pictureArea.top},"width":${pictureArea.width()},"height":${pictureArea.height()}}$more}""",
        )

        /** [area] inside the unit square, the whole square for none or one with nothing in it. */
        private fun pictureArea(area: RectF?): RectF =
            area?.let(::RectF)?.takeIf { it.intersect(UNIT) && it.width() > 0f && it.height() > 0f } ?: UNIT

        /** The engine's own shape: a rounded square with a small tail that points at the pin's place. */
        val bubble = shape("bubble", 0.5f, 1f, RectF(0f, 0f, 1f, 1f - BUBBLE_TAIL_HEIGHT))

        /** A circle centred on the pin's place. */
        val circle = roundedRectangle(0.5f)

        /**
         * A rounded rectangle, its corners' radius a part of the pin's
         * size from 0 (a square) to 0.5 (a circle). With a [tail] the tip
         * of the tail stands on the pin's coordinate, without one the
         * centre of the shape does.
         */
        fun roundedRectangle(cornerRadius: Float, tail: Boolean = false): ImmersiveMapPinShape {
            val height = if (tail) 1f - TAIL_HEIGHT else 1f
            val r = cornerRadius.coerceIn(0f, 0.5f) * height
            val body = if (r == 0f) {
                "M0,0H1V${height}H0Z"
            } else {
                "M$r,0H${1 - r}A$r,$r 0 0 1 1,${r}V${height - r}A$r,$r 0 0 1 ${1 - r},${height}H${r}A$r,$r 0 0 1 0,${height - r}V${r}A$r,$r 0 0 1 $r,0Z"
            }
            if (!tail) return shape("paths", 0.5f, 0.5f, UNIT, ""","paths":["$body"]""")
            // A wedge from inside the body down to the tip, as wide as the tail where it crosses the body's lower edge.
            val half = TAIL_HALF_WIDTH * (TAIL_HEIGHT + TAIL_DEPTH) / TAIL_HEIGHT
            val wedge = "M${0.5f - half},${height - TAIL_DEPTH}L${0.5f + half},${height - TAIL_DEPTH}L0.5,1Z"
            return shape("paths", 0.5f, 1f, RectF(0f, 0f, 1f, height), ""","paths":["$body","$wedge"]""")
        }

        /**
         * A shape of the app's own: a closed outline as SVG path data
         * (`"M0.5,0L1,1H0Z"`), filled. What lies outside the unit square
         * is cut off. ([anchorX], [anchorY]) is the point that stands on
         * the pin's coordinate, a pointer's tip for a shape that has one.
         * [pictureArea] is where the pin's picture is laid, the outline's
         * bounds with null: give it when the shape has a part the picture
         * should not reach. Throws for what is not path data.
         */
        fun path(svgPathData: String, anchorX: Float = 0.5f, anchorY: Float = 1f, pictureArea: RectF? = null): ImmersiveMapPinShape {
            val bounds = RectF().also { PathParser().parsePathString(svgPathData).toPath().asAndroidPath().computeBounds(it, true) }
            return shape("paths", anchorX, anchorY, pictureArea(pictureArea ?: bounds), ""","paths":[${org.json.JSONObject.quote(svgPathData)}]""")
        }

        /**
         * A shape taken from a picture of it: the pin is where the picture
         * is light and opaque, and is not where it is black or
         * transparent. The picture is stretched to a square, and 256
         * pixels a side are enough. [pictureArea] is the whole square with
         * null.
         */
        fun mask(mask: Bitmap, anchorX: Float = 0.5f, anchorY: Float = 1f, pictureArea: RectF? = null): ImmersiveMapPinShape {
            val png = java.io.ByteArrayOutputStream().also { mask.compress(Bitmap.CompressFormat.PNG, 100, it) }.toByteArray()
            val url = DATA_URL_START + Base64.encodeToString(png, Base64.NO_WRAP)
            return shape("mask", anchorX, anchorY, pictureArea(pictureArea), ""","maskURL":"$url"""")
        }

        /** No frame: the pin is its picture alone, cut by the picture's own alpha, with no outline and no fill. */
        fun picture(anchorX: Float = 0.5f, anchorY: Float = 0.5f) = shape("picture", anchorX, anchorY, UNIT)

        private const val DATA_URL_START = "data:image/png;base64,"

        /** The picture a `data:` URL holds in base64, null for another URL and for what is no picture. */
        internal fun pictureOf(url: String): Bitmap? {
            if (!url.startsWith("data:")) return null
            val bytes = Base64.decode(url.substringAfter(";base64,", ""), Base64.DEFAULT)
            return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        }
    }
}
