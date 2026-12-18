// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.Typeface
import android.icu.text.BreakIterator
import android.os.Build
import android.os.LocaleList
import io.github.artembobkin.immersivemap.engine.EngineFonts
import java.nio.ByteBuffer
import kotlin.math.ceil
import kotlin.math.floor

/**
 * The system's fonts, as the engine sets the map's text with them (the
 * web's worker canvas, `system-glyph-canvas.ts`): every script the device
 * has a font for, shaped, and fallen back by the device's locales as the
 * system does, with nothing shipped.
 *
 * A piece of text, a character with its marks or a whole word of a script
 * whose letters join, is measured and drawn alone from its place on the
 * baseline, at the atlas's em. Its picture is the whole pixels its ink
 * covers and a margin of half the distance range round them. The engine
 * measures from the threads that parse the tiles and draws from the
 * render thread, so each thread has its own paints.
 */
internal object SystemFonts : EngineFonts {
    /** Pixels per em: the atlas's (`system_glyphs::EM_TEXELS`). */
    private const val EM = 48f

    /** The pixels a picture reaches past the ink on every side: half the distance range, 16. */
    private const val MARGIN = 8f

    /** The widest and the tallest a picture is drawn: a longer word is not shown. */
    private const val MAXIMUM_PICTURE_WIDTH = 1536f
    private const val MAXIMUM_PICTURE_HEIGHT = 256f

    /** The weights the web and the Swift engine set names in: semibold and regular. */
    private val bold = Typeface.create(Typeface.DEFAULT, 600, false)
    private val regular = Typeface.create(Typeface.DEFAULT, 400, false)

    private class Paints {
        val bold = paint(SystemFonts.bold)
        val regular = paint(SystemFonts.regular)
        val bounds = Rect()

        fun of(isBold: Boolean) = if (isBold) bold else regular

        private fun paint(typeface: Typeface) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.typeface = typeface
            textSize = EM
            color = 0xFFFFFFFF.toInt()
            // The device's languages choose among the fonts of a script, as its own text does.
            textLocales = LocaleList.getDefault()
        }
    }

    private val paints = ThreadLocal.withInitial { Paints() }

    /** A piece's advance and its picture's box from its place on the baseline, y up: advance, left, bottom, right, top. */
    private fun box(text: String, isBold: Boolean): FloatArray {
        val paints = paints.get()!!
        val paint = paints.of(isBold)
        val advance = paint.measureText(text)
        val ink = paints.bounds
        paint.getTextBounds(text, 0, text.length, ink)
        if (ink.isEmpty) return floatArrayOf(advance, 0f, 0f, 0f, 0f)
        // The bounds are y down from the baseline.
        val left = floor(ink.left - MARGIN)
        val right = ceil(ink.right + MARGIN)
        val top = ceil(-ink.top + MARGIN)
        val bottom = floor(-ink.bottom - MARGIN)
        if (right - left > MAXIMUM_PICTURE_WIDTH || top - bottom > MAXIMUM_PICTURE_HEIGHT) return floatArrayOf(advance, 0f, 0f, 0f, 0f)
        return floatArrayOf(advance, left, bottom, right, top)
    }

    override fun measure(text: String, bold: Boolean): List<Float> = box(text, bold).toList()

    override fun wordStarts(text: String): List<UInt> {
        val words = BreakIterator.getWordInstance()
        words.setText(text)
        val starts = ArrayList<UInt>()
        var start = words.first()
        while (start != BreakIterator.DONE && start < text.length) {
            starts.add(start.toUInt())
            start = words.next()
        }
        return starts
    }

    override fun lineHeight(bold: Boolean): Float {
        val metrics = paints.get()!!.of(bold).fontMetrics
        val height = (metrics.descent - metrics.ascent) / EM
        return if (height.isFinite() && height > 0f) height else 1.2f
    }

    /** The fonts change with the system, and the fallback with the device's languages. */
    override fun identity(): String = Integer.toHexString((Build.FINGERPRINT + "|" + LocaleList.getDefault().toLanguageTags()).hashCode())

    override fun draw(text: String, bold: Boolean, left: Int, top: Int, width: UInt, height: UInt): ByteArray {
        val (w, h) = width.toInt() to height.toInt()
        if (w <= 0 || h <= 0) return ByteArray(0)
        val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ALPHA_8)
        try {
            Canvas(bitmap).drawText(text, -left.toFloat(), top.toFloat(), paints.get()!!.of(bold))
            // An ALPHA_8 row may be padded: the rows are copied out one by one.
            val rows = ByteBuffer.allocate(bitmap.rowBytes * h)
            bitmap.copyPixelsToBuffer(rows)
            val coverage = ByteArray(w * h)
            for (row in 0 until h) rows.position(row * bitmap.rowBytes).let { rows.get(coverage, row * w, w) }
            return coverage
        } finally {
            bitmap.recycle()
        }
    }
}
