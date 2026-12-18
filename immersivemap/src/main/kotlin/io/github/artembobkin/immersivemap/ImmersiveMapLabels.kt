// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import android.content.res.AssetManager
import android.util.Log
import io.github.artembobkin.immersivemap.engine.EngineLabelImages
import java.io.IOException

/**
 * Where the glyphs of the map's text come from, for an app that says so
 * in code over the style file's `labels.glyphs`
 * ([ImmersiveMapSettings.labels]).
 */
enum class ImmersiveMapGlyphs {
    /**
     * The device's fonts: every script it has a font for, Arabic, Hindi,
     * Chinese and the rest, as the system writes them. The text looks as
     * the device's own does, so it differs between devices.
     */
    SYSTEM,

    /** The atlases the library ships, Latin and Cyrillic only: the same look on every device. */
    BAKED,
}

/**
 * The images the labels are drawn from, in the library's assets (the core's
 * `map-assets`): the POI sprites, and the bold and thin text atlases of
 * the baked glyphs. Each is read when the engine first asks for it and
 * kept for the process. The engine asks for the text atlases only when the
 * style file draws its text from them (`labels.glyphs`): by a file that
 * writes with the device's fonts they are never read.
 */
internal class LabelImages private constructor(private val assets: AssetManager) : EngineLabelImages {
    private val sprites by lazy { read(POI_SPRITES) }
    private val text by lazy { read(TEXT_ATLAS) }
    private val thinText by lazy { read(THIN_TEXT_ATLAS) }

    override fun poiSprites(): ByteArray? = sprites

    override fun textAtlas(): ByteArray? = text

    override fun thinTextAtlas(): ByteArray? = thinText

    /** An asset's bytes, null when the app was packaged without it (logged once): the map then has no labels. */
    private fun read(name: String): ByteArray? = try {
        assets.open(name).use { it.readBytes() }
    } catch (error: IOException) {
        Log.w("ImmersiveMap", "no $name in the assets: the map has no labels", error)
        null
    }

    companion object {
        private const val TEXT_ATLAS = "immersivemap/atlas.webp"
        private const val THIN_TEXT_ATLAS = "immersivemap/atlas_thin.webp"
        private const val POI_SPRITES = "immersivemap/poi_sprites.webp"

        @Volatile
        private var shared: LabelImages? = null

        /** The process's images, over the app's assets. */
        fun of(context: Context): LabelImages = shared ?: synchronized(this) {
            shared ?: LabelImages(context.applicationContext.assets).also { shared = it }
        }
    }
}
