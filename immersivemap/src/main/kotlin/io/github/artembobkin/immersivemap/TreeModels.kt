// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import android.util.Log
import io.github.artembobkin.immersivemap.engine.EngineTreeAssets
import java.io.IOException

/**
 * What the trees of the woods and the parks are drawn with, read from the
 * library's assets once per process (the core's `map-assets`): the model of
 * each kind of tree and the table of where each grows.
 */
internal object TreeModels {
    @Volatile
    private var assets: EngineTreeAssets? = null

    /** The files, null for one the app was packaged without (logged once): the trees of that kind are then not drawn. */
    fun read(context: Context): EngineTreeAssets = assets ?: synchronized(this) {
        assets ?: EngineTreeAssets(
            broadleaf = file(context, "tree_broadleaf.immtree"),
            palm = file(context, "tree_palm.immtree"),
            conifer = file(context, "tree_conifer.immtree"),
            umbrellaPine = file(context, "tree_umbrella_pine.immtree"),
            acacia = file(context, "tree_acacia.immtree"),
            zones = file(context, "tree_zones.imtz"),
        ).also { assets = it }
    }

    private fun file(context: Context, name: String): ByteArray? = try {
        context.assets.open("immersivemap/$name").use { it.readBytes() }
    } catch (error: IOException) {
        Log.w("ImmersiveMap", "no $name in the assets: its trees are not drawn", error)
        null
    }
}
