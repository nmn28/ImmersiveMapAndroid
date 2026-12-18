// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.os.Handler
import android.os.Looper

/**
 * The map views whose screens went away, kept for a little while
 * (`viewReuse`): the next [ImmersiveMap] of the same activity takes one
 * over with its engine warm, the pipelines built, the atlases filled and
 * the tiles in memory, so going from one screen with a map to another
 * skips the first frames' work. A view nothing took within its time is let
 * go of, and its engine with it. Main thread.
 */
internal object ParkedMapViews {
    private class Parked(val view: ImmersiveMapView, val expire: Runnable)

    private val main = Handler(Looper.getMainLooper())
    private val parked = ArrayList<Parked>()

    /** One view waits at a time: a second engine kept is memory for a screen that may never come. */
    private const val CAPACITY = 1

    /** Keeps a view its composable has let go of, for as long as its settings say. */
    fun park(view: ImmersiveMapView) {
        val keep = view.parkedTimeToLiveMillis
        // An activity on its way out has no next screen for the map to be taken over by.
        val leaving = view.context.activity()?.let { it.isFinishing || it.isDestroyed || it.isChangingConfigurations } == true
        if (keep <= 0L || leaving) {
            view.retire()
            return
        }
        while (parked.size >= CAPACITY) drop(parked.first())
        val entry = Parked(view, Runnable { parked.removeAll { it.view === view } })
        parked.add(entry)
        main.postDelayed(entry.expire, keep)
    }

    /** A kept view of this context that is out of its window, taken over, or null. */
    fun adopt(context: Context): ImmersiveMapView? {
        val entry = parked.lastOrNull { it.view.context === context && it.view.parent == null } ?: return null
        parked.remove(entry)
        main.removeCallbacks(entry.expire)
        return entry.view
    }

    private tailrec fun Context.activity(): Activity? = when (this) {
        is Activity -> this
        is ContextWrapper -> baseContext.activity()
        else -> null
    }

    private fun drop(entry: Parked) {
        parked.remove(entry)
        main.removeCallbacks(entry.expire)
        entry.view.releaseParkedEngine()
    }
}
