// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.graphics.Color
import androidx.annotation.ColorInt
import org.json.JSONArray
import org.json.JSONObject

/**
 * What [ImmersiveMapSettings.mapTheme] changes in the theme of the
 * built-in style: each value by its path in the style file's
 * `mapStyle.theme`, such as `layers.water`, `labels.city.sizePoints` or
 * `features.buildingExtrusion`. The last change of a path stands.
 */
class ImmersiveMapThemeChanges internal constructor() {
    internal val changes = LinkedHashMap<String, String>()

    private fun set(path: String, json: String) {
        changes.remove(path)
        changes[path] = json
    }

    /**
     * A colour. Its alpha is kept where the theme's colour has an
     * opacity and left out where it has none, and a colour that ran by
     * the zoom becomes this one at every zoom.
     */
    fun color(path: String, @ColorInt color: Int) {
        val channels = listOf(Color.red(color), Color.green(color), Color.blue(color), Color.alpha(color)).map { it / CHANNEL_MAXIMUM }
        set(path, JSONObject().put("\$color", JSONArray(channels)).toString())
    }

    /** A colour by the camera's zoom, where the theme's colour may run by it: a road's, a biome's. */
    fun color(path: String, byZoom: ImmersiveMapRGBACurve) = set(path, byZoom.json)

    /** A number: a size in points, a zoom, an opacity, a width. */
    fun number(path: String, value: Number) = set(path, JSONObject.numberToString(value))

    /** A number by the camera's zoom, where the theme's number may run by it. */
    fun number(path: String, byZoom: ImmersiveMapZoomCurve) = set(path, byZoom.json)

    /** A switch: `features.buildingExtrusion`, `labels.city.uppercased`. */
    fun flag(path: String, isOn: Boolean) = set(path, isOn.toString())

    /** A name the theme chooses among: a label's `weight`, a curve's `interpolation`. */
    fun name(path: String, value: String) = set(path, JSONObject.quote(value))

    private companion object {
        const val CHANNEL_MAXIMUM = 255.0
    }
}
