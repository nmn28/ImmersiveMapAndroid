// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import org.json.JSONArray
import org.json.JSONObject

/** How a curve runs between two of its stops (the Swift `ImmersiveMapCurveInterpolation`). */
enum class ImmersiveMapCurveInterpolation {
    /** A smoothstep of the zoom from one value to the next: it starts and arrives at rest. */
    Smooth,

    /** Evenly with the zoom. */
    Linear,

    /** Not at all: a stop's value holds up to the next stop and changes there at once. */
    Step,

    /**
     * The same ratio for every step of zoom, the way the map's scale
     * changes: for a length on the ground. Runs as [Smooth] where a stop is
     * not above zero, and for a colour.
     */
    Geometric,
}

/**
 * A number by the camera's zoom (the Swift `ImmersiveMapZoomCurve`): one
 * value at every zoom, or stops the value runs between,
 * `ImmersiveMapZoomCurve(12.5 to 0.0, 13.0 to 0.22)`. Below the first stop
 * and above the last the value is theirs.
 */
class ImmersiveMapZoomCurve private constructor(internal val json: String) {
    constructor(value: Double) : this(0.0 to value)

    constructor(vararg stops: Pair<Double, Double>, interpolation: ImmersiveMapCurveInterpolation = ImmersiveMapCurveInterpolation.Smooth) :
        this(curveJson(stops.map { it.first to it.second as Any }, interpolation))
}

/** A colour of the light: red, green and blue, 0 to 1 each. */
data class ImmersiveMapRGB(val red: Double, val green: Double, val blue: Double)

/** A colour by the camera's zoom (the Swift `ImmersiveMapRGBCurve`), as [ImmersiveMapZoomCurve] is a number. */
class ImmersiveMapRGBCurve private constructor(internal val json: String) {
    constructor(value: ImmersiveMapRGB) : this(0.0 to value)

    constructor(vararg stops: Pair<Double, ImmersiveMapRGB>, interpolation: ImmersiveMapCurveInterpolation = ImmersiveMapCurveInterpolation.Smooth) :
        this(curveJson(stops.map { (zoom, color) -> zoom to JSONArray(listOf(color.red, color.green, color.blue)) }, interpolation))
}

/** A colour with its opacity: red, green, blue and alpha, 0 to 1 each. */
data class ImmersiveMapRGBA(val red: Double, val green: Double, val blue: Double, val alpha: Double = 1.0)

/** A colour with its opacity by the camera's zoom (the Swift `ImmersiveMapRGBACurve`). */
class ImmersiveMapRGBACurve private constructor(internal val json: String) {
    constructor(value: ImmersiveMapRGBA) : this(0.0 to value)

    constructor(vararg stops: Pair<Double, ImmersiveMapRGBA>, interpolation: ImmersiveMapCurveInterpolation = ImmersiveMapCurveInterpolation.Smooth) :
        this(curveJson(stops.map { (zoom, color) -> zoom to JSONArray(listOf(color.red, color.green, color.blue, color.alpha)) }, interpolation))
}

/** A curve as the style file's settings write it: its values by their zooms, and how it runs where that is not smoothly. */
private fun curveJson(stops: List<Pair<Double, Any>>, interpolation: ImmersiveMapCurveInterpolation): String {
    require(stops.isNotEmpty()) { "a curve has a stop" }
    val json = JSONObject()
    for ((zoom, value) in stops) json.put(JSONObject.numberToString(zoom), value)
    if (interpolation != ImmersiveMapCurveInterpolation.Smooth) json.put("interpolation", interpolation.name.lowercase())
    return json.toString()
}
