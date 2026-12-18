// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.round

/**
 * Gives two fingers on the map one meaning at a time, as the Swift
 * engine's `TwoFingerGestureArbiter` and the web's do. A pinch and a turn
 * zoom and rotate the map and never tilt it. Two fingers side by side
 * dragged up or down tilt it and never zoom or turn it. The touch starts
 * undecided, and while it is undecided none of the three moves the camera.
 * It is settled by where the fingers are against where they came down, in
 * points, and stays settled until they lift:
 *
 * - a pinch: the spread changed by [PINCH_SLOP] and by no less than the
 *   fingers' middle moved;
 * - a turn: a finger's arc about the middle reached [ROTATION_ARC_SLOP]
 *   while the middle moved less than twice that;
 * - a drag: the middle moved [TILT_ACTIVATION_DISTANCE] and at least twice
 *   a finger's arc, a tilt if mostly vertically and a pinch or a turn
 *   otherwise.
 *
 * Fingers stacked closer to vertically than horizontally never tilt, so
 * they are a pinch or a turn from the start.
 */
internal class TwoFingerGestureArbiter(
    private val startFirstX: Double,
    private val startFirstY: Double,
    private val startSecondX: Double,
    private val startSecondY: Double,
) {
    enum class Mode { UNDECIDED, ZOOM_ROTATE, TILT }

    var mode: Mode =
        if (abs(startSecondY - startFirstY) <= abs(startSecondX - startFirstX)) Mode.UNDECIDED else Mode.ZOOM_ROTATE
        private set

    /** The fingers are here now, in points. Which finger is which does not matter. */
    fun observe(firstX: Double, firstY: Double, secondX: Double, secondY: Double) {
        if (mode != Mode.UNDECIDED) return
        val startSpread = hypot(startSecondX - startFirstX, startSecondY - startFirstY)
        val spreadChange = abs(hypot(secondX - firstX, secondY - firstY) - startSpread)
        val startAngle = atan2(startSecondY - startFirstY, startSecondX - startFirstX)
        val turn = atan2(secondY - firstY, secondX - firstX) - startAngle
        // A line has no direction: its turn is taken within a quarter turn.
        val lineTurn = abs(turn - PI * round(turn / PI)).takeIf { it.isFinite() } ?: 0.0
        val rotationArc = lineTurn * startSpread / 2
        val translationX = (firstX + secondX - startFirstX - startSecondX) / 2
        val translationY = (firstY + secondY - startFirstY - startSecondY) / 2
        val travel = abs(translationX) + abs(translationY)
        mode = when {
            spreadChange >= PINCH_SLOP && spreadChange >= travel -> Mode.ZOOM_ROTATE
            rotationArc >= ROTATION_ARC_SLOP && travel < 2 * rotationArc -> Mode.ZOOM_ROTATE
            travel >= 2 * rotationArc && travel >= TILT_ACTIVATION_DISTANCE ->
                if (abs(translationY) > abs(translationX)) Mode.TILT else Mode.ZOOM_ROTATE
            else -> Mode.UNDECIDED
        }
    }

    companion object {
        /** How far, in points, the fingers' spread must change to make a pinch. */
        const val PINCH_SLOP = 6.0

        /** How far, in points, a finger must travel about the fingers' middle to make a turn. */
        const val ROTATION_ARC_SLOP = 8.0

        /** How far, in points, the fingers' middle must move to make a drag. */
        const val TILT_ACTIVATION_DISTANCE = 8.0
    }
}
