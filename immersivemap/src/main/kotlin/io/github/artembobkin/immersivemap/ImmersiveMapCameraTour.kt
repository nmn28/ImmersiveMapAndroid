// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.os.Handler
import android.os.Looper
import kotlin.time.Duration

/** One shot of a camera tour: where to fly, how, and how long to hold the shot after the camera arrives. */
data class ImmersiveMapCameraTourShot(
    val position: ImmersiveMapCameraPosition,
    val options: ImmersiveMapCameraFlightOptions = ImmersiveMapCameraFlightOptions.default,
    val holdAfter: Duration = Duration.ZERO,
)

/**
 * Takes the camera through a sequence of shots, a flight after a flight:
 * a cinematic tour, a demo flyover, an onboarding. It ends with [stop]
 * and, unless told otherwise, when the user takes the camera, so the
 * flights do not fight the gestures. Main thread.
 */
class ImmersiveMapCameraTourController(private val camera: ImmersiveMapCameraController) {
    private val main = Handler(Looper.getMainLooper())

    /** What a running tour is told to end by, null with none. */
    private var interactionObserver: (() -> Unit)? = null
    private var onFinished: (() -> Unit)? = null

    /** Counts the tours: what is left of one that ended cannot go on in the next. */
    private var generation = 0

    /** Whether a tour is running. */
    var isRunning = false
        private set

    /**
     * Starts a tour, ending the one before it. [establish] is where the
     * tour starts, taken at once. With [loop] the shots repeat until
     * [stop]. [stopOnUserInteraction] ends the tour when a finger comes
     * down on the map. [onFinished] is called once, however the tour ends.
     */
    fun start(
        shots: List<ImmersiveMapCameraTourShot>,
        establish: ImmersiveMapCameraPosition? = null,
        loop: Boolean = false,
        stopOnUserInteraction: Boolean = true,
        onFinished: (() -> Unit)? = null,
    ) {
        stop()
        if (shots.isEmpty()) {
            onFinished?.invoke()
            return
        }
        this.onFinished = onFinished
        if (stopOnUserInteraction) {
            val observer = { stop() }
            interactionObserver = observer
            camera.addUserInteractionObserver(observer)
        }
        establish?.let { camera.jump(it) }
        isRunning = true
        generation += 1
        fly(shots.toList(), 0, loop, generation)
    }

    /** Ends the tour where the camera is. */
    fun stop() {
        if (!isRunning) return
        generation += 1
        main.removeCallbacksAndMessages(null)
        camera.cancelFlight()
        finish()
    }

    private fun fly(shots: List<ImmersiveMapCameraTourShot>, index: Int, loop: Boolean, tour: Int) {
        if (index >= shots.size) {
            if (loop) fly(shots, 0, true, tour) else finish()
            return
        }
        val shot = shots[index]
        camera.fly(shot.position, options = shot.options) {
            // A flight another command ended is a tour that was stopped, or one that goes on from where the camera is.
            if (tour != generation) return@fly
            if (shot.holdAfter.isPositive()) {
                main.postDelayed({ if (tour == generation) fly(shots, index + 1, loop, tour) }, shot.holdAfter.inWholeMilliseconds)
            } else {
                // Not from within the flight's own completion: a tour of shots the camera is at already would recurse.
                main.post { if (tour == generation) fly(shots, index + 1, loop, tour) }
            }
        }
    }

    private fun finish() {
        isRunning = false
        interactionObserver?.let(camera::removeUserInteractionObserver)
        interactionObserver = null
        val finished = onFinished
        onFinished = null
        finished?.invoke()
    }
}
