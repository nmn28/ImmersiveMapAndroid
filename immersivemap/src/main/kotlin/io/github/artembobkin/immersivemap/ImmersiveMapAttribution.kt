// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.provider.Settings
import android.util.Log
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.Shadow
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.artembobkin.immersivemap.engine.AttributionBadge
import kotlinx.coroutines.delay
import org.json.JSONArray
import org.json.JSONObject

/**
 * The credits of the map's data, the line the badge shows, and where a tap
 * on it leads: usually the licence of the data. An app that draws its own
 * tiles states their credit with [ImmersiveMapSettings.attribution].
 */
data class ImmersiveMapAttribution(val credits: List<ImmersiveMapAttributionCredit>, val linkUrl: String? = null) {
    /** One credit at every zoom, the common case of one source of data. */
    constructor(text: String, linkUrl: String? = null) : this(listOf(ImmersiveMapAttributionCredit(text)), linkUrl)

    internal fun json(): String = JSONObject()
        .put("credits", JSONArray(credits.map { credit ->
            val range = credit.zoomRange?.let { JSONObject().put("lowerBound", it.start).put("upperBound", it.endExclusive) }
            JSONObject().put("text", credit.text).put("zoomRange", range ?: JSONObject.NULL)
        }))
        .put("linkURL", linkUrl ?: JSONObject.NULL)
        .toString()

    companion object {
        /** No credit: the badge draws nothing, and the app shows the data's credit itself. */
        val none = ImmersiveMapAttribution(emptyList())

        /** The least credit OpenStreetMap's data asks for (ODbL). */
        val openStreetMap = ImmersiveMapAttribution("© OpenStreetMap contributors", "https://www.openstreetmap.org/copyright")
    }
}

/** One credit on the line: its words, as the data's licence asks for them, at the camera zooms of [zoomRange], or at every zoom without one. */
data class ImmersiveMapAttributionCredit(val text: String, val zoomRange: OpenEndRange<Double>? = null)

/** The badge's size: its text and the room round it, together. */
enum class ImmersiveMapAttributionSize(internal val key: String) {
    SMALL("small"),
    REGULAR("regular"),
    LARGE("large"),
}

/** Where the badge sits in the map. The start and the end follow the layout's direction. */
enum class ImmersiveMapAttributionPosition(internal val key: String) {
    BOTTOM_END("bottomTrailing"),
    BOTTOM_START("bottomLeading"),
    TOP_END("topTrailing"),
    TOP_START("topLeading"),
    BOTTOM_CENTER("bottomCenter"),
    TOP_CENTER("topCenter"),
}

/** One size of the badge (`AttributionBadgeLayoutMath.metrics`): the text's size and the insets round the line. */
private class BadgeMetrics(val fontSize: Int, val horizontalInset: Int, val verticalInset: Int)

private val badgeMetrics = arrayOf(BadgeMetrics(10, 8, 5), BadgeMetrics(12, 10, 7), BadgeMetrics(14, 12, 9))

private val badgeAlignments = arrayOf(Alignment.BottomEnd, Alignment.BottomStart, Alignment.TopEnd, Alignment.TopStart, Alignment.BottomCenter, Alignment.TopCenter)

/** The positions along the bottom edge, as the engine numbers them. */
private fun isAtBottom(position: Int) = position == 0 || position == 1 || position == 4

/** The words between two credits on the line. */
private const val CREDIT_SEPARATOR = " · "

/** The dark halo round every glyph, so the words read on any map: its blur and its strength (`AttributionBadgeView`). */
private val HALO_BLUR = 3.5.dp
private const val HALO_ALPHA = 0.95f

/** The share of the colour's alpha the credits behind a leading one are drawn at. */
private const val DIMMED_CREDIT_ALPHA = 0.76f

/** A line less than this wider than its room is left still, pixels: the two widths are rounded apart. */
private const val MINIMUM_MARQUEE_OVERFLOW = 1

private const val MILLIS_PER_SECOND = 1000

/**
 * The insets the badge keeps from the window's edges
 * (`AttributionBadgeLayoutMath.badgeInsets`). A badge at the bottom that
 * does not respect the bottom safe area sits on the bottom edge, and moves
 * in from each side by at least the bottom inset: a screen with a gesture
 * bar has rounded corners, and that much keeps them from cutting the line.
 */
private class BottomEdgeInsets(private val safe: WindowInsets) : WindowInsets {
    override fun getLeft(density: Density, layoutDirection: LayoutDirection) = maxOf(safe.getLeft(density, layoutDirection), safe.getBottom(density))

    override fun getRight(density: Density, layoutDirection: LayoutDirection) = maxOf(safe.getRight(density, layoutDirection), safe.getBottom(density))

    override fun getTop(density: Density) = safe.getTop(density)

    override fun getBottom(density: Density) = 0
}

/** The line: every credit and the dots between them semibold in one colour, or the first bold and the rest a shade dimmer (`AttributionBadgeView.lineText`). */
private fun badgeLine(credits: List<String>, color: Color, emphasizesLeading: Boolean, haloBlur: Float): AnnotatedString = buildAnnotatedString {
    val restShare = if (emphasizesLeading) DIMMED_CREDIT_ALPHA else 1f
    fun style(weight: FontWeight, share: Float) = SpanStyle(
        color = color.copy(alpha = color.alpha * share),
        fontWeight = weight,
        shadow = Shadow(Color.Black.copy(alpha = HALO_ALPHA * share), Offset.Zero, haloBlur),
    )
    val rest = style(FontWeight.SemiBold, restShare)
    credits.forEachIndexed { index, credit ->
        if (index > 0) withStyle(rest) { append(CREDIT_SEPARATOR) }
        withStyle(if (emphasizesLeading && index == 0) style(FontWeight.Bold, 1f) else rest) { append(credit) }
    }
}

/**
 * The badge of the map's credits (`AttributionBadgeView`): one line of
 * text along the map's edge with no plate, each glyph in a dark halo, the
 * credits the engine shows at the camera's zoom with a dot between them.
 * A tap opens the attribution's link.
 *
 * A line too wide for the map scrolls from its start to its end and back,
 * resting at each, its ends faded out. The scroll moves the line's own
 * layer, so it neither lays the badge out again nor draws a frame of the map.
 */
@Composable
internal fun BoxScope.ImmersiveMapAttributionBadge(credits: List<String>, look: AttributionBadge) {
    if (!look.isVisible || credits.isEmpty()) return
    val density = LocalDensity.current
    val metrics = badgeMetrics[look.size.toInt().coerceIn(0, badgeMetrics.lastIndex)]
    val position = look.position.toInt().coerceIn(0, badgeAlignments.lastIndex)
    val color = look.textColor?.let { Color(it[0], it[1], it[2], it[3]) } ?: Color.White
    val haloBlur = with(density) { HALO_BLUR.toPx() }
    val line = remember(credits, color, look.emphasizesLeadingCredit, haloBlur) { badgeLine(credits, color, look.emphasizesLeadingCredit, haloBlur) }
    val style = TextStyle(fontSize = metrics.fontSize.sp)

    val safe = WindowInsets.safeDrawing
    val insets = if (isAtBottom(position) && !look.respectsBottomSafeArea) remember(safe) { BottomEdgeInsets(safe) } else safe
    val uriHandler = LocalUriHandler.current
    val link = look.linkUrl
    val placed = Modifier
        .align(badgeAlignments[position])
        .windowInsetsPadding(insets)
        .padding(look.margin.toFloat().coerceAtLeast(0f).dp)
        .then(if (link == null) Modifier else Modifier.clickable(remember { MutableInteractionSource() }, indication = null) { uriHandler.openUri(link) })
    val inset = Modifier.padding(metrics.horizontalInset.dp, metrics.verticalInset.dp)

    // With the system's animations off the line stays still, cut with an ellipsis.
    val resolver = LocalContext.current.contentResolver
    val animates = remember(resolver) { Settings.Global.getFloat(resolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) > 0f }
    val speed = with(density) { look.scrollSpeed.toFloat().dp.toPx() }
    if (!look.scrollsWhenOverflowing || !animates || !(speed > 0f) || !speed.isFinite()) {
        BasicText(line, placed.then(inset), style, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
        return
    }

    var room by remember { mutableIntStateOf(0) }
    var lineWidth by remember { mutableIntStateOf(0) }
    val overflow = if (room > 0) (lineWidth - room).coerceAtLeast(0) else 0
    val scrolls = overflow >= MINIMUM_MARQUEE_OVERFLOW
    val moved = remember { Animatable(0f) }
    val pauseMillis = (look.scrollPauseSeconds.takeIf { it.isFinite() } ?: 0.0).coerceAtLeast(0.0).times(MILLIS_PER_SECOND).toLong()
    LaunchedEffect(overflow, speed, pauseMillis) {
        moved.snapTo(0f)
        if (!scrolls) return@LaunchedEffect
        val way = tween<Float>((overflow / speed * MILLIS_PER_SECOND).toInt().coerceAtLeast(1), easing = LinearEasing)
        while (true) {
            delay(pauseMillis)
            moved.animateTo(overflow.toFloat(), way)
            delay(pauseMillis)
            moved.animateTo(0f, way)
        }
    }
    val towardsStart = if (LocalLayoutDirection.current == LayoutDirection.Rtl) 1f else -1f
    val fade = with(density) { metrics.horizontalInset.dp.toPx() }
    // A scrolling line fades out over the inset at each end.
    val faded = if (!scrolls) Modifier else Modifier
        .graphicsLayer { compositingStrategy = CompositingStrategy.Offscreen }
        .drawWithContent {
            drawContent()
            val share = (fade / size.width).coerceIn(0f, 0.5f)
            drawRect(Brush.horizontalGradient(0f to Color.Transparent, share to Color.Black, 1f - share to Color.Black, 1f to Color.Transparent), blendMode = BlendMode.DstIn)
        }
    Layout(
        content = {
            BasicText(line, Modifier.onSizeChanged { lineWidth = it.width }.graphicsLayer { translationX = moved.value * towardsStart }, style, maxLines = 1, softWrap = false)
        },
        modifier = placed.then(faded).clipToBounds().then(inset).onSizeChanged { room = it.width },
    ) { measurables, constraints ->
        // The line is measured whole, and the badge is as wide as the map lets it be.
        val text = measurables[0].measure(Constraints())
        val width = minOf(text.width, constraints.maxWidth)
        layout(width, text.height) { text.placeRelative(0, 0) }
    }
}

/**
 * The warning that the map shows no credit (`AttributionHiddenNotice`),
 * once for the app: every map with a hidden badge carries the same news,
 * and the licence's obligation is the app's.
 */
internal object AttributionHiddenNotice {
    private const val MESSAGE = "The attribution badge is hidden or empty, but map data licenses (ODbL for OpenStreetMap data) " +
        "require visible attribution near the map. Show the data credit in your app, or make the badge visible. " +
        "If your app already shows the credit, declare it with ImmersiveMapSettings.attributionProvidedExternally() to silence this warning. " +
        "What has to be credited and where it has to appear: https://github.com/artembobkin/ImmersiveMap#attribution"

    @Volatile
    private var didLog = false

    fun warnIfWarranted(look: AttributionBadge) {
        if (!look.warrantsHiddenNotice || didLog) return
        didLog = true
        Log.w("ImmersiveMap", MESSAGE)
    }
}
