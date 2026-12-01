package com.poultry.beddingclassifier.ui

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import android.view.animation.DecelerateInterpolator
import androidx.core.content.ContextCompat
import com.poultry.beddingclassifier.R

/**
 * Custom 3-Pillar Vertical Bar Chart for Condition Analytics.
 * Matches Screen 3 of the design reference:
 * Three rounded capsule pillars (Good = Green, Damp = Amber, Wet = Red)
 * with soft pastel background tracks and animated fill heights.
 */
class AnalyticsBarChartView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val colorGoodFill = ContextCompat.getColor(context, R.color.pillar_good_fill)
    private val colorGoodTrack = ContextCompat.getColor(context, R.color.pillar_good_track)

    private val colorDampFill = ContextCompat.getColor(context, R.color.pillar_damp_fill)
    private val colorDampTrack = ContextCompat.getColor(context, R.color.pillar_damp_track)

    private val colorWetFill = ContextCompat.getColor(context, R.color.pillar_wet_fill)
    private val colorWetTrack = ContextCompat.getColor(context, R.color.pillar_wet_track)

    private val colorTextSec = ContextCompat.getColor(context, R.color.text_secondary)

    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val legendTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorTextSec
        textSize = 34f
        isFakeBoldText = true
    }

    private val legendDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val trackRect = RectF()
    private val fillRect = RectF()
    private val legendDotRect = RectF()

    private var goodFraction = 0.72f
    private var dampFraction = 0.45f
    private var wetFraction = 0.22f

    private var animProgress = 1f
    private var animator: ValueAnimator? = null

    init {
        val density = context.resources.displayMetrics.density
        legendTextPaint.textSize = 12f * density
    }

    fun setScanStats(good: Int, damp: Int, wet: Int, animate: Boolean = true) {
        val total = (good + damp + wet).coerceAtLeast(1).toFloat()
        // Compute relative heights (scaled so max condition reaches ~0.85 of pillar height)
        val maxVal = maxOf(good, maxOf(damp, wet)).coerceAtLeast(1).toFloat()
        val targetGood = (good.toFloat() / maxVal) * 0.82f + 0.08f
        val targetDamp = (damp.toFloat() / maxVal) * 0.82f + 0.08f
        val targetWet = (wet.toFloat() / maxVal) * 0.82f + 0.08f

        goodFraction = targetGood.coerceIn(0.08f, 0.95f)
        dampFraction = targetDamp.coerceIn(0.08f, 0.95f)
        wetFraction = targetWet.coerceIn(0.08f, 0.95f)

        if (!animate) {
            animProgress = 1f
            invalidate()
            return
        }

        animator?.cancel()
        animator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 900
            interpolator = DecelerateInterpolator(1.8f)
            addUpdateListener {
                animProgress = it.animatedValue as Float
                invalidate()
            }
            start()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0 || h <= 0) return

        val legendHeight = 48f
        val chartHeight = h - legendHeight - 20f
        val chartTop = 10f
        val chartBottom = chartTop + chartHeight

        // Dimensions of the 3 pillars
        val pillarCount = 3
        val pillarWidth = (w * 0.22f).coerceAtMost(180f)
        val totalPillarsWidth = pillarCount * pillarWidth
        val availableGap = (w - totalPillarsWidth) / (pillarCount + 1)
        val cornerRadius = pillarWidth / 2f

        // Draw 3 Pillars: Good (0), Damp (1), Wet (2)
        val colors = listOf(
            Triple(colorGoodTrack, colorGoodFill, goodFraction),
            Triple(colorDampTrack, colorDampFill, dampFraction),
            Triple(colorWetTrack, colorWetFill, wetFraction)
        )

        for (i in 0 until pillarCount) {
            val (trackColor, fillColor, fraction) = colors[i]
            val left = availableGap + i * (pillarWidth + availableGap)
            val right = left + pillarWidth

            // 1. Background Track (full height rounded capsule)
            trackPaint.color = trackColor
            trackRect.set(left, chartTop, right, chartBottom)
            canvas.drawRoundRect(trackRect, cornerRadius, cornerRadius, trackPaint)

            // 2. Filled Bar (bottom-aligned rounded capsule)
            val fillHeight = chartHeight * fraction * animProgress
            val fillTop = chartBottom - fillHeight
            fillPaint.color = fillColor
            fillRect.set(left, fillTop, right, chartBottom)
            canvas.drawRoundRect(fillRect, cornerRadius, cornerRadius, fillPaint)
        }

        // Draw Legend underneath: [■ Good]  [■ Damp]  [■ Wet]
        drawLegend(canvas, w, h - 16f)
    }

    private fun drawLegend(canvas: Canvas, w: Float, baselineY: Float) {
        val density = context.resources.displayMetrics.density
        val dotSize = 10f * density
        val spacing = 24f * density

        val items = listOf(
            Pair("Good", colorGoodFill),
            Pair("Damp", colorDampFill),
            Pair("Wet", colorWetFill)
        )

        var totalLegendWidth = 0f
        val widths = items.map {
            val textW = legendTextPaint.measureText(it.first)
            val itemW = dotSize + (6f * density) + textW
            totalLegendWidth += itemW
            itemW
        }
        totalLegendWidth += spacing * 2

        var startX = (w - totalLegendWidth) / 2f
        val dotCorner = 3f * density

        for (i in items.indices) {
            val (label, color) = items[i]
            legendDotPaint.color = color

            // Rounded square dot
            val dotTop = baselineY - dotSize - (2f * density)
            legendDotRect.set(startX, dotTop, startX + dotSize, dotTop + dotSize)
            canvas.drawRoundRect(legendDotRect, dotCorner, dotCorner, legendDotPaint)

            // Label
            val textX = startX + dotSize + (6f * density)
            canvas.drawText(label, textX, baselineY, legendTextPaint)

            startX += widths[i] + spacing
        }
    }
}

