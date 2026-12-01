package com.poultry.beddingclassifier.ui

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.View
import android.view.animation.PathInterpolator
import androidx.core.content.ContextCompat
import com.poultry.beddingclassifier.R

/**
 * Calibration Line Chart for Bedding Moisture Trajectory.
 * Clean field-instrument rendering:
 * - Hairline dashed reference thresholds (Good, Damp, Wet)
 * - Crisp ember spline without gradient fog or glowing halos
 * - Semantic condition dots seated directly on the trajectory line
 */
class AnalyticsWaveChartView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val colorGood = ContextCompat.getColor(context, R.color.status_good)
    private val colorDamp = ContextCompat.getColor(context, R.color.status_damp)
    private val colorWet = ContextCompat.getColor(context, R.color.status_wet)
    private val colorLine = ContextCompat.getColor(context, R.color.text_primary)
    private val colorTextMuted = ContextCompat.getColor(context, R.color.text_tertiary)
    private val colorGrid = Color.parseColor("#181F1B16")
    private val colorSurface = ContextCompat.getColor(context, R.color.card_surface)

    private val density = context.resources.displayMetrics.density

    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorGrid
        strokeWidth = 1f * density
        style = Paint.Style.STROKE
        pathEffect = DashPathEffect(floatArrayOf(3f * density, 4f * density), 0f)
    }

    private val gridTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorTextMuted
        textSize = 11f * density
    }

    private val dayTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorTextMuted
        textSize = 11f * density
        textAlign = Paint.Align.CENTER
        fontFeatureSettings = "tnum"
    }

    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorLine
        strokeWidth = 2f * density
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val pointRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorSurface
        style = Paint.Style.FILL
    }

    private val pointDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val curvePath = Path()

    private var dataPoints: List<TrendChartView.TrendPoint> = listOf(
        TrendChartView.TrendPoint("Mon", "good"),
        TrendChartView.TrendPoint("Tue", "good"),
        TrendChartView.TrendPoint("Wed", "damp"),
        TrendChartView.TrendPoint("Thu", "good"),
        TrendChartView.TrendPoint("Fri", "damp"),
        TrendChartView.TrendPoint("Sat", "good"),
        TrendChartView.TrendPoint("Today", "good")
    )

    private var animProgress = 1f
    private var animator: ValueAnimator? = null

    fun setData(points: List<TrendChartView.TrendPoint>, animate: Boolean = true) {
        if (points.isNotEmpty()) {
            this.dataPoints = points
            if (!animate) {
                animProgress = 1f
                invalidate()
                return
            }
            animator?.cancel()
            animator = ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 400
                interpolator = PathInterpolator(0.22f, 1f, 0.36f, 1f)
                addUpdateListener {
                    animProgress = it.animatedValue as Float
                    invalidate()
                }
                start()
            }
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0 || h <= 0) return

        val paddingLeft = 44f * density
        val paddingRight = 16f * density
        val paddingTop = 16f * density
        val paddingBottom = 28f * density

        val chartWidth = w - paddingLeft - paddingRight
        val chartHeight = h - paddingTop - paddingBottom
        val chartBottom = paddingTop + chartHeight

        val yGood = paddingTop + (chartHeight * 0.14f)
        val yDamp = paddingTop + (chartHeight * 0.52f)
        val yWet = paddingTop + (chartHeight * 0.88f)

        val gridLevels = listOf(
            Triple("Good", yGood, colorGood),
            Triple("Damp", yDamp, colorDamp),
            Triple("Wet", yWet, colorWet)
        )

        for ((label, yPos, labelColor) in gridLevels) {
            canvas.drawLine(paddingLeft, yPos, paddingLeft + chartWidth, yPos, gridPaint)
            gridTextPaint.color = labelColor
            canvas.drawText(label, 0f, yPos + (4f * density), gridTextPaint)
        }

        val n = dataPoints.size
        if (n < 2) return

        val stepX = chartWidth / (n - 1)
        val coords = mutableListOf<Pair<Float, Float>>()

        // Thin out X-axis labels cleanly when displaying > 8 points
        val labelStep = when {
            n > 20 -> 5
            n > 10 -> 2
            else -> 1
        }

        for (i in 0 until n) {
            val pt = dataPoints[i]
            val cx = paddingLeft + (i * stepX)
            val targetY = when (pt.condition.lowercase()) {
                "good" -> yGood
                "damp" -> yDamp
                "wet" -> yWet
                else -> yGood
            }
            val cy = chartBottom - ((chartBottom - targetY) * animProgress)
            coords.add(Pair(cx, cy))

            if (i % labelStep == 0 || i == n - 1) {
                dayTextPaint.color = if (i == n - 1) colorLine else colorTextMuted
                canvas.drawText(pt.dayLabel, cx, h - (4f * density), dayTextPaint)
            }
        }

        curvePath.reset()
        curvePath.moveTo(coords[0].first, coords[0].second)

        for (i in 0 until n - 1) {
            val p0 = coords[i]
            val p1 = coords[i + 1]
            val midX = (p0.first + p1.first) / 2f
            curvePath.cubicTo(midX, p0.second, midX, p1.second, p1.first, p1.second)
        }

        canvas.drawPath(curvePath, linePaint)

        val outerRadius = 5f * density
        val innerRadius = if (n > 14) 2.5f * density else 3.5f * density

        for (i in 0 until n) {
            val (cx, cy) = coords[i]
            val pointColor = when (dataPoints[i].condition.lowercase()) {
                "good" -> colorGood
                "damp" -> colorDamp
                "wet" -> colorWet
                else -> colorGood
            }

            if (n <= 14 || i == n - 1 || dataPoints[i].condition != "good") {
                canvas.drawCircle(cx, cy, outerRadius, pointRingPaint)
                pointDotPaint.color = pointColor
                canvas.drawCircle(cx, cy, innerRadius, pointDotPaint)
            }
        }
    }
}
