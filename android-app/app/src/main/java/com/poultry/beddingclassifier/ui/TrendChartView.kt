package com.poultry.beddingclassifier.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import com.poultry.beddingclassifier.R
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Custom Canvas Line Chart for Litter Health Trend (Past 7 Days).
 * Features three tinted horizontal background bands (Good, Damp, Wet)
 * and a smooth cubic Bezier curve connecting historical scan points.
 */
class TrendChartView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    data class TrendPoint(
        val dayLabel: String,
        val condition: String // "good", "damp", "wet"
    )

    private val colorGoodBand = ContextCompat.getColor(context, R.color.status_good_band)
    private val colorDampBand = ContextCompat.getColor(context, R.color.status_damp_band)
    private val colorWetBand = ContextCompat.getColor(context, R.color.status_wet_band)

    private val colorGood = ContextCompat.getColor(context, R.color.status_good)
    private val colorDamp = ContextCompat.getColor(context, R.color.status_damp)
    private val colorWet = ContextCompat.getColor(context, R.color.status_wet)

    private val colorLine = ContextCompat.getColor(context, R.color.forest_green_dark)
    private val colorTextSec = ContextCompat.getColor(context, R.color.text_secondary)
    private val colorWhite = ContextCompat.getColor(context, R.color.white)

    private val bandPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        color = colorLine
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val pointOuterPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = colorWhite
    }

    private val pointInnerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val density = context.resources.displayMetrics.scaledDensity

    private val axisPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorTextSec
        textSize = density * 11.5f
        isFakeBoldText = true
    }

    private val dayPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorTextSec
        textSize = density * 10.5f
        textAlign = Paint.Align.CENTER
    }

    private var dataPoints: List<TrendPoint> = listOf(
        TrendPoint("Mon", "good"),
        TrendPoint("Tue", "good"),
        TrendPoint("Wed", "damp"),
        TrendPoint("Thu", "good"),
        TrendPoint("Fri", "damp"),
        TrendPoint("Sat", "good"),
        TrendPoint("Today", "good")
    )

    private val path = Path()

    fun setTrendData(points: List<TrendPoint>) {
        if (points.isNotEmpty()) {
            this.dataPoints = points
            invalidate()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0 || h <= 0) return

        val paddingLeft = 110f // Space for Y-axis labels ("Good", "Damp", "Wet")
        val paddingRight = 32f
        val paddingTop = 24f
        val paddingBottom = 60f // Space for X-axis day labels

        val chartWidth = w - paddingLeft - paddingRight
        val chartHeight = h - paddingTop - paddingBottom
        val bandHeight = chartHeight / 3f

        // 1. Draw 3 Horizontal Status Bands
        // Top Band: Good (#DFF2E3)
        bandPaint.color = colorGoodBand
        canvas.drawRoundRect(
            RectF(paddingLeft, paddingTop, paddingLeft + chartWidth, paddingTop + bandHeight),
            12f, 12f, bandPaint
        )

        // Middle Band: Damp (#FDF3D7)
        bandPaint.color = colorDampBand
        canvas.drawRect(
            RectF(paddingLeft, paddingTop + bandHeight, paddingLeft + chartWidth, paddingTop + 2 * bandHeight),
            bandPaint
        )

        // Bottom Band: Wet (#FCE2E2)
        bandPaint.color = colorWetBand
        canvas.drawRoundRect(
            RectF(paddingLeft, paddingTop + 2 * bandHeight, paddingLeft + chartWidth, paddingTop + 3 * bandHeight),
            12f, 12f, bandPaint
        )

        // 2. Draw Y-Axis Status Labels
        axisPaint.color = colorGood
        canvas.drawText("Good", 24f, paddingTop + (bandHeight * 0.58f), axisPaint)

        axisPaint.color = colorDamp
        canvas.drawText("Damp", 24f, paddingTop + (bandHeight * 1.58f), axisPaint)

        axisPaint.color = colorWet
        canvas.drawText("Wet", 24f, paddingTop + (bandHeight * 2.58f), axisPaint)

        // 3. Compute Coordinates for Data Points
        val n = dataPoints.size
        if (n < 2) return

        val stepX = chartWidth / (n - 1)
        val coords = mutableListOf<Pair<Float, Float>>()

        for (i in 0 until n) {
            val pt = dataPoints[i]
            val cx = paddingLeft + (i * stepX)
            val cy = when (pt.condition.lowercase()) {
                "good" -> paddingTop + (bandHeight * 0.50f)
                "damp" -> paddingTop + (bandHeight * 1.50f)
                "wet" -> paddingTop + (bandHeight * 2.50f)
                else -> paddingTop + (bandHeight * 1.50f)
            }
            coords.add(Pair(cx, cy))

            // Draw X-Axis Day Label
            canvas.drawText(pt.dayLabel, cx, h - 16f, dayPaint)
        }

        // 4. Draw Smooth Cubic Bezier Curve
        path.reset()
        path.moveTo(coords[0].first, coords[0].second)

        for (i in 0 until n - 1) {
            val p0 = coords[i]
            val p1 = coords[i + 1]

            val cX1 = (p0.first + p1.first) / 2f
            val cY1 = p0.second
            val cX2 = (p0.first + p1.first) / 2f
            val cY2 = p1.second

            path.cubicTo(cX1, cY1, cX2, cY2, p1.first, p1.second)
        }

        canvas.drawPath(path, linePaint)

        // 5. Draw Point Markers
        for (i in 0 until n) {
            val (cx, cy) = coords[i]
            val pointColor = when (dataPoints[i].condition.lowercase()) {
                "good" -> colorGood
                "damp" -> colorDamp
                "wet" -> colorWet
                else -> colorLine
            }

            // Outer white ring
            canvas.drawCircle(cx, cy, 14f, pointOuterPaint)
            // Inner colored dot
            pointInnerPaint.color = pointColor
            canvas.drawCircle(cx, cy, 9f, pointInnerPaint)
        }
    }
}

