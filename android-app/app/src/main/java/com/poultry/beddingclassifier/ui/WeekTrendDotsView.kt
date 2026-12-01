package com.poultry.beddingclassifier.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import com.poultry.beddingclassifier.R

/**
 * 7-Day Barn Strip with calibration hairline connecting daily semantic condition dots.
 */
class WeekTrendDotsView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    data class DayStatus(
        val dayLabel: String,
        val condition: String // "good", "damp", "wet"
    )

    private val colorGood = ContextCompat.getColor(context, R.color.status_good)
    private val colorDamp = ContextCompat.getColor(context, R.color.status_damp)
    private val colorWet = ContextCompat.getColor(context, R.color.status_wet)
    private val colorTextPrimary = ContextCompat.getColor(context, R.color.text_primary)
    private val colorTextMuted = ContextCompat.getColor(context, R.color.text_tertiary)
    private val colorHairline = Color.parseColor("#1A1F1B16")

    private val density = context.resources.displayMetrics.density

    private val hairlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorHairline
        strokeWidth = 1f * density
        style = Paint.Style.STROKE
    }

    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorTextMuted
        textSize = 12f * density
        textAlign = Paint.Align.CENTER
        fontFeatureSettings = "tnum"
    }

    private var days: List<DayStatus> = listOf(
        DayStatus("Mon", "good"),
        DayStatus("Tue", "good"),
        DayStatus("Wed", "damp"),
        DayStatus("Thu", "good"),
        DayStatus("Fri", "good"),
        DayStatus("Sat", "good"),
        DayStatus("Today", "good")
    )

    fun setDaysData(trendList: List<TrendChartView.TrendPoint>) {
        if (trendList.isNotEmpty()) {
            this.days = trendList.map {
                DayStatus(it.dayLabel, it.condition)
            }
            invalidate()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0 || h <= 0) return

        val count = days.size
        if (count == 0) return

        val colWidth = w / count
        val dotRadius = 4.5f * density
        val dotY = 14f * density

        val startX = colWidth / 2f
        val endX = w - (colWidth / 2f)
        canvas.drawLine(startX, dotY, endX, dotY, hairlinePaint)

        for (i in 0 until count) {
            val item = days[i]
            val centerX = (i * colWidth) + (colWidth / 2f)

            val dotColor = when (item.condition.lowercase()) {
                "good" -> colorGood
                "damp" -> colorDamp
                "wet" -> colorWet
                else -> colorGood
            }
            dotPaint.color = dotColor
            canvas.drawCircle(centerX, dotY, dotRadius, dotPaint)

            textPaint.color = if (i == count - 1) colorTextPrimary else colorTextMuted
            canvas.drawText(item.dayLabel, centerX, h - (4f * density), textPaint)
        }
    }
}
