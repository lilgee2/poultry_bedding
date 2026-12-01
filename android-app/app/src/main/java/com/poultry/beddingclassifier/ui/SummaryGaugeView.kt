package com.poultry.beddingclassifier.ui

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import android.view.animation.DecelerateInterpolator
import androidx.core.content.ContextCompat
import com.poultry.beddingclassifier.R
import kotlin.math.cos
import kotlin.math.sin

/**
 * Custom Semicircular 3-Segment Gauge for Poultry Bedding Summary.
 * Visualizes condition across Good (Green), Damp (Yellow/Amber), and Wet (Red)
 * with an animated forest green tapered needle.
 */
class SummaryGaugeView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val colorGood = ContextCompat.getColor(context, R.color.status_good)
    private val colorDamp = ContextCompat.getColor(context, R.color.status_damp)
    private val colorWet = ContextCompat.getColor(context, R.color.status_wet)
    private val colorNeedle = ContextCompat.getColor(context, R.color.forest_green_dark)
    private val colorWhite = ContextCompat.getColor(context, R.color.white)

    // Segment Angles in degrees: 180° is Left, 270° is Top, 360° is Right
    private val angleGoodMid = 210f
    private val angleDampMid = 270f
    private val angleWetMid = 330f

    private var currentNeedleAngle = angleGoodMid
    private var targetNeedleAngle = angleGoodMid
    private var needleAnimator: ValueAnimator? = null

    private val arcBounds = RectF()
    private val segmentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.BUTT
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorWhite
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }

    private val needlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorNeedle
        style = Paint.Style.FILL
    }

    private val pivotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorNeedle
        style = Paint.Style.FILL
    }

    private val pivotAccentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.nav_active_indicator)
        style = Paint.Style.FILL
    }

    private val needlePath = Path()

    fun setCondition(condition: String, confidence: Float = 1.0f, animate: Boolean = true) {
        val target = when (condition.lowercase()) {
            "good" -> angleGoodMid
            "damp" -> angleDampMid
            "wet" -> angleWetMid
            else -> angleGoodMid
        }

        if (!animate) {
            currentNeedleAngle = target
            invalidate()
            return
        }

        needleAnimator?.cancel()
        needleAnimator = ValueAnimator.ofFloat(currentNeedleAngle, target).apply {
            duration = 900
            interpolator = DecelerateInterpolator(1.8f)
            addUpdateListener { animator ->
                currentNeedleAngle = animator.animatedValue as Float
                invalidate()
            }
            start()
        }
        targetNeedleAngle = target
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0 || h <= 0) return

        // Gauge geometry: center pivot near bottom center
        val centerX = w / 2f
        val centerY = h * 0.88f
        val strokeWidth = w * 0.15f
        val radius = (w / 2f) - (strokeWidth / 2f) - 16f

        segmentPaint.strokeWidth = strokeWidth
        arcBounds.set(
            centerX - radius,
            centerY - radius,
            centerX + radius,
            centerY + radius
        )

        // 1. Draw 3 Equal Semicircular Segments with thin 3° white gap
        // Left Segment: Good
        segmentPaint.color = colorGood
        canvas.drawArc(arcBounds, 181f, 57f, false, segmentPaint)

        // Middle Segment: Damp
        segmentPaint.color = colorDamp
        canvas.drawArc(arcBounds, 241f, 58f, false, segmentPaint)

        // Right Segment: Wet
        segmentPaint.color = colorWet
        canvas.drawArc(arcBounds, 302f, 57f, false, segmentPaint)

        // 2. Draw Text Labels inside segments
        val colorDarkText = ContextCompat.getColor(context, R.color.text_primary)
        textPaint.textSize = strokeWidth * 0.33f
        
        textPaint.color = colorWhite
        drawSegmentLabel(canvas, "Good", centerX, centerY, radius, angleGoodMid)

        textPaint.color = colorDarkText
        drawSegmentLabel(canvas, "Damp", centerX, centerY, radius, angleDampMid)

        textPaint.color = colorWhite
        drawSegmentLabel(canvas, "Wet", centerX, centerY, radius, angleWetMid)

        // 3. Draw Tapered Forest Green Needle
        drawNeedle(canvas, centerX, centerY, radius)

        // 4. Draw Center Pivot Cap
        val pivotRadius = strokeWidth * 0.40f
        canvas.drawCircle(centerX, centerY, pivotRadius, pivotPaint)
        canvas.drawCircle(centerX, centerY, pivotRadius * 0.45f, pivotAccentPaint)
    }

    private fun drawSegmentLabel(
        canvas: Canvas,
        label: String,
        cx: Float,
        cy: Float,
        radius: Float,
        angleDeg: Float
    ) {
        val rad = Math.toRadians(angleDeg.toDouble())
        val tx = cx + radius * cos(rad).toFloat()
        val ty = cy + radius * sin(rad).toFloat() + (textPaint.textSize * 0.35f)
        canvas.drawText(label, tx, ty, textPaint)
    }

    private fun drawNeedle(canvas: Canvas, cx: Float, cy: Float, radius: Float) {
        val needleLength = radius * 0.95f
        val baseWidth = radius * 0.09f
        val rad = Math.toRadians(currentNeedleAngle.toDouble())

        // Tip coordinates
        val tipX = cx + needleLength * cos(rad).toFloat()
        val tipY = cy + needleLength * sin(rad).toFloat()

        // Perpendicular angles for tapered base
        val leftBaseRad = rad - Math.PI / 2
        val rightBaseRad = rad + Math.PI / 2

        val p1x = cx + baseWidth * cos(leftBaseRad).toFloat()
        val p1y = cy + baseWidth * sin(leftBaseRad).toFloat()

        val p2x = cx + baseWidth * cos(rightBaseRad).toFloat()
        val p2y = cy + baseWidth * sin(rightBaseRad).toFloat()

        needlePath.reset()
        needlePath.moveTo(tipX, tipY)
        needlePath.lineTo(p1x, p1y)
        needlePath.lineTo(p2x, p2y)
        needlePath.close()

        canvas.drawPath(needlePath, needlePaint)
    }
}

