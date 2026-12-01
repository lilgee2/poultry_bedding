package com.poultry.beddingclassifier.data

import android.content.Context
import android.content.SharedPreferences
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import com.poultry.beddingclassifier.ui.TrendChartView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale
import java.util.UUID

/**
 * Scan history record stored offline.
 */
data class ScanRecord(
    val id: String = UUID.randomUUID().toString(),
    val imagePath: String? = null,
    val label: String,
    val confidence: Float,
    val advice: String = "",
    val timestampMs: Long = System.currentTimeMillis(),
    val inferenceTimeMs: Long = 38L
) {
    // Compatibility accessor for earlier analytics & charts
    val timestamp: Long get() = timestampMs
}

/**
 * Manages persistent offline storage of bedding classification scans.
 * 100% on-device using local JSON storage and compressed thumbnails.
 */
class ScanHistoryRepository(private val context: Context) {

    private val prefs: SharedPreferences = context.getSharedPreferences("bedding_history_prefs", Context.MODE_PRIVATE)

    companion object {
        private const val KEY_HISTORY = "scan_history_json"

        /**
         * Formats timestamps cleanly:
         * "Today, 09:42 AM", "Yesterday, 04:15 PM", or "MMM dd, hh:mm a" for older entries.
         */
        fun formatDisplayTimestamp(timestampMs: Long): String {
            val now = Calendar.getInstance()
            val scanTime = Calendar.getInstance().apply { timeInMillis = timestampMs }
            val timeOnlyFormat = SimpleDateFormat("hh:mm a", Locale.getDefault())
            val fullFormat = SimpleDateFormat("MMM dd, hh:mm a", Locale.getDefault())

            val isToday = now.get(Calendar.YEAR) == scanTime.get(Calendar.YEAR) &&
                    now.get(Calendar.DAY_OF_YEAR) == scanTime.get(Calendar.DAY_OF_YEAR)

            val yesterday = Calendar.getInstance().apply { add(Calendar.DAY_OF_YEAR, -1) }
            val isYesterday = yesterday.get(Calendar.YEAR) == scanTime.get(Calendar.YEAR) &&
                    yesterday.get(Calendar.DAY_OF_YEAR) == scanTime.get(Calendar.DAY_OF_YEAR)

            return when {
                isToday -> "Today, " + timeOnlyFormat.format(Date(timestampMs))
                isYesterday -> "Yesterday, " + timeOnlyFormat.format(Date(timestampMs))
                else -> fullFormat.format(Date(timestampMs))
            }
        }

        fun getAdviceForCondition(label: String): String {
            return when (label.lowercase(Locale.ROOT)) {
                "good" -> "Condition is good. Maintain current ventilation and monitoring."
                "damp" -> "Bedding is damp. Turn the litter, check drinkers for leaks, and top up with dry material."
                "wet" -> "Bedding is wet/caked. Remove wet patches and replace bedding immediately to prevent footpad dermatitis."
                else -> "Condition is good. Maintain current ventilation and monitoring."
            }
        }
    }

    init {
        // Seed realistic 7-day initial demo data if history is empty
        if (!prefs.contains(KEY_HISTORY)) {
            seedInitialDemoHistory()
        } else {
            backfillSeedThumbnailsIfNeeded()
        }
    }

    private fun backfillSeedThumbnailsIfNeeded() {
        val current = getAllScans()
        var updated = false
        val patched = current.mapIndexed { idx, record ->
            val missingFile = record.imagePath.isNullOrEmpty() || !File(record.imagePath).exists()
            if (missingFile && record.id.startsWith("seed_")) {
                val seedIdx = record.id.removePrefix("seed_").toIntOrNull() ?: idx
                val path = generateDemoBeddingThumbnail(record.label, seedIdx)
                if (path != null) {
                    updated = true
                    record.copy(imagePath = path)
                } else {
                    record
                }
            } else {
                record
            }
        }
        if (updated) {
            saveScans(patched)
        }
    }

    /**
     * Creates realistic demo bedding samples with generated thumbnails
     */
    private fun seedInitialDemoHistory() {
        val calendar = Calendar.getInstance()
        val seeded = mutableListOf<ScanRecord>()

        val demoConditions = listOf(
            Triple(0, "good", 0.94f),
            Triple(1, "good", 0.91f),
            Triple(2, "damp", 0.86f),
            Triple(3, "good", 0.93f),
            Triple(4, "damp", 0.82f),
            Triple(5, "good", 0.89f),
            Triple(6, "wet", 0.95f)
        )

        for ((daysAgo, cond, conf) in demoConditions) {
            calendar.time = Date()
            calendar.add(Calendar.DAY_OF_YEAR, -daysAgo)
            val thumbPath = generateDemoBeddingThumbnail(cond, daysAgo)
            val advice = getAdviceForCondition(cond)
            seeded.add(
                ScanRecord(
                    id = "seed_$daysAgo",
                    imagePath = thumbPath,
                    label = cond,
                    confidence = conf,
                    advice = advice,
                    timestampMs = calendar.timeInMillis,
                    inferenceTimeMs = 38L + (daysAgo * 3)
                )
            )
        }
        saveScans(seeded)
    }

    private fun generateDemoBeddingThumbnail(condition: String, seedIndex: Int): String? {
        return try {
            val dir = File(context.filesDir, "scan_thumbnails")
            if (!dir.exists()) dir.mkdirs()
            val file = File(dir, "demo_thumb_$seedIndex.jpg")
            if (file.exists()) return file.absolutePath

            val size = 200
            val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(bitmap)
            val paint = Paint(Paint.ANTI_ALIAS_FLAG)

            val (baseColor, speckleColor) = when (condition.lowercase(Locale.ROOT)) {
                "good" -> Pair(Color.parseColor("#EBD4A8"), Color.parseColor("#D4B986"))
                "damp" -> Pair(Color.parseColor("#9C7752"), Color.parseColor("#7F5E3D"))
                "wet" -> Pair(Color.parseColor("#4B3728"), Color.parseColor("#342419"))
                else -> Pair(Color.parseColor("#EBD4A8"), Color.parseColor("#D4B986"))
            }

            canvas.drawColor(baseColor)
            paint.color = speckleColor
            paint.strokeWidth = 3f

            val rand = java.util.Random(seedIndex.toLong() * 37L)
            for (i in 0 until 120) {
                val x = rand.nextFloat() * size
                val y = rand.nextFloat() * size
                val len = 6f + rand.nextFloat() * 14f
                val angle = rand.nextFloat() * 3.14159f
                canvas.drawLine(x, y, x + (len * kotlin.math.cos(angle)).toFloat(), y + (len * kotlin.math.sin(angle)).toFloat(), paint)
            }

            FileOutputStream(file).use { out ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 85, out)
            }
            file.absolutePath
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }

    /**
     * Saves a compressed JPEG thumbnail of the captured photo to internal app storage.
     * Path: context.filesDir/scan_thumbnails/thumb_<timestamp>.jpg
     */
    fun saveThumbnail(bitmap: Bitmap): String? {
        return try {
            val dir = File(context.filesDir, "scan_thumbnails")
            if (!dir.exists()) {
                dir.mkdirs()
            }
            val filename = "thumb_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(6)}.jpg"
            val file = File(dir, filename)

            FileOutputStream(file).use { out ->
                // Resize if needed to max 480x480 to keep offline storage ultra-lightweight
                val maxDim = 480
                val scaled = if (bitmap.width > maxDim || bitmap.height > maxDim) {
                    val ratio = bitmap.width.toFloat() / bitmap.height.toFloat()
                    val w = if (ratio > 1) maxDim else (maxDim * ratio).toInt()
                    val h = if (ratio > 1) (maxDim / ratio).toInt() else maxDim
                    Bitmap.createScaledBitmap(bitmap, w, h, true)
                } else {
                    bitmap
                }
                scaled.compress(Bitmap.CompressFormat.JPEG, 85, out)
            }
            file.absolutePath
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }

    fun getAllScans(): List<ScanRecord> {
        val raw = prefs.getString(KEY_HISTORY, null) ?: return emptyList()
        val list = mutableListOf<ScanRecord>()
        try {
            val jsonArray = JSONArray(raw)
            for (i in 0 until jsonArray.length()) {
                val obj = jsonArray.getJSONObject(i)
                val label = obj.getString("label")
                val advice = if (obj.has("advice") && obj.getString("advice").isNotEmpty()) {
                    obj.getString("advice")
                } else {
                    getAdviceForCondition(label)
                }
                val ts = if (obj.has("timestampMs")) {
                    obj.getLong("timestampMs")
                } else if (obj.has("timestamp")) {
                    obj.getLong("timestamp")
                } else {
                    System.currentTimeMillis()
                }

                list.add(
                    ScanRecord(
                        id = if (obj.has("id")) obj.getString("id") else UUID.randomUUID().toString(),
                        imagePath = if (obj.has("imagePath")) obj.getString("imagePath") else null,
                        label = label,
                        confidence = obj.getDouble("confidence").toFloat(),
                        advice = advice,
                        timestampMs = ts,
                        inferenceTimeMs = if (obj.has("inferenceTimeMs")) obj.getLong("inferenceTimeMs") else 38L
                    )
                )
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
        return list.sortedByDescending { it.timestampMs }
    }

    fun getLatestScan(): ScanRecord? {
        return getAllScans().firstOrNull()
    }

    fun addScan(
        label: String,
        confidence: Float,
        inferenceTimeMs: Long,
        imagePath: String? = null,
        advice: String? = null
    ): ScanRecord {
        val finalAdvice = if (!advice.isNullOrEmpty()) advice else getAdviceForCondition(label)
        val record = ScanRecord(
            id = UUID.randomUUID().toString(),
            imagePath = imagePath,
            label = label,
            confidence = confidence,
            advice = finalAdvice,
            timestampMs = System.currentTimeMillis(),
            inferenceTimeMs = inferenceTimeMs
        )
        val current = getAllScans().toMutableList()
        current.add(0, record)
        saveScans(current)
        return record
    }

    fun deleteScan(id: String): Boolean {
        val scans = getAllScans().toMutableList()
        val record = scans.find { it.id == id } ?: return false

        // Delete thumbnail file if present
        if (!record.imagePath.isNullOrEmpty()) {
            try {
                val file = File(record.imagePath)
                if (file.exists()) {
                    file.delete()
                }
            } catch (e: Exception) {
                e.printStackTrace()
            }
        }

        scans.removeAll { it.id == id }
        saveScans(scans)
        return true
    }

    data class StorageStats(
        val scanCount: Int,
        val totalBytes: Long,
        val formattedSize: String
    )

    /**
     * Calculates storage statistics for saved records and compressed thumbnails.
     */
    fun getStorageStats(): StorageStats {
        val count = getAllScans().size
        var totalBytes = 0L
        try {
            val dir = File(context.filesDir, "scan_thumbnails")
            if (dir.exists() && dir.isDirectory) {
                dir.listFiles()?.forEach { file ->
                    if (file.isFile) totalBytes += file.length()
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }

        val formattedSize = when {
            totalBytes >= 1024 * 1024 -> String.format(Locale.getDefault(), "%.1f MB", totalBytes / (1024f * 1024f))
            totalBytes >= 1024 -> String.format(Locale.getDefault(), "%.1f KB", totalBytes / 1024f)
            else -> "$totalBytes B"
        }

        return StorageStats(count, totalBytes, formattedSize)
    }

    /**
     * Deletes all saved scan records and clears the thumbnail cache.
     */
    fun clearAllScans(): Boolean {
        prefs.edit().remove(KEY_HISTORY).apply()
        try {
            val dir = File(context.filesDir, "scan_thumbnails")
            if (dir.exists() && dir.isDirectory) {
                dir.listFiles()?.forEach { it.delete() }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
        return true
    }

    /**
     * Generates a plain-text report for sharing with farm advisors or vets.
     */
    fun generateSummaryExportText(): String {
        val scans = getAllScans()
        val dateFormat = SimpleDateFormat("dd MMM yyyy, hh:mm a", Locale.getDefault())
        val exportDate = dateFormat.format(Date())

        val totalScans = scans.size
        val goodScans = scans.count { it.label.equals("good", ignoreCase = true) }
        val healthyRate = if (totalScans > 0) (goodScans * 100) / totalScans else 0

        val sb = StringBuilder()
        sb.appendLine("==========================================")
        sb.appendLine("   POULTRY BEDDING CONDITION SCAN REPORT  ")
        sb.appendLine("==========================================")
        sb.appendLine("Exported: $exportDate")
        sb.appendLine("Total Scans: $totalScans | Optimal Bedding Rate: $healthyRate%")
        sb.appendLine("Model: MobileNetV2 (Offline TFLite)")
        sb.appendLine("------------------------------------------")
        sb.appendLine()

        if (scans.isEmpty()) {
            sb.appendLine("No scan records found in local offline storage.")
        } else {
            scans.forEachIndexed { index, s ->
                val timeStr = formatDisplayTimestamp(s.timestampMs)
                val confPercent = (s.confidence * 100).toInt()
                sb.appendLine("[#${index + 1}] $timeStr")
                sb.appendLine("  Condition : ${s.label.uppercase(Locale.ROOT)}")
                sb.appendLine("  Confidence: $confPercent%")
                sb.appendLine("  Advice    : ${s.advice}")
                sb.appendLine()
            }
        }

        sb.appendLine("------------------------------------------")
        sb.appendLine("Generated by Poultry Bedding Classifier")
        sb.appendLine("100% On-Device Offline ML Inference")
        sb.appendLine("==========================================")
        return sb.toString()
    }

    private fun saveScans(scans: List<ScanRecord>) {
        val jsonArray = JSONArray()
        for (s in scans.take(200)) { // Keep last 200 scans offline
            val obj = JSONObject().apply {
                put("id", s.id)
                put("imagePath", s.imagePath)
                put("label", s.label)
                put("confidence", s.confidence.toDouble())
                put("advice", s.advice)
                put("timestampMs", s.timestampMs)
                put("timestamp", s.timestampMs)
                put("inferenceTimeMs", s.inferenceTimeMs)
            }
            jsonArray.put(obj)
        }
        prefs.edit().putString(KEY_HISTORY, jsonArray.toString()).apply()
    }

    /**
     * Constructs the 7-day trend list for TrendChartView and Analytics charts.
     */
    fun getPast7DaysTrend(): List<TrendChartView.TrendPoint> {
        return getTrendForDays(7)
    }

    /**
     * Constructs a daily trend list for the given number of days (e.g., 7 or 30).
     * If no scans occurred within the trailing window from today, anchors to the most recent scan date.
     */
    fun getTrendForDays(days: Int): List<TrendChartView.TrendPoint> {
        val allScans = getAllScans()
        val now = Date()
        val anchorCal = Calendar.getInstance().apply { time = now }

        if (allScans.isNotEmpty()) {
            val cutoffCal = Calendar.getInstance().apply {
                time = now
                add(Calendar.DAY_OF_YEAR, -(days - 1))
                set(Calendar.HOUR_OF_DAY, 0)
                set(Calendar.MINUTE, 0)
                set(Calendar.SECOND, 0)
                set(Calendar.MILLISECOND, 0)
            }
            val hasRecent = allScans.any { it.timestampMs >= cutoffCal.timeInMillis }
            if (!hasRecent) {
                anchorCal.timeInMillis = allScans.maxOf { it.timestampMs }
            }
        }

        val anchorIsToday = run {
            val today = Calendar.getInstance()
            today.get(Calendar.YEAR) == anchorCal.get(Calendar.YEAR) &&
                today.get(Calendar.DAY_OF_YEAR) == anchorCal.get(Calendar.DAY_OF_YEAR)
        }

        val dayFormat = if (days <= 7 && anchorIsToday) {
            SimpleDateFormat("EEE", Locale.getDefault())
        } else {
            SimpleDateFormat("MMM d", Locale.getDefault())
        }
        val calendar = Calendar.getInstance()

        val points = mutableListOf<TrendChartView.TrendPoint>()
        for (i in (days - 1) downTo 0) {
            calendar.timeInMillis = anchorCal.timeInMillis
            calendar.add(Calendar.DAY_OF_YEAR, -i)
            val dayStart = calendar.apply {
                set(Calendar.HOUR_OF_DAY, 0)
                set(Calendar.MINUTE, 0)
                set(Calendar.SECOND, 0)
                set(Calendar.MILLISECOND, 0)
            }.timeInMillis
            val dayEnd = calendar.apply {
                set(Calendar.HOUR_OF_DAY, 23)
                set(Calendar.MINUTE, 59)
                set(Calendar.SECOND, 59)
                set(Calendar.MILLISECOND, 999)
            }.timeInMillis

            val matching = allScans.filter { it.timestampMs in dayStart..dayEnd }
            val dayLabel = if (i == 0 && anchorIsToday) "Today" else dayFormat.format(calendar.time)

            val condition = if (matching.isNotEmpty()) {
                matching.maxByOrNull { it.timestampMs }?.label ?: "good"
            } else {
                "good"
            }
            points.add(TrendChartView.TrendPoint(dayLabel, condition))
        }
        return points
    }
}
