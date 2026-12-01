package com.poultry.beddingclassifier.ui

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.view.animation.PathInterpolator
import android.widget.ImageView
import android.widget.PopupMenu
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.google.android.material.datepicker.MaterialDatePicker
import com.poultry.beddingclassifier.R
import com.poultry.beddingclassifier.data.ScanHistoryRepository
import com.poultry.beddingclassifier.data.ScanRecord
import com.poultry.beddingclassifier.databinding.ActivityMainBinding
import com.poultry.beddingclassifier.databinding.ItemScanHistoryBinding
import com.poultry.beddingclassifier.ml.BeddingClassifier
import kotlinx.coroutines.launch
import java.io.File
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Poultry Bedding Monitor - Offline Field Instrument
 * Hosts Home, Scan History, Analytics, Settings, and Care Guide tabs
 * over 100% on-device TensorFlow Lite inference and local storage.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private var classifier: BeddingClassifier? = null
    private lateinit var historyRepository: ScanHistoryRepository
    private lateinit var historyAdapter: HistoryAdapter

    // History screen state
    private var historyFilter: String = "all" // "all", "good", "damp", "wet"
    private var historyDateFilter: String = "all" // "all", "today", "7days", "30days", "custom"
    private var customDateStartMs: Long? = null
    private var customDateEndMs: Long? = null
    private var isSortNewestFirst: Boolean = true

    // Analytics timeframe state ("7days", "30days", "all")
    private var analyticsTimeframe: String = "30days"

    // CameraX
    private var imageCapture: ImageCapture? = null
    private lateinit var cameraExecutor: ExecutorService

    private var currentTabIndex = 0 // 0: Home, 1: History, 2: Analytics, 3: Settings, 4: Care Guide
    private val easeOutCubic = PathInterpolator(0.22f, 1f, 0.36f, 1f)

    // Camera permission contract
    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted: Boolean ->
        if (isGranted) {
            launchCameraX()
        } else {
            Toast.makeText(this, R.string.permission_camera_denied, Toast.LENGTH_LONG).show()
        }
    }

    // Photo picker contract
    private val pickMediaLauncher = registerForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        if (uri != null) {
            processSelectedImageUri(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        cameraExecutor = Executors.newSingleThreadExecutor()
        historyRepository = ScanHistoryRepository(applicationContext)

        initClassifier()
        setupBottomNavigation()
        setupQuickActions()
        setupHistoryScreen()
        setupAnalyticsControls()
        setupSettingsControls()
        setupCameraControls()
        refreshAllDashboardData()
        refreshSettingsData()
    }

    private fun initClassifier() {
        try {
            classifier = BeddingClassifier(applicationContext)
        } catch (e: Exception) {
            showMissingModelDialog(e.localizedMessage ?: "Unknown initialization error")
        }
    }

    // -------------------------------------------------------------------------
    // Bottom Navigation Bar & Tab Navigation
    // -------------------------------------------------------------------------

    private fun setupBottomNavigation() {
        binding.tabHome.setOnClickListener { switchTab(0) }
        binding.tabHistory.setOnClickListener { switchTab(1) }
        binding.fabCameraShutter.setOnClickListener { checkCameraPermissionAndLaunch() }
        binding.tabAnalytics.setOnClickListener { switchTab(2) }
        binding.tabSettings.setOnClickListener { switchTab(3) }
    }

    private fun switchTab(tabIndex: Int) {
        val changed = currentTabIndex != tabIndex
        currentTabIndex = tabIndex
        val activeColor = ContextCompat.getColor(this, R.color.brand_orange)
        val inactiveColor = ContextCompat.getColor(this, R.color.nav_inactive)

        binding.headerHome.visibility = if (tabIndex == 0) View.VISIBLE else View.GONE
        binding.headerHistory.visibility = if (tabIndex == 1) View.VISIBLE else View.GONE
        binding.headerAnalytics.visibility = if (tabIndex == 2) View.VISIBLE else View.GONE
        binding.headerSettings.visibility = if (tabIndex == 3) View.VISIBLE else View.GONE
        binding.headerCareGuide.visibility = if (tabIndex == 4) View.VISIBLE else View.GONE

        binding.layoutHomeContent.visibility = if (tabIndex == 0) View.VISIBLE else View.GONE
        binding.layoutHistoryContent.visibility = if (tabIndex == 1) View.VISIBLE else View.GONE
        binding.layoutAnalyticsContent.visibility = if (tabIndex == 2) View.VISIBLE else View.GONE
        binding.layoutSettingsContent.visibility = if (tabIndex == 3) View.VISIBLE else View.GONE
        binding.layoutCareGuideContent.visibility = if (tabIndex == 4) View.VISIBLE else View.GONE

        val isHome = (tabIndex == 0)
        binding.ivTabHome.setColorFilter(if (isHome) activeColor else inactiveColor)
        binding.tvTabHome.setTextColor(if (isHome) activeColor else inactiveColor)

        val isHistory = (tabIndex == 1)
        binding.ivTabHistory.setColorFilter(if (isHistory) activeColor else inactiveColor)
        binding.tvTabHistory.setTextColor(if (isHistory) activeColor else inactiveColor)

        val isAnalytics = (tabIndex == 2)
        binding.ivTabAnalytics.setColorFilter(if (isAnalytics) activeColor else inactiveColor)
        binding.tvTabAnalytics.setTextColor(if (isAnalytics) activeColor else inactiveColor)

        val isSettings = (tabIndex == 3)
        binding.ivTabSettings.setColorFilter(if (isSettings) activeColor else inactiveColor)
        binding.tvTabSettings.setTextColor(if (isSettings) activeColor else inactiveColor)

        if (changed) {
            binding.mainScrollView.scrollTo(0, 0)
            val activeView = when (tabIndex) {
                0 -> binding.layoutHomeContent
                1 -> binding.layoutHistoryContent
                2 -> binding.layoutAnalyticsContent
                3 -> binding.layoutSettingsContent
                else -> binding.layoutCareGuideContent
            }
            animateContentEntrance(activeView)
        }

        when (tabIndex) {
            1 -> applyHistoryFilterAndSort()
            2 -> updateAnalyticsCharts()
            3 -> refreshSettingsData()
        }
    }

    private fun animateContentEntrance(view: View) {
        val risePx = 8f * resources.displayMetrics.density
        view.animate().cancel()
        view.alpha = 0f
        view.translationY = risePx
        view.animate()
            .alpha(1f)
            .translationY(0f)
            .setDuration(260)
            .setInterpolator(easeOutCubic)
            .start()
    }

    // -------------------------------------------------------------------------
    // Quick Actions & Headers
    // -------------------------------------------------------------------------

    private fun setupQuickActions() {
        binding.actionTakePhoto.setOnClickListener {
            checkCameraPermissionAndLaunch()
        }

        binding.actionGallery.setOnClickListener {
            pickMediaLauncher.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
            )
        }

        binding.actionCareTips.setOnClickListener {
            switchTab(4)
        }

        binding.actionHistory.setOnClickListener {
            switchTab(1)
        }

        binding.btnInfoApp.setOnClickListener {
            switchTab(4)
        }

        binding.btnHomeToAnalytics.setOnClickListener {
            switchTab(2)
        }
    }

    private fun setupAnalyticsControls() {
        binding.btnTimeFilter.setOnClickListener { anchor ->
            val popup = PopupMenu(this, anchor)
            popup.menu.add(0, 1, 0, "Past 7 days")
            popup.menu.add(0, 2, 1, "Past 30 days")
            popup.menu.add(0, 3, 2, "All time")
            popup.setOnMenuItemClickListener { item ->
                analyticsTimeframe = when (item.itemId) {
                    2 -> "30days"
                    3 -> "all"
                    else -> "7days"
                }
                binding.tvAnalyticsTimeframeLabel.text = "${item.title} ▾"
                updateAnalyticsCharts()
                true
            }
            popup.show()
        }
    }

    private fun setupSettingsControls() {
        binding.btnSettingsBack.setOnClickListener { switchTab(0) }
        binding.btnCareGuideBack.setOnClickListener { switchTab(0) }

        binding.btnSettingsClearHistory.setOnClickListener {
            AlertDialog.Builder(this)
                .setTitle("Clear scan history")
                .setMessage("Delete all saved scan records and cached bedding photos on this device?")
                .setPositiveButton("Clear all") { _, _ ->
                    historyRepository.clearAllScans()
                    refreshAllDashboardData()
                    refreshSettingsData()
                    applyHistoryFilterAndSort()
                    Toast.makeText(this, "Scan history cleared", Toast.LENGTH_SHORT).show()
                }
                .setNegativeButton("Cancel", null)
                .show()
        }

        binding.btnSettingsExportSummary.setOnClickListener {
            val summaryText = historyRepository.generateSummaryExportText()
            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_SUBJECT, "Poultry Bedding Condition Scan Report")
                putExtra(Intent.EXTRA_TEXT, summaryText)
            }
            startActivity(Intent.createChooser(sendIntent, "Share scan report"))
        }
    }

    private fun refreshSettingsData() {
        val ready = classifier != null
        val dotColor = ContextCompat.getColor(
            this,
            if (ready) R.color.status_good else R.color.status_wet
        )
        binding.viewModelStatusDot.backgroundTintList = ColorStateList.valueOf(dotColor)
        binding.tvModelStatusBadge.text = if (ready) "Offline ready" else "Model missing"
        binding.tvModelStatusBadge.setTextColor(dotColor)

        val stats = historyRepository.getStorageStats()
        val noun = if (stats.scanCount == 1) "scan" else "scans"
        binding.tvStorageUsageStat.text = "${stats.scanCount} saved $noun (${stats.formattedSize})"
    }

    private fun setupCameraControls() {
        binding.btnCloseCamera.setOnClickListener {
            binding.layoutCameraOverlay.visibility = View.GONE
        }

        binding.btnCaptureShutter.setOnClickListener {
            capturePhoto()
        }
    }

    // -------------------------------------------------------------------------
    // Dedicated Scan History Screen Implementation
    // -------------------------------------------------------------------------

    private fun setupHistoryScreen() {
        binding.rvHistoryScans.layoutManager = LinearLayoutManager(this)
        historyAdapter = HistoryAdapter(emptyList()) { record ->
            showScanDetailDialog(record)
        }
        binding.rvHistoryScans.adapter = historyAdapter

        binding.pillFilterAll.setOnClickListener { setHistoryFilter("all") }
        binding.pillFilterGood.setOnClickListener { setHistoryFilter("good") }
        binding.pillFilterDamp.setOnClickListener { setHistoryFilter("damp") }
        binding.pillFilterWet.setOnClickListener { setHistoryFilter("wet") }

        binding.pillDateAll.setOnClickListener { setHistoryDateFilter("all") }
        binding.pillDateToday.setOnClickListener { setHistoryDateFilter("today") }
        binding.pillDate7Days.setOnClickListener { setHistoryDateFilter("7days") }
        binding.pillDate30Days.setOnClickListener { setHistoryDateFilter("30days") }
        binding.pillDateCustom.setOnClickListener { showDatePickerDialog() }

        binding.btnHistoryBack.setOnClickListener { switchTab(0) }
        binding.btnHistorySort.setOnClickListener { toggleHistorySort() }

        applyHistoryFilterAndSort()
    }

    private fun setHistoryFilter(filter: String) {
        historyFilter = filter
        val activeBg = ContextCompat.getDrawable(this, R.drawable.bg_filter_pill_active)
        val inactiveBg = ContextCompat.getDrawable(this, R.drawable.bg_filter_pill_inactive)
        val whiteColor = ContextCompat.getColor(this, R.color.white)
        val secondaryColor = ContextCompat.getColor(this, R.color.text_secondary)

        val pills = listOf(
            Pair(binding.pillFilterAll, filter == "all"),
            Pair(binding.pillFilterGood, filter == "good"),
            Pair(binding.pillFilterDamp, filter == "damp"),
            Pair(binding.pillFilterWet, filter == "wet")
        )

        for ((pill, isActive) in pills) {
            pill.background = if (isActive) activeBg else inactiveBg
            pill.setTextColor(if (isActive) whiteColor else secondaryColor)
        }

        applyHistoryFilterAndSort()
    }

    private fun setHistoryDateFilter(filter: String) {
        historyDateFilter = filter
        val activeBg = ContextCompat.getDrawable(this, R.drawable.bg_filter_pill_active)
        val inactiveBg = ContextCompat.getDrawable(this, R.drawable.bg_filter_pill_inactive)
        val whiteColor = ContextCompat.getColor(this, R.color.white)
        val secondaryColor = ContextCompat.getColor(this, R.color.text_secondary)

        val pills = listOf(
            Pair(binding.pillDateAll, filter == "all"),
            Pair(binding.pillDateToday, filter == "today"),
            Pair(binding.pillDate7Days, filter == "7days"),
            Pair(binding.pillDate30Days, filter == "30days")
        )

        for ((pill, isActive) in pills) {
            pill.background = if (isActive) activeBg else inactiveBg
            pill.setTextColor(if (isActive) whiteColor else secondaryColor)
        }

        val isCustom = (filter == "custom")
        binding.pillDateCustom.background = if (isCustom) activeBg else inactiveBg
        binding.tvDateCustomLabel.setTextColor(if (isCustom) whiteColor else secondaryColor)
        binding.ivDateCustomIcon.setColorFilter(if (isCustom) whiteColor else secondaryColor)

        if (!isCustom) {
            binding.tvDateCustomLabel.text = "Pick date"
            customDateStartMs = null
            customDateEndMs = null
        }

        applyHistoryFilterAndSort()
    }

    private fun showDatePickerDialog() {
        val picker = MaterialDatePicker.Builder.datePicker()
            .setTitleText("Filter scans by date")
            .setSelection(MaterialDatePicker.todayInUtcMilliseconds())
            .build()

        picker.addOnPositiveButtonClickListener { utcMs ->
            val utcCal = Calendar.getInstance(java.util.TimeZone.getTimeZone("UTC")).apply {
                timeInMillis = utcMs
            }
            val localCal = Calendar.getInstance().apply {
                set(utcCal.get(Calendar.YEAR), utcCal.get(Calendar.MONTH), utcCal.get(Calendar.DAY_OF_MONTH), 0, 0, 0)
                set(Calendar.MILLISECOND, 0)
            }
            customDateStartMs = localCal.timeInMillis

            localCal.set(Calendar.HOUR_OF_DAY, 23)
            localCal.set(Calendar.MINUTE, 59)
            localCal.set(Calendar.SECOND, 59)
            localCal.set(Calendar.MILLISECOND, 999)
            customDateEndMs = localCal.timeInMillis

            val displayFormat = SimpleDateFormat("MMM d", Locale.getDefault())
            binding.tvDateCustomLabel.text = displayFormat.format(Date(customDateStartMs ?: utcMs))
            setHistoryDateFilter("custom")
        }

        picker.show(supportFragmentManager, "HISTORY_DATE_PICKER")
    }

    private fun toggleHistorySort() {
        isSortNewestFirst = !isSortNewestFirst
        val message = if (isSortNewestFirst) "Sorted newest first" else "Sorted oldest first"
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
        applyHistoryFilterAndSort()
    }

    private fun applyHistoryFilterAndSort() {
        val allScans = historyRepository.getAllScans()

        val conditionFiltered = if (historyFilter == "all") {
            allScans
        } else {
            allScans.filter { it.label.equals(historyFilter, ignoreCase = true) }
        }

        val dateFiltered = when (historyDateFilter) {
            "today" -> {
                val cal = Calendar.getInstance().apply {
                    set(Calendar.HOUR_OF_DAY, 0)
                    set(Calendar.MINUTE, 0)
                    set(Calendar.SECOND, 0)
                    set(Calendar.MILLISECOND, 0)
                }
                conditionFiltered.filter { it.timestampMs >= cal.timeInMillis }
            }
            "7days" -> {
                val cal = Calendar.getInstance().apply {
                    add(Calendar.DAY_OF_YEAR, -6)
                    set(Calendar.HOUR_OF_DAY, 0)
                    set(Calendar.MINUTE, 0)
                    set(Calendar.SECOND, 0)
                    set(Calendar.MILLISECOND, 0)
                }
                conditionFiltered.filter { it.timestampMs >= cal.timeInMillis }
            }
            "30days" -> {
                val cal = Calendar.getInstance().apply {
                    add(Calendar.DAY_OF_YEAR, -29)
                    set(Calendar.HOUR_OF_DAY, 0)
                    set(Calendar.MINUTE, 0)
                    set(Calendar.SECOND, 0)
                    set(Calendar.MILLISECOND, 0)
                }
                conditionFiltered.filter { it.timestampMs >= cal.timeInMillis }
            }
            "custom" -> {
                val start = customDateStartMs ?: 0L
                val end = customDateEndMs ?: Long.MAX_VALUE
                conditionFiltered.filter { it.timestampMs in start..end }
            }
            else -> conditionFiltered
        }

        val sorted = if (isSortNewestFirst) {
            dateFiltered.sortedByDescending { it.timestampMs }
        } else {
            dateFiltered.sortedBy { it.timestampMs }
        }

        historyAdapter.updateData(sorted)

        if (sorted.isEmpty()) {
            binding.rvHistoryScans.visibility = View.GONE
            binding.layoutHistoryEmpty.visibility = View.VISIBLE
            val filterName = if (historyFilter == "all") "" else "${historyFilter.lowercase(Locale.ROOT)} "
            val dateLabel = when (historyDateFilter) {
                "today" -> " today"
                "7days" -> " in the past 7 days"
                "30days" -> " in the past 30 days"
                "custom" -> " on selected date"
                else -> ""
            }
            binding.tvEmptyHistoryTitle.text = if (filterName.isEmpty()) "No scans found" else "No ${filterName}scans found"
            binding.tvEmptyHistorySubtitle.text = "No records match the current filter$dateLabel. Tap the camera button below to capture a sample."
        } else {
            binding.rvHistoryScans.visibility = View.VISIBLE
            binding.layoutHistoryEmpty.visibility = View.GONE
        }
    }

    private fun showScanDetailDialog(record: ScanRecord) {
        val dialog = BottomSheetDialog(this)
        val view = layoutInflater.inflate(R.layout.dialog_scan_detail, null)
        dialog.setContentView(view)

        val ivPhoto = view.findViewById<ImageView>(R.id.ivDetailPhoto)
        val viewDot = view.findViewById<View>(R.id.viewDetailStatusDot)
        val tvStatusPill = view.findViewById<TextView>(R.id.tvDetailStatusPill)
        val tvConfidence = view.findViewById<TextView>(R.id.tvDetailConfidence)
        val tvTimestamp = view.findViewById<TextView>(R.id.tvDetailTimestamp)
        val tvAdvice = view.findViewById<TextView>(R.id.tvDetailAdvice)
        val btnClose = view.findViewById<View>(R.id.btnDetailClose)
        val btnDone = view.findViewById<View>(R.id.btnDetailDone)
        val btnDelete = view.findViewById<View>(R.id.btnDetailDelete)

        if (!record.imagePath.isNullOrEmpty()) {
            val file = File(record.imagePath)
            if (file.exists()) {
                val bitmap = BitmapFactory.decodeFile(file.absolutePath)
                if (bitmap != null) {
                    ivPhoto.setImageBitmap(bitmap)
                } else {
                    ivPhoto.setImageResource(R.drawable.bg_thumbnail_placeholder)
                }
            } else {
                ivPhoto.setImageResource(R.drawable.bg_thumbnail_placeholder)
            }
        } else {
            ivPhoto.setImageResource(R.drawable.bg_thumbnail_placeholder)
        }

        val cond = record.label.lowercase(Locale.ROOT)
        val (statusColorRes, labelText) = when (cond) {
            "good" -> Pair(R.color.status_good, "Good")
            "damp" -> Pair(R.color.status_damp, "Damp")
            "wet" -> Pair(R.color.status_wet, "Wet")
            else -> Pair(R.color.status_good, record.label.replaceFirstChar { it.uppercase(Locale.ROOT) })
        }
        val semanticColor = ContextCompat.getColor(this, statusColorRes)
        viewDot.backgroundTintList = ColorStateList.valueOf(semanticColor)
        tvStatusPill.text = labelText
        tvStatusPill.setTextColor(semanticColor)

        tvConfidence.text = "${(record.confidence * 100).toInt()}% confidence"
        tvTimestamp.text = ScanHistoryRepository.formatDisplayTimestamp(record.timestampMs)

        val advice = if (record.advice.isNotEmpty()) record.advice else ScanHistoryRepository.getAdviceForCondition(record.label)
        tvAdvice.text = advice

        btnClose.setOnClickListener { dialog.dismiss() }
        btnDone.setOnClickListener { dialog.dismiss() }

        btnDelete.setOnClickListener {
            AlertDialog.Builder(this)
                .setTitle("Delete scan record")
                .setMessage("Delete this scan record and its stored thumbnail?")
                .setPositiveButton("Delete") { _, _ ->
                    historyRepository.deleteScan(record.id)
                    dialog.dismiss()
                    refreshAllDashboardData()
                    refreshSettingsData()
                    applyHistoryFilterAndSort()
                    Toast.makeText(this, "Scan record deleted", Toast.LENGTH_SHORT).show()
                }
                .setNegativeButton("Cancel", null)
                .show()
        }

        dialog.show()
    }

    // -------------------------------------------------------------------------
    // Dashboard Data Population & Metrics Calculation
    // -------------------------------------------------------------------------

    private fun refreshAllDashboardData() {
        val allScans = historyRepository.getAllScans()
        val latest = historyRepository.getLatestScan()

        val totalScans = allScans.size
        val goodScans = allScans.count { it.label.equals("good", ignoreCase = true) }
        val healthyRatePercent = if (totalScans > 0) (goodScans * 100) / totalScans else 0
        val avgMs = if (allScans.isNotEmpty()) allScans.map { it.inferenceTimeMs }.average().toInt() else 0

        binding.tvScansWeekValue.text = "$totalScans"
        binding.tvHealthyRateValue.text = "$healthyRatePercent%"
        binding.tvHomeAvgLatencyValue.text = if (totalScans > 0) "$avgMs ms" else "—"

        if (latest != null) {
            val cond = latest.label.lowercase(Locale.ROOT)
            val (labelText, statusColorRes) = when (cond) {
                "good" -> Pair("Good", R.color.status_good)
                "damp" -> Pair("Damp", R.color.status_damp)
                "wet" -> Pair("Wet", R.color.status_wet)
                else -> Pair(latest.label.replaceFirstChar { it.uppercase(Locale.ROOT) }, R.color.status_good)
            }
            val semanticColor = ContextCompat.getColor(this, statusColorRes)

            binding.tvLatestStatusValue.text = labelText
            binding.tvLatestStatusValue.setTextColor(semanticColor)
            binding.viewLatestDot.backgroundTintList = ColorStateList.valueOf(semanticColor)
            binding.viewAdviceDot.backgroundTintList = ColorStateList.valueOf(semanticColor)

            val confPercent = (latest.confidence * 100).toInt()
            binding.tvConfidenceValue.text = "$confPercent%"
            binding.tvHomeLatestTime.text = ScanHistoryRepository.formatDisplayTimestamp(latest.timestampMs)
            binding.tvAdviceBannerText.text = if (latest.advice.isNotEmpty()) latest.advice else getAdviceForLabel(latest.label)

            if (!latest.imagePath.isNullOrEmpty() && File(latest.imagePath).exists()) {
                val bm = BitmapFactory.decodeFile(latest.imagePath)
                if (bm != null) {
                    binding.ivHomeLatestThumb.setImageBitmap(bm)
                } else {
                    binding.ivHomeLatestThumb.setImageResource(R.drawable.bg_thumbnail_placeholder)
                }
            } else {
                binding.ivHomeLatestThumb.setImageResource(R.drawable.bg_thumbnail_placeholder)
            }

            binding.cardLatestStatus.setOnClickListener {
                showScanDetailDialog(latest)
            }
        } else {
            val mutedColor = ContextCompat.getColor(this, R.color.text_tertiary)
            binding.tvLatestStatusValue.text = "No scans"
            binding.tvLatestStatusValue.setTextColor(mutedColor)
            binding.viewLatestDot.backgroundTintList = ColorStateList.valueOf(mutedColor)
            binding.viewAdviceDot.backgroundTintList = ColorStateList.valueOf(mutedColor)
            binding.tvConfidenceValue.text = "—"
            binding.tvHomeLatestTime.text = "Ready to capture"
            binding.tvAdviceBannerText.text = "Capture a bedding sample to inspect condition and advice"
            binding.ivHomeLatestThumb.setImageResource(R.drawable.bg_thumbnail_placeholder)
            binding.cardLatestStatus.setOnClickListener {
                checkCameraPermissionAndLaunch()
            }
        }

        binding.weekTrendDotsView.setDaysData(historyRepository.getPast7DaysTrend())
        updateAnalyticsCharts()
    }

    private fun updateAnalyticsCharts() {
        val allScans = historyRepository.getAllScans()

        val windowScans = when (analyticsTimeframe) {
            "7days" -> {
                val cal = Calendar.getInstance().apply {
                    add(Calendar.DAY_OF_YEAR, -6)
                    set(Calendar.HOUR_OF_DAY, 0)
                    set(Calendar.MINUTE, 0)
                    set(Calendar.SECOND, 0)
                    set(Calendar.MILLISECOND, 0)
                }
                allScans.filter { it.timestampMs >= cal.timeInMillis }
            }
            "30days" -> {
                val cal = Calendar.getInstance().apply {
                    add(Calendar.DAY_OF_YEAR, -29)
                    set(Calendar.HOUR_OF_DAY, 0)
                    set(Calendar.MINUTE, 0)
                    set(Calendar.SECOND, 0)
                    set(Calendar.MILLISECOND, 0)
                }
                allScans.filter { it.timestampMs >= cal.timeInMillis }
            }
            else -> allScans
        }

        val totalScans = windowScans.size.coerceAtLeast(1)
        val goodScans = windowScans.count { it.label.equals("good", ignoreCase = true) }
        val dampScans = windowScans.count { it.label.equals("damp", ignoreCase = true) }
        val wetScans = windowScans.count { it.label.equals("wet", ignoreCase = true) }

        val spanDays = if (windowScans.size >= 2) {
            val minTs = windowScans.minOf { it.timestampMs }
            val maxTs = windowScans.maxOf { it.timestampMs }
            (((maxTs - minTs) / 86_400_000L).toInt() + 1).coerceIn(7, 30)
        } else {
            7
        }
        val trendDays = if (analyticsTimeframe == "30days") spanDays else 7
        binding.tvChartWindowHeading.text = when (analyticsTimeframe) {
            "30days" -> "Moisture trajectory (recent $trendDays days)"
            "all" -> "Moisture trajectory (recent 7 days)"
            else -> "Moisture trajectory (7 days)"
        }
        binding.analyticsWaveChart.setData(historyRepository.getTrendForDays(trendDays), animate = true)

        val healthyPercent = if (windowScans.isNotEmpty()) (goodScans * 100) / totalScans else 0
        binding.tvAnalyticsHealthScore.text = "$healthyPercent% optimal"

        val (badgeLabel, badgeColorRes, healthDesc) = when {
            windowScans.isEmpty() -> Triple("No data", R.color.text_tertiary, "No scans recorded in this window")
            wetScans > 0 -> Triple("Critical", R.color.status_wet, "Wet patches logged; replace soaked litter immediately")
            dampScans > 1 -> Triple("Attention", R.color.status_damp, "Damp litter observed; turn bedding and inspect drinkers")
            else -> Triple("Safe", R.color.status_good, "Dry bedding dominant across recorded samples")
        }

        val badgeColor = ContextCompat.getColor(this, badgeColorRes)
        binding.tvAnalyticsStatusBadge.text = badgeLabel
        binding.tvAnalyticsStatusBadge.setTextColor(badgeColor)
        binding.viewAnalyticsStatusDot.backgroundTintList = ColorStateList.valueOf(badgeColor)
        binding.tvAnalyticsHealthSummary.text = healthDesc

        val goodPercent = if (windowScans.isNotEmpty()) (goodScans * 100) / totalScans else 0
        val dampPercent = if (windowScans.isNotEmpty()) (dampScans * 100) / totalScans else 0
        val wetPercent = if (windowScans.isNotEmpty()) (wetScans * 100) / totalScans else 0

        binding.progressDistGood.progress = goodPercent
        binding.tvDistGoodCount.text = "$goodScans · $goodPercent%"

        binding.progressDistDamp.progress = dampPercent
        binding.tvDistDampCount.text = "$dampScans · $dampPercent%"

        binding.progressDistWet.progress = wetPercent
        binding.tvDistWetCount.text = "$wetScans · $wetPercent%"

        binding.tvAnalyticsTotalScans.text = "${windowScans.size}"

        val riskLabel = when {
            windowScans.isEmpty() -> "—"
            wetScans > 0 -> "High"
            dampScans > 1 -> "Moderate"
            else -> "Low"
        }
        val riskColorRes = when {
            windowScans.isEmpty() -> R.color.text_tertiary
            wetScans > 0 -> R.color.status_wet
            dampScans > 1 -> R.color.status_damp
            else -> R.color.status_good
        }
        binding.tvAnalyticsRiskLevel.text = riskLabel
        binding.tvAnalyticsRiskLevel.setTextColor(ContextCompat.getColor(this, riskColorRes))

        binding.tvAnalyticsActionRequired.text = when {
            windowScans.isEmpty() -> "Scan"
            wetScans > 0 -> "Replace"
            dampScans > 0 -> "Turn litter"
            else -> "Maintain"
        }

        // Recent Scan Activity Feed (Top 3)
        binding.containerRecentScansList.removeAllViews()
        val recentScans = windowScans.take(3)

        for (item in recentScans) {
            val itemBinding = ItemScanHistoryBinding.inflate(layoutInflater, binding.containerRecentScansList, false)
            val cond = item.label.lowercase(Locale.ROOT)
            val (itemDotColorRes, itemLabelText) = when (cond) {
                "good" -> Pair(R.color.status_good, "Good")
                "damp" -> Pair(R.color.status_damp, "Damp")
                "wet" -> Pair(R.color.status_wet, "Wet")
                else -> Pair(R.color.status_good, item.label.replaceFirstChar { it.uppercase(Locale.ROOT) })
            }
            val itemColor = ContextCompat.getColor(this, itemDotColorRes)
            itemBinding.viewItemStatusDot.backgroundTintList = ColorStateList.valueOf(itemColor)
            itemBinding.tvItemStatusPill.text = itemLabelText
            itemBinding.tvItemStatusPill.setTextColor(itemColor)

            itemBinding.tvItemTimestamp.text = ScanHistoryRepository.formatDisplayTimestamp(item.timestampMs)
            itemBinding.tvItemConfidence.text = String.format(Locale.getDefault(), "%d%% conf.", (item.confidence * 100).toInt())
            itemBinding.tvItemAdvice.text = if (item.advice.isNotEmpty()) item.advice else getAdviceForLabel(item.label)

            if (!item.imagePath.isNullOrEmpty()) {
                val f = File(item.imagePath)
                if (f.exists()) {
                    val bm = BitmapFactory.decodeFile(f.absolutePath)
                    if (bm != null) itemBinding.ivThumbnail.setImageBitmap(bm)
                }
            }

            itemBinding.cardScanItem.setOnClickListener {
                showScanDetailDialog(item)
            }

            binding.containerRecentScansList.addView(itemBinding.root)
        }

        binding.btnViewAllHistory.setOnClickListener {
            switchTab(1)
        }
    }

    private fun getAdviceForLabel(label: String): String {
        return ScanHistoryRepository.getAdviceForCondition(label)
    }

    // -------------------------------------------------------------------------
    // CameraX Pipeline
    // -------------------------------------------------------------------------

    private fun checkCameraPermissionAndLaunch() {
        when {
            ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED -> {
                launchCameraX()
            }
            shouldShowRequestPermissionRationale(Manifest.permission.CAMERA) -> {
                AlertDialog.Builder(this)
                    .setTitle(R.string.app_name)
                    .setMessage(R.string.permission_camera_denied)
                    .setPositiveButton("Allow") { _, _ ->
                        requestPermissionLauncher.launch(Manifest.permission.CAMERA)
                    }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
            else -> {
                requestPermissionLauncher.launch(Manifest.permission.CAMERA)
            }
        }
    }

    private fun launchCameraX() {
        binding.layoutCameraOverlay.visibility = View.VISIBLE

        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.cameraPreviewView.surfaceProvider)
            }

            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    cameraSelector,
                    preview,
                    imageCapture
                )
            } catch (e: Exception) {
                Toast.makeText(this, "Camera initialization failed: ${e.message}", Toast.LENGTH_SHORT).show()
                binding.layoutCameraOverlay.visibility = View.GONE
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun capturePhoto() {
        val capture = imageCapture ?: return
        binding.layoutLoadingOverlay.visibility = View.VISIBLE

        capture.takePicture(
            cameraExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(imageProxy: ImageProxy) {
                    val uprightBitmap = ImageUtils.imageProxyToUprightBitmap(imageProxy)
                    imageProxy.close()

                    runOnUiThread {
                        binding.layoutCameraOverlay.visibility = View.GONE
                        if (uprightBitmap != null) {
                            runClassification(uprightBitmap)
                        } else {
                            binding.layoutLoadingOverlay.visibility = View.GONE
                            Toast.makeText(this@MainActivity, "Could not decode captured photo", Toast.LENGTH_SHORT).show()
                        }
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    runOnUiThread {
                        binding.layoutLoadingOverlay.visibility = View.GONE
                        binding.layoutCameraOverlay.visibility = View.GONE
                        Toast.makeText(this@MainActivity, "Photo capture failed: ${exception.message}", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        )
    }

    // -------------------------------------------------------------------------
    // Gallery Flow
    // -------------------------------------------------------------------------

    private fun processSelectedImageUri(uri: Uri) {
        binding.layoutLoadingOverlay.visibility = View.VISIBLE
        lifecycleScope.launch {
            val bitmap = ImageUtils.decodeUriToUprightBitmap(this@MainActivity, uri)
            if (bitmap != null) {
                runClassification(bitmap)
            } else {
                binding.layoutLoadingOverlay.visibility = View.GONE
                Toast.makeText(this@MainActivity, "Failed to read image from gallery", Toast.LENGTH_SHORT).show()
            }
        }
    }

    // -------------------------------------------------------------------------
    // Inference & Real-Time Dashboard Updates
    // -------------------------------------------------------------------------

    private fun runClassification(bitmap: Bitmap) {
        val activeClassifier = classifier
        if (activeClassifier == null) {
            binding.layoutLoadingOverlay.visibility = View.GONE
            showMissingModelDialog("BeddingClassifier is uninitialized.")
            return
        }

        binding.layoutLoadingOverlay.visibility = View.VISIBLE

        lifecycleScope.launch {
            try {
                val result = activeClassifier.classify(bitmap)
                binding.layoutLoadingOverlay.visibility = View.GONE

                val thumbPath = historyRepository.saveThumbnail(bitmap)

                historyRepository.addScan(
                    label = result.label,
                    confidence = result.confidence,
                    inferenceTimeMs = result.inferenceTimeMs,
                    imagePath = thumbPath
                )

                refreshAllDashboardData()
                refreshSettingsData()
                applyHistoryFilterAndSort()

                switchTab(0)

                val displayCondition = result.label.replaceFirstChar { it.uppercase(Locale.ROOT) }
                Toast.makeText(
                    this@MainActivity,
                    "$displayCondition (${(result.confidence * 100).toInt()}%) · ${result.inferenceTimeMs} ms",
                    Toast.LENGTH_SHORT
                ).show()

            } catch (e: Exception) {
                binding.layoutLoadingOverlay.visibility = View.GONE
                Toast.makeText(this@MainActivity, "Classification error: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun showMissingModelDialog(details: String) {
        AlertDialog.Builder(this)
            .setTitle("Model not loaded")
            .setMessage(getString(R.string.error_model_missing) + "\n\nDetails: " + details)
            .setPositiveButton("OK", null)
            .show()
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        classifier?.close()
        classifier = null
    }
}
