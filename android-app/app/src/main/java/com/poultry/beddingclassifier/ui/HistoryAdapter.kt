package com.poultry.beddingclassifier.ui

import android.content.res.ColorStateList
import android.graphics.BitmapFactory
import android.view.LayoutInflater
import android.view.ViewGroup
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.RecyclerView
import com.poultry.beddingclassifier.R
import com.poultry.beddingclassifier.data.ScanHistoryRepository
import com.poultry.beddingclassifier.data.ScanRecord
import com.poultry.beddingclassifier.databinding.ItemScanHistoryBinding
import java.io.File
import java.util.Locale

/**
 * Adapter for the chronological Scan History list.
 * Renders nested-radius bedding thumbnails, signature semantic dot + label,
 * tabular confidence percentage, formatted timestamp, and concise advice.
 */
class HistoryAdapter(
    private var scans: List<ScanRecord>,
    private val onItemClick: (ScanRecord) -> Unit
) : RecyclerView.Adapter<HistoryAdapter.ViewHolder>() {

    fun updateData(newScans: List<ScanRecord>) {
        this.scans = newScans
        notifyDataSetChanged()
    }

    inner class ViewHolder(val binding: ItemScanHistoryBinding) :
        RecyclerView.ViewHolder(binding.root)

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
        val binding = ItemScanHistoryBinding.inflate(
            LayoutInflater.from(parent.context),
            parent,
            false
        )
        return ViewHolder(binding)
    }

    override fun onBindViewHolder(holder: ViewHolder, position: Int) {
        val item = scans[position]
        val context = holder.itemView.context

        // 1. Bedding thumbnail
        if (!item.imagePath.isNullOrEmpty()) {
            val file = File(item.imagePath)
            if (file.exists()) {
                val bitmap = BitmapFactory.decodeFile(file.absolutePath)
                if (bitmap != null) {
                    holder.binding.ivThumbnail.setImageBitmap(bitmap)
                } else {
                    holder.binding.ivThumbnail.setImageResource(R.drawable.bg_thumbnail_placeholder)
                }
            } else {
                holder.binding.ivThumbnail.setImageResource(R.drawable.bg_thumbnail_placeholder)
            }
        } else {
            holder.binding.ivThumbnail.setImageResource(R.drawable.bg_thumbnail_placeholder)
        }

        // 2. Signature Calibration Dot + Sentence-case Condition Label
        val cond = item.label.lowercase(Locale.ROOT)
        val (dotColorRes, labelText) = when (cond) {
            "good" -> Pair(R.color.status_good, "Good")
            "damp" -> Pair(R.color.status_damp, "Damp")
            "wet" -> Pair(R.color.status_wet, "Wet")
            else -> Pair(R.color.status_good, item.label.replaceFirstChar { it.uppercase(Locale.ROOT) })
        }
        val semanticColor = ContextCompat.getColor(context, dotColorRes)
        holder.binding.viewItemStatusDot.backgroundTintList = ColorStateList.valueOf(semanticColor)
        holder.binding.tvItemStatusPill.text = labelText
        holder.binding.tvItemStatusPill.setTextColor(semanticColor)

        // 3. Tabular Confidence
        val confPercent = (item.confidence * 100).toInt()
        holder.binding.tvItemConfidence.text = String.format(Locale.getDefault(), "%d%% conf.", confPercent)

        // 4. Formatted Timestamp
        holder.binding.tvItemTimestamp.text = ScanHistoryRepository.formatDisplayTimestamp(item.timestampMs)

        // 5. Actionable Advice
        val adviceBody = if (item.advice.isNotEmpty()) item.advice else ScanHistoryRepository.getAdviceForCondition(item.label)
        holder.binding.tvItemAdvice.text = adviceBody

        // 6. Click handler
        holder.binding.cardScanItem.setOnClickListener {
            onItemClick(item)
        }
    }

    override fun getItemCount(): Int = scans.size
}
