package com.poultry.beddingclassifier.ml

import android.content.Context
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.Interpreter
import java.io.BufferedReader
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * Result data holder for poultry bedding condition analysis.
 */
data class ClassificationResult(
    val label: String,
    val confidence: Float,
    val inferenceTimeMs: Long,
    val advice: String,
    val allProbabilities: Map<String, Float> = emptyMap()
)

/**
 * On-device offline classifier for poultry bedding condition using MobileNetV2 TFLite.
 */
class BeddingClassifier(private val context: Context) : AutoCloseable {

    companion object {
        private const val MODEL_NAME = "bedding_classifier.tflite"
        private const val LABELS_NAME = "labels.txt"

        const val INPUT_SIZE = 224
        private const val CHANNELS = 3
        private const val BYTES_PER_CHANNEL = 4 // Float32

        // Strict technical invariants from GEMINI.md
        private val ADVICE_DIRECTORY = mapOf(
            "good" to "Condition is good. Maintain current ventilation and monitoring.",
            "damp" to "Bedding is damp. Turn the litter, check drinkers for leaks, and top up with dry material.",
            "wet" to "Bedding is wet/caked. Remove wet patches and replace bedding immediately to prevent footpad dermatitis."
        )
    }

    private val labels: List<String> by lazy { loadLabels() }
    private val interpreter: Interpreter by lazy { initInterpreter() }

    private fun initInterpreter(): Interpreter {
        val assetFd = context.assets.openFd(MODEL_NAME)
        val stream = assetFd.createInputStream()
        val channel = stream.channel
        val buffer = channel.map(FileChannel.MapMode.READ_ONLY, assetFd.startOffset, assetFd.declaredLength)
        val options = Interpreter.Options().apply {
            setNumThreads(4)
        }
        return Interpreter(buffer, options)
    }

    private fun loadLabels(): List<String> {
        val result = mutableListOf<String>()
        context.assets.open(LABELS_NAME).use { input ->
            BufferedReader(InputStreamReader(input)).useLines { lines ->
                lines.forEach { line ->
                    val trimmed = line.trim()
                    if (trimmed.isNotEmpty()) result.add(trimmed)
                }
            }
        }
        return result
    }

    /**
     * Executes inference on Dispatchers.Default to ensure the UI thread is never blocked.
     */
    suspend fun classify(sourceBitmap: Bitmap): ClassificationResult = withContext(Dispatchers.Default) {
        val startEpoch = System.currentTimeMillis()

        // 1. Prepare 224x224 scaled bitmap
        val scaled = if (sourceBitmap.width == INPUT_SIZE && sourceBitmap.height == INPUT_SIZE) {
            sourceBitmap
        } else {
            Bitmap.createScaledBitmap(sourceBitmap, INPUT_SIZE, INPUT_SIZE, true)
        }

        // 2. Preprocessing Parity: (pixel / 127.5f) - 1.0f -> [-1.0, 1.0]
        val byteBuffer = ByteBuffer.allocateDirect(1 * INPUT_SIZE * INPUT_SIZE * CHANNELS * BYTES_PER_CHANNEL).apply {
            order(ByteOrder.nativeOrder())
            rewind()
        }

        val pixelArray = IntArray(INPUT_SIZE * INPUT_SIZE)
        scaled.getPixels(pixelArray, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        for (pixel in pixelArray) {
            val r = (pixel shr 16) and 0xFF
            val g = (pixel shr 8) and 0xFF
            val b = pixel and 0xFF

            // MobileNetV2 preprocessing parity
            byteBuffer.putFloat((r / 127.5f) - 1.0f)
            byteBuffer.putFloat((g / 127.5f) - 1.0f)
            byteBuffer.putFloat((b / 127.5f) - 1.0f)
        }

        // 3. Run TFLite inference
        val classCount = labels.size
        val outputBuffer = Array(1) { FloatArray(classCount) }
        interpreter.run(byteBuffer, outputBuffer)

        val probabilities = outputBuffer[0]
        val durationMs = System.currentTimeMillis() - startEpoch

        // 4. Find winning class
        var maxIndex = 0
        var maxConfidence = -1.0f
        val probMap = mutableMapOf<String, Float>()

        for (i in probabilities.indices) {
            val conf = probabilities[i]
            val labelName = labels.getOrElse(i) { "class_$i" }
            probMap[labelName] = conf
            if (conf > maxConfidence) {
                maxConfidence = conf
                maxIndex = i
            }
        }

        val topLabel = labels.getOrElse(maxIndex) { "unknown" }
        val adviceText = ADVICE_DIRECTORY[topLabel]
            ?: "Inspect bedding regularly and maintain adequate barn airflow."

        ClassificationResult(
            label = topLabel,
            confidence = maxConfidence,
            inferenceTimeMs = durationMs,
            advice = adviceText,
            allProbabilities = probMap
        )
    }

    override fun close() {
        interpreter.close()
    }
}

