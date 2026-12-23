package dev.cortexedge.core.model

import kotlinx.serialization.Serializable

@Serializable
enum class RamFitBadge(val label: String) {
    OPTIMAL("Optimal"),
    TIGHT("Tight"),
    WONT_FIT("Won't Fit"),
}

@Serializable
data class RamFitAssessment(
    val badge: RamFitBadge,
    val estimatedTotalBytes: Long,
    val weightsOverheadBytes: Long,
    val kvCacheBytes: Long,
    val availableHeadroomBytes: Long,
    val recommendedContextTokens: Int,
    val recommendedKvQuant: KvCacheQuantization,
    val reason: String,
) {
    val utilizationRatio: Float
        get() = if (availableHeadroomBytes <= 0L) 1f else {
            (estimatedTotalBytes.toDouble() / availableHeadroomBytes.toDouble()).toFloat()
        }
}

@Serializable
data class BenchmarkMetrics(
    val modelId: String,
    val modelDisplayName: String,
    val engineType: EngineType,
    val accelerator: AcceleratorType,
    val quantization: String,
    val contextTokens: Int,
    val promptTokens: Int,
    val generatedTokens: Int,
    val ttftMs: Double,
    val prefillTokensPerSec: Double,
    val decodeTokensPerSec: Double,
    val peakRssBytes: Long,
    val thermalStateStart: ThermalState,
    val thermalStateEnd: ThermalState,
    val timestampEpochMs: Long,
)
