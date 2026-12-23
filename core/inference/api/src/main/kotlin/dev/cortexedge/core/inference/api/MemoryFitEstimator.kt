package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.RamFitAssessment
import dev.cortexedge.core.model.RamFitBadge
import dev.cortexedge.core.model.SystemMemorySnapshot
import kotlin.math.roundToLong

/**
 * Estimates total memory footprint before downloading or loading a model:
 *
 *   Estimated RAM = FileSize * 1.15 + KV_Cache(ctx, layers, kvHeads, headDim, kvQuant)
 *
 * Evaluates against `SystemMemorySnapshot.effectiveHeadroomBytes`, which incorporates
 * the Android per-UID cgroup memory ceiling (`/proc/self/cgroup`) rather than blindly
 * assuming full device RAM is allocatable.
 */
class MemoryFitEstimator {

    fun estimate(
        bundle: ModelBundle,
        memory: SystemMemorySnapshot,
        contextTokens: Int = 4096,
        kvQuant: KvCacheQuantization = KvCacheQuantization.Q8_0,
    ): RamFitAssessment {
        val weightsOverheadBytes = (bundle.totalWeightBytes.bytes * WEIGHT_OVERHEAD_MULTIPLIER).roundToLong()
        val kvBytes = estimateKvCacheBytes(
            contextTokens = contextTokens,
            layerCount = bundle.layerCount,
            kvHeadCount = bundle.kvHeadCount,
            headDim = bundle.headDim,
            kvQuant = kvQuant,
        )
        val totalEstimated = weightsOverheadBytes + kvBytes
        val headroom = memory.effectiveHeadroomBytes

        val ratio = if (headroom <= 0L) Double.POSITIVE_INFINITY else {
            totalEstimated.toDouble() / headroom.toDouble()
        }

        val (badge, recCtx, recQuant, reason) = when {
            ratio <= OPTIMAL_THRESHOLD -> Quad(
                RamFitBadge.OPTIMAL,
                contextTokens,
                kvQuant,
                "Fits comfortably within cgroup/available RAM headroom (${(ratio * 100).toInt()}%).",
            )
            ratio <= TIGHT_THRESHOLD -> Quad(
                RamFitBadge.TIGHT,
                contextTokens.coerceAtMost(4096),
                KvCacheQuantization.Q4_0,
                "Tight fit (${(ratio * 100).toInt()}% of headroom). Recommend Q4_0 KV cache and <=4096 ctx.",
            )
            else -> Quad(
                RamFitBadge.WONT_FIT,
                contextTokens.coerceAtMost(2048),
                KvCacheQuantization.Q4_0,
                "Exceeds safe RAM/cgroup headroom (${(ratio * 100).toInt()}%). High lmkd kill risk.",
            )
        }

        return RamFitAssessment(
            badge = badge,
            estimatedTotalBytes = totalEstimated,
            weightsOverheadBytes = weightsOverheadBytes,
            kvCacheBytes = kvBytes,
            availableHeadroomBytes = headroom,
            recommendedContextTokens = recCtx,
            recommendedKvQuant = recQuant,
            reason = reason,
        )
    }

    /**
     * K + V tensors across all transformer layers:
     *   2 (K & V) * layers * kvHeads * headDim * ctx * (bitsPerElement / 8)
     */
    fun estimateKvCacheBytes(
        contextTokens: Int,
        layerCount: Int,
        kvHeadCount: Int,
        headDim: Int,
        kvQuant: KvCacheQuantization,
    ): Long {
        val bytesPerElement = kvQuant.bitsPerElement / 8.0
        val raw = 2.0 * layerCount * kvHeadCount * headDim * contextTokens * bytesPerElement
        return raw.roundToLong().coerceAtLeast(0L)
    }

    private data class Quad<A, B, C, D>(val a: A, val b: B, val c: C, val d: D)

    companion object {
        const val WEIGHT_OVERHEAD_MULTIPLIER = 1.15
        const val OPTIMAL_THRESHOLD = 0.72
        const val TIGHT_THRESHOLD = 0.90
    }
}
