package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.ModelBundle

/**
 * Named partial-offload ratios probed by [MoEHybridCandidates], most RAM first.
 *
 * Expressed as a fraction of the model's total layers so the optimizer never hardcodes
 * a layer count: a 28-layer MoE and a 61-layer MoE both get "half" and "three quarters"
 * probes derived from their own [ModelBundle.capabilities.totalLayers].
 */
enum class HybridOffloadRatio(val numerator: Int, val denominator: Int) {
    THREE_QUARTERS(3, 4),
    HALF(1, 2),
    QUARTER(1, 4),
}

/**
 * Computes `totalLayers * numerator / denominator`, guarding against a zero or negative
 * layer count so a malformed bundle can never produce a negative offload depth.
 */
internal fun proportionalLayerCount(
    totalLayers: Int,
    ratio: HybridOffloadRatio,
): Int = (totalLayers.coerceAtLeast(1) * ratio.numerator) / ratio.denominator

/**
 * Named sentinels for [RuntimeTuningPolicy.cpuMoeLayers], the MoE routed-expert placement
 * lever (`--cpu-moe` / `--n-cpu-moe` in llama.cpp terms).
 *
 * Keeping the values here — instead of scattering `-1`/`0` literals across the optimizer,
 * the Settings chips and the JNI bridge — is what lets the same wire encoding be shared by
 * Kotlin and C++ without a magic number on either side.
 */
object MoeExpertOffload {

    /**
     * No explicit override: routed experts follow `gpuLayers` exactly like a dense model.
     * This is the default, so existing policies and pre-WP5g saved winners keep behaving
     * identically after the upgrade.
     */
    val AUTO: Int? = null

    /** Every routed expert stays in CPU/RAM (`--cpu-moe`). */
    const val ALL_ON_CPU: Int = -1

    /** Every routed expert goes to GPU (no CPU expert override at all). */
    const val ALL_ON_GPU: Int = 0

    /**
     * Wire encoding of [AUTO] for the JNI boundary, which can only carry primitives.
     * [Int.MIN_VALUE] sits outside every valid `cpuMoeLayers` value, so "unset" can never
     * be confused with "all on CPU" (-1) or "all on GPU" (0).
     */
    const val AUTO_WIRE_VALUE: Int = Int.MIN_VALUE

    /** Layers whose routed experts stay in RAM for the Settings "Half RAM" preset. */
    fun halfRamLayers(totalLayers: Int): Int = proportionalLayerCount(totalLayers, HybridOffloadRatio.HALF)

    /** Encodes [layers] for the native bridge; null becomes [AUTO_WIRE_VALUE]. */
    fun toWireValue(layers: Int?): Int = layers ?: AUTO_WIRE_VALUE

    /** Decodes the native bridge value; [AUTO_WIRE_VALUE] becomes null (auto). */
    fun fromWireValue(value: Int): Int? = if (value == AUTO_WIRE_VALUE) null else value
}

/**
 * Named active-expert GPU cache presets for [RuntimeTuningPolicy.moeCacheMib]
 * (`llama_context_params::moe_cache_size`). Zero disables the cache, which is also the
 * default so non-MoE models are unaffected. [MINIMAL_MIB] and [COMPACT_MIB] are small
 * presets for constrained devices and experiments; [MoEHybridCandidates] does not probe
 * them, only the larger presets.
 */
object MoeCachePreset {

    /** No expert cache (default). */
    const val DISABLED_MIB: Int = 0

    /** Minimal cache for 12 GB devices where larger caches trigger LMKD. */
    const val MINIMAL_MIB: Int = 64

    /** Compact cache for experiments pairing Beast Mode with HTP0 moe_cache. */
    const val COMPACT_MIB: Int = 128

    /** Small cache: covers a couple of active experts on tight-RAM devices. */
    const val SMALL_MIB: Int = 256

    /** Medium cache: the usual sweet spot for 7B-class MoE bundles. */
    const val MEDIUM_MIB: Int = 512

    /** Large cache: only probed when the device has generous headroom. */
    const val LARGE_MIB: Int = 1024

    /** Every preset offered in Settings, smallest first. */
    val OPTIONS_MIB: List<Int> = listOf(DISABLED_MIB, MINIMAL_MIB, COMPACT_MIB, SMALL_MIB, MEDIUM_MIB, LARGE_MIB)

    /** Bytes in one MiB, used when converting a preset to `moe_cache_size`. */
    const val BYTES_PER_MIB: Long = 1024L * 1024L
}

/**
 * Named sentinels for [RuntimeTuningPolicy.gpuLayersOverride] / [BackendLoadConfig.gpuLayers].
 */
object GpuLayerOffload {

    /** Every layer on GPU (`n_gpu_layers = -1`). */
    const val ALL: Int = -1

    /** No layer on GPU (pure CPU execution). */
    const val NONE: Int = 0
}

/**
 * One auto-optimizer probe derived from a model's architecture and the device's memory.
 *
 * [apply] returns null when the lever does not apply to the given [RuntimeTuningPolicy]
 * (for example the active-expert cache only matters while experts live partially or fully
 * in RAM). That mirrors the single-lever lambdas already used inside [InferenceAutoOptimizer],
 * so a non-applicable lever is reported as "no change to evaluate" instead of being probed.
 */
data class HybridOffloadLever(
    val name: String,
    val apply: (RuntimeTuningPolicy) -> RuntimeTuningPolicy?,
)

/**
 * Pure (Android-free, I/O-free) candidate generator for the hybrid GPU/RAM MoE levers and
 * the large-dense partial-GPU levers consumed by [InferenceAutoOptimizer.optimize].
 *
 * Everything is derived from GGUF header metadata (`expert_count`, `expert_used_count`,
 * `block_count`) plus the live [HardwareProfile]; no model name is ever inspected, so a new
 * MoE release is handled without a code change.
 */
object MoEHybridCandidates {

    /**
     * Layer-count fallback when neither the capability profile nor [ModelBundle.layerCount]
     * carries a positive value. Matches [ModelBundle.layerCount]'s own default.
     */
    const val FALLBACK_TOTAL_LAYERS: Int = 32

    /**
     * Dense bundles larger than this fraction of the device's effective headroom get
     * partial-GPU-split probes; smaller ones already fit and need no split.
     */
    const val DENSE_HEADROOM_FRACTION: Double = 0.75

    /**
     * Effective headroom above which the largest active-expert cache preset becomes
     * eligible. Below it, probing [MoeCachePreset.LARGE_MIB] would only evict weights.
     */
    const val LARGE_CACHE_HEADROOM_BYTES: Long = 4L * 1024L * 1024L * 1024L

    /** Total transformer blocks to split, from GGUF metadata with safe fallbacks. */
    fun totalLayers(bundle: ModelBundle): Int =
        bundle.capabilities.totalLayers?.takeIf { it > 0 }
            ?: bundle.layerCount.takeIf { it > 0 }
            ?: FALLBACK_TOTAL_LAYERS

    /** True when the whole bundle's weights fit inside the device's effective headroom. */
    fun fitsInHeadroom(bundle: ModelBundle, hardware: HardwareProfile): Boolean {
        val headroom = hardware.memory.effectiveHeadroomBytes
        return headroom > 0L && bundle.primarySizeBytes <= headroom
    }

    /**
     * Routed-expert placement probes, most RAM first: all experts in RAM, three quarters,
     * half, a quarter, then all on GPU. The last is only offered when the bundle actually
     * fits the headroom — otherwise it would be a guaranteed OOM probe.
     */
    fun moeExpertSplits(totalLayers: Int, allOnGpuFitsHeadroom: Boolean): List<Int> = buildList {
        add(MoeExpertOffload.ALL_ON_CPU)
        add(proportionalLayerCount(totalLayers, HybridOffloadRatio.THREE_QUARTERS))
        add(proportionalLayerCount(totalLayers, HybridOffloadRatio.HALF))
        add(proportionalLayerCount(totalLayers, HybridOffloadRatio.QUARTER))
        if (allOnGpuFitsHeadroom) {
            add(MoeExpertOffload.ALL_ON_GPU)
        }
    }

    /**
     * Active-expert GPU cache sizes to probe, in MiB. The disabled preset is always probed
     * (it is the baseline the cache has to beat); the large preset only when headroom allows.
     */
    fun activeExpertCachePresetsMib(headroomBytes: Long): List<Int> = buildList {
        add(MoeCachePreset.DISABLED_MIB)
        add(MoeCachePreset.SMALL_MIB)
        add(MoeCachePreset.MEDIUM_MIB)
        if (headroomBytes > LARGE_CACHE_HEADROOM_BYTES) {
            add(MoeCachePreset.LARGE_MIB)
        }
    }

    /**
     * Partial-GPU layer splits for large dense bundles: half, three quarters, then every
     * layer. Mirrors the MoE split ladder so both architectures explore the same shapes.
     */
    fun denseGpuLayerSplits(totalLayers: Int): List<Int> = listOf(
        proportionalLayerCount(totalLayers, HybridOffloadRatio.HALF),
        proportionalLayerCount(totalLayers, HybridOffloadRatio.THREE_QUARTERS),
        GpuLayerOffload.ALL,
    )

    /**
     * True while [RuntimeTuningPolicy.cpuMoeLayers] keeps routed experts partially or fully
     * in RAM, which is the only situation where an active-expert GPU cache can help.
     */
    fun expertsResideInRam(policy: RuntimeTuningPolicy): Boolean {
        val layers = policy.cpuMoeLayers ?: return false
        return layers == MoeExpertOffload.ALL_ON_CPU || layers > MoeExpertOffload.ALL_ON_GPU
    }

    /**
     * Builds every hybrid-offload lever applicable to [bundle] on [hardware].
     *
     * MoE bundles with a Vulkan backend get the routed-expert split ladder plus the
     * active-expert cache probes; large dense bundles with a Vulkan backend get the
     * partial-GPU split ladder. Small dense bundles and CPU-only devices get nothing, so
     * the optimizer's probe count (and its runtime) is unchanged for them.
     */
    fun levers(bundle: ModelBundle, hardware: HardwareProfile): List<HybridOffloadLever> {
        if (!hardware.hasVulkan) return emptyList()
        val totalLayers = totalLayers(bundle)
        val headroomBytes = hardware.memory.effectiveHeadroomBytes
        val levers = mutableListOf<HybridOffloadLever>()

        if (bundle.capabilities.isMoe) {
            moeExpertSplits(totalLayers, fitsInHeadroom(bundle, hardware)).forEach { split ->
                levers += HybridOffloadLever(
                    name = "MoE experts: ${moeSplitLabel(split)}",
                    apply = { best ->
                        best.copy(
                            preferredAccelerator = AcceleratorType.VULKAN_GPU,
                            gpuLayersOverride = GpuLayerOffload.ALL,
                            cpuMoeLayers = split,
                        )
                    },
                )
            }
            activeExpertCachePresetsMib(headroomBytes).forEach { cacheMib ->
                levers += HybridOffloadLever(
                    name = "MoE expert cache: ${moeCacheLabel(cacheMib)}",
                    apply = { best ->
                        if (best.preferredAccelerator != AcceleratorType.VULKAN_GPU ||
                            !expertsResideInRam(best)
                        ) {
                            null
                        } else {
                            best.copy(moeCacheMib = cacheMib)
                        }
                    },
                )
            }
        } else if (bundle.primarySizeBytes > headroomBytes * DENSE_HEADROOM_FRACTION) {
            denseGpuLayerSplits(totalLayers).forEach { layers ->
                levers += HybridOffloadLever(
                    name = "Dense GPU layers: $layers",
                    apply = { best ->
                        best.copy(
                            preferredAccelerator = AcceleratorType.VULKAN_GPU,
                            gpuLayersOverride = layers,
                        )
                    },
                )
            }
        }

        return levers
    }

    /** Short technical label for a routed-expert split, used in the experiment ledger. */
    private fun moeSplitLabel(cpuMoeLayers: Int): String = when (cpuMoeLayers) {
        MoeExpertOffload.ALL_ON_CPU -> "all in RAM"
        MoeExpertOffload.ALL_ON_GPU -> "all on GPU"
        else -> "$cpuMoeLayers layers in RAM"
    }

    /** Short technical label for an active-expert cache preset, used in the experiment ledger. */
    private fun moeCacheLabel(cacheMib: Int): String = when (cacheMib) {
        MoeCachePreset.DISABLED_MIB -> "off"
        else -> "${cacheMib} MiB"
    }
}