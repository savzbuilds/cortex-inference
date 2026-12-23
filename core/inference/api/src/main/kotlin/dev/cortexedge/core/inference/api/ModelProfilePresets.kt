package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.ModelBundle

/** Which engine profile a model bundle is advised to run under. */
enum class EngineProfileKind {
    /** Standard llama.cpp defaults, driven by the user's [RuntimeTuningPolicy] unchanged. */
    STANDARD,

    /** Mobile MoE preset tuned for Qwen4-35B-A3B (`qwen4exp`) and similarly large,
     * flash-streamed MoE bundles. */
    QWEN4_MOBILE_MOE,
}

/**
 * Advisory result of [ModelProfilePresets.recommendFor]: the [kind] to use plus the
 * [policyDelta] tuning policy to load the model with. Pure data — applying it is the
 * caller's decision, so a user can always override the advisory preset.
 */
data class RecommendedEngineProfile(
    val kind: EngineProfileKind,
    val policyDelta: RuntimeTuningPolicy,
)

/**
 * Pure, advisory engine-profile presets keyed off a [ModelBundle].
 *
 * Only Qwen4-35B-A3B (`qwen4exp`) gets a specialized profile. Its S24 Ultra benchmark winners
 * are promoted by default: pure-CPU 4 threads (6T throttled at 47C and stalled), the
 * `PLE_RANDOM` (`MADV_RANDOM`) memory hint (2.2x prefill, 720 MiB lower peak RSS, +12.5%
 * decode), and built-in MTP with `n_max=2` (+50% decode, 24% faster end-to-end, 64.3%
 * acceptance, lossless output). Every other model keeps the standard llama.cpp defaults
 * exactly as configured by the user — no silent retuning.
 */
object ModelProfilePresets {

    /** Context window for the Qwen4 mobile MoE preset. */
    const val QWEN4_CONTEXT_TOKENS = 1024

    /** Physical batch size for the Qwen4 mobile MoE preset. */
    const val QWEN4_BATCH_SIZE = 256

    /** Logical (micro) batch size for the Qwen4 mobile MoE preset. */
    const val QWEN4_UBATCH_SIZE = 128

    /** Decode and prefill thread count for the Qwen4 mobile MoE preset (4T beat 6T on S24 Ultra). */
    const val QWEN4_THREADS = 4

    /** Built-in MTP draft-token cap (`n_max`) for the Qwen4 preset — the S24 Ultra benchmark winner. */
    const val QWEN4_MTP_MAX_DRAFT_TOKENS = 2

    /**
     * Size at/above which a bundle counts as a "large" MoE model that may benefit from
     * flash-streamed expert loading. Advisory threshold only; the preset decision itself
     * is driven by [isQwen4Exp].
     */
    const val LARGE_MOE_THRESHOLD_BYTES = 8L * 1024 * 1024 * 1024

    /**
     * True when the bundle is a Qwen4 MoE (`qwen4exp`, e.g. Qwen4-35B-A3B) bundle:
     * explicitly tagged `qwen4exp`, or a `qwen4` bundle that is MoE / >= [LARGE_MOE_THRESHOLD_BYTES]
     * / names `35b`, `a3b`, or `moe`. Smaller dense Qwen4 models stay on [EngineProfileKind.STANDARD].
     */
    fun isQwen4Exp(bundle: ModelBundle): Boolean {
        val fields = listOf(bundle.displayName, bundle.id, bundle.primaryWeightPath)
        if (fields.any { it.contains("qwen4exp", ignoreCase = true) }) return true
        val mentionsQwen4 = fields.any { it.contains("qwen4", ignoreCase = true) }
        if (!mentionsQwen4) return false
        return bundle.capabilities.isMoe ||
            bundle.totalWeightBytes.bytes >= LARGE_MOE_THRESHOLD_BYTES ||
            fields.any { field ->
                field.contains("a3b", ignoreCase = true) ||
                    field.contains("35b", ignoreCase = true) ||
                    field.contains("moe", ignoreCase = true)
            }
    }

    /**
     * Recommends an engine profile for [bundle], starting from [basePolicy].
     *
     * Qwen4-35B-A3B gets [EngineProfileKind.QWEN4_MOBILE_MOE] with the tuning fields below
     * overridden on top of [basePolicy] (unrelated user preferences are preserved). Every
     * other model gets [EngineProfileKind.STANDARD] with [basePolicy] unchanged.
     */
    fun recommendFor(
        bundle: ModelBundle,
        basePolicy: RuntimeTuningPolicy,
    ): RecommendedEngineProfile {
        if (!isQwen4Exp(bundle)) {
            return RecommendedEngineProfile(
                kind = EngineProfileKind.STANDARD,
                policyDelta = basePolicy,
            )
        }

        val useHexagonNpu = basePolicy.allowHexagonNpu
        return RecommendedEngineProfile(
            kind = EngineProfileKind.QWEN4_MOBILE_MOE,
            policyDelta = basePolicy.copy(
                preferredAccelerator = if (useHexagonNpu) AcceleratorType.HEXAGON_NPU else AcceleratorType.ARM_CPU,
                contextTokens = QWEN4_CONTEXT_TOKENS,
                batchSize = QWEN4_BATCH_SIZE,
                ubatchSize = QWEN4_UBATCH_SIZE,
                decodeThreadsOverride = QWEN4_THREADS,
                prefillThreadsOverride = QWEN4_THREADS,
                gpuLayersOverride = if (useHexagonNpu) -1 else 0,
                cpuMoeLayers = MoeExpertOffload.ALL_ON_CPU,
                kvCacheQuantOverride = if (useHexagonNpu) KvCacheQuantization.Q8_0 else KvCacheQuantization.Q4_0,
                flashAttention = true,
                useMmap = true,
                lazyLoadMode = LazyLoadMode.ON,
                // Honor a user-chosen expert cache (default 0 stays the safe S24 Ultra default).
                moeCacheMib = basePolicy.moeCacheMib.coerceAtLeast(0),
                offloadLargeEmbeddingsToCpu = true,
                // S24 Ultra benchmark winner: 2.2x prefill, 720 MiB lower peak RSS, +12.5% decode.
                memoryHintMode = MemoryHintMode.PLE_RANDOM,
                // S24 Ultra benchmark winner: +50% decode, 24% faster end-to-end, lossless.
                enableMtp = true,
                speculativeMode = SpeculativeDecodingMode.OFF,
                speculativeMaxDraftTokens = QWEN4_MTP_MAX_DRAFT_TOKENS,
            ),
        )
    }

    /**
     * Accelerators a bundle may run on, or `null` for no restriction.
     * `qwen4exp` is restricted to Hexagon NPU / ARM CPU only: Vulkan corrupts numerics
     * and OpenCL crashes the Adreno GSL driver on Qwen4.
     */
    fun allowedAcceleratorsFor(bundle: ModelBundle): Set<AcceleratorType>? =
        if (isQwen4Exp(bundle)) {
            setOf(AcceleratorType.HEXAGON_NPU, AcceleratorType.ARM_CPU)
        } else {
            null
        }

    /** Convenience wrapper: the tuning policy [recommendFor] advises for [bundle]. */
    fun applyPreset(
        bundle: ModelBundle,
        basePolicy: RuntimeTuningPolicy,
    ): RuntimeTuningPolicy = recommendFor(bundle, basePolicy).policyDelta

    /**
     * Resolves the policy a load should actually use for [bundle]. In
     * [EngineProfileMode.AUTO] (the default), `qwen4exp` gets the optimized mobile MoE preset;
     * in [EngineProfileMode.MANUAL], or for any non-`qwen4exp` bundle, [policy] is returned
     * unchanged so explicit user overrides stick.
     */
    fun resolveEffectivePolicy(
        bundle: ModelBundle,
        policy: RuntimeTuningPolicy,
    ): RuntimeTuningPolicy =
        // LLAMA_CPP runs standard llama.cpp defaults: no automatic Cortex preset retuning.
        // [applyPreset] / [recommendFor] remain available for explicit user invocation.
        if (policy.localBackend != LocalInferenceBackend.CORTEX_INFERENCE) {
            policy
        } else if (policy.engineProfileMode == EngineProfileMode.AUTO && isQwen4Exp(bundle)) {
            applyPreset(bundle, policy)
        } else {
            policy
        }
}
