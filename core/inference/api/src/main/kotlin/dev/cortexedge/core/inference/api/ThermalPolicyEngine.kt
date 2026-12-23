package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.ThermalState
import kotlinx.serialization.Serializable

/**
 * Harness-style automatic context compaction settings (WP5i).
 *
 * When the estimated prompt size crosses [triggerThresholdPercent] of the context window, the
 * agent loop summarizes the older messages (keeping the last [keepRecentMessages] verbatim) so
 * long multi-tool tasks keep running instead of dying on a context overflow. All fields are
 * defaulted, so policies serialized before this feature existed deserialize cleanly with zero
 * migration.
 */
@Serializable
data class AutoCompactionConfig(
    val enabled: Boolean = true,
    val triggerThresholdPercent: Int = AutoCompactionDefaults.DEFAULT_THRESHOLD_PERCENT,
    val keepRecentMessages: Int = AutoCompactionDefaults.DEFAULT_KEEP_RECENT_MESSAGES,
    val summaryMaxTokens: Int = AutoCompactionDefaults.DEFAULT_SUMMARY_MAX_TOKENS,
)

/**
 * Named constants for [AutoCompactionConfig]: defaults, Settings chip presets, and the sanity
 * bounds the threshold is coerced into. Single source of truth for every compaction surface.
 */
object AutoCompactionDefaults {
    /** Context utilization (percent) at which compaction kicks in. */
    const val DEFAULT_THRESHOLD_PERCENT = 85

    /** Threshold chip presets offered in Settings. */
    val THRESHOLD_PRESETS = listOf(70, 80, 85, 90)

    /** Recent messages kept verbatim after a compaction. */
    const val DEFAULT_KEEP_RECENT_MESSAGES = 4

    /** Keep-recent chip presets offered in Settings. */
    val KEEP_RECENT_PRESETS = listOf(2, 4, 6)

    /** Max new tokens requested from the model when summarizing older turns. */
    const val DEFAULT_SUMMARY_MAX_TOKENS = 384

    /** Sanity bounds for [AutoCompactionConfig.triggerThresholdPercent]. */
    const val MIN_THRESHOLD_PERCENT = 50
    const val MAX_THRESHOLD_PERCENT = 95
}

/**
 * Lazy tensor loading mode, matching the `llama_lazy_mode` values in llama.h.
 * [AUTO] preserves the historical behavior derived from [RuntimeTuningPolicy.useMmap]:
 * `ON` when mmap is enabled, `OFF` otherwise.
 */
@Serializable
enum class LazyLoadMode(val nativeValue: Int) {
    OFF(0),
    AUTO(1),
    ON(2),
}

/**
 * High-abstraction selector for the local (on-device) inference backend.
 *
 * [CORTEX_INFERENCE] (default): Hexagon NPU-first routing plus Cortex model-profile
 * optimizations — [ModelProfilePresets] presets such as the Qwen4 mobile MoE profile are
 * applied automatically when a load resolves its effective policy.
 *
 * [LLAMA_CPP] (optional): standard llama.cpp routing — when auto-selecting, Adreno OpenCL,
 * then Vulkan, then ARM CPU are preferred and the Hexagon NPU is not auto-selected (it
 * remains selectable only via an explicit [RuntimeTuningPolicy.preferredAccelerator]
 * override) — with no automatic Cortex preset retuning.
 */
@Serializable
enum class LocalInferenceBackend {
    CORTEX_INFERENCE,
    LLAMA_CPP,
}

/**
 * How engine profiles are resolved for a load.
 *
 * [AUTO] lets [ModelProfilePresets] route `qwen4exp` to its optimized mobile MoE profile
 * (4 threads, `PLE_RANDOM` memory hint, built-in MTP with `n_max=2`); every other model keeps
 * the standard llama.cpp policy. [MANUAL] respects explicit user overrides verbatim and never
 * applies a preset.
 */
@Serializable
enum class EngineProfileMode {
    AUTO,
    MANUAL,
}

/** Speculative-decoding selection mode: [OFF] disables it, [AUTO] lets the backend choose,
 * and [MANUAL] requires an explicit draft model path. */
@Serializable
enum class SpeculativeDecodingMode {
    OFF,
    AUTO,
    MANUAL,
}

/** Which speculative-decoding backend implementation to use for a load. */
@Serializable
enum class SpeculativeBackendKind {
    NONE,
    EXTERNAL_DRAFT,
    BUILTIN_MTP,
}

/** Memory-hint mode passed to the native backend when loading a model. */
@Serializable
enum class MemoryHintMode(val nativeValue: Int) {
    OFF(0),
    PLE_RANDOM(1),
}

/** Named constants for speculative-decoding draft-token bounds and Settings presets. */
object SpeculativeDraftPreset {
    const val DEFAULT_MAX_DRAFT_TOKENS = 8
    const val MIN_MAX_DRAFT_TOKENS = 1
    const val MAX_MAX_DRAFT_TOKENS = 15
    val OPTIONS_MAX_TOKENS = listOf(1, 2, 3, 4, 6, 8, 12, 15)
}

/**
 * Full engine and sampling configuration controllable from Settings or written automatically
 * by [InferenceAutoOptimizer].
 */
@Serializable
data class RuntimeTuningPolicy(
    val technicalMode: Boolean = false,
    val preferredAccelerator: AcceleratorType? = null,
    val contextTokens: Int = 4096,
    val decodeThreadsOverride: Int? = null,
    val prefillThreadsOverride: Int? = null,
    val gpuLayersOverride: Int? = null,
    val batchSize: Int = 512,
    val ubatchSize: Int = 256,
    val flashAttention: Boolean = true,
    val useMmap: Boolean = true,
    val lazyLoadMode: LazyLoadMode = LazyLoadMode.AUTO,
    val kvCacheQuantOverride: KvCacheQuantization? = null,
    val allowHexagonNpu: Boolean = true,
    val thermalGuardrailEnabled: Boolean = true,
    val defaultTemperature: Float = 0.7f,
    val defaultTopP: Float = 0.95f,
    val defaultTopK: Int = 40,
    val defaultMinP: Float = 0.05f,
    val defaultRepeatPenalty: Float = 1.05f,
    /**
     * MoE routed-expert placement (`--cpu-moe` / `--n-cpu-moe`). Null follows [gpuLayersOverride]
     * like a dense model; -1 keeps every expert in RAM; 0 puts every expert on GPU; N > 0 keeps
     * the first N layers' experts in RAM. See [MoeExpertOffload] for the named sentinels.
     */
    val cpuMoeLayers: Int? = null,
    /**
     * Active-expert GPU cache size in MiB (`llama_context_params::moe_cache_size`). Zero
     * disables the cache, which keeps non-MoE models byte-identical to before WP5g.
     */
    val moeCacheMib: Int = 0,
    /**
     * Keeps large per-layer token embeddings (`per_layer_token_embd`) in CPU/RAM even when the
     * rest of the model is on GPU, which is what makes big-vocab MoE bundles fit on mobile.
     * On by default; only consulted by GPU accelerators.
     */
    val offloadLargeEmbeddingsToCpu: Boolean = true,
    /**
     * Harness-style automatic context compaction (WP5i). Defaulted so DataStore policies
     * serialized before this feature existed keep deserializing without any migration.
     */
    val autoCompaction: AutoCompactionConfig = AutoCompactionConfig(),
    val speculativeMode: SpeculativeDecodingMode = SpeculativeDecodingMode.AUTO,
    val speculativeDraftModelPath: String? = null,
    val speculativeMaxDraftTokens: Int = SpeculativeDraftPreset.DEFAULT_MAX_DRAFT_TOKENS,
    val loraAdapters: List<LoraAdapterSpec> = emptyList(),
    val enableMtp: Boolean = false,
    val memoryHintMode: MemoryHintMode = MemoryHintMode.OFF,
    val engineProfileMode: EngineProfileMode = EngineProfileMode.AUTO,
    /**
     * Local backend selector. Defaulted so DataStore policies serialized before this field
     * existed deserialize to [LocalInferenceBackend.CORTEX_INFERENCE] with zero migration.
     */
    val localBackend: LocalInferenceBackend = LocalInferenceBackend.CORTEX_INFERENCE,
)

/**
 * Translates Android ADPF [ThermalState] and user tuning preferences into safe decode threads,
 * prefill threads, context window caps, and KV-cache quantization to prevent OS thermal kills.
 */
object ThermalPolicyEngine {

    fun applyPolicy(
        plan: AccelerationPlan,
        requestedContextTokens: Int,
        thermalState: ThermalState,
        tuning: RuntimeTuningPolicy = RuntimeTuningPolicy(),
    ): Pair<AccelerationPlan, Int> {
        val baseKv = tuning.kvCacheQuantOverride ?: plan.kvCacheQuant
        val baseDecode = tuning.decodeThreadsOverride?.coerceIn(1, 8) ?: plan.decodeThreads
        val basePrefill = tuning.prefillThreadsOverride?.coerceIn(1, 8) ?: plan.prefillThreads
        val baseGpuLayers = tuning.gpuLayersOverride ?: plan.recommendedGpuLayers
        val basePlan = plan.copy(
            decodeThreads = baseDecode,
            prefillThreads = basePrefill,
            recommendedGpuLayers = baseGpuLayers,
            kvCacheQuant = baseKv,
        )
        val effectiveCtx = requestedContextTokens.coerceAtLeast(512)

        if (!tuning.thermalGuardrailEnabled) {
            return basePlan to effectiveCtx
        }

        return when (thermalState) {
            ThermalState.NONE, ThermalState.LIGHT -> {
                basePlan to effectiveCtx
            }
            ThermalState.MODERATE -> {
                basePlan.copy(
                    decodeThreads = baseDecode.coerceAtMost(4).coerceAtLeast(2),
                    prefillThreads = basePrefill.coerceAtMost(4).coerceAtLeast(2),
                ) to effectiveCtx.coerceAtMost(4096)
            }
            ThermalState.SEVERE -> {
                basePlan.copy(
                    decodeThreads = baseDecode.coerceAtMost(2).coerceAtLeast(1),
                    prefillThreads = basePrefill.coerceAtMost(2).coerceAtLeast(1),
                    kvCacheQuant = KvCacheQuantization.Q4_0,
                ) to effectiveCtx.coerceAtMost(2048)
            }
            ThermalState.CRITICAL, ThermalState.EMERGENCY -> {
                basePlan.copy(
                    decodeThreads = 1,
                    prefillThreads = 1,
                    kvCacheQuant = KvCacheQuantization.Q4_0,
                ) to effectiveCtx.coerceAtMost(1024)
            }
        }
    }
}
