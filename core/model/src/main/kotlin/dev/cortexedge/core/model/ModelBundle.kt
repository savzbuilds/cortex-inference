package dev.cortexedge.core.model

import dev.cortexedge.core.common.MemoryBytes
import kotlinx.serialization.Serializable

@Serializable
enum class EngineType {
    LLAMA_CPP,
    LITERT_LM,
    OPENAI_REMOTE,
}

@Serializable
enum class AcceleratorType {
    HEXAGON_NPU,
    ADRENO_OPENCL,
    VULKAN_GPU,
    LITERT_GPU,
    ARM_CPU,
    REMOTE,
}

@Serializable
enum class KvCacheQuantization(val bitsPerElement: Double, val label: String) {
    FP16(16.0, "FP16"),
    Q8_0(8.5, "Q8_0"),
    Q4_0(4.5, "Q4_0"),
}

/**
 * Drives dynamic UI capabilities (Camera/Image picker, Live Voice orb, Tool pill,
 * Thinking Trace drawer) strictly from the active model's verified capabilities.
 */
@Serializable
data class ModelCapabilityProfile(
    val supportsVision: Boolean = false,
    val supportsNativeAudioIn: Boolean = false,
    val supportsNativeAudioOut: Boolean = false,
    val supportsToolCalling: Boolean = false,
    val supportsThinkingTraces: Boolean = false,
    /**
     * Graded reasoning-effort literals the model's chat template exposes (e.g. `low`, `high`,
     * `max`), in canonical order. Empty for binary thinking models (on/off only) and for models
     * with no thinking support. Detected from the GGUF template by `GgufTemplateInspector`.
     */
    val reasoningEffortLevels: List<String> = emptyList(),
    val supportsConstrainedGrammar: Boolean = false,
    val maxContextTokens: Int = 4096,
    val supportedAccelerators: Set<AcceleratorType> = setOf(AcceleratorType.ARM_CPU),
    /**
     * Total transformer blocks reported by the GGUF header (`<arch>.block_count`).
     * Null when the bundle predates header-derived layer detection; the auto-optimizer
     * falls back to [ModelBundle.layerCount] and then to a conservative default.
     */
    val totalLayers: Int? = null,
    /**
     * Routed experts per MoE layer (`<arch>.expert_count`). Null for dense models.
     * Detected from GGUF metadata only — never inferred from a model name.
     */
    val expertCount: Int? = null,
    /**
     * Experts activated per token (`<arch>.expert_used_count`). Null when the file
     * does not declare it; drives how much of the expert cache is actually useful.
     */
    val activeExpertCount: Int? = null,
) {
    /**
     * True when the bundle declares more than one routed expert per layer, i.e. it is a
     * Mixture-of-Experts model. Drives the hybrid GPU/RAM offload levers and the
     * MoE badge in Settings; dense bundles stay `false`.
     */
    val isMoe: Boolean
        get() = (expertCount ?: 0) >= MOE_MIN_EXPERT_COUNT

    companion object {
        /** Smallest expert count that still counts as Mixture-of-Experts. */
        const val MOE_MIN_EXPERT_COUNT: Int = 2
    }
}

/**
 * Day-1 multimodal model bundle representation.
 * GGUF vision/audio repos frequently split weights into `model.gguf` + `mmproj-*.gguf`,
 * while LiteRT-LM ships self-contained `.litertlm` / `.task` bundles.
 */
@Serializable
data class ModelBundle(
    val id: String,
    val displayName: String,
    val repoId: String? = null,
    val engineType: EngineType,
    val primaryWeightPath: String,
    val projectorPath: String? = null,
    val tokenizerAssetPath: String? = null,
    val voiceAssetPaths: List<String> = emptyList(),
    val primarySizeBytes: Long,
    val projectorSizeBytes: Long = 0L,
    val quantizationLabel: String = "Q4_K_M",
    val architecture: String? = null,
    val layerCount: Int = 32,
    val kvHeadCount: Int = 8,
    val headDim: Int = 128,
    val sha256: String? = null,
    val chatTemplateOverride: String? = null,
    val capabilities: ModelCapabilityProfile = ModelCapabilityProfile(),
) {
    val totalWeightBytes: MemoryBytes
        get() = MemoryBytes(primarySizeBytes + projectorSizeBytes)

    val isLocal: Boolean
        get() = engineType != EngineType.OPENAI_REMOTE

    val hasMultimodalProjector: Boolean
        get() = !projectorPath.isNullOrBlank()

    /** Every conversational GGUF/LiteRT bundle can accept text prompts. */
    val supportsTextChat: Boolean
        get() = engineType == EngineType.LITERT_LM ||
            engineType == EngineType.OPENAI_REMOTE ||
            primaryWeightPath.endsWith(".gguf", ignoreCase = true)

    /** Live Voice candidates: models that can hear speech (natively or via ASR cascade). */
    val supportsLiveVoice: Boolean
        get() = supportsTextChat

    /** True when the model itself hears and speaks audio (no ASR/TTS cascade needed). */
    val isNativeAudioModel: Boolean
        get() = capabilities.supportsNativeAudioIn && capabilities.supportsNativeAudioOut
}
