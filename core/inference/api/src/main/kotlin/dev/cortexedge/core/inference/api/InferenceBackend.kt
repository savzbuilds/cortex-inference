package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.AppError
import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.ChatMessage
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.ToolCallRecord
import kotlinx.coroutines.flow.Flow
import kotlinx.serialization.Serializable

@Serializable
data class LoraAdapterSpec(
    val path: String,
    val scale: Float = DEFAULT_SCALE,
) {
    companion object {
        const val DEFAULT_SCALE = 1.0f
        const val MIN_SCALE = 0.0f
        const val MAX_SCALE = 2.0f
    }
}

data class BackendLoadConfig(
    val accelerator: AcceleratorType,
    val contextTokens: Int = 4096,
    val decodeThreads: Int = 5,
    val prefillThreads: Int = 5,
    val gpuLayers: Int = -1,
    val kvCacheQuant: KvCacheQuantization = KvCacheQuantization.Q8_0,
    val useMmap: Boolean = true,
    val lazyLoadMode: LazyLoadMode = LazyLoadMode.AUTO,
    val batchSize: Int = 512,
    val ubatchSize: Int = 256,
    val flashAttention: Boolean = true,
    /**
     * MoE routed-expert placement carried through to the native bridge; see
     * [RuntimeTuningPolicy.cpuMoeLayers] and [MoeExpertOffload]. Null means "no override".
     */
    val cpuMoeLayers: Int? = null,
    /** Active-expert GPU cache size in MiB; zero disables it. See [MoeCachePreset]. */
    val moeCacheMib: Int = 0,
    /** Keeps large per-layer token embeddings in CPU/RAM on GPU accelerators. */
    val offloadLargeEmbeddingsToCpu: Boolean = true,
    /** Path to a paired speculative-decoding draft model; null disables it. */
    val draftModelPath: String? = null,
    /** Maximum tokens to draft per speculative-decoding step; zero disables it. */
    val speculativeMaxDraftTokens: Int = 0,
    val speculativeMode: SpeculativeDecodingMode = SpeculativeDecodingMode.AUTO,
    val loraAdapters: List<LoraAdapterSpec> = emptyList(),
    val enableMtp: Boolean = false,
    val memoryHintMode: MemoryHintMode = MemoryHintMode.OFF,
    val speculativeBackendKind: SpeculativeBackendKind = SpeculativeBackendKind.NONE,
)

data class GenerationRequest(
    val messages: List<ChatMessage>,
    val systemPrompt: String? = null,
    val maxNewTokens: Int = 1024,
    val temperature: Float = 0.7f,
    val topP: Float = 0.95f,
    val topK: Int = 40,
    val minP: Float = 0.05f,
    val repeatPenalty: Float = 1.05f,
    val stopSequences: List<String> = emptyList(),
    val gbnfGrammar: String? = null,
    val jsonSchema: String? = null,
    val enableThinking: Boolean = true,
    /**
     * Reasoning-effort level to request for graded thinking models (a canonical literal such as
     * `low`/`high`/`max`, see `ModelCapabilityProfile.reasoningEffortLevels`). Null leaves the
     * model's own default in place; backends ignore it when the model has no effort ladder.
     */
    val reasoningEffort: String? = null,
    /**
     * When true and the loaded model natively supports speech output (e.g. LFM3-Audio-2B),
     * backends may emit [GenerationEvent.AudioPcm] chunks alongside text tokens.
     */
    val requestAudioOutput: Boolean = false,
)

data class GenerationTelemetry(
    val promptTokens: Int,
    val generatedTokens: Int,
    val ttftMs: Double,
    val prefillTokensPerSec: Double,
    val decodeTokensPerSec: Double,
    val peakRssBytes: Long = 0L,
)

sealed interface GenerationEvent {
    data class Token(val text: String) : GenerationEvent
    data class ThinkingToken(val text: String) : GenerationEvent
    data class ToolCallDetected(val call: ToolCallRecord) : GenerationEvent

    /**
     * A chunk of model-generated speech audio (native audio-output models only).
     *
     * [samples] are mono float PCM in [-1, 1] at [sampleRateHz]. Playback consumers resample
     * when the rate differs from the output device. A regular class (not a data class) because
     * [FloatArray] equality is referential; equals/hashCode use content semantics.
     */
    class AudioPcm(val samples: FloatArray, val sampleRateHz: Int) : GenerationEvent {
        override fun equals(other: Any?): Boolean =
            other is AudioPcm &&
                sampleRateHz == other.sampleRateHz &&
                samples.contentEquals(other.samples)

        override fun hashCode(): Int = 31 * sampleRateHz + samples.contentHashCode()

        override fun toString(): String = "AudioPcm(samples=${samples.size} @ ${sampleRateHz}Hz)"
    }

    data class Completed(val telemetry: GenerationTelemetry) : GenerationEvent
    data class Failed(val error: AppError) : GenerationEvent
}

/**
 * Unified inference SPI implemented by:
 * 1. `LlamaCppBackend` (:core:inference:llama, local GGUF + mmproj via C++20 JNI/NDK)
 * 2. `LiteRtLmBackend` (:core:inference:litert, local .litertlm via Google AI Edge)
 * 3. `OpenAiRemoteBackend` (:core:inference:remote, PC llama-server / Ollama / vLLM)
 */
interface InferenceBackend {
    val engineType: EngineType

    /** True only when this backend can consume raw PCM audio parts end-to-end. */
    val supportsNativeAudioIn: Boolean get() = false

    /** True only when this backend can emit model-generated speech as [GenerationEvent.AudioPcm]. */
    val supportsNativeAudioOut: Boolean get() = false

    val isLoaded: Boolean
    val loadedModelId: String?
    val activeAccelerator: AcceleratorType?

    suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit>

    fun generate(request: GenerationRequest): Flow<GenerationEvent>

    suspend fun embed(inputs: List<String>): AppResult<List<List<Float>>> =
        AppResult.Failure(
            AppError.BackendUnavailable(engineType.name, "Embedding is not supported by this backend"),
        )

    suspend fun cancelActiveGeneration()

    suspend fun clearKvCache()

    suspend fun unload()
}
