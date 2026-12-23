package dev.cortexedge.core.inference.llama

import dev.cortexedge.core.common.AppError
import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.common.CortexLogger
import dev.cortexedge.core.common.DispatcherProvider
import dev.cortexedge.core.common.StdoutCortexLogger
import dev.cortexedge.core.inference.api.BackendLoadConfig
import dev.cortexedge.core.inference.api.GenerationEvent
import dev.cortexedge.core.inference.api.GenerationRequest
import dev.cortexedge.core.inference.api.GenerationTelemetry
import dev.cortexedge.core.inference.api.InferenceBackend
import dev.cortexedge.core.inference.api.LoraAdapterSpec
import dev.cortexedge.core.inference.api.ModelProfilePresets
import dev.cortexedge.core.inference.api.MoeExpertOffload
import dev.cortexedge.core.inference.api.SpeculativeDecodingMode
import dev.cortexedge.core.inference.api.SpeculativeDraftPreset
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.ChatRole
import dev.cortexedge.core.model.ContentPart
import dev.cortexedge.core.model.DraftModelPairing
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.ModelBundle
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Local GGUF inference backend backed by `llama.cpp` over C++20 JNI/NDK.
 *
 * All blocking native work executes on [dispatchers.inference] (a dedicated single-thread
 * native decode executor), keeping Compose UI, Ktor CIO, and Oboe callbacks responsive.
 */
class LlamaCppBackend(
    private val dispatchers: DispatcherProvider,
    private val logger: CortexLogger = StdoutCortexLogger,
) : InferenceBackend {

    override val engineType: EngineType = EngineType.LLAMA_CPP

    private val nativeHandle = AtomicLong(0L)

    @Volatile
    override var loadedModelId: String? = null
        private set

    @Volatile
    override var supportsNativeAudioOut: Boolean = false
        private set

    @Volatile
    override var activeAccelerator: AcceleratorType? = null
        private set

    override val isLoaded: Boolean
        get() = nativeHandle.get() != 0L

    override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> =
        withContext(dispatchers.inference) {
            val weightFile = File(bundle.primaryWeightPath)
            if (!weightFile.exists() || !weightFile.canRead()) {
                return@withContext AppResult.Failure(
                    AppError.ModelInvalid("GGUF file missing or unreadable: ${bundle.primaryWeightPath}"),
                )
            }

            val loaded = LlamaNativeBridge.ensureLoaded()
            if (loaded.isFailure) {
                return@withContext AppResult.Failure(
                    AppError.BackendUnavailable(
                        backendName = "llama.cpp",
                        message = "Failed to load native libcortex_llama.so",
                        cause = loaded.exceptionOrNull(),
                    ),
                )
            }

            // Tear down any previous handle before allocating a new context
            val previous = nativeHandle.getAndSet(0L)
            if (previous != 0L) {
                LlamaNativeBridge.nativeUnload(previous)
            }

            val draftPath = resolveDraftModelPath(weightFile, config)
            val loras = resolveLoraAdapters(config)
            val handle = LlamaNativeBridge.nativeLoadModel(
                modelPath = bundle.primaryWeightPath,
                projectorPath = bundle.projectorPath,
                chatTemplateOverride = bundle.chatTemplateOverride,
                contextTokens = config.contextTokens,
                decodeThreads = config.decodeThreads,
                prefillThreads = config.prefillThreads,
                gpuLayers = config.gpuLayers,
                kvQuantMode = config.kvCacheQuant.toNativeCode(),
                acceleratorMode = config.accelerator.toNativeCode(),
                useMmap = config.useMmap,
                lazyMode = config.lazyLoadMode.nativeValue,
                batchSize = config.batchSize,
                ubatchSize = config.ubatchSize,
                flashAttention = config.flashAttention,
                cpuMoeLayers = MoeExpertOffload.toWireValue(config.cpuMoeLayers),
                moeCacheMib = config.moeCacheMib,
                offloadLargeEmbeddingsToCpu = config.offloadLargeEmbeddingsToCpu,
                draftModelPath = draftPath,
                speculativeMaxDraftTokens = resolveSpeculativeMaxDraftTokens(
                    draftPath,
                    config.speculativeMaxDraftTokens,
                    enableMtp = config.enableMtp,
                ),
                loraPaths = if (loras.isEmpty()) null else loras.map { it.path }.toTypedArray(),
                loraScales = if (loras.isEmpty()) null else loras.map { it.scale }.toFloatArray(),
                enableMtp = config.enableMtp,
                memoryHintMode = config.memoryHintMode.nativeValue,
            )

            if (handle <= 0L) {
                loadedModelId = null
                supportsNativeAudioOut = false
                activeAccelerator = null
                return@withContext AppResult.Failure(
                    AppError.OutOfMemory(
                        message = "llama.cpp failed to initialize ${bundle.displayName} on ${config.accelerator}",
                    ),
                )
            }

            nativeHandle.set(handle)
            loadedModelId = bundle.id
            supportsNativeAudioOut = LlamaNativeBridge.nativeSupportsNativeAudioOut(handle)
            activeAccelerator = config.accelerator
            logger.i(TAG, "Loaded ${bundle.displayName} (handle=$handle, draft=${draftPath?.let { File(it).name } ?: "none"}, accel=${config.accelerator}, nativeAudioOut=$supportsNativeAudioOut, page=${LlamaNativeBridge.nativeRuntimePageSize()}B, mtp=${config.enableMtp} memHint=${config.memoryHintMode.name})")
            AppResult.Success(Unit)
        }

    override fun generate(request: GenerationRequest): Flow<GenerationEvent> = callbackFlow {
        val handle = nativeHandle.get()
        if (handle == 0L) {
            trySend(
                GenerationEvent.Failed(
                    AppError.BackendUnavailable("llama.cpp", "No model is currently loaded"),
                ),
            )
            close()
            return@callbackFlow
        }

        val structuredPrompt = formatPrompt(request)
        var finalTelemetry: GenerationTelemetry? = null
        var nativeErrorMessage: String? = null

        val callback = object : NativeTokenCallback {
            override fun onToken(piece: String, isThinking: Boolean): Boolean {
                if (isClosedForSend) return false
                val event = if (isThinking) {
                    GenerationEvent.ThinkingToken(piece)
                } else {
                    GenerationEvent.Token(piece)
                }
                return trySend(event).isSuccess
            }

            override fun onAudioPcm(samples: FloatArray, sampleRateHz: Int): Boolean {
                if (isClosedForSend) return false
                if (samples.isEmpty() || sampleRateHz <= 0) return true
                return trySend(GenerationEvent.AudioPcm(samples, sampleRateHz)).isSuccess
            }

            override fun onTelemetry(
                promptTokens: Int,
                generatedTokens: Int,
                ttftMs: Double,
                prefillTps: Double,
                decodeTps: Double,
                peakRssBytes: Long,
            ) {
                finalTelemetry = GenerationTelemetry(
                    promptTokens = promptTokens,
                    generatedTokens = generatedTokens,
                    ttftMs = ttftMs,
                    prefillTokensPerSec = prefillTps,
                    decodeTokensPerSec = decodeTps,
                    peakRssBytes = peakRssBytes,
                )
            }

            override fun onError(message: String) {
                nativeErrorMessage = message.takeIf { it.isNotBlank() }
            }
        }

        val status = LlamaNativeBridge.nativeGenerate(
            handle = handle,
            prompt = structuredPrompt.prompt,
            roles = structuredPrompt.roles.toTypedArray(),
            contents = structuredPrompt.contents.toTypedArray(),
            reasoningContents = structuredPrompt.reasoningContents.toTypedArray(),
            partTypes = structuredPrompt.partTypes.map { it.toTypedArray() }.toTypedArray(),
            partTexts = structuredPrompt.partTexts.map { it.toTypedArray() }.toTypedArray(),
            enableThinking = request.enableThinking,
            maxNewTokens = request.maxNewTokens,
            temperature = request.temperature,
            topP = request.topP,
            topK = request.topK,
            minP = request.minP,
            repeatPenalty = request.repeatPenalty,
            gbnfGrammar = request.gbnfGrammar,
            reasoningEffort = request.reasoningEffort,
            requestAudioOutput = request.requestAudioOutput && supportsNativeAudioOut,
            callback = callback,
        )

        when (status) {
            STATUS_OK -> {
                trySend(
                    GenerationEvent.Completed(
                        finalTelemetry ?: GenerationTelemetry(0, 0, 0.0, 0.0, 0.0, 0L),
                    ),
                )
            }
            STATUS_CANCELLED -> {
                trySend(GenerationEvent.Failed(AppError.Cancelled()))
            }
            else -> {
                trySend(
                    GenerationEvent.Failed(
                        AppError.Unknown(
                            nativeErrorMessage ?: "Native llama.cpp generation failed with code $status",
                        ),
                    ),
                )
            }
        }

        close()

        awaitClose {
            LlamaNativeBridge.nativeCancel(handle)
        }
    }.flowOn(dispatchers.inference)

    override suspend fun embed(inputs: List<String>): AppResult<List<List<Float>>> =
        withContext(dispatchers.inference) {
            val handle = nativeHandle.get()
            if (handle == 0L) {
                return@withContext AppResult.Failure(
                    AppError.BackendUnavailable("llama.cpp", "No model is currently loaded"),
                )
            }
            if (inputs.isEmpty()) {
                return@withContext AppResult.Success(emptyList())
            }
            val vectors = mutableListOf<List<Float>>()
            var nativeError: String? = null
            val callback = object : NativeEmbeddingCallback {
                override fun onVector(values: FloatArray) {
                    vectors += values.toList()
                }

                override fun onError(message: String) {
                    nativeError = message
                }
            }
            val ok = LlamaNativeBridge.nativeEmbed(
                handle = handle,
                inputs = inputs.toTypedArray(),
                callback = callback,
            )
            val error = nativeError
            if (!ok || error != null || vectors.size != inputs.size) {
                AppResult.Failure(
                    AppError.BackendUnavailable(
                        "llama.cpp",
                        error ?: "Native embedding failed",
                    ),
                )
            } else {
                AppResult.Success(vectors)
            }
        }

    override suspend fun cancelActiveGeneration() {
        val handle = nativeHandle.get()
        if (handle != 0L) {
            LlamaNativeBridge.nativeCancel(handle)
        }
    }

    override suspend fun clearKvCache() = withContext(dispatchers.inference) {
        val handle = nativeHandle.get()
        if (handle != 0L) {
            LlamaNativeBridge.nativeClearKvCache(handle)
        }
    }

    override suspend fun unload() = withContext(dispatchers.inference) {
        val handle = nativeHandle.getAndSet(0L)
        if (handle != 0L) {
            LlamaNativeBridge.nativeUnload(handle)
        }
        loadedModelId = null
        activeAccelerator = null
    }

    internal fun resolveDraftModelPath(weightFile: File, config: BackendLoadConfig): String? {
        if (config.enableMtp) return null
        when (config.speculativeMode) {
            SpeculativeDecodingMode.OFF -> return null
            SpeculativeDecodingMode.MANUAL -> {
                return config.draftModelPath?.takeIf { it.isNotBlank() && File(it).canRead() }
            }
            SpeculativeDecodingMode.AUTO -> Unit
        }
        val explicit = config.draftModelPath?.takeIf { it.isNotBlank() }
        if (explicit != null && File(explicit).canRead()) {
            return explicit
        }
        val parent = weightFile.parentFile ?: return null
        val candidates = parent.listFiles().orEmpty()
            .filter { it.isFile && it.name.endsWith(".gguf", ignoreCase = true) && DraftModelPairing.isDraftModel(it.name) }
        if (candidates.isEmpty()) return null
        val matchedName = DraftModelPairing.findMatchingDraftName(
            weightFile.name,
            candidates.map(File::getName),
        ) ?: return null
        return candidates.firstOrNull { it.name == matchedName }?.absolutePath
    }

    internal fun resolveLoraAdapters(config: BackendLoadConfig): List<LoraAdapterSpec> =
        config.loraAdapters
            .filter { it.path.isNotBlank() && File(it.path).canRead() }
            .map { it.copy(scale = it.scale.coerceIn(LoraAdapterSpec.MIN_SCALE, LoraAdapterSpec.MAX_SCALE)) }

    internal fun resolveSpeculativeMaxDraftTokens(draftPath: String?, requested: Int, enableMtp: Boolean = false): Int {
        if (enableMtp) {
            return if (requested <= 0) ModelProfilePresets.QWEN4_MTP_MAX_DRAFT_TOKENS
            else requested.coerceIn(SpeculativeDraftPreset.MIN_MAX_DRAFT_TOKENS, MAX_MTP_DRAFT_TOKENS)
        }
        if (draftPath == null) return 0
        if (requested <= 0) return SpeculativeDraftPreset.DEFAULT_MAX_DRAFT_TOKENS
        return requested.coerceIn(
            SpeculativeDraftPreset.MIN_MAX_DRAFT_TOKENS,
            SpeculativeDraftPreset.MAX_MAX_DRAFT_TOKENS,
        )
    }

    private data class StructuredPrompt(
        val prompt: String,
        val roles: List<String>,
        val contents: List<String>,
        val reasoningContents: List<String>,
        val partTypes: List<List<String>>,
        val partTexts: List<List<String>>,
    )

    private fun formatPrompt(request: GenerationRequest): StructuredPrompt {
        val roles = mutableListOf<String>()
        val contents = mutableListOf<String>()
        val reasoningContents = mutableListOf<String>()
        val partTypes = mutableListOf<List<String>>()
        val partTexts = mutableListOf<List<String>>()

        request.systemPrompt?.takeIf { it.isNotBlank() }?.let { systemPrompt ->
            roles += "system"
            contents += systemPrompt
            reasoningContents += ""
            partTypes += listOf("text")
            partTexts += listOf(systemPrompt)
        }

        for (message in request.messages) {
            val roleTag = when (message.role) {
                ChatRole.SYSTEM -> "system"
                ChatRole.USER -> "user"
                ChatRole.ASSISTANT -> "assistant"
                ChatRole.TOOL -> "tool"
            }
            roles += roleTag
            contents += message.plainText
            reasoningContents += message.thinkingTrace.orEmpty()
            val types = mutableListOf<String>()
            val texts = mutableListOf<String>()
            for (part in message.parts) {
                when (part) {
                    is ContentPart.Text -> {
                        types += "text"
                        texts += part.text
                    }
                    is ContentPart.AudioPcm16 -> {
                        types += "audio"
                        texts += part.pathOrId
                    }
                    is ContentPart.ImageUri -> {
                        types += "image"
                        texts += part.uri
                    }

                    is ContentPart.A2uiSurface -> Unit
                }
            }
            if (types.isEmpty()) {
                types += "text"
                texts += message.plainText
            }
            partTypes += types
            partTexts += texts
        }

        // The native backend renders the model's own GGUF chat template (or an
        // explicit bundle override). Keep the legacy string only as a defensive
        // fallback for builds without llama-common template support.
        val fallbackPrompt = buildString {
            if (!request.systemPrompt.isNullOrBlank()) {
                append("<|im_start|>system\n")
                append(request.systemPrompt)
                append("\n<|im_end|>\n")
            }
            for (message in request.messages) {
                val roleTag = when (message.role) {
                    ChatRole.SYSTEM -> "system"
                    ChatRole.USER -> "user"
                    ChatRole.ASSISTANT -> "assistant"
                    ChatRole.TOOL -> "tool"
                }
                append("<|im_start|>").append(roleTag).append('\n')
                append(message.plainText)
                append("\n<|im_end|>\n")
            }
            append("<|im_start|>assistant\n")
        }

        return StructuredPrompt(
            prompt = fallbackPrompt,
            roles = roles,
            contents = contents,
            reasoningContents = reasoningContents,
            partTypes = partTypes,
            partTexts = partTexts,
        )
    }

    private fun KvCacheQuantization.toNativeCode(): Int = when (this) {
        KvCacheQuantization.FP16 -> 0
        KvCacheQuantization.Q8_0 -> 1
        KvCacheQuantization.Q4_0 -> 2
    }

    private fun AcceleratorType.toNativeCode(): Int = when (this) {
        AcceleratorType.ARM_CPU -> 0
        AcceleratorType.ADRENO_OPENCL -> 1
        AcceleratorType.VULKAN_GPU -> 2
        AcceleratorType.HEXAGON_NPU -> 3
        else -> 0
    }

    companion object {
        internal const val MAX_MTP_DRAFT_TOKENS = 4
        private const val TAG = "LlamaCppBackend"
        private const val STATUS_OK = 0
        private const val STATUS_CANCELLED = 1
    }
}
