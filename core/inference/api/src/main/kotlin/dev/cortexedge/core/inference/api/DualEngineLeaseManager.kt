package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.AppError
import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.common.CortexLogger
import dev.cortexedge.core.common.StdoutCortexLogger
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.MemoryPressureLevel
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.ThermalState
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * Policy for recovering from a local inference execution failure after a successful load.
 *
 * [FALLBACK_TO_NON_GPU] unloads the failed GPU accelerator, reloads the model on a non-GPU
 * accelerator, and retries the execution block exactly once.
 */
enum class ExecutionFallbackPolicy {
    NONE,
    FALLBACK_TO_NON_GPU,
}

/**
 * Coordinates dual-engine local model residency (`LLAMA_CPP` + `LITERT_LM`) and remote inference
 * (`OPENAI_REMOTE`) with strict single-GPU-owner enforcement and automatic tier fallback.
 */
class DualEngineLeaseManager(
    private val backends: Map<EngineType, InferenceBackend>,
    private val router: AccelerationRouter = AccelerationRouter(),
    private val logger: CortexLogger = StdoutCortexLogger,
    private val onBeforeLocalLoad: suspend () -> Unit = {},
    private val executionFallbackPolicy: ExecutionFallbackPolicy = ExecutionFallbackPolicy.FALLBACK_TO_NON_GPU,
    private val localBackends: Map<LocalInferenceBackend, InferenceBackend> = emptyMap(),
) : ModelLeaseManager {

    private val localMutex = Mutex()

    // @Volatile so lock-free readers (thermal/memory callbacks) always observe the latest
    // residency reference written under localMutex. Writes stay under the mutex; the volatile
    // only guarantees visibility, never mutual exclusion.
    @Volatile
    private var activeLocalBackend: InferenceBackend? = null
    private var activeLocalPlan: AccelerationPlan? = null
    private var activeLocalLoadConfig: BackendLoadConfig? = null
    private var activeRequestedPrimaryCfg: BackendLoadConfig? = null
    private var activeLeaseCount: Int = 0

    private val _activeLocalModelId = MutableStateFlow<String?>(null)
    override val activeLocalModelId: StateFlow<String?> = _activeLocalModelId.asStateFlow()

    private val _activeGpuOwner = MutableStateFlow<EngineType?>(null)
    override val activeGpuOwner: StateFlow<EngineType?> = _activeGpuOwner.asStateFlow()

    private val _memoryPressure = MutableStateFlow(MemoryPressureLevel.NORMAL)
    override val memoryPressure: StateFlow<MemoryPressureLevel> = _memoryPressure.asStateFlow()

    private val _thermalState = MutableStateFlow(ThermalState.NONE)
    override val thermalState: StateFlow<ThermalState> = _thermalState.asStateFlow()

    @Volatile
    override var runtimeTuningPolicy: RuntimeTuningPolicy = RuntimeTuningPolicy()

    override fun backendSupportsNativeAudioIn(bundle: ModelBundle): Boolean =
        backends[bundle.engineType]?.supportsNativeAudioIn == true

    override fun backendSupportsNativeAudioOut(bundle: ModelBundle): Boolean =
        backends[bundle.engineType]?.supportsNativeAudioOut == true

    override suspend fun <T> withModelLease(
        bundle: ModelBundle,
        hardware: HardwareProfile,
        preferredAccelerator: AcceleratorType?,
        contextTokens: Int,
        block: suspend (ActiveModelLease) -> T,
    ): AppResult<T> {
        // Preliminary resolution for the remote / pre-load check uses the raw tuning policy;
        // local loads re-resolve inside localMutex against the effective tuning (below).
        val backend = if (bundle.engineType == EngineType.LLAMA_CPP) {
            localBackends[runtimeTuningPolicy.localBackend] ?: backends[bundle.engineType]
        } else {
            backends[bundle.engineType]
        } ?: return AppResult.Failure(
            AppError.BackendUnavailable(
                backendName = bundle.engineType.name,
                message = "No registered InferenceBackend for ${bundle.engineType}",
            ),
        )

        // Remote models bypass local heavyweight memory & GPU locks.
        if (!bundle.isLocal) {
            val plan = router.route(bundle, hardware, preferredAccelerator)
            val loadResult = ensureLoaded(backend, bundle, plan, contextTokens)
            if (loadResult is AppResult.Failure) return loadResult
            return try {
                AppResult.Success(block(ActiveModelLease(bundle, backend, plan)))
            } catch (t: Throwable) {
                AppResult.Failure(AppError.Unknown(t.message ?: "Remote inference failed", t))
            }
        }

        // Invoke cross-engine eviction outside localMutex to prevent AB-BA lock inversion with
        // competing local lease managers (e.g. image/video diffusion).
        if (!backend.isLoaded || backend.loadedModelId != bundle.id) {
            onBeforeLocalLoad()
        }

        // Local models serialize residency transitions under localMutex so llama.cpp & LiteRT-LM
        // never fight over Adreno 750 VRAM or trigger Android lmkd.
        return localMutex.withLock {
            val effectiveHardware = hardware.copy(thermalState = _thermalState.value)
            val effectiveTuning = ModelProfilePresets.resolveEffectivePolicy(bundle, runtimeTuningPolicy)
            val effectiveBackend = if (bundle.engineType == EngineType.LLAMA_CPP) {
                localBackends[effectiveTuning.localBackend] ?: backends[bundle.engineType]
            } else {
                backends[bundle.engineType]
            } ?: return@withLock AppResult.Failure(
                AppError.BackendUnavailable(
                    backendName = bundle.engineType.name,
                    message = "No registered InferenceBackend for ${bundle.engineType} (localBackend=${effectiveTuning.localBackend})",
                ),
            )
            if (effectiveTuning !== runtimeTuningPolicy) {
                logger.i(TAG, "Applying Qwen4 Mobile MoE profile for ${bundle.displayName} (accel=${effectiveTuning.preferredAccelerator}, mtp=${effectiveTuning.enableMtp}, nMax=${effectiveTuning.speculativeMaxDraftTokens}, memHint=${effectiveTuning.memoryHintMode})")
            }
            val chosenAccelerator = preferredAccelerator ?: effectiveTuning.preferredAccelerator
            val rawPlan = router.route(bundle, effectiveHardware, chosenAccelerator, localBackend = effectiveTuning.localBackend)
            val filteredPlan = if (effectiveTuning.allowHexagonNpu) {
                rawPlan
            } else {
                val nonNpu = (listOf(rawPlan.primary) + rawPlan.fallbacks)
                    .filter { it != AcceleratorType.HEXAGON_NPU }
                    .ifEmpty { listOf(AcceleratorType.ARM_CPU) }
                rawPlan.copy(primary = nonNpu.first(), fallbacks = nonNpu.drop(1))
            }
            val allowedPlan = if (effectiveTuning.engineProfileMode == EngineProfileMode.AUTO) {
                ModelProfilePresets.allowedAcceleratorsFor(bundle)?.let { allowed ->
                    val restricted = (listOf(filteredPlan.primary) + filteredPlan.fallbacks)
                        .filter { it in allowed }
                        .ifEmpty { listOf(AcceleratorType.ARM_CPU) }
                    filteredPlan.copy(primary = restricted.first(), fallbacks = restricted.drop(1))
                } ?: filteredPlan
            } else {
                filteredPlan
            }
            val (plan, effectiveContextTokens) = ThermalPolicyEngine.applyPolicy(
                plan = allowedPlan,
                requestedContextTokens = contextTokens,
                thermalState = effectiveHardware.thermalState,
                tuning = effectiveTuning,
            )

            // Evict any competing local engine or different loaded model first.
            val current = activeLocalBackend
            if (current != null && (current !== effectiveBackend || current.loadedModelId != bundle.id)) {
                logger.i(TAG, "Unloading previous local backend ${current.engineType} (${current.loadedModelId}) before loading ${bundle.id}")
                current.unload()
                activeLocalBackend = null
                activeLocalPlan = null
                activeLocalLoadConfig = null
                activeRequestedPrimaryCfg = null
                _activeLocalModelId.value = null
                _activeGpuOwner.value = null
            }

            val loadedPlanResult = loadWithFallback(effectiveBackend, bundle, plan, effectiveContextTokens, effectiveTuning)
            val effectivePlan = when (loadedPlanResult) {
                is AppResult.Success -> loadedPlanResult.value
                is AppResult.Failure -> return@withLock loadedPlanResult
            }

            activeLocalBackend = effectiveBackend
            activeLocalPlan = effectivePlan
            _activeLocalModelId.value = bundle.id
            _activeGpuOwner.value = if (effectivePlan.primary.usesGpu()) bundle.engineType else null

            activeLeaseCount++
            try {
                AppResult.Success(block(ActiveModelLease(bundle, effectiveBackend, effectivePlan)))
            } catch (t: CancellationException) {
                // Coroutine cancellation must never be swallowed or retried.
                throw t
            } catch (t: Throwable) {
                attemptExecutionFallback(effectiveBackend, bundle, effectivePlan, effectiveContextTokens, t, block, effectiveTuning)
                    ?: AppResult.Failure(AppError.Unknown(t.message ?: "Local inference execution error", t))
            } finally {
                activeLeaseCount--
            }
        }
    }

    /**
     * Recovers from a local execution failure on a GPU accelerator by reloading on a non-GPU
     * accelerator and retrying [block] once. Returns `null` when no fallback applies, so the
     * caller reports the original execution error instead.
     */
    private suspend fun <T> attemptExecutionFallback(
        backend: InferenceBackend,
        bundle: ModelBundle,
        effectivePlan: AccelerationPlan,
        effectiveContextTokens: Int,
        originalError: Throwable,
        block: suspend (ActiveModelLease) -> T,
        tuning: RuntimeTuningPolicy = runtimeTuningPolicy,
    ): AppResult<T>? {
        if (executionFallbackPolicy != ExecutionFallbackPolicy.FALLBACK_TO_NON_GPU ||
            !effectivePlan.primary.usesGpu()
        ) {
            return null
        }
        val fallbackAccelerator = effectivePlan.fallbacks.firstOrNull { !it.usesGpu() }
            ?: AcceleratorType.ARM_CPU.takeIf { effectivePlan.primary != AcceleratorType.ARM_CPU }
            ?: return null
        logger.w(
            TAG,
            "Local execution failed on ${effectivePlan.primary} (${originalError.message}); " +
                "unloading and retrying on non-GPU accelerator $fallbackAccelerator",
            originalError,
        )
        backend.unload()
        activeLocalBackend = null
        activeLocalPlan = null
        activeLocalLoadConfig = null
        activeRequestedPrimaryCfg = null
        _activeLocalModelId.value = null
        _activeGpuOwner.value = null

        return when (val fallbackResult = loadWithFallback(
            backend,
            bundle,
            effectivePlan.copy(primary = fallbackAccelerator, fallbacks = emptyList()),
            effectiveContextTokens,
            tuning,
        )) {
            is AppResult.Failure -> AppResult.Failure(
                AppError.Unknown(
                    "${originalError.message ?: "Local inference execution error"}; " +
                        "fallback load on $fallbackAccelerator failed: ${fallbackResult.error.message}",
                    originalError,
                ),
            )
            is AppResult.Success -> {
                val fallbackPlan = fallbackResult.value
                activeLocalBackend = backend
                activeLocalPlan = fallbackPlan
                _activeLocalModelId.value = bundle.id
                _activeGpuOwner.value = null
                try {
                    AppResult.Success(block(ActiveModelLease(bundle, backend, fallbackPlan)))
                } catch (t: CancellationException) {
                    throw t
                } catch (t: Throwable) {
                    AppResult.Failure(AppError.Unknown(t.message ?: "Local inference execution error", t))
                }
            }
        }
    }

    override suspend fun onMemoryPressure(level: MemoryPressureLevel) {
        _memoryPressure.value = level
        localMutex.withLock {
            val backend = activeLocalBackend ?: return@withLock
            when (level) {
                MemoryPressureLevel.NORMAL -> Unit
                MemoryPressureLevel.MODERATE, MemoryPressureLevel.LOW -> {
                    if (activeLeaseCount == 0) {
                        logger.w(TAG, "Memory pressure=$level: clearing idle KV cache on ${backend.engineType}")
                        backend.clearKvCache()
                    }
                }
                MemoryPressureLevel.CRITICAL -> {
                    if (activeLeaseCount == 0) {
                        logger.w(TAG, "Memory pressure=CRITICAL: unloading idle local model ${backend.loadedModelId}")
                        backend.unload()
                        activeLocalBackend = null
                        activeLocalPlan = null
                        activeLocalLoadConfig = null
                        activeRequestedPrimaryCfg = null
                        _activeLocalModelId.value = null
                        _activeGpuOwner.value = null
                    } else {
                        logger.w(TAG, "Memory pressure=CRITICAL while lease active; cancelling active generation")
                        backend.cancelActiveGeneration()
                    }
                }
            }
        }
    }

    override suspend fun onThermalStateChanged(state: ThermalState, headroom: Float) {
        _thermalState.value = state
        if (state >= ThermalState.CRITICAL) {
            // Capture the residency reference once (volatile read) so we cancel the same backend
            // we observed, and do it WITHOUT holding localMutex — a critical-thermal event must be
            // able to interrupt an in-flight generation that is currently holding the lease.
            val backend = activeLocalBackend
            if (backend != null) {
                logger.w(TAG, "Thermal state=$state (headroom=$headroom); cancelling active local generation")
                backend.cancelActiveGeneration()
            }
        }
    }

    override suspend fun unloadLocalModels() {
        localMutex.withLock {
            activeLocalBackend?.unload()
            activeLocalBackend = null
            activeLocalPlan = null
            activeLocalLoadConfig = null
            activeRequestedPrimaryCfg = null
            _activeLocalModelId.value = null
            _activeGpuOwner.value = null
        }
    }

    private suspend fun ensureLoaded(
        backend: InferenceBackend,
        bundle: ModelBundle,
        plan: AccelerationPlan,
        contextTokens: Int,
    ): AppResult<Unit> {
        if (backend.isLoaded && backend.loadedModelId == bundle.id) {
            return AppResult.Success(Unit)
        }
        return backend.load(
            bundle = bundle,
            config = BackendLoadConfig(
                accelerator = plan.primary,
                contextTokens = contextTokens,
                decodeThreads = plan.decodeThreads,
                prefillThreads = plan.prefillThreads,
                gpuLayers = plan.recommendedGpuLayers,
                kvCacheQuant = plan.kvCacheQuant,
            ),
        )
    }

    private suspend fun loadWithFallback(
        backend: InferenceBackend,
        bundle: ModelBundle,
        plan: AccelerationPlan,
        contextTokens: Int,
        tuning: RuntimeTuningPolicy = runtimeTuningPolicy,
    ): AppResult<AccelerationPlan> {
        val primaryGpuLayers = when (plan.primary) {
            AcceleratorType.ADRENO_OPENCL, AcceleratorType.VULKAN_GPU, AcceleratorType.HEXAGON_NPU ->
                tuning.gpuLayersOverride ?: plan.recommendedGpuLayers
            else -> 0
        }
        val desiredPrimaryCfg = BackendLoadConfig(
            accelerator = plan.primary,
            contextTokens = contextTokens,
            decodeThreads = plan.decodeThreads,
            prefillThreads = plan.prefillThreads,
            gpuLayers = primaryGpuLayers,
            kvCacheQuant = plan.kvCacheQuant,
            useMmap = tuning.useMmap,
            lazyLoadMode = tuning.lazyLoadMode,
            batchSize = tuning.batchSize.coerceIn(64, 2048),
            ubatchSize = tuning.ubatchSize.coerceIn(32, tuning.batchSize.coerceIn(64, 2048)),
            flashAttention = tuning.flashAttention,
            // MoE hybrid offload: routed-expert placement, active-expert GPU cache and the
            // large-embedding RAM pin. Null/zero defaults keep dense models untouched.
            cpuMoeLayers = tuning.cpuMoeLayers,
            moeCacheMib = tuning.moeCacheMib.coerceAtLeast(0),
            offloadLargeEmbeddingsToCpu = tuning.offloadLargeEmbeddingsToCpu,
            speculativeMode = tuning.speculativeMode,
            draftModelPath = if (tuning.speculativeMode == SpeculativeDecodingMode.MANUAL) tuning.speculativeDraftModelPath?.takeIf { it.isNotBlank() } else null,
            speculativeMaxDraftTokens = if (tuning.enableMtp || tuning.speculativeMode != SpeculativeDecodingMode.OFF) tuning.speculativeMaxDraftTokens.coerceIn(SpeculativeDraftPreset.MIN_MAX_DRAFT_TOKENS, SpeculativeDraftPreset.MAX_MAX_DRAFT_TOKENS) else 0,
            loraAdapters = tuning.loraAdapters.filter { it.path.isNotBlank() }.map { it.copy(scale = it.scale.coerceIn(LoraAdapterSpec.MIN_SCALE, LoraAdapterSpec.MAX_SCALE)) },
            enableMtp = tuning.enableMtp,
            memoryHintMode = tuning.memoryHintMode,
            speculativeBackendKind = when {
                tuning.enableMtp -> SpeculativeBackendKind.BUILTIN_MTP
                tuning.speculativeMode == SpeculativeDecodingMode.OFF -> SpeculativeBackendKind.NONE
                else -> SpeculativeBackendKind.EXTERNAL_DRAFT
            },
        )

        if (backend.isLoaded &&
            backend.loadedModelId == bundle.id &&
            (activeLocalLoadConfig == desiredPrimaryCfg || activeRequestedPrimaryCfg == desiredPrimaryCfg) &&
            activeLocalPlan != null
        ) {
            return AppResult.Success(activeLocalPlan!!)
        }

        val attempts = listOf(plan.primary) + plan.fallbacks
        var lastError: AppError? = null

        for (accelerator in attempts) {
            val gpuLayers = when (accelerator) {
                AcceleratorType.ADRENO_OPENCL, AcceleratorType.VULKAN_GPU, AcceleratorType.HEXAGON_NPU ->
                    tuning.gpuLayersOverride ?: -1
                else -> 0
            }
            val cfg = desiredPrimaryCfg.copy(
                accelerator = accelerator,
                gpuLayers = gpuLayers,
                moeCacheMib = if (accelerator.supportsMoeCache()) desiredPrimaryCfg.moeCacheMib else 0,
            )
            when (val res = backend.load(bundle, cfg)) {
                is AppResult.Success -> {
                    activeLocalLoadConfig = cfg
                    activeRequestedPrimaryCfg = desiredPrimaryCfg
                    return AppResult.Success(plan.copy(primary = accelerator, recommendedGpuLayers = gpuLayers))
                }
                is AppResult.Failure -> {
                    val isOom = res.error is AppError.OutOfMemory ||
                        res.error.message.contains("oom", ignoreCase = true) ||
                        res.error.message.contains("memory", ignoreCase = true)
                    if (isOom && accelerator.usesGpu()) {
                        val reducedContext = (contextTokens / 2).coerceAtLeast(1024)
                        val partialLayers = if (gpuLayers < 0) 16 else (gpuLayers / 2).coerceAtLeast(0)
                        logger.w(TAG, "OOM on $accelerator; retrying with gpuLayers=$partialLayers ctx=$reducedContext kv=Q4_0")
                        val recoveryCfg = cfg.copy(
                            contextTokens = reducedContext,
                            gpuLayers = partialLayers,
                            kvCacheQuant = KvCacheQuantization.Q4_0,
                        )
                        if (backend.load(bundle, recoveryCfg) is AppResult.Success) {
                            activeLocalLoadConfig = recoveryCfg
                            activeRequestedPrimaryCfg = desiredPrimaryCfg
                            return AppResult.Success(
                                plan.copy(
                                    primary = accelerator,
                                    recommendedGpuLayers = partialLayers,
                                    kvCacheQuant = KvCacheQuantization.Q4_0,
                                ),
                            )
                        }
                    }
                    logger.w(TAG, "Load failed on $accelerator (${res.error.message}); attempting next tier")
                    lastError = res.error
                }
            }
        }

        return AppResult.Failure(
            lastError ?: AppError.BackendUnavailable(
                backendName = backend.engineType.name,
                message = "All acceleration tiers failed for ${bundle.displayName}",
            ),
        )
    }

    private fun AcceleratorType.usesGpu(): Boolean =
        this == AcceleratorType.ADRENO_OPENCL ||
            this == AcceleratorType.VULKAN_GPU ||
            this == AcceleratorType.LITERT_GPU

    // ggml-hexagon reports GGML_BACKEND_DEVICE_TYPE_GPU, so llama_moe_cache works on HEXAGON_NPU too.
    private fun AcceleratorType.supportsMoeCache(): Boolean =
        usesGpu() || this == AcceleratorType.HEXAGON_NPU

    companion object {
        private const val TAG = "DualEngineLease"
    }
}
