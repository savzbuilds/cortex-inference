package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.AppError
import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.common.MemoryBytes
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.ModelCapabilityProfile
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.SystemMemorySnapshot
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.test.runTest
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotSame
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ModelProfilePresetsTest {

    private fun bundle(
        id: String,
        displayName: String,
        primaryWeightPath: String,
    ): ModelBundle = ModelBundle(
        id = id,
        displayName = displayName,
        engineType = EngineType.LLAMA_CPP,
        primaryWeightPath = primaryWeightPath,
        primarySizeBytes = 20L * 1024 * 1024 * 1024,
    )

    private val qwen4Bundle = ModelBundle(
        id = "qwen4exp-35b-a3b-q4",
        displayName = "Qwen4-35B-A3B",
        engineType = EngineType.LLAMA_CPP,
        primaryWeightPath = "/models/Qwen4Exp-35B-A3B-Q4_K_M.gguf",
        primarySizeBytes = 20L * 1024 * 1024 * 1024,
        capabilities = ModelCapabilityProfile(
            supportedAccelerators = setOf(
                AcceleratorType.HEXAGON_NPU,
                AcceleratorType.VULKAN_GPU,
                AcceleratorType.ADRENO_OPENCL,
                AcceleratorType.ARM_CPU,
            ),
        ),
    )

    @Test
    fun `isQwen4Exp matches qwen4 identifiers case-insensitively`() {
        // Match via each of the three inspected fields, in mixed case.
        assertTrue(ModelProfilePresets.isQwen4Exp(qwen4Bundle))
        assertTrue(
            ModelProfilePresets.isQwen4Exp(
                bundle("some-id", "QWEN4-EXPERIMENTAL", "/models/model.gguf"),
            ),
        )
        assertTrue(
            ModelProfilePresets.isQwen4Exp(
                bundle("qwen4exp", "Unnamed", "/models/model.gguf"),
            ),
        )
        assertTrue(
            ModelProfilePresets.isQwen4Exp(
                bundle("some-id", "Unnamed", "/models/qwen4-35b.gguf"),
            ),
        )

        assertFalse(
            ModelProfilePresets.isQwen4Exp(
                bundle("llama-3.1-8b", "Llama 3.1 8B", "/models/llama-8b.gguf"),
            ),
        )
        assertFalse(
            ModelProfilePresets.isQwen4Exp(
                ModelBundle(
                    id = "qwen4-7b-q4",
                    displayName = "Qwen4 7B Q4_K_M",
                    engineType = EngineType.LLAMA_CPP,
                    primaryWeightPath = "/models/qwen4-7b.gguf",
                    primarySizeBytes = 4L * 1024 * 1024 * 1024,
                ),
            ),
        )
        assertFalse(
            ModelProfilePresets.isQwen4Exp(
                bundle("qwen2.5-7b", "Qwen2.5 7B", "/models/qwen2.5-7b.gguf"),
            ),
        )
    }

    @Test
    fun `recommendFor returns mobile MoE preset for qwen4exp`() {
        val basePolicy = RuntimeTuningPolicy()

        val recommendation = ModelProfilePresets.recommendFor(qwen4Bundle, basePolicy)

        assertEquals(EngineProfileKind.QWEN4_MOBILE_MOE, recommendation.kind)
        val policy = recommendation.policyDelta
        assertEquals(AcceleratorType.HEXAGON_NPU, policy.preferredAccelerator)
        assertEquals(ModelProfilePresets.QWEN4_CONTEXT_TOKENS, policy.contextTokens)
        assertEquals(1024, policy.contextTokens)
        assertEquals(ModelProfilePresets.QWEN4_BATCH_SIZE, policy.batchSize)
        assertEquals(ModelProfilePresets.QWEN4_UBATCH_SIZE, policy.ubatchSize)
        assertEquals(4, policy.decodeThreadsOverride)
        assertEquals(4, policy.prefillThreadsOverride)
        assertEquals(-1, policy.gpuLayersOverride)
        assertEquals(MoeExpertOffload.ALL_ON_CPU, policy.cpuMoeLayers)
        assertEquals(KvCacheQuantization.Q8_0, policy.kvCacheQuantOverride)
        assertTrue(policy.flashAttention)
        assertTrue(policy.useMmap)
        assertEquals(LazyLoadMode.ON, policy.lazyLoadMode)
        assertEquals(0, policy.moeCacheMib)
        assertTrue(policy.offloadLargeEmbeddingsToCpu)
        assertEquals(MemoryHintMode.PLE_RANDOM, policy.memoryHintMode)
        assertTrue(policy.enableMtp)
        assertEquals(SpeculativeDecodingMode.OFF, policy.speculativeMode)
        assertEquals(
            ModelProfilePresets.QWEN4_MTP_MAX_DRAFT_TOKENS,
            policy.speculativeMaxDraftTokens,
        )
        assertEquals(2, policy.speculativeMaxDraftTokens)

        // applyPreset is exactly the recommended policy delta.
        assertEquals(policy, ModelProfilePresets.applyPreset(qwen4Bundle, basePolicy))

        // Without Hexagon NPU, the Tier 2 CPU fallback applies the same shared levers
        // but on ARM_CPU with Q4_0 KV (Hexagon SET_ROWS does not support Q4_0).
        val cpuPolicy = ModelProfilePresets.recommendFor(
            qwen4Bundle,
            RuntimeTuningPolicy(allowHexagonNpu = false),
        ).policyDelta
        assertEquals(AcceleratorType.ARM_CPU, cpuPolicy.preferredAccelerator)
        assertEquals(0, cpuPolicy.gpuLayersOverride)
        assertEquals(MoeExpertOffload.ALL_ON_CPU, cpuPolicy.cpuMoeLayers)
        assertEquals(KvCacheQuantization.Q4_0, cpuPolicy.kvCacheQuantOverride)
        assertEquals(ModelProfilePresets.QWEN4_CONTEXT_TOKENS, cpuPolicy.contextTokens)
        assertEquals(4, cpuPolicy.decodeThreadsOverride)
        assertEquals(4, cpuPolicy.prefillThreadsOverride)
        assertTrue(cpuPolicy.enableMtp)
        assertEquals(2, cpuPolicy.speculativeMaxDraftTokens)
        assertEquals(MemoryHintMode.PLE_RANDOM, cpuPolicy.memoryHintMode)
    }

    @Test
    fun `recommendFor honors explicit moeCacheMib for qwen4exp while default stays 0`() {
        assertEquals(64, ModelProfilePresets.recommendFor(qwen4Bundle, RuntimeTuningPolicy(moeCacheMib = 64)).policyDelta.moeCacheMib)
        assertEquals(128, ModelProfilePresets.recommendFor(qwen4Bundle, RuntimeTuningPolicy(moeCacheMib = 128)).policyDelta.moeCacheMib)
        assertEquals(0, ModelProfilePresets.recommendFor(qwen4Bundle, RuntimeTuningPolicy()).policyDelta.moeCacheMib)
        assertEquals(64, ModelProfilePresets.applyPreset(qwen4Bundle, RuntimeTuningPolicy(moeCacheMib = 64)).moeCacheMib)
    }

    @Test
    fun `recommendFor leaves non-qwen4 models on the standard policy unchanged`() {
        val basePolicy = RuntimeTuningPolicy(
            contextTokens = 8192,
            decodeThreadsOverride = 4,
            flashAttention = false,
        )
        val llamaBundle = bundle("llama-3.1-8b", "Llama 3.1 8B", "/models/llama-8b.gguf")

        val recommendation = ModelProfilePresets.recommendFor(llamaBundle, basePolicy)

        assertEquals(EngineProfileKind.STANDARD, recommendation.kind)
        assertSame(basePolicy, recommendation.policyDelta)
        assertSame(basePolicy, ModelProfilePresets.applyPreset(llamaBundle, basePolicy))
        assertFalse(ModelProfilePresets.isQwen4Exp(llamaBundle))
    }

    @Test
    fun `resolveEffectivePolicy respects EngineProfileMode AUTO vs MANUAL and never alters non-qwen4 models`() {
        val defaultPolicy = RuntimeTuningPolicy()
        assertEquals(EngineProfileMode.AUTO, defaultPolicy.engineProfileMode)

        // AUTO + qwen4exp: the mobile MoE preset is applied.
        val autoQwen4 = ModelProfilePresets.resolveEffectivePolicy(qwen4Bundle, defaultPolicy)
        assertNotSame(defaultPolicy, autoQwen4)
        assertEquals(AcceleratorType.HEXAGON_NPU, autoQwen4.preferredAccelerator)
        assertEquals(4, autoQwen4.decodeThreadsOverride)
        assertEquals(4, autoQwen4.prefillThreadsOverride)
        assertEquals(MemoryHintMode.PLE_RANDOM, autoQwen4.memoryHintMode)
        assertTrue(autoQwen4.enableMtp)
        assertEquals(2, autoQwen4.speculativeMaxDraftTokens)

        // MANUAL + qwen4exp: explicit user overrides are respected verbatim.
        val manualPolicy = RuntimeTuningPolicy(
            engineProfileMode = EngineProfileMode.MANUAL,
            enableMtp = false,
            memoryHintMode = MemoryHintMode.OFF,
        )
        assertSame(manualPolicy, ModelProfilePresets.resolveEffectivePolicy(qwen4Bundle, manualPolicy))

        // AUTO + non-qwen4: standard llama.cpp policy, untouched.
        val llamaBundle = bundle("llama-3.1-8b", "Llama 3.1 8B", "/models/llama-8b.gguf")
        assertSame(defaultPolicy, ModelProfilePresets.resolveEffectivePolicy(llamaBundle, defaultPolicy))
    }

    private fun s24Hardware(): HardwareProfile = HardwareProfile(
        deviceModel = "Samsung SM-S928B",
        socManufacturer = "QTI",
        socModel = "SM8650",
        androidRelease = "17",
        sdkInt = 37,
        hasHexagonNpu = true,
        hasAdrenoOpenCl = true,
        hasVulkan = true,
        memory = SystemMemorySnapshot(MemoryBytes.ofGiB(12.0).bytes, MemoryBytes.ofGiB(6.0).bytes),
    )

    private suspend fun loadAttemptRecord(
        bundle: ModelBundle,
        hardware: HardwareProfile = s24Hardware(),
        failingAccelerators: Set<AcceleratorType> = emptySet(),
    ): Pair<List<AcceleratorType>, BackendLoadConfig?> {
        val attempts = mutableListOf<AcceleratorType>()
        var captured: BackendLoadConfig? = null
        val backend = object : InferenceBackend {
            override val engineType = EngineType.LLAMA_CPP
            override var isLoaded = false
            override var loadedModelId: String? = null
            override var activeAccelerator: AcceleratorType? = null

            override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> {
                attempts += config.accelerator
                if (config.accelerator in failingAccelerators) {
                    return AppResult.Failure(
                        AppError.BackendUnavailable("LLAMA_CPP", "Simulated failure on ${config.accelerator}"),
                    )
                }
                captured = config
                isLoaded = true
                loadedModelId = bundle.id
                activeAccelerator = config.accelerator
                return AppResult.Success(Unit)
            }

            override fun generate(request: GenerationRequest): Flow<GenerationEvent> = emptyFlow()
            override suspend fun cancelActiveGeneration() = Unit
            override suspend fun clearKvCache() = Unit
            override suspend fun unload() { isLoaded = false }
        }
        // Default RuntimeTuningPolicy(): AUTO, so qwen4exp should get the preset.
        val leaseManager = DualEngineLeaseManager(mapOf(EngineType.LLAMA_CPP to backend))
        val result = leaseManager.withModelLease(
            bundle = bundle,
            hardware = hardware,
            contextTokens = 4096,
        ) { lease -> lease.plan }
        assertTrue(result is AppResult.Success)
        return attempts to captured
    }

    private suspend fun loadConfigFor(bundle: ModelBundle): BackendLoadConfig =
        checkNotNull(loadAttemptRecord(bundle).second)

    @Test
    fun `loading qwen4exp under default policy applies mobile MoE winners and LFM3 stays standard`() = runTest {
        val qwen4Config = loadConfigFor(qwen4Bundle)
        assertTrue(qwen4Config.enableMtp)
        assertEquals(2, qwen4Config.speculativeMaxDraftTokens)
        assertEquals(SpeculativeBackendKind.BUILTIN_MTP, qwen4Config.speculativeBackendKind)
        assertEquals(MemoryHintMode.PLE_RANDOM, qwen4Config.memoryHintMode)
        assertEquals(AcceleratorType.HEXAGON_NPU, qwen4Config.accelerator)
        assertEquals(-1, qwen4Config.gpuLayers)
        assertEquals(MoeExpertOffload.ALL_ON_CPU, qwen4Config.cpuMoeLayers)
        assertEquals(KvCacheQuantization.Q8_0, qwen4Config.kvCacheQuant)

        val lfm3Config = loadConfigFor(
            bundle("lfm3-2b", "LFM3 2B", "/models/lfm3-2b.gguf"),
        )
        assertFalse(lfm3Config.enableMtp)
        assertEquals(MemoryHintMode.OFF, lfm3Config.memoryHintMode)
    }

    @Test
    fun `qwen4exp falls straight back to ARM_CPU when HEXAGON_NPU load fails`() = runTest {
        val (attempts, config) = loadAttemptRecord(
            bundle = qwen4Bundle,
            failingAccelerators = setOf(AcceleratorType.HEXAGON_NPU),
        )
        assertEquals(listOf(AcceleratorType.HEXAGON_NPU, AcceleratorType.ARM_CPU), attempts)
        val fallbackConfig = checkNotNull(config)
        assertEquals(AcceleratorType.ARM_CPU, fallbackConfig.accelerator)
        assertEquals(MoeExpertOffload.ALL_ON_CPU, fallbackConfig.cpuMoeLayers)
        assertTrue(fallbackConfig.enableMtp)
    }
}
