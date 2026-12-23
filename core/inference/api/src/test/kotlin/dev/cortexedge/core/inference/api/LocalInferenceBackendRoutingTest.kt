package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.AppError
import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.common.MemoryBytes
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.ModelCapabilityProfile
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.SystemMemorySnapshot
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotSame
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class LocalInferenceBackendRoutingTest {

    private val json = Json { ignoreUnknownKeys = true }

    private fun s24UltraHardware(): HardwareProfile = HardwareProfile(
        deviceModel = "Samsung SM-S928B",
        socManufacturer = "Qualcomm",
        socModel = "SM8650-AC",
        androidRelease = "17",
        sdkInt = 37,
        hasHexagonNpu = true,
        hasAdrenoOpenCl = true,
        hasVulkan = true,
        memory = SystemMemorySnapshot(
            totalDeviceBytes = MemoryBytes.ofGiB(12.0).bytes,
            availableDeviceBytes = MemoryBytes.ofGiB(7.0).bytes,
        ),
    )

    /** GGUF bundle supporting all four local accelerators, on S24 Ultra hardware. */
    private fun ggufBundleAllAccelerators(): ModelBundle = ModelBundle(
        id = "llama-3.1-8b",
        displayName = "Llama 3.1 8B",
        engineType = EngineType.LLAMA_CPP,
        primaryWeightPath = "/models/llama-8b.gguf",
        primarySizeBytes = MemoryBytes.ofGiB(4.2).bytes,
        capabilities = ModelCapabilityProfile(
            supportedAccelerators = setOf(
                AcceleratorType.HEXAGON_NPU,
                AcceleratorType.ADRENO_OPENCL,
                AcceleratorType.VULKAN_GPU,
                AcceleratorType.ARM_CPU,
            ),
        ),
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
    fun `default RuntimeTuningPolicy localBackend is CORTEX_INFERENCE`() {
        assertEquals(LocalInferenceBackend.CORTEX_INFERENCE, RuntimeTuningPolicy().localBackend)
    }

    @Test
    fun `JSON without localBackend deserializes to CORTEX_INFERENCE`() {
        assertEquals(
            LocalInferenceBackend.CORTEX_INFERENCE,
            json.decodeFromString<RuntimeTuningPolicy>("{}").localBackend,
        )
        val legacy = json.decodeFromString<RuntimeTuningPolicy>("{\"contextTokens\":8192}")
        assertEquals(LocalInferenceBackend.CORTEX_INFERENCE, legacy.localBackend)
        assertEquals(8192, legacy.contextTokens)
    }

    @Test
    fun `JSON roundtrip preserves LLAMA_CPP localBackend`() {
        val original = RuntimeTuningPolicy(localBackend = LocalInferenceBackend.LLAMA_CPP)
        val decoded = json.decodeFromString<RuntimeTuningPolicy>(json.encodeToString(original))
        assertEquals(LocalInferenceBackend.LLAMA_CPP, decoded.localBackend)
    }

    @Test
    fun `CORTEX_INFERENCE routes Hexagon NPU first with GPU and CPU fallbacks`() {
        val router = AccelerationRouter()
        val bundle = ggufBundleAllAccelerators()
        val hardware = s24UltraHardware()

        val explicit = router.route(bundle, hardware, localBackend = LocalInferenceBackend.CORTEX_INFERENCE)
        assertEquals(AcceleratorType.HEXAGON_NPU, explicit.primary)
        assertEquals(
            listOf(AcceleratorType.ADRENO_OPENCL, AcceleratorType.VULKAN_GPU, AcceleratorType.ARM_CPU),
            explicit.fallbacks,
        )

        // Omitting localBackend defaults to the same CORTEX_INFERENCE ordering.
        val defaulted = router.route(bundle, hardware)
        assertEquals(AcceleratorType.HEXAGON_NPU, defaulted.primary)
        assertEquals(explicit.fallbacks, defaulted.fallbacks)
    }

    @Test
    fun `LLAMA_CPP routes Adreno OpenCL first without auto-selecting Hexagon NPU`() {
        val plan = AccelerationRouter().route(
            ggufBundleAllAccelerators(),
            s24UltraHardware(),
            localBackend = LocalInferenceBackend.LLAMA_CPP,
        )

        assertEquals(AcceleratorType.ADRENO_OPENCL, plan.primary)
        assertEquals(listOf(AcceleratorType.VULKAN_GPU, AcceleratorType.ARM_CPU), plan.fallbacks)
        assertFalse(AcceleratorType.HEXAGON_NPU in listOf(plan.primary) + plan.fallbacks)
    }

    @Test
    fun `LLAMA_CPP explicit preferred Hexagon NPU still routes to Hexagon NPU`() {
        val plan = AccelerationRouter().route(
            ggufBundleAllAccelerators(),
            s24UltraHardware(),
            preferredAccelerator = AcceleratorType.HEXAGON_NPU,
            localBackend = LocalInferenceBackend.LLAMA_CPP,
        )

        assertEquals(AcceleratorType.HEXAGON_NPU, plan.primary)
        assertEquals(
            listOf(AcceleratorType.ADRENO_OPENCL, AcceleratorType.VULKAN_GPU, AcceleratorType.ARM_CPU),
            plan.fallbacks,
        )
    }

    @Test
    fun `resolveEffectivePolicy applies Qwen4 preset under CORTEX_INFERENCE but not LLAMA_CPP`() {
        val cortexPolicy = RuntimeTuningPolicy(localBackend = LocalInferenceBackend.CORTEX_INFERENCE)
        val cortexEffective = ModelProfilePresets.resolveEffectivePolicy(qwen4Bundle, cortexPolicy)
        assertNotSame(cortexPolicy, cortexEffective)
        assertEquals(AcceleratorType.HEXAGON_NPU, cortexEffective.preferredAccelerator)
        assertEquals(4, cortexEffective.decodeThreadsOverride)
        assertEquals(MemoryHintMode.PLE_RANDOM, cortexEffective.memoryHintMode)
        assertTrue(cortexEffective.enableMtp)
        assertEquals(2, cortexEffective.speculativeMaxDraftTokens)

        val llamaPolicy = RuntimeTuningPolicy(localBackend = LocalInferenceBackend.LLAMA_CPP)
        assertSame(llamaPolicy, ModelProfilePresets.resolveEffectivePolicy(qwen4Bundle, llamaPolicy))
    }

    @Test
    fun `applyPreset and recommendFor still apply the preset when explicitly called under LLAMA_CPP`() {
        val llamaPolicy = RuntimeTuningPolicy(localBackend = LocalInferenceBackend.LLAMA_CPP)

        val preset = ModelProfilePresets.applyPreset(qwen4Bundle, llamaPolicy)
        assertEquals(4, preset.decodeThreadsOverride)
        assertEquals(MemoryHintMode.PLE_RANDOM, preset.memoryHintMode)
        assertTrue(preset.enableMtp)

        assertEquals(
            EngineProfileKind.QWEN4_MOBILE_MOE,
            ModelProfilePresets.recommendFor(qwen4Bundle, llamaPolicy).kind,
        )
    }

    @Test
    fun `DualEngineLeaseManager dispatches via localBackends and unloads previous on backend switch`() = runTest {
        val cortexBackend = FakeBackend()
        val llamaCppBackend = FakeBackend()
        val manager = DualEngineLeaseManager(
            backends = emptyMap(),
            localBackends = mapOf(
                LocalInferenceBackend.CORTEX_INFERENCE to cortexBackend,
                LocalInferenceBackend.LLAMA_CPP to llamaCppBackend,
            ),
        )
        val bundle = ggufBundleAllAccelerators()
        val hardware = s24UltraHardware()

        manager.runtimeTuningPolicy = RuntimeTuningPolicy(localBackend = LocalInferenceBackend.CORTEX_INFERENCE)
        val first = manager.withModelLease(bundle, hardware) { lease ->
            lease.backend to lease.plan.primary
        }
        assertTrue(first is AppResult.Success)
        assertSame(cortexBackend, (first as AppResult.Success).value.first)
        assertEquals(AcceleratorType.HEXAGON_NPU, first.value.second)
        assertTrue(cortexBackend.isLoaded)
        assertFalse(llamaCppBackend.isLoaded)

        manager.runtimeTuningPolicy = RuntimeTuningPolicy(localBackend = LocalInferenceBackend.LLAMA_CPP)
        val second = manager.withModelLease(bundle, hardware) { lease ->
            lease.backend to lease.plan.primary
        }
        assertTrue(second is AppResult.Success)
        assertSame(llamaCppBackend, (second as AppResult.Success).value.first)
        assertEquals(AcceleratorType.ADRENO_OPENCL, second.value.second)
        assertTrue(llamaCppBackend.isLoaded)
        // Switching distinct InferenceBackend instances cleanly unloaded the previous one.
        assertFalse(cortexBackend.isLoaded)
        assertEquals(1, cortexBackend.unloadCount)
    }

    @Test
    fun `DualEngineLeaseManager returns BackendUnavailable when no localBackend is registered`() = runTest {
        val manager = DualEngineLeaseManager(backends = emptyMap())
        manager.runtimeTuningPolicy = RuntimeTuningPolicy(localBackend = LocalInferenceBackend.LLAMA_CPP)

        val result = manager.withModelLease(ggufBundleAllAccelerators(), s24UltraHardware()) { Unit }

        assertTrue(result is AppResult.Failure)
        assertTrue((result as AppResult.Failure).error is AppError.BackendUnavailable)
    }

    private class FakeBackend : InferenceBackend {
        override val engineType = EngineType.LLAMA_CPP
        override var isLoaded: Boolean = false
        override var loadedModelId: String? = null
        override var activeAccelerator: AcceleratorType? = null
        var unloadCount: Int = 0

        override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> {
            isLoaded = true
            loadedModelId = bundle.id
            activeAccelerator = config.accelerator
            return AppResult.Success(Unit)
        }

        override fun generate(request: GenerationRequest): Flow<GenerationEvent> = emptyFlow()
        override suspend fun cancelActiveGeneration() = Unit
        override suspend fun clearKvCache() = Unit
        override suspend fun unload() {
            unloadCount++
            isLoaded = false
            loadedModelId = null
            activeAccelerator = null
        }
    }
}
