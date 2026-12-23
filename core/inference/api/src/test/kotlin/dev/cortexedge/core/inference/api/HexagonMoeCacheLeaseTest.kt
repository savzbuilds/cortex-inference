package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.common.MemoryBytes
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.ModelCapabilityProfile
import dev.cortexedge.core.model.SystemMemorySnapshot
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.test.runTest
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Verifies that [DualEngineLeaseManager] forwards [RuntimeTuningPolicy.moeCacheMib] as
 * [BackendLoadConfig.moeCacheMib] for GPU-class accelerators — including HEXAGON_NPU, whose
 * ggml-hexagon backend reports GGML_BACKEND_DEVICE_TYPE_GPU so `llama_moe_cache` works on
 * HTP0 — while zeroing it for ARM_CPU.
 */
class HexagonMoeCacheLeaseTest {

    private fun s24Hardware(): HardwareProfile = HardwareProfile(
        deviceModel = "Samsung SM-S928B",
        socManufacturer = "QTI",
        socModel = "SM8650",
        androidRelease = "17",
        sdkInt = 37,
        hasHexagonNpu = true,
        hasVulkan = true,
        memory = SystemMemorySnapshot(MemoryBytes.ofGiB(12.0).bytes, MemoryBytes.ofGiB(6.0).bytes),
    )

    private fun bundleFor(accelerator: AcceleratorType): ModelBundle = ModelBundle(
        id = "hexagon-moe-cache-test",
        displayName = "Generic MoE Test",
        engineType = EngineType.LLAMA_CPP,
        primaryWeightPath = "/models/test.gguf",
        primarySizeBytes = MemoryBytes.ofGiB(3.0).bytes,
        capabilities = ModelCapabilityProfile(
            supportedAccelerators = setOf(accelerator),
        ),
    )

    private fun recordingBackend(recorded: MutableList<BackendLoadConfig>): InferenceBackend =
        object : InferenceBackend {
            override val engineType = EngineType.LLAMA_CPP
            override var isLoaded = false
            override var loadedModelId: String? = null
            override var activeAccelerator: AcceleratorType? = null

            override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> {
                recorded += config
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

    @Test
    fun `HEXAGON_NPU receives moeCacheMib from runtime tuning policy`() = runTest {
        val recorded = mutableListOf<BackendLoadConfig>()
        val backend = recordingBackend(recorded)
        val leaseManager = DualEngineLeaseManager(mapOf(EngineType.LLAMA_CPP to backend))
        leaseManager.runtimeTuningPolicy = RuntimeTuningPolicy(moeCacheMib = 128)

        val result = leaseManager.withModelLease(bundleFor(AcceleratorType.HEXAGON_NPU), s24Hardware(), contextTokens = 2048) { lease ->
            lease.plan.primary
        }

        assertTrue(result is AppResult.Success)
        assertEquals(AcceleratorType.HEXAGON_NPU, (result as AppResult.Success).value)
        val config = recorded.single()
        assertEquals(AcceleratorType.HEXAGON_NPU, config.accelerator)
        assertEquals(128, config.moeCacheMib)
    }

    @Test
    fun `ARM_CPU receives zeroed moeCacheMib`() = runTest {
        val recorded = mutableListOf<BackendLoadConfig>()
        val backend = recordingBackend(recorded)
        val leaseManager = DualEngineLeaseManager(mapOf(EngineType.LLAMA_CPP to backend))
        leaseManager.runtimeTuningPolicy = RuntimeTuningPolicy(moeCacheMib = 128)

        val result = leaseManager.withModelLease(bundleFor(AcceleratorType.ARM_CPU), s24Hardware(), contextTokens = 2048) { lease ->
            lease.plan.primary
        }

        assertTrue(result is AppResult.Success)
        assertEquals(AcceleratorType.ARM_CPU, (result as AppResult.Success).value)
        val config = recorded.single()
        assertEquals(AcceleratorType.ARM_CPU, config.accelerator)
        assertEquals(0, config.moeCacheMib)
    }

    @Test
    fun `VULKAN_GPU receives moeCacheMib from runtime tuning policy`() = runTest {
        val recorded = mutableListOf<BackendLoadConfig>()
        val backend = recordingBackend(recorded)
        val leaseManager = DualEngineLeaseManager(mapOf(EngineType.LLAMA_CPP to backend))
        leaseManager.runtimeTuningPolicy = RuntimeTuningPolicy(moeCacheMib = 128)

        val result = leaseManager.withModelLease(bundleFor(AcceleratorType.VULKAN_GPU), s24Hardware(), contextTokens = 2048) { lease ->
            lease.plan.primary
        }

        assertTrue(result is AppResult.Success)
        assertEquals(AcceleratorType.VULKAN_GPU, (result as AppResult.Success).value)
        val config = recorded.single()
        assertEquals(AcceleratorType.VULKAN_GPU, config.accelerator)
        assertEquals(128, config.moeCacheMib)
    }
}
