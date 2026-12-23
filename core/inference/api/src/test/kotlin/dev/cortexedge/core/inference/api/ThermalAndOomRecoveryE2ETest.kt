package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.AppError
import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.common.MemoryBytes
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.ModelCapabilityProfile
import dev.cortexedge.core.model.SystemMemorySnapshot
import dev.cortexedge.core.model.ThermalState
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.test.runTest
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * End-to-end verification of Hexagon NPU fallback, GPU OOM partial-layer + Q4_0 context rollback,
 * and ADPF SEVERE thermal throttling inside [DualEngineLeaseManager].
 */
class ThermalAndOomRecoveryE2ETest {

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

    @Test
    fun `Hexagon NPU failure falls back to GPU and GPU OOM recovers via reduced layers and Q4_0 KV`() = runTest {
        val attempts = mutableListOf<BackendLoadConfig>()
        val backend = object : InferenceBackend {
            override val engineType = EngineType.LLAMA_CPP
            override var isLoaded = false
            override var loadedModelId: String? = null
            override var activeAccelerator: AcceleratorType? = null

            override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> {
                attempts += config
                // 1. Simulate unsupported op on Hexagon NPU
                if (config.accelerator == AcceleratorType.HEXAGON_NPU) {
                    return AppResult.Failure(AppError.BackendUnavailable("Hexagon", "Op Q4_K_M unsupported on NPU"))
                }
                // 2. Simulate full-offload GPU OOM, but succeed on reduced layers + Q4_0 recovery!
                if ((config.accelerator == AcceleratorType.ADRENO_OPENCL || config.accelerator == AcceleratorType.VULKAN_GPU) &&
                    config.gpuLayers < 0
                ) {
                    return AppResult.Failure(
                        AppError.OutOfMemory(
                            message = "GPU OOM on full layer offload",
                            requestedBytes = 8_000_000_000,
                            availableBytes = 5_000_000_000,
                        ),
                    )
                }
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

        val leaseManager = DualEngineLeaseManager(mapOf(EngineType.LLAMA_CPP to backend))
        val bundle = ModelBundle(
            id = "test-oom-recovery",
            displayName = "Test GGUF",
            engineType = EngineType.LLAMA_CPP,
            primaryWeightPath = "/models/test.gguf",
            primarySizeBytes = MemoryBytes.ofGiB(3.0).bytes,
            capabilities = ModelCapabilityProfile(
                supportedAccelerators = setOf(
                    AcceleratorType.HEXAGON_NPU,
                    AcceleratorType.ADRENO_OPENCL,
                    AcceleratorType.VULKAN_GPU,
                    AcceleratorType.ARM_CPU,
                ),
            ),
        )

        val result = leaseManager.withModelLease(
            bundle = bundle,
            hardware = s24Hardware(),
            contextTokens = 4096,
        ) { lease -> lease.plan }

        assertTrue(result is AppResult.Success)
        val finalPlan = (result as AppResult.Success).value
        assertEquals(16, finalPlan.recommendedGpuLayers)
        assertEquals(KvCacheQuantization.Q4_0, finalPlan.kvCacheQuant)
        assertTrue(attempts.any { it.accelerator == AcceleratorType.HEXAGON_NPU })
        assertTrue(attempts.any { it.gpuLayers == 16 && it.contextTokens == 2048 && it.kvCacheQuant == KvCacheQuantization.Q4_0 })
    }

    @Test
    fun `SEVERE thermal status throttles decode threads, context window, and KV quantization`() = runTest {
        var loadedConfig: BackendLoadConfig? = null
        val backend = object : InferenceBackend {
            override val engineType = EngineType.LLAMA_CPP
            override var isLoaded = false
            override var loadedModelId: String? = null
            override var activeAccelerator: AcceleratorType? = null

            override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> {
                loadedConfig = config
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

        val leaseManager = DualEngineLeaseManager(mapOf(EngineType.LLAMA_CPP to backend))
        leaseManager.onThermalStateChanged(ThermalState.SEVERE, headroom = 0.25f)

        val bundle = ModelBundle(
            id = "thermal-check",
            displayName = "Thermal Test",
            engineType = EngineType.LLAMA_CPP,
            primaryWeightPath = "/models/t.gguf",
            primarySizeBytes = MemoryBytes.ofGiB(2.0).bytes,
        )

        val res = leaseManager.withModelLease(
            bundle = bundle,
            hardware = s24Hardware(),
            contextTokens = 8192,
        ) { lease -> lease.plan }

        assertTrue(res is AppResult.Success)
        val cfg = loadedConfig!!
        assertTrue(cfg.decodeThreads <= 2, "SEVERE thermal state must cap decode threads to <= 2")
        assertTrue(cfg.contextTokens <= 2048, "SEVERE thermal state must cap context tokens to <= 2048")
        assertEquals(KvCacheQuantization.Q4_0, cfg.kvCacheQuant)
    }

    @Test
    fun `GPU execution failure unloads, reloads on ARM_CPU without GPU layers or MoE cache, and retries once`() = runTest {
        val moeCacheMib = 512
        val attempts = mutableListOf<BackendLoadConfig>()
        var unloadCount = 0
        val backend = object : InferenceBackend {
            override val engineType = EngineType.LLAMA_CPP
            override var isLoaded = false
            override var loadedModelId: String? = null
            override var activeAccelerator: AcceleratorType? = null

            override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> {
                attempts += config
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
            }
        }

        val leaseManager = DualEngineLeaseManager(mapOf(EngineType.LLAMA_CPP to backend))
        leaseManager.runtimeTuningPolicy = RuntimeTuningPolicy(moeCacheMib = moeCacheMib)
        val bundle = ModelBundle(
            id = "gpu-execution-fallback",
            displayName = "GPU Fallback Test",
            engineType = EngineType.LLAMA_CPP,
            primaryWeightPath = "/models/fallback.gguf",
            primarySizeBytes = MemoryBytes.ofGiB(3.0).bytes,
            capabilities = ModelCapabilityProfile(
                supportedAccelerators = setOf(
                    AcceleratorType.VULKAN_GPU,
                    AcceleratorType.ARM_CPU,
                ),
            ),
        )

        var blockCalls = 0
        val result = leaseManager.withModelLease(
            bundle = bundle,
            hardware = s24Hardware(),
            preferredAccelerator = AcceleratorType.VULKAN_GPU,
            contextTokens = 4096,
        ) { lease ->
            blockCalls++
            if (lease.plan.primary == AcceleratorType.VULKAN_GPU) {
                throw IllegalStateException("Native llama.cpp generation failed with code -1")
            }
            lease.plan
        }

        assertTrue(result is AppResult.Success)
        val finalPlan = (result as AppResult.Success).value
        assertEquals(AcceleratorType.ARM_CPU, finalPlan.primary)
        assertNull(leaseManager.activeGpuOwner.value)
        assertEquals(2, blockCalls)
        assertEquals(1, unloadCount)
        assertEquals(2, attempts.size)
        assertEquals(AcceleratorType.VULKAN_GPU, attempts[0].accelerator)
        assertEquals(moeCacheMib, attempts[0].moeCacheMib)
        assertEquals(AcceleratorType.ARM_CPU, attempts[1].accelerator)
        assertEquals(0, attempts[1].gpuLayers)
        assertEquals(0, attempts[1].moeCacheMib)
    }

    @Test
    fun `CancellationException on GPU is rethrown without reloading on ARM_CPU`() = runTest {
        val attempts = mutableListOf<BackendLoadConfig>()
        var unloadCount = 0
        val backend = object : InferenceBackend {
            override val engineType = EngineType.LLAMA_CPP
            override var isLoaded = false
            override var loadedModelId: String? = null
            override var activeAccelerator: AcceleratorType? = null

            override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> {
                attempts += config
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
            }
        }

        val leaseManager = DualEngineLeaseManager(mapOf(EngineType.LLAMA_CPP to backend))
        val bundle = ModelBundle(
            id = "gpu-cancellation",
            displayName = "GPU Cancellation Test",
            engineType = EngineType.LLAMA_CPP,
            primaryWeightPath = "/models/cancel.gguf",
            primarySizeBytes = MemoryBytes.ofGiB(3.0).bytes,
            capabilities = ModelCapabilityProfile(
                supportedAccelerators = setOf(
                    AcceleratorType.VULKAN_GPU,
                    AcceleratorType.ARM_CPU,
                ),
            ),
        )

        var caught: CancellationException? = null
        try {
            leaseManager.withModelLease(
                bundle = bundle,
                hardware = s24Hardware(),
                preferredAccelerator = AcceleratorType.VULKAN_GPU,
                contextTokens = 4096,
            ) { throw CancellationException("Generation cancelled") }
        } catch (e: CancellationException) {
            caught = e
        }

        assertNotNull(caught)
        assertEquals("Generation cancelled", caught?.message)
        assertEquals(0, unloadCount)
        assertEquals(1, attempts.size)
        assertEquals(AcceleratorType.VULKAN_GPU, attempts.single().accelerator)
    }
}
