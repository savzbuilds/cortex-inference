package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.AppError
import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.common.MemoryBytes
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.CpuCoreSpec
import dev.cortexedge.core.model.CpuCoreTier
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.MemoryPressureLevel
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.ModelCapabilityProfile
import dev.cortexedge.core.model.RamFitBadge
import dev.cortexedge.core.model.SystemMemorySnapshot
import dev.cortexedge.core.model.ThermalState
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.test.runTest
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class InferencePolicyTests {

    private fun s24UltraHardware(
        availableGiB: Double = 7.0,
        cgroupGiB: Double? = 6.5,
        thermalState: ThermalState = ThermalState.NONE,
        thermalHeadroom: Float = 0.2f,
    ): HardwareProfile = HardwareProfile(
        deviceModel = "Samsung SM-S928B",
        socManufacturer = "Qualcomm",
        socModel = "SM8650-AC",
        androidRelease = "17",
        sdkInt = 37,
        pageSizeBytes = 16384,
        hasHexagonNpu = true,
        hasAdrenoOpenCl = true,
        hasVulkan = true,
        cpuCores = listOf(
            CpuCoreSpec(0, 2_265_600, CpuCoreTier.EFFICIENCY),
            CpuCoreSpec(1, 2_265_600, CpuCoreTier.EFFICIENCY),
            CpuCoreSpec(2, 2_956_800, CpuCoreTier.PERFORMANCE),
            CpuCoreSpec(3, 2_956_800, CpuCoreTier.PERFORMANCE),
            CpuCoreSpec(4, 3_148_800, CpuCoreTier.PERFORMANCE),
            CpuCoreSpec(5, 3_148_800, CpuCoreTier.PERFORMANCE),
            CpuCoreSpec(6, 3_148_800, CpuCoreTier.PERFORMANCE),
            CpuCoreSpec(7, 3_398_400, CpuCoreTier.PRIME),
        ),
        memory = SystemMemorySnapshot(
            totalDeviceBytes = MemoryBytes.ofGiB(12.0).bytes,
            availableDeviceBytes = MemoryBytes.ofGiB(availableGiB).bytes,
            cgroupLimitBytes = cgroupGiB?.let { MemoryBytes.ofGiB(it).bytes },
            currentProcessRssBytes = MemoryBytes.ofMiB(256).bytes,
        ),
        thermalState = thermalState,
        thermalHeadroom = thermalHeadroom,
    )

    private fun ggufBundle(sizeGiB: Double = 4.2) = ModelBundle(
        id = "qwen4-7b-q4",
        displayName = "Qwen4 7B Q4_K_M",
        engineType = EngineType.LLAMA_CPP,
        primaryWeightPath = "/models/qwen4-7b.gguf",
        primarySizeBytes = MemoryBytes.ofGiB(sizeGiB).bytes,
        layerCount = 32,
        kvHeadCount = 8,
        headDim = 128,
        capabilities = ModelCapabilityProfile(
            supportsToolCalling = true,
            supportedAccelerators = setOf(
                AcceleratorType.ADRENO_OPENCL,
                AcceleratorType.VULKAN_GPU,
                AcceleratorType.ARM_CPU,
            ),
        ),
    )

    private fun litertBundle(sizeGiB: Double = 2.1) = ModelBundle(
        id = "gemma4-e2b",
        displayName = "Gemma 4 E2B",
        engineType = EngineType.LITERT_LM,
        primaryWeightPath = "/models/gemma4-e2b.litertlm",
        primarySizeBytes = MemoryBytes.ofGiB(sizeGiB).bytes,
        layerCount = 26,
        kvHeadCount = 4,
        headDim = 128,
        capabilities = ModelCapabilityProfile(
            supportsVision = true,
            supportsNativeAudioIn = true,
            supportsToolCalling = true,
            supportedAccelerators = setOf(
                AcceleratorType.HEXAGON_NPU,
                AcceleratorType.LITERT_GPU,
                AcceleratorType.ARM_CPU,
            ),
        ),
    )

    @Test
    fun `router prefers Hexagon NPU for LiteRT-LM and Adreno OpenCL for GGUF on S24 Ultra`() {
        val router = AccelerationRouter()
        val hw = s24UltraHardware()

        val litertPlan = router.route(litertBundle(), hw)
        assertEquals(AcceleratorType.HEXAGON_NPU, litertPlan.primary)
        assertEquals(listOf(AcceleratorType.LITERT_GPU, AcceleratorType.ARM_CPU), litertPlan.fallbacks)
        assertEquals(5, litertPlan.prefillThreads)
        assertEquals(5, litertPlan.decodeThreads)

        val llamaPlan = router.route(ggufBundle(), hw)
        assertEquals(AcceleratorType.ADRENO_OPENCL, llamaPlan.primary)
        assertEquals(listOf(AcceleratorType.VULKAN_GPU, AcceleratorType.ARM_CPU), llamaPlan.fallbacks)
        assertEquals(-1, llamaPlan.recommendedGpuLayers)
    }

    @Test
    fun `router scales down thread count under severe thermal headroom`() {
        val router = AccelerationRouter()
        val hotHw = s24UltraHardware(thermalState = ThermalState.SEVERE, thermalHeadroom = 0.95f)

        val plan = router.route(ggufBundle(), hotHw)
        assertTrue(plan.decodeThreads <= 3)
        assertTrue(plan.prefillThreads <= 3)
    }

    @Test
    fun `memory fit estimator respects UID cgroup ceiling over raw available RAM`() {
        val estimator = MemoryFitEstimator()
        // Device shows 7 GiB free, but UID cgroup ceiling caps remaining headroom to ~3.75 GiB
        val constrainedMemory = SystemMemorySnapshot(
            totalDeviceBytes = MemoryBytes.ofGiB(12.0).bytes,
            availableDeviceBytes = MemoryBytes.ofGiB(7.0).bytes,
            cgroupLimitBytes = MemoryBytes.ofGiB(4.0).bytes,
            currentProcessRssBytes = MemoryBytes.ofMiB(256).bytes,
        )

        val largeAssessment = estimator.estimate(ggufBundle(sizeGiB = 4.2), constrainedMemory, contextTokens = 4096)
        assertEquals(RamFitBadge.WONT_FIT, largeAssessment.badge)

        val compactAssessment = estimator.estimate(litertBundle(sizeGiB = 1.8), constrainedMemory, contextTokens = 4096)
        assertEquals(RamFitBadge.OPTIMAL, compactAssessment.badge)
    }

    @Test
    fun `dual engine lease manager evicts llama before loading litert and enforces single GPU owner`() = runTest {
        val llama = FakeBackend(EngineType.LLAMA_CPP)
        val litert = FakeBackend(EngineType.LITERT_LM)
        val manager = DualEngineLeaseManager(
            backends = mapOf(EngineType.LLAMA_CPP to llama, EngineType.LITERT_LM to litert),
        )
        val hw = s24UltraHardware()

        val r1 = manager.withModelLease(ggufBundle(), hw) { lease -> lease.plan.primary }
        assertTrue(r1 is AppResult.Success)
        assertEquals(EngineType.LLAMA_CPP, manager.activeGpuOwner.value)
        assertTrue(llama.isLoaded)

        // Switching to LiteRT-LM must unload llama.cpp first
        val r2 = manager.withModelLease(litertBundle(), hw) { lease -> lease.plan.primary }
        assertTrue(r2 is AppResult.Success)
        assertFalse(llama.isLoaded)
        assertTrue(litert.isLoaded)
        assertEquals("gemma4-e2b", manager.activeLocalModelId.value)
        // Hexagon NPU is primary, so GPU owner should be null
        assertNull(manager.activeGpuOwner.value)
    }

    @Test
    fun `lease manager falls back from GPU to CPU when GPU load fails`() = runTest {
        val flakyLlama = FakeBackend(
            engineType = EngineType.LLAMA_CPP,
            failingAccelerators = setOf(AcceleratorType.ADRENO_OPENCL, AcceleratorType.VULKAN_GPU),
        )
        val manager = DualEngineLeaseManager(backends = mapOf(EngineType.LLAMA_CPP to flakyLlama))

        val res = manager.withModelLease(ggufBundle(), s24UltraHardware()) { it.plan.primary }
        assertEquals(AppResult.Success(AcceleratorType.ARM_CPU), res)
    }

    @Test
    fun `memory pressure clears KV cache on LOW and unloads model on CRITICAL`() = runTest {
        val llama = FakeBackend(EngineType.LLAMA_CPP)
        val manager = DualEngineLeaseManager(backends = mapOf(EngineType.LLAMA_CPP to llama))

        manager.withModelLease(ggufBundle(), s24UltraHardware()) { Unit }
        assertTrue(llama.isLoaded)

        manager.onMemoryPressure(MemoryPressureLevel.LOW)
        assertEquals(1, llama.kvClearCount)
        assertTrue(llama.isLoaded)

        manager.onMemoryPressure(MemoryPressureLevel.CRITICAL)
        assertFalse(llama.isLoaded)
        assertNull(manager.activeLocalModelId.value)
    }

    private class FakeBackend(
        override val engineType: EngineType,
        private val failingAccelerators: Set<AcceleratorType> = emptySet(),
    ) : InferenceBackend {
        override var isLoaded: Boolean = false
        override var loadedModelId: String? = null
        override var activeAccelerator: AcceleratorType? = null
        var kvClearCount: Int = 0

        override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> {
            if (config.accelerator in failingAccelerators) {
                return AppResult.Failure(AppError.OutOfMemory("Simulated OOM on ${config.accelerator}"))
            }
            isLoaded = true
            loadedModelId = bundle.id
            activeAccelerator = config.accelerator
            return AppResult.Success(Unit)
        }

        override fun generate(request: GenerationRequest): Flow<GenerationEvent> = emptyFlow()
        override suspend fun cancelActiveGeneration() = Unit
        override suspend fun clearKvCache() { kvClearCount++ }
        override suspend fun unload() {
            isLoaded = false
            loadedModelId = null
            activeAccelerator = null
        }
    }
}
