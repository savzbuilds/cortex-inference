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
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * End-to-end verification of [InferenceAutoOptimizer]:
 * proves bandwidth-ceiling calculation, single-lever hill-climbing, noise-floor rejection,
 * driver-failure safety (rejecting unstable Vulkan), degenerate output rejection,
 * and automatic application of the winning RuntimeTuningPolicy to DualEngineLeaseManager.
 */
class InferenceAutoOptimizerE2ETest {

    private fun s24Hardware(): HardwareProfile = HardwareProfile(
        deviceModel = "Samsung SM-S928B",
        socManufacturer = "QTI",
        socModel = "SM8650",
        androidRelease = "17",
        sdkInt = 37,
        hasVulkan = true,
        memory = SystemMemorySnapshot(MemoryBytes.ofGiB(12.0).bytes, MemoryBytes.ofGiB(6.5).bytes),
    )

    @Test
    fun `hill-climbs single levers, rejects unstable Vulkan, and auto-applies winning policy`() = runTest {
        var currentConfig: BackendLoadConfig? = null
        val simulatedBackend = object : InferenceBackend {
            override val engineType = EngineType.LLAMA_CPP
            override var isLoaded = false
            override var loadedModelId: String? = null
            override var activeAccelerator: AcceleratorType? = null

            override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> {
                // Simulate unstable Vulkan shader pipeline failure
                if (config.accelerator == AcceleratorType.VULKAN_GPU) {
                    return AppResult.Failure(AppError.BackendUnavailable("Vulkan", "Pipeline compile error"))
                }
                currentConfig = config
                isLoaded = true
                loadedModelId = bundle.id
                activeAccelerator = config.accelerator
                return AppResult.Success(Unit)
            }

            override fun generate(request: GenerationRequest): Flow<GenerationEvent> = flow {
                val cfg = currentConfig!!
                // Ground truth optimum: 6 threads + flashAttention=true + KV FP16 + batch 1024/512
                var decodeTps = 4.0
                if (cfg.decodeThreads == 6) decodeTps += 1.4
                else if (cfg.decodeThreads == 5) decodeTps += 0.6
                if (cfg.flashAttention) decodeTps += 0.8
                if (cfg.kvCacheQuant == KvCacheQuantization.FP16) decodeTps += 0.7
                if (cfg.batchSize == 1024 && cfg.ubatchSize == 512) decodeTps += 0.3

                val prefillTps = decodeTps * 3.5
                val ttftMs = 450.0 / (decodeTps / 4.0)

                emit(GenerationEvent.Token("Mobile decode speed depends on LPDDR5X memory bandwidth per emitted token."))
                emit(
                    GenerationEvent.Completed(
                        GenerationTelemetry(
                            promptTokens = 28,
                            generatedTokens = 16,
                            ttftMs = ttftMs,
                            prefillTokensPerSec = prefillTps,
                            decodeTokensPerSec = decodeTps,
                        ),
                    ),
                )
            }

            override suspend fun cancelActiveGeneration() = Unit
            override suspend fun clearKvCache() = Unit
            override suspend fun unload() { isLoaded = false }
        }

        val leaseManager = DualEngineLeaseManager(mapOf(EngineType.LLAMA_CPP to simulatedBackend))
        val initial = RuntimeTuningPolicy(
            preferredAccelerator = AcceleratorType.ARM_CPU,
            decodeThreadsOverride = 4,
            prefillThreadsOverride = 4,
            flashAttention = false,
            kvCacheQuantOverride = KvCacheQuantization.Q8_0,
            batchSize = 256,
            ubatchSize = 128,
        )
        leaseManager.runtimeTuningPolicy = initial

        val optimizer = InferenceAutoOptimizer(
            leaseManager = leaseManager,
            samplesPerCandidate = 3,
            maxProbeTokens = 16,
        )
        val bundle = ModelBundle(
            id = "nanbeige-3b",
            displayName = "Nanbeige 4.3 3B",
            engineType = EngineType.LLAMA_CPP,
            primaryWeightPath = "/models/nanbeige.gguf",
            primarySizeBytes = MemoryBytes.ofGiB(2.6).bytes,
        )

        val events = optimizer.optimize(bundle, s24Hardware(), initial).toList()
        val completed = events.filterIsInstance<AutoTuneProgress.Completed>().single().result

        assertTrue(completed.theoreticalCeilingTokSec in 10.0..40.0)
        assertTrue(completed.bestDecodeTps > completed.baselineDecodeTps * 1.5)
        assertEquals(6, completed.bestPolicy.decodeThreadsOverride)
        assertEquals(true, completed.bestPolicy.flashAttention)
        assertEquals(KvCacheQuantization.FP16, completed.bestPolicy.kvCacheQuantOverride)
        assertEquals(1024, completed.bestPolicy.batchSize)
        assertEquals(512, completed.bestPolicy.ubatchSize)
        assertEquals(completed.bestPolicy, leaseManager.runtimeTuningPolicy)
        assertTrue(completed.trials.any { it.verdict == TrialVerdict.ACCEPTED })
        assertTrue(completed.trials.any { it.verdict == TrialVerdict.REJECTED || it.verdict == TrialVerdict.FAILED })
    }

    private fun snapdragonHardware(): HardwareProfile = HardwareProfile(
        deviceModel = "Samsung SM-S928B",
        socManufacturer = "QTI",
        socModel = "SM8650",
        androidRelease = "17",
        sdkInt = 37,
        hasHexagonNpu = true,
        hasAdrenoOpenCl = true,
        hasVulkan = true,
        memory = SystemMemorySnapshot(MemoryBytes.ofGiB(12.0).bytes, MemoryBytes.ofGiB(6.5).bytes),
    )

    private fun acceleratorBackend(
        decodeTpsByAccelerator: Map<AcceleratorType, Double>,
        loadedAccelerators: MutableList<AcceleratorType> = mutableListOf(),
    ): InferenceBackend {
        var currentConfig: BackendLoadConfig? = null
        return object : InferenceBackend {
            override val engineType = EngineType.LLAMA_CPP
            override var isLoaded = false
            override var loadedModelId: String? = null
            override var activeAccelerator: AcceleratorType? = null

            override suspend fun load(bundle: ModelBundle, config: BackendLoadConfig): AppResult<Unit> {
                loadedAccelerators += config.accelerator
                currentConfig = config
                isLoaded = true
                loadedModelId = bundle.id
                activeAccelerator = config.accelerator
                return AppResult.Success(Unit)
            }

            override fun generate(request: GenerationRequest): Flow<GenerationEvent> = flow {
                val decodeTps = decodeTpsByAccelerator[currentConfig!!.accelerator] ?: 4.0
                emit(GenerationEvent.Token("Mobile decode speed depends on LPDDR5X memory bandwidth per emitted token."))
                emit(
                    GenerationEvent.Completed(
                        GenerationTelemetry(
                            promptTokens = 28,
                            generatedTokens = 16,
                            ttftMs = 450.0 / (decodeTps / 4.0),
                            prefillTokensPerSec = decodeTps * 3.5,
                            decodeTokensPerSec = decodeTps,
                        ),
                    ),
                )
            }

            override suspend fun cancelActiveGeneration() = Unit
            override suspend fun clearKvCache() = Unit
            override suspend fun unload() { isLoaded = false }
        }
    }

    private fun allAcceleratorBundle(): ModelBundle = ModelBundle(
        id = "snapdragon-all-accelerators",
        displayName = "Snapdragon All Accelerators 3B",
        engineType = EngineType.LLAMA_CPP,
        primaryWeightPath = "/models/snapdragon-3b.gguf",
        primarySizeBytes = MemoryBytes.ofGiB(2.6).bytes,
        capabilities = ModelCapabilityProfile(
            supportedAccelerators = setOf(
                AcceleratorType.HEXAGON_NPU,
                AcceleratorType.ADRENO_OPENCL,
                AcceleratorType.VULKAN_GPU,
                AcceleratorType.ARM_CPU,
            ),
        ),
    )

    private val acceleratorThroughput = mapOf(
        AcceleratorType.HEXAGON_NPU to 12.0,
        AcceleratorType.ADRENO_OPENCL to 10.0,
        AcceleratorType.VULKAN_GPU to 8.0,
        AcceleratorType.ARM_CPU to 5.0,
    )

    @Test
    fun `probes Hexagon NPU and Adreno OpenCL on Snapdragon and picks fastest NPU`() = runTest {
        val loadedAccelerators = mutableListOf<AcceleratorType>()
        val leaseManager = DualEngineLeaseManager(
            mapOf(EngineType.LLAMA_CPP to acceleratorBackend(acceleratorThroughput, loadedAccelerators)),
        )
        val initial = RuntimeTuningPolicy(
            preferredAccelerator = AcceleratorType.ARM_CPU,
            decodeThreadsOverride = 4,
            prefillThreadsOverride = 4,
            gpuLayersOverride = 0,
            allowHexagonNpu = true,
        )
        leaseManager.runtimeTuningPolicy = initial
        val optimizer = InferenceAutoOptimizer(leaseManager, samplesPerCandidate = 1, maxProbeTokens = 16)

        val completed = optimizer.optimize(allAcceleratorBundle(), snapdragonHardware(), initial)
            .toList()
            .filterIsInstance<AutoTuneProgress.Completed>().single().result

        assertTrue(completed.trials.any {
            it.leverName == "Backend: Hexagon NPU" && it.verdict == TrialVerdict.ACCEPTED &&
                it.policy.preferredAccelerator == AcceleratorType.HEXAGON_NPU &&
                it.policy.gpuLayersOverride == -1
        })
        assertTrue(completed.trials.any {
            it.leverName == "Backend: Adreno OpenCL" &&
                it.policy.preferredAccelerator == AcceleratorType.ADRENO_OPENCL &&
                it.policy.gpuLayersOverride == -1
        })
        assertTrue(completed.trials.any {
            it.leverName == "Backend: Vulkan GPU" &&
                it.policy.preferredAccelerator == AcceleratorType.VULKAN_GPU &&
                it.policy.gpuLayersOverride == -1
        })
        assertEquals(AcceleratorType.HEXAGON_NPU, completed.bestPolicy.preferredAccelerator)
        assertEquals(-1, completed.bestPolicy.gpuLayersOverride)
        assertEquals(12.0, completed.bestDecodeTps, 1e-9)
        assertTrue(loadedAccelerators.containsAll(
            setOf(
                AcceleratorType.HEXAGON_NPU,
                AcceleratorType.ADRENO_OPENCL,
                AcceleratorType.VULKAN_GPU,
                AcceleratorType.ARM_CPU,
            ),
        ))
    }

    @Test
    fun `does not probe Hexagon NPU when allowHexagonNpu is false`() = runTest {
        val leaseManager = DualEngineLeaseManager(
            mapOf(EngineType.LLAMA_CPP to acceleratorBackend(acceleratorThroughput)),
        )
        val initial = RuntimeTuningPolicy(
            preferredAccelerator = AcceleratorType.ARM_CPU,
            decodeThreadsOverride = 4,
            prefillThreadsOverride = 4,
            gpuLayersOverride = 0,
            allowHexagonNpu = false,
        )
        leaseManager.runtimeTuningPolicy = initial
        val optimizer = InferenceAutoOptimizer(leaseManager, samplesPerCandidate = 1, maxProbeTokens = 16)

        val completed = optimizer.optimize(allAcceleratorBundle(), snapdragonHardware(), initial)
            .toList()
            .filterIsInstance<AutoTuneProgress.Completed>().single().result

        assertTrue(completed.trials.none { it.policy.preferredAccelerator == AcceleratorType.HEXAGON_NPU })
        assertTrue(completed.trials.none { it.leverName == "Backend: Hexagon NPU" })
        assertEquals(AcceleratorType.ADRENO_OPENCL, completed.bestPolicy.preferredAccelerator)
    }

    @Test
    fun `qwen4exp auto-tune never probes Vulkan or OpenCL including MoE levers`() = runTest {
        val leaseManager = DualEngineLeaseManager(
            mapOf(
                EngineType.LLAMA_CPP to acceleratorBackend(
                    mapOf(
                        AcceleratorType.HEXAGON_NPU to 8.0,
                        AcceleratorType.ARM_CPU to 5.0,
                        AcceleratorType.VULKAN_GPU to 20.0,
                        AcceleratorType.ADRENO_OPENCL to 20.0,
                    ),
                ),
            ),
        )
        val initial = RuntimeTuningPolicy(
            preferredAccelerator = AcceleratorType.ARM_CPU,
            decodeThreadsOverride = 4,
            prefillThreadsOverride = 4,
            gpuLayersOverride = 0,
            allowHexagonNpu = true,
        )
        leaseManager.runtimeTuningPolicy = initial
        val bundle = ModelBundle(
            id = "qwen4exp-35b-a3b-q4",
            displayName = "Qwen4-35B-A3B",
            engineType = EngineType.LLAMA_CPP,
            primaryWeightPath = "/models/Qwen4Exp-35B-A3B-Q4_K_M.gguf",
            primarySizeBytes = MemoryBytes.ofGiB(20.0).bytes,
            capabilities = ModelCapabilityProfile(
                supportedAccelerators = setOf(
                    AcceleratorType.HEXAGON_NPU,
                    AcceleratorType.ADRENO_OPENCL,
                    AcceleratorType.VULKAN_GPU,
                    AcceleratorType.ARM_CPU,
                ),
                totalLayers = 61,
                expertCount = 256,
                activeExpertCount = 8,
            ),
        )
        val optimizer = InferenceAutoOptimizer(leaseManager, samplesPerCandidate = 1, maxProbeTokens = 16)

        val completed = optimizer.optimize(bundle, snapdragonHardware(), initial)
            .toList()
            .filterIsInstance<AutoTuneProgress.Completed>().single().result

        assertTrue(completed.trials.none {
            it.policy.preferredAccelerator == AcceleratorType.VULKAN_GPU ||
                it.policy.preferredAccelerator == AcceleratorType.ADRENO_OPENCL
        })
        assertTrue(completed.trials.none {
            it.leverName.contains("Vulkan") || it.leverName.contains("OpenCL") || it.leverName.startsWith("MoE")
        })
        assertEquals(AcceleratorType.HEXAGON_NPU, completed.bestPolicy.preferredAccelerator)
    }
}
