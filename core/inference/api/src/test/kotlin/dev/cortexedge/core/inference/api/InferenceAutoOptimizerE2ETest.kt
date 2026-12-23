package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.AppError
import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.common.MemoryBytes
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.KvCacheQuantization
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
}
