package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.ThermalState

data class AccelerationPlan(
    val primary: AcceleratorType,
    val fallbacks: List<AcceleratorType>,
    val prefillThreads: Int,
    val decodeThreads: Int,
    val recommendedGpuLayers: Int,
    val kvCacheQuant: KvCacheQuantization,
    val rationale: String,
)

/**
 * Pure policy engine that selects the optimal Snapdragon 8 Gen 3 / fallback acceleration tier:
 * - Tier 1: Qualcomm Hexagon NPU (fastest prefill & lowest power)
 * - Tier 2: Adreno 750 GPU (LiteRT ML Drift GPU or llama.cpp OpenCL/Vulkan)
 * - Tier 3: ARMv9 CPU (5 Prime+Perf threads on S24 Ultra, never scheduling onto A520 E-cores)
 *
 * Dynamically scales thread count under thermal pressure (from `ThermalState` + `thermalHeadroom`).
 */
class AccelerationRouter {

    fun route(
        bundle: ModelBundle,
        hardware: HardwareProfile,
        preferredAccelerator: AcceleratorType? = null,
        localBackend: LocalInferenceBackend = LocalInferenceBackend.CORTEX_INFERENCE,
        preferredKvQuant: KvCacheQuantization = KvCacheQuantization.Q8_0,
    ): AccelerationPlan {
        if (bundle.engineType == EngineType.OPENAI_REMOTE) {
            return AccelerationPlan(
                primary = AcceleratorType.REMOTE,
                fallbacks = emptyList(),
                prefillThreads = 1,
                decodeThreads = 1,
                recommendedGpuLayers = 0,
                kvCacheQuant = preferredKvQuant,
                rationale = "Remote OpenAI-compatible backend bypasses local accelerator locks.",
            )
        }

        val candidates = buildOrderedCandidates(bundle, hardware, preferredAccelerator, localBackend)
        val primary = candidates.firstOrNull() ?: AcceleratorType.ARM_CPU
        val fallbacks = candidates.drop(1)

        val (prefillThreads, decodeThreads) = computeThreadBudget(hardware)
        val gpuLayers = when (primary) {
            AcceleratorType.ADRENO_OPENCL, AcceleratorType.VULKAN_GPU, AcceleratorType.HEXAGON_NPU -> -1
            else -> 0
        }

        val kvQuant = if (hardware.memory.effectiveHeadroomBytes < 4L * 1024 * 1024 * 1024) {
            KvCacheQuantization.Q4_0
        } else {
            preferredKvQuant
        }

        val rationale = buildString {
            append("Selected ${primary.name} for ${bundle.engineType.name} on ${hardware.socModel.ifBlank { hardware.deviceModel }}")
            append(" (prefill=$prefillThreads, decode=$decodeThreads, kv=${kvQuant.label}, thermal=${hardware.thermalState.label})")
        }

        return AccelerationPlan(
            primary = primary,
            fallbacks = fallbacks,
            prefillThreads = prefillThreads,
            decodeThreads = decodeThreads,
            recommendedGpuLayers = gpuLayers,
            kvCacheQuant = kvQuant,
            rationale = rationale,
        )
    }

    private fun buildOrderedCandidates(
        bundle: ModelBundle,
        hardware: HardwareProfile,
        preferred: AcceleratorType?,
        localBackend: LocalInferenceBackend = LocalInferenceBackend.CORTEX_INFERENCE,
    ): List<AcceleratorType> {
        val supported = bundle.capabilities.supportedAccelerators
        val ordered = mutableListOf<AcceleratorType>()

        fun addIfEligible(type: AcceleratorType, hardwareAvailable: Boolean) {
            if (hardwareAvailable && (supported.isEmpty() || type in supported) && type !in ordered) {
                ordered += type
            }
        }

        if (preferred != null && preferred != AcceleratorType.REMOTE) {
            val available = when (preferred) {
                AcceleratorType.HEXAGON_NPU -> hardware.hasHexagonNpu
                AcceleratorType.ADRENO_OPENCL -> hardware.hasAdrenoOpenCl
                AcceleratorType.VULKAN_GPU -> hardware.hasVulkan
                AcceleratorType.LITERT_GPU -> hardware.hasAdrenoOpenCl || hardware.hasVulkan
                AcceleratorType.ARM_CPU -> true
                AcceleratorType.REMOTE -> false
            }
            addIfEligible(preferred, available)
        }

        when (bundle.engineType) {
            EngineType.LITERT_LM -> {
                // Tier 1: Qualcomm Hexagon NPU
                addIfEligible(AcceleratorType.HEXAGON_NPU, hardware.hasHexagonNpu)
                // Tier 2: LiteRT ML Drift GPU
                addIfEligible(AcceleratorType.LITERT_GPU, hardware.hasAdrenoOpenCl || hardware.hasVulkan)
                // Tier 3: ARMv9 CPU
                ordered += AcceleratorType.ARM_CPU
            }
            EngineType.LLAMA_CPP -> {
                if (localBackend == LocalInferenceBackend.CORTEX_INFERENCE) {
                    // Tier 1: Hexagon NPU (if bundle explicitly supports ggml-hexagon)
                    if (AcceleratorType.HEXAGON_NPU in supported) {
                        addIfEligible(AcceleratorType.HEXAGON_NPU, hardware.hasHexagonNpu)
                    }
                }
                // Tier 2: Adreno OpenCL preferred on Snapdragon, then Vulkan. Under
                // LLAMA_CPP the Hexagon NPU is not auto-selected: it is only added first
                // by the explicit `preferred` block above when the user overrides to it.
                addIfEligible(AcceleratorType.ADRENO_OPENCL, hardware.hasAdrenoOpenCl)
                addIfEligible(AcceleratorType.VULKAN_GPU, hardware.hasVulkan)
                // Tier 3: ARMv9 CPU
                ordered += AcceleratorType.ARM_CPU
            }
            EngineType.OPENAI_REMOTE -> ordered += AcceleratorType.REMOTE
        }

        return ordered.distinct()
    }

    private fun computeThreadBudget(hardware: HardwareProfile): Pair<Int, Int> {
        // S24 Ultra Snapdragon 8 Gen 3 topology: 1x X4 + 3x A720@3.15 + 2x A720@2.96 + 2x A520
        // Exclude A520 efficiency cores to prevent ggml thread barrier stalls; default to 5 threads.
        val primeAndPerf = hardware.primeAndPerformanceCoreIds.size.takeIf { it > 0 } ?: 6
        val perfOnly = hardware.performanceOnlyCoreIds.size.takeIf { it > 0 } ?: 5

        val basePrefill = primeAndPerf.coerceIn(2, 5)
        val baseDecode = perfOnly.coerceIn(2, 5)

        val thermalFactor = when {
            hardware.thermalState >= ThermalState.SEVERE || hardware.thermalHeadroom >= 0.90f -> 0.5f
            hardware.thermalState == ThermalState.MODERATE || hardware.thermalHeadroom >= 0.75f -> 0.75f
            else -> 1.0f
        }

        val scaledPrefill = (basePrefill * thermalFactor).toInt().coerceAtLeast(2)
        val scaledDecode = (baseDecode * thermalFactor).toInt().coerceAtLeast(2)
        return scaledPrefill to scaledDecode
    }
}
