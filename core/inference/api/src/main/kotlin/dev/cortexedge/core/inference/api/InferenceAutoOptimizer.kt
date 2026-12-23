package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.ChatMessage
import dev.cortexedge.core.model.ChatRole
import dev.cortexedge.core.model.ContentPart
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.KvCacheQuantization
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.ThermalState
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/**
 * Verdict for a single auto tune probe.
 */
enum class TrialVerdict {
    BASELINE,
    ACCEPTED,
    REJECTED,
    FAILED,
}

/**
 * One measured candidate during an auto tune run.
 */
data class AutoTuneTrial(
    val stepIndex: Int,
    val leverName: String,
    val policy: RuntimeTuningPolicy,
    val medianDecodeTps: Double,
    val medianPrefillTps: Double,
    val medianTtftMs: Double,
    val percentOfCeiling: Double,
    val verdict: TrialVerdict,
    val reason: String,
)

/**
 * Final summary of an auto tune run.
 */
data class AutoTuneResult(
    val modelId: String,
    val theoreticalCeilingTokSec: Double,
    val baselinePolicy: RuntimeTuningPolicy,
    val bestPolicy: RuntimeTuningPolicy,
    val baselineDecodeTps: Double,
    val bestDecodeTps: Double,
    val bestPrefillTps: Double,
    val bestTtftMs: Double,
    val improvementPercent: Double,
    val percentOfCeiling: Double,
    val trials: List<AutoTuneTrial>,
)

/**
 * Progress stream for [InferenceAutoOptimizer.optimize].
 */
sealed interface AutoTuneProgress {
    data class Running(
        val currentStep: Int,
        val totalSteps: Int,
        val currentLeverName: String,
        val theoreticalCeilingTokSec: Double,
        val completedTrials: List<AutoTuneTrial>,
        val bestSoFar: RuntimeTuningPolicy,
    ) : AutoTuneProgress

    data class Completed(val result: AutoTuneResult) : AutoTuneProgress
    data class Failed(val message: String) : AutoTuneProgress
}

/**
 * One click hill climbing tuner for llama.cpp runtime levers.
 *
 * The optimizer first measures a practical memory bandwidth ceiling for the bundle,
 * then probes a fixed list of single lever mutations against the current best policy.
 * Each probe is scored with a decode weighted objective and only accepted on a clean
 * win above a two percent noise floor, so the run converges instead of thrashing.
 */
class InferenceAutoOptimizer(
    private val leaseManager: ModelLeaseManager,
    private val samplesPerCandidate: Int = 3,
    private val maxProbeTokens: Int = 24,
) {

    /**
     * Estimates the practical decode ceiling in tokens per second from the memory
     * bandwidth bound of the device plus a conservative KV cache read cost.
     */
    fun estimatePracticalDecodeCeilingTokSec(
        bundle: ModelBundle,
        hardware: HardwareProfile,
        contextTokens: Int,
    ): Double {
        val bandwidthBytesPerSec = when {
            hardware.socModel.contains("SM8650", ignoreCase = true) ||
                hardware.memory.totalDeviceBytes >= 10L * 1024 * 1024 * 1024 -> 50.0e9
            hardware.memory.totalDeviceBytes >= 7L * 1024 * 1024 * 1024 -> 36.0e9
            else -> 24.0e9
        }
        val weightBytes = bundle.primarySizeBytes.coerceAtLeast(512L * 1024 * 1024).toDouble()
        val kvBytes = contextTokens.coerceAtLeast(512).toDouble() * 32_768.0
        return (bandwidthBytesPerSec / (weightBytes + kvBytes)).coerceIn(2.0, 250.0)
    }

    /**
     * Runs the hill climb and emits progress for each lever probe.
     */
    fun optimize(
        bundle: ModelBundle,
        hardware: HardwareProfile,
        initialPolicy: RuntimeTuningPolicy = leaseManager.runtimeTuningPolicy,
    ): Flow<AutoTuneProgress> = flow {
        val ceiling = estimatePracticalDecodeCeilingTokSec(bundle, hardware, initialPolicy.contextTokens)

        val allowed = ModelProfilePresets.allowedAcceleratorsFor(bundle)
        val supported = bundle.capabilities.supportedAccelerators
        fun canProbe(type: AcceleratorType, hwAvailable: Boolean): Boolean =
            hwAvailable && (supported.isEmpty() || type in supported) && (allowed == null || type in allowed)

        val baseLevers: List<(RuntimeTuningPolicy) -> Pair<String, RuntimeTuningPolicy>?> = listOf(
            { best ->
                val candidate = best.copy(decodeThreadsOverride = 4, prefillThreadsOverride = 4)
                if (candidate == best) null else "Threads: 4 Prime+Perf" to candidate
            },
            { best ->
                val candidate = best.copy(decodeThreadsOverride = 5, prefillThreadsOverride = 5)
                if (candidate == best) null else "Threads: 5 Prime+Perf" to candidate
            },
            { best ->
                val candidate = best.copy(decodeThreadsOverride = 6, prefillThreadsOverride = 6)
                if (candidate == best) null else "Threads: 6 Prime+Perf" to candidate
            },
            { best ->
                val candidate = best.copy(flashAttention = !best.flashAttention)
                if (candidate == best) null else "Flash Attention: toggle" to candidate
            },
            { best ->
                val candidate = best.copy(kvCacheQuantOverride = KvCacheQuantization.FP16)
                if (candidate == best) null else "KV Cache: FP16" to candidate
            },
            { best ->
                val candidate = best.copy(kvCacheQuantOverride = KvCacheQuantization.Q8_0)
                if (candidate == best) null else "KV Cache: Q8_0" to candidate
            },
            { best ->
                val candidate = best.copy(kvCacheQuantOverride = KvCacheQuantization.Q4_0)
                if (candidate == best) null else "KV Cache: Q4_0" to candidate
            },
            { best ->
                val candidate = best.copy(batchSize = 512, ubatchSize = 256)
                if (candidate == best) null else "Batch 512 / uBatch 256" to candidate
            },
            { best ->
                val candidate = best.copy(batchSize = 256, ubatchSize = 128)
                if (candidate == best) null else "Batch 256 / uBatch 128" to candidate
            },
            { best ->
                val candidate = best.copy(batchSize = 1024, ubatchSize = 512)
                if (candidate == best) null else "Batch 1024 / uBatch 512" to candidate
            },
            { best ->
                val memoryAllowsMmap = hardware.memory.effectiveHeadroomBytes > bundle.primarySizeBytes * 1.4
                if (!memoryAllowsMmap && best.useMmap) {
                    null
                } else {
                    val candidate = best.copy(useMmap = !best.useMmap)
                    if (candidate == best) null else "Memory Map: toggle" to candidate
                }
            },
            { best ->
                if (!initialPolicy.allowHexagonNpu || !canProbe(AcceleratorType.HEXAGON_NPU, hardware.hasHexagonNpu) ||
                    best.preferredAccelerator == AcceleratorType.HEXAGON_NPU
                ) {
                    null
                } else {
                    "Backend: Hexagon NPU" to best.copy(
                        preferredAccelerator = AcceleratorType.HEXAGON_NPU,
                        gpuLayersOverride = -1,
                    )
                }
            },
            { best ->
                if (!canProbe(AcceleratorType.ADRENO_OPENCL, hardware.hasAdrenoOpenCl) ||
                    best.preferredAccelerator == AcceleratorType.ADRENO_OPENCL
                ) {
                    null
                } else {
                    "Backend: Adreno OpenCL" to best.copy(
                        preferredAccelerator = AcceleratorType.ADRENO_OPENCL,
                        gpuLayersOverride = -1,
                    )
                }
            },
            { best ->
                if (!canProbe(AcceleratorType.VULKAN_GPU, hardware.hasVulkan) ||
                    best.preferredAccelerator == AcceleratorType.VULKAN_GPU
                ) {
                    null
                } else {
                    "Backend: Vulkan GPU" to best.copy(
                        preferredAccelerator = AcceleratorType.VULKAN_GPU,
                        gpuLayersOverride = -1,
                    )
                }
            },
            { best ->
                if (best.preferredAccelerator == AcceleratorType.ARM_CPU) {
                    null
                } else {
                    "Backend: ARMv9 CPU" to best.copy(
                        preferredAccelerator = AcceleratorType.ARM_CPU,
                        gpuLayersOverride = 0,
                    )
                }
            },
        )
        // Hybrid GPU/RAM MoE splits, active-expert GPU caches and large-dense partial GPU
        // splits. Generated from GGUF MoE metadata + live headroom, so dense and small
        // bundles contribute no extra probes at all.
        val moeLevers: List<(RuntimeTuningPolicy) -> Pair<String, RuntimeTuningPolicy>?> =
            if (allowed != null && AcceleratorType.VULKAN_GPU !in allowed) {
                emptyList()
            } else {
                MoEHybridCandidates.levers(bundle, hardware).map { lever ->
                    { best -> lever.apply(best)?.let { candidate -> lever.name to candidate } }
                }
            }
        val levers: List<(RuntimeTuningPolicy) -> Pair<String, RuntimeTuningPolicy>?> =
            baseLevers + moeLevers

        val trials = mutableListOf<AutoTuneTrial>()

        // Baseline probe. Without a trustworthy baseline the climb has no reference point.
        val baseline = evaluateCandidate(initialPolicy, bundle, hardware)
        if (baseline.verdict == TrialVerdict.FAILED) {
            leaseManager.runtimeTuningPolicy = initialPolicy
            emit(AutoTuneProgress.Failed(baseline.reason.ifBlank { "Baseline probe failed" }))
            return@flow
        }

        var bestPolicy = initialPolicy
        var bestDecode = baseline.medianDecodeTps
        var bestPrefill = baseline.medianPrefillTps
        var bestTtft = baseline.medianTtftMs
        var bestScore = score(bestDecode, bestPrefill, bestTtft)
        trials += baseline.copy(
            stepIndex = 0,
            leverName = "Baseline",
            percentOfCeiling = percentOfCeiling(ceiling, baseline.medianDecodeTps),
            verdict = TrialVerdict.BASELINE,
            reason = "Reference run",
        )

        val totalSteps = levers.size
        levers.forEachIndexed { index, lever ->
            val derived = runCatching { lever(bestPolicy) }.getOrNull()
            val leverName = derived?.first ?: "Lever ${index + 1}"
            val candidatePolicy = derived?.second

            emit(
                AutoTuneProgress.Running(
                    currentStep = index + 1,
                    totalSteps = totalSteps,
                    currentLeverName = leverName,
                    theoreticalCeilingTokSec = ceiling,
                    completedTrials = trials.toList(),
                    bestSoFar = bestPolicy,
                )
            )

            if (candidatePolicy == null || candidatePolicy == bestPolicy) {
                trials += AutoTuneTrial(
                    stepIndex = index + 1,
                    leverName = leverName,
                    policy = bestPolicy,
                    medianDecodeTps = bestDecode,
                    medianPrefillTps = bestPrefill,
                    medianTtftMs = bestTtft,
                    percentOfCeiling = percentOfCeiling(ceiling, bestDecode),
                    verdict = TrialVerdict.REJECTED,
                    reason = "No change to evaluate",
                )
                return@forEachIndexed
            }

            val candidate = evaluateCandidate(candidatePolicy, bundle, hardware)
            val candidateScore = score(
                candidate.medianDecodeTps,
                candidate.medianPrefillTps,
                candidate.medianTtftMs,
            )
            val decodeDeltaPercent = if (bestDecode > 0.0) {
                ((candidate.medianDecodeTps - bestDecode) / bestDecode) * 100.0
            } else {
                0.0
            }

            val accepted = when {
                candidate.verdict == TrialVerdict.FAILED -> false
                candidate.medianDecodeTps < bestDecode * 0.97 -> false
                candidate.medianDecodeTps >= bestDecode * 1.02 || candidateScore >= bestScore * 1.02 -> true
                else -> false
            }

            if (accepted) {
                bestPolicy = candidatePolicy
                bestDecode = candidate.medianDecodeTps
                bestPrefill = candidate.medianPrefillTps
                bestTtft = candidate.medianTtftMs
                bestScore = candidateScore
                trials += AutoTuneTrial(
                    stepIndex = index + 1,
                    leverName = leverName,
                    policy = candidatePolicy,
                    medianDecodeTps = candidate.medianDecodeTps,
                    medianPrefillTps = candidate.medianPrefillTps,
                    medianTtftMs = candidate.medianTtftMs,
                    percentOfCeiling = percentOfCeiling(ceiling, candidate.medianDecodeTps),
                    verdict = TrialVerdict.ACCEPTED,
                    reason = String.format(java.util.Locale.US, "%+.1f%% decode tok/s", decodeDeltaPercent),
                )
            } else {
                val reason = when {
                    candidate.verdict == TrialVerdict.FAILED ->
                        candidate.reason.ifBlank { "Probe failed" }
                    candidate.medianDecodeTps < bestDecode * 0.97 -> "Decode regressed >3%"
                    else -> "Within 2% noise floor"
                }
                trials += AutoTuneTrial(
                    stepIndex = index + 1,
                    leverName = leverName,
                    policy = candidatePolicy,
                    medianDecodeTps = candidate.medianDecodeTps,
                    medianPrefillTps = candidate.medianPrefillTps,
                    medianTtftMs = candidate.medianTtftMs,
                    percentOfCeiling = percentOfCeiling(ceiling, candidate.medianDecodeTps),
                    verdict = if (candidate.verdict == TrialVerdict.FAILED) TrialVerdict.FAILED else TrialVerdict.REJECTED,
                    reason = reason,
                )
            }
        }

        leaseManager.runtimeTuningPolicy = bestPolicy

        val improvementPercent = if (baseline.medianDecodeTps > 0.0) {
            ((bestDecode - baseline.medianDecodeTps) / baseline.medianDecodeTps) * 100.0
        } else {
            0.0
        }

        emit(
            AutoTuneProgress.Completed(
                AutoTuneResult(
                    modelId = bundle.id,
                    theoreticalCeilingTokSec = ceiling,
                    baselinePolicy = initialPolicy,
                    bestPolicy = bestPolicy,
                    baselineDecodeTps = baseline.medianDecodeTps,
                    bestDecodeTps = bestDecode,
                    bestPrefillTps = bestPrefill,
                    bestTtftMs = bestTtft,
                    improvementPercent = improvementPercent,
                    percentOfCeiling = percentOfCeiling(ceiling, bestDecode),
                    trials = trials.toList(),
                )
            )
        )
    }

    private fun percentOfCeiling(ceiling: Double, decodeTps: Double): Double =
        if (ceiling <= 0.0) 0.0 else ((decodeTps / ceiling) * 100.0).coerceIn(0.0, 999.0)

    private fun score(decodeTps: Double, prefillTps: Double, ttftMs: Double): Double =
        0.70 * decodeTps + 0.20 * (prefillTps / 10.0) + 0.10 * (1000.0 / ttftMs.coerceAtLeast(10.0))

    private suspend fun evaluateCandidate(
        policy: RuntimeTuningPolicy,
        bundle: ModelBundle,
        hardware: HardwareProfile,
    ): AutoTuneTrial {
        leaseManager.runtimeTuningPolicy = policy

        val prompt = ChatMessage(
            id = "autotune-probe",
            role = ChatRole.USER,
            parts = listOf(
                ContentPart.Text(
                    "Summarize why mobile LLM decode is memory bandwidth bound in two concise sentences.",
                ),
            ),
        )

        val samples = mutableListOf<Triple<Double, Double, Double>>()
        var failureReason: String? = null

        val leaseOutcome = leaseManager.withModelLease(
            bundle = bundle,
            hardware = hardware,
            preferredAccelerator = policy.preferredAccelerator,
            contextTokens = policy.contextTokens,
        ) { lease ->
            // Warmup pass so first-token page faults do not skew measured samples.
            val warmupReq = GenerationRequest(
                messages = listOf(prompt),
                maxNewTokens = 8,
                temperature = 0f,
            )
            lease.backend.generate(warmupReq).collect { }

            val probeReq = GenerationRequest(
                messages = listOf(prompt),
                maxNewTokens = maxProbeTokens.coerceAtLeast(8),
                temperature = 0f,
            )
            repeat(samplesPerCandidate.coerceAtLeast(1)) {
                val textBuf = StringBuilder()
                var telemetry: GenerationTelemetry? = null
                var genErr: String? = null
                lease.backend.generate(probeReq).collect { event ->
                    when (event) {
                        is GenerationEvent.Token -> textBuf.append(event.text)
                        is GenerationEvent.ThinkingToken -> textBuf.append(event.text)
                        is GenerationEvent.Completed -> telemetry = event.telemetry
                        is GenerationEvent.Failed -> genErr = event.error.message
                        is GenerationEvent.ToolCallDetected -> Unit
                        is GenerationEvent.AudioPcm -> Unit
                    }
                }
                val text = textBuf.toString()
                val t = telemetry
                when {
                    genErr != null -> failureReason = genErr
                    text.isBlank() -> failureReason = "Empty generation output"
                    isDegenerate(text) -> failureReason = "Degenerate generation output"
                    t == null || t.decodeTokensPerSec <= 0.0 -> failureReason = "Missing decode throughput sample"
                    else -> samples += Triple(t.decodeTokensPerSec, t.prefillTokensPerSec, t.ttftMs)
                }
            }
        }

        if (leaseOutcome is AppResult.Failure) {
            failureReason = leaseOutcome.error.message
        }

        val thermalGuard = leaseManager.thermalState.value >= ThermalState.SEVERE
        if (samples.isEmpty()) {
            return AutoTuneTrial(
                stepIndex = -1,
                leverName = "probe",
                policy = policy,
                medianDecodeTps = 0.0,
                medianPrefillTps = 0.0,
                medianTtftMs = 0.0,
                percentOfCeiling = 0.0,
                verdict = TrialVerdict.FAILED,
                reason = failureReason ?: "No valid samples",
            )
        }

        val decodeMedian = median(samples.map { it.first })
        val prefillMedian = median(samples.map { it.second })
        val ttftMedian = median(samples.map { it.third })

        return AutoTuneTrial(
            stepIndex = -1,
            leverName = "probe",
            policy = policy,
            medianDecodeTps = decodeMedian,
            medianPrefillTps = prefillMedian,
            medianTtftMs = ttftMedian,
            percentOfCeiling = 0.0,
            verdict = if (thermalGuard) TrialVerdict.FAILED else TrialVerdict.ACCEPTED,
            reason = if (thermalGuard) "Thermal guardrail triggered" else "ok",
        )
    }

    private fun isDegenerate(text: String): Boolean {
        val trimmed = text.trim()
        if (trimmed.length < 12) return false
        val counts = HashMap<Char, Int>()
        for (ch in trimmed) {
            counts[ch] = (counts[ch] ?: 0) + 1
        }
        val worst = counts.values.maxOrNull() ?: 0
        return worst.toDouble() / trimmed.length.toDouble() > 0.85
    }

    private fun median(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        val sorted = values.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[mid] else (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}