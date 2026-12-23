package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.AppResult
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.MemoryPressureLevel
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.ThermalState
import kotlinx.coroutines.flow.StateFlow

data class ActiveModelLease(
    val bundle: ModelBundle,
    val backend: InferenceBackend,
    val plan: AccelerationPlan,
)

/**
 * Process-wide model residency coordinator.
 *
 * Enforces:
 * 1. Single heavyweight local engine / single GPU owner at any time (no Adreno VRAM contention
 *    between llama.cpp and LiteRT-LM).
 * 2. Ref-counted leases so Chat UI, Live Voice, and Local Ktor API Server cannot unload a model
 *    out from under another consumer.
 * 3. Remote backends bypass local heavyweight memory locks (enabling hybrid PC + phone voice mode).
 * 4. Coordinated KV-cache eviction and model unloading under `onTrimMemory` / thermal pressure.
 */
interface ModelLeaseManager {
    val activeLocalModelId: StateFlow<String?>
    val activeGpuOwner: StateFlow<EngineType?>
    val memoryPressure: StateFlow<MemoryPressureLevel>
    val thermalState: StateFlow<ThermalState>

    /**
     * Runtime tuning knobs applied to every lease decision (accelerator preference, thread
     * counts, context size, NPU opt-in). The auto-optimizer rewrites it after probe runs;
     * Settings reads and writes it. Kept on the SPI so features and the optimizer depend on
     * the contract, not on a concrete lease manager.
     */
    var runtimeTuningPolicy: RuntimeTuningPolicy

    suspend fun <T> withModelLease(
        bundle: ModelBundle,
        hardware: HardwareProfile,
        preferredAccelerator: AcceleratorType? = null,
        contextTokens: Int = 4096,
        block: suspend (ActiveModelLease) -> T,
    ): AppResult<T>

    fun backendSupportsNativeAudioIn(bundle: ModelBundle): Boolean = false

    fun backendSupportsNativeAudioOut(bundle: ModelBundle): Boolean = false

    suspend fun onMemoryPressure(level: MemoryPressureLevel)

    suspend fun onThermalStateChanged(state: ThermalState, headroom: Float = 0f)

    suspend fun unloadLocalModels()
}
