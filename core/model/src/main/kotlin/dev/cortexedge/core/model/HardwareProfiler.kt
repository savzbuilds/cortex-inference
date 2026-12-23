package dev.cortexedge.core.model

/**
 * Hardware capability probe contract.
 *
 * The only implementation shipped today is `AndroidHardwareProfiler`
 * (:core:inference:orchestrator), which reads Android sysfs / PowerManager facts. Feature
 * modules depend on this interface alone, so the probe can be swapped (test fake, new platform
 * API, another OS) without touching any ViewModel or UI code.
 */
interface HardwareProfiler {

    /** Full device snapshot: SoC, CPU topology, memory headroom, thermal state. */
    fun snapshot(): HardwareProfile

    /**
     * Memory-only snapshot for callers that poll RAM frequently (fit badges, process guards).
     * Cheaper than [snapshot]: no sysfs CPU probing or thermal queries.
     */
    fun readMemorySnapshot(): SystemMemorySnapshot
}