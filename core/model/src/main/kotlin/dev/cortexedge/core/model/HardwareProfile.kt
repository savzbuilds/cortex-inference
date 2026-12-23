package dev.cortexedge.core.model

import dev.cortexedge.core.common.MemoryBytes
import kotlinx.serialization.Serializable

@Serializable
enum class ThermalState(val severity: Int, val label: String) {
    NONE(0, "Nominal"),
    LIGHT(1, "Light"),
    MODERATE(2, "Moderate"),
    SEVERE(3, "Severe"),
    CRITICAL(4, "Critical"),
    EMERGENCY(5, "Emergency"),
}

@Serializable
enum class MemoryPressureLevel {
    NORMAL,
    MODERATE,
    LOW,
    CRITICAL,
}

@Serializable
enum class CpuCoreTier {
    PRIME,
    PERFORMANCE,
    EFFICIENCY,
}

@Serializable
data class CpuCoreSpec(
    val coreId: Int,
    val maxFreqKHz: Long,
    val tier: CpuCoreTier,
)

/**
 * Snapshot of Android memory facts including per-UID cgroup memory ceilings
 * (`/proc/self/cgroup` -> `memory.max`/`memory.high`) alongside `ActivityManager.MemoryInfo`.
 */
@Serializable
data class SystemMemorySnapshot(
    val totalDeviceBytes: Long,
    val availableDeviceBytes: Long,
    val cgroupLimitBytes: Long? = null,
    val currentProcessRssBytes: Long = 0L,
    val isLowMemory: Boolean = false,
) {
    /**
     * Conservative usable headroom: minimum of available device RAM and remaining UID cgroup budget.
     */
    val effectiveHeadroomBytes: Long
        get() {
            val cgroupRemaining = cgroupLimitBytes?.let { (it - currentProcessRssBytes).coerceAtLeast(0L) }
            return if (cgroupRemaining != null) {
                minOf(availableDeviceBytes, cgroupRemaining)
            } else {
                availableDeviceBytes
            }
        }

    val effectiveHeadroom: MemoryBytes get() = MemoryBytes(effectiveHeadroomBytes)
}

@Serializable
data class HardwareProfile(
    val deviceModel: String,
    val socManufacturer: String,
    val socModel: String,
    val androidRelease: String,
    val sdkInt: Int,
    val pageSizeBytes: Int = 16384,
    val hasHexagonNpu: Boolean = false,
    val hasAdrenoOpenCl: Boolean = false,
    val hasVulkan: Boolean = true,
    val hasDotProd: Boolean = true,
    val hasI8mm: Boolean = true,
    val cpuCores: List<CpuCoreSpec> = emptyList(),
    val memory: SystemMemorySnapshot,
    val thermalState: ThermalState = ThermalState.NONE,
    val thermalHeadroom: Float = 0f,
) {
    val isSnapdragon8Gen3Class: Boolean
        get() = socModel.contains("SM8650", ignoreCase = true) ||
            socModel.contains("8 Gen 3", ignoreCase = true)

    val primeAndPerformanceCoreIds: List<Int>
        get() = cpuCores
            .filter { it.tier == CpuCoreTier.PRIME || it.tier == CpuCoreTier.PERFORMANCE }
            .map { it.coreId }

    val performanceOnlyCoreIds: List<Int>
        get() = cpuCores
            .filter { it.tier == CpuCoreTier.PERFORMANCE }
            .map { it.coreId }
}
