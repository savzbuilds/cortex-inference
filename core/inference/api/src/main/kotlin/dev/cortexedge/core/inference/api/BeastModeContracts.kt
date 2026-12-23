package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.SystemMemorySnapshot
import dev.cortexedge.core.model.ThermalState

/** Aggressiveness tier for a Beast Mode activation. */
enum class BeastModeTier {
    /** Clear only caches and engines owned by this app. */
    IN_APP_ONLY,

    /** Also request reclamation of background packages via the platform API. */
    ANDROID_BACKGROUND_API,
}

/** Shared, retunable Beast Mode defaults. */
/** Implementations should use these instead of local magic values. */
object BeastModeDefaults {
    /** Bytes in one mebibyte (MiB). */
    const val BYTES_PER_MIB: Long = 1024L * 1024L
    /** Headroom below which a report should be treated as a warning. */
    const val MIN_HEADROOM_WARNING_MIB: Long = 2048L
    /** Background kill requests should exclude the host app itself. */
    const val SUGGESTED_KILL_EXCLUDE_SELF: Boolean = true
}

/** Immutable result of one Beast Mode activation. */
/** Byte counts bracket the reclamation work, so deltas are attributable. */
data class BeastModeReport(
    val tier: BeastModeTier,
    val beforeAvailableBytes: Long,
    val afterAvailableBytes: Long,
    val reclaimedBytes: Long,
    val clearedInAppCaches: Boolean,
    val unloadedEnginesCount: Int,
    val backgroundPackagesRequested: Int,
    val thermalState: ThermalState,
    val note: String? = null,
) {
    /** Reclaimed bytes in MiB, clamped to be non-negative. */
    val reclaimedMiB: Long
        get() = (reclaimedBytes.coerceAtLeast(0L)) / BeastModeDefaults.BYTES_PER_MIB
}

/** Platform-specific reclamation for a single [BeastModeTier]. */
interface BackgroundReclaimStrategy {
    /** The tier this strategy handles. */
    val tier: BeastModeTier
    /** Requests reclamation; returns the number of packages requested. */
    suspend fun reclaim(excludedPackages: Set<String> = emptySet()): Int
}

/** No-op strategy for tiers without background-package reclamation. */
object NoOpBackgroundReclaimStrategy : BackgroundReclaimStrategy {
    override val tier: BeastModeTier = BeastModeTier.IN_APP_ONLY
    override suspend fun reclaim(excludedPackages: Set<String>): Int = 0
}

/** Entry point for Beast Mode activations. */
interface BeastModeController {
    suspend fun activate(tier: BeastModeTier = BeastModeTier.ANDROID_BACKGROUND_API): BeastModeReport
}

/** Default, platform-agnostic [BeastModeController]. */
/** Measures memory, clears in-app state, unloads engines, delegates background reclamation, hints GC, and re-measures. */
class DefaultBeastModeController(
    private val memorySnapshotProvider: () -> SystemMemorySnapshot,
    private val thermalStateProvider: () -> ThermalState,
    private val onClearInAppCaches: suspend () -> Unit,
    private val unloadHooks: List<suspend () -> Boolean>,
    private val backgroundStrategies: Map<BeastModeTier, BackgroundReclaimStrategy>,
    private val excludedPackages: Set<String> = emptySet(),
    private val gcHint: () -> Unit = { System.gc() },
) : BeastModeController {
    override suspend fun activate(tier: BeastModeTier): BeastModeReport {
        val before = memorySnapshotProvider()
        onClearInAppCaches()
        val unloadedEnginesCount = unloadHooks.count { it() }
        val strategy = backgroundStrategies[tier] ?: NoOpBackgroundReclaimStrategy
        val backgroundPackagesRequested = strategy.reclaim(excludedPackages)
        gcHint()
        val after = memorySnapshotProvider()
        val reclaimedBytes =
            (after.availableDeviceBytes - before.availableDeviceBytes).coerceAtLeast(0L)
        return BeastModeReport(
            tier = tier,
            beforeAvailableBytes = before.availableDeviceBytes,
            afterAvailableBytes = after.availableDeviceBytes,
            reclaimedBytes = reclaimedBytes,
            clearedInAppCaches = true,
            unloadedEnginesCount = unloadedEnginesCount,
            backgroundPackagesRequested = backgroundPackagesRequested,
            thermalState = thermalStateProvider(),
        )
    }
}
