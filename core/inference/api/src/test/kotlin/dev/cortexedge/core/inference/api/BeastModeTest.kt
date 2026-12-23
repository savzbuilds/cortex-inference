package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.SystemMemorySnapshot
import dev.cortexedge.core.model.ThermalState
import kotlinx.coroutines.test.runTest
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test

class BeastModeTest {

    private fun snapshot(availableMiB: Long) = SystemMemorySnapshot(
        totalDeviceBytes = 16 * BeastModeDefaults.BYTES_PER_MIB,
        availableDeviceBytes = availableMiB * BeastModeDefaults.BYTES_PER_MIB,
    )

    private class FakeStrategy(override val tier: BeastModeTier) : BackgroundReclaimStrategy {
        var calls = 0
        var seenExcluded: Set<String>? = null
        override suspend fun reclaim(excludedPackages: Set<String>): Int {
            calls++
            seenExcluded = excludedPackages
            return 3
        }
    }

    private fun controller(
        snapshots: ArrayDeque<SystemMemorySnapshot>,
        strategy: BackgroundReclaimStrategy? = null,
        onClear: () -> Unit = {},
        unloadHooks: List<suspend () -> Boolean> = emptyList(),
        gcHint: () -> Unit = {},
        excluded: Set<String> = setOf("com.example.keep"),
    ) = DefaultBeastModeController(
        memorySnapshotProvider = { snapshots.removeFirst() },
        thermalStateProvider = { ThermalState.LIGHT },
        onClearInAppCaches = onClear,
        unloadHooks = unloadHooks,
        backgroundStrategies = listOfNotNull(strategy).associateBy { it.tier },
        excludedPackages = excluded,
        gcHint = gcHint,
    )

    @Test
    fun `activate ANDROID_BACKGROUND_API reclaims and reports accurately`() = runTest {
        var cachesCleared = false
        var gcHinted = false
        val strategy = FakeStrategy(BeastModeTier.ANDROID_BACKGROUND_API)
        val controller = controller(
            ArrayDeque(listOf(snapshot(100), snapshot(200))),
            strategy = strategy,
            onClear = { cachesCleared = true },
            unloadHooks = listOf({ true }, { false }, { true }),
            gcHint = { gcHinted = true },
        )
        val result = controller.activate(BeastModeTier.ANDROID_BACKGROUND_API)

        assertTrue(cachesCleared)
        assertTrue(gcHinted)
        assertEquals(2, result.unloadedEnginesCount)
        assertEquals(1, strategy.calls)
        assertEquals(setOf("com.example.keep"), strategy.seenExcluded)
        assertEquals(3, result.backgroundPackagesRequested)
        assertEquals(100 * BeastModeDefaults.BYTES_PER_MIB, result.reclaimedBytes)
        assertEquals(100L, result.reclaimedMiB)
    }

    @Test
    fun `activate IN_APP_ONLY skips background strategy`() = runTest {
        val strategy = FakeStrategy(BeastModeTier.ANDROID_BACKGROUND_API)
        val result = controller(ArrayDeque(listOf(snapshot(100), snapshot(100))), strategy = strategy)
            .activate(BeastModeTier.IN_APP_ONLY)

        assertEquals(0, strategy.calls)
        assertEquals(0, result.backgroundPackagesRequested)
    }

    @Test
    fun `negative memory delta clamps reclaimed values to zero`() = runTest {
        val result = controller(ArrayDeque(listOf(snapshot(200), snapshot(100))))
            .activate(BeastModeTier.ANDROID_BACKGROUND_API)

        assertEquals(0L, result.reclaimedBytes)
        assertEquals(0L, result.reclaimedMiB)
    }
}
