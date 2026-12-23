package dev.cortexedge.core.inference.api

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class MoeCachePresetTest {

    @Test
    fun `OPTIONS_MIB lists every preset smallest first, sorted with no duplicates`() {
        assertEquals(listOf(0, 64, 128, 256, 512, 1024), MoeCachePreset.OPTIONS_MIB)
        assertEquals(MoeCachePreset.OPTIONS_MIB.sorted(), MoeCachePreset.OPTIONS_MIB)
        assertEquals(MoeCachePreset.OPTIONS_MIB.size, MoeCachePreset.OPTIONS_MIB.toSet().size)
    }

    @Test
    fun `tiny presets have the expected sizes`() {
        assertEquals(64, MoeCachePreset.MINIMAL_MIB)
        assertEquals(128, MoeCachePreset.COMPACT_MIB)
    }

    @Test
    fun `candidate generator does not probe the tiny presets`() {
        assertEquals(
            listOf(0, 256, 512),
            MoEHybridCandidates.activeExpertCachePresetsMib(2L * 1024 * 1024 * 1024),
        )
        assertTrue(
            MoEHybridCandidates.activeExpertCachePresetsMib(2L * 1024 * 1024 * 1024)
                .none { it == MoeCachePreset.MINIMAL_MIB || it == MoeCachePreset.COMPACT_MIB },
        )
    }
}
