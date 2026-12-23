package dev.cortexedge.core.model

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class DraftModelPairingTest {

    @Test
    fun `detects dflash draft by architecture and filename`() {
        assertTrue(DraftModelPairing.isDraftModel("LFM3-1.7B-DFlash2-Q4_K_M.gguf", "dflash"))
        assertTrue(DraftModelPairing.isDraftModel("model.gguf", "DFLASH"))
        assertTrue(DraftModelPairing.isDraftModel("LFM3-1.7B-DFlash2-Q4_K_M.gguf", null))
        assertTrue(DraftModelPairing.isDraftModel("some-draft-q4.gguf"))
        assertFalse(DraftModelPairing.isDraftModel("LFM3-1.7B-QAD-Q4_0.gguf", "lfm3"))
        assertFalse(DraftModelPairing.isDraftModel("qwen2.5-1.5b-instruct-q4_k_m.gguf", "qwen2"))
    }

    @Test
    fun `pairs LFM3 DFlash2 exclusively with matching plain LFM3 target`() {
        val candidates = listOf("LFM3-1.7B-DFlash2-Q4_K_M.gguf")

        assertEquals(
            "LFM3-1.7B-DFlash2-Q4_K_M.gguf",
            DraftModelPairing.findMatchingDraftName("LFM3-1.7B-QAD-Q4_0.gguf", candidates),
        )
        assertNull(DraftModelPairing.findMatchingDraftName("LFM3-1.7B-Uncensored-AD-Q6_K.gguf", candidates))
        assertNull(DraftModelPairing.findMatchingDraftName("LFM3-Audio-2B-Q4_K_M.gguf", candidates))
        assertNull(DraftModelPairing.findMatchingDraftName("qwen2.5-1.5b-instruct-q4_k_m.gguf", candidates))
    }

    @Test
    fun `pairs VL draft only with matching VL target`() {
        val candidates = listOf(
            "LFM3-1.7B-DFlash2-Q4_K_M.gguf",
            "LFM3-VL-2B-DFlash2-Q4_K_M.gguf",
        )

        assertEquals(
            "LFM3-VL-2B-DFlash2-Q4_K_M.gguf",
            DraftModelPairing.findMatchingDraftName("LFM3-VL-2B-Q4_0.gguf", candidates),
        )
        assertEquals(
            "LFM3-1.7B-DFlash2-Q4_K_M.gguf",
            DraftModelPairing.findMatchingDraftName("LFM3-1.7B-QAD-Q4_0.gguf", candidates),
        )
    }

    @Test
    fun `prefers candidate with more overlapping tokens including qad`() {
        val candidates = listOf(
            "LFM3-1.7B-DFlash2-Q4_K_M.gguf",
            "LFM3-1.7B-QAD-DFlash2-Q4_K_M.gguf",
        )

        assertEquals(
            "LFM3-1.7B-QAD-DFlash2-Q4_K_M.gguf",
            DraftModelPairing.findMatchingDraftName("LFM3-1.7B-QAD-Q4_0.gguf", candidates),
        )
    }
}
