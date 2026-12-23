package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.AcceleratorType
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Test

class SpeculativeDecodingPolicyTest {

    private val json = Json { ignoreUnknownKeys = true }

    @Test
    fun defaultsAreAutoWithEightDraftTokens() {
        val policy = RuntimeTuningPolicy()
        assertEquals(SpeculativeDecodingMode.AUTO, policy.speculativeMode)
        assertNull(policy.speculativeDraftModelPath)
        assertEquals(SpeculativeDraftPreset.DEFAULT_MAX_DRAFT_TOKENS, policy.speculativeMaxDraftTokens)

        val loadCfg = BackendLoadConfig(accelerator = AcceleratorType.ARM_CPU)
        assertEquals(SpeculativeDecodingMode.AUTO, loadCfg.speculativeMode)
        assertNull(loadCfg.draftModelPath)
        assertEquals(0, loadCfg.speculativeMaxDraftTokens)
    }

    @Test
    fun jsonRoundtripPreservesManualDraftSelection() {
        val original = RuntimeTuningPolicy(
            speculativeMode = SpeculativeDecodingMode.MANUAL,
            speculativeDraftModelPath = "/models/LFM3-1.7B-DFlash2-Q4_K_M.gguf",
            speculativeMaxDraftTokens = 6,
        )
        val decoded = json.decodeFromString<RuntimeTuningPolicy>(json.encodeToString(original))
        assertEquals(SpeculativeDecodingMode.MANUAL, decoded.speculativeMode)
        assertEquals("/models/LFM3-1.7B-DFlash2-Q4_K_M.gguf", decoded.speculativeDraftModelPath)
        assertEquals(6, decoded.speculativeMaxDraftTokens)
    }

    @Test
    fun jsonRoundtripPreservesOffMode() {
        val original = RuntimeTuningPolicy(speculativeMode = SpeculativeDecodingMode.OFF)
        val decoded = json.decodeFromString<RuntimeTuningPolicy>(json.encodeToString(original))
        assertEquals(SpeculativeDecodingMode.OFF, decoded.speculativeMode)
    }

    @Test
    fun decodingEmptyObjectDefaultsSafely() {
        val decoded = json.decodeFromString<RuntimeTuningPolicy>("{}")
        assertEquals(SpeculativeDecodingMode.AUTO, decoded.speculativeMode)
        assertNull(decoded.speculativeDraftModelPath)
        assertEquals(SpeculativeDraftPreset.DEFAULT_MAX_DRAFT_TOKENS, decoded.speculativeMaxDraftTokens)
    }
}
