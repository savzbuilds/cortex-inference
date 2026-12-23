package dev.cortexedge.core.model

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Guards the conservative vision-name heuristics: text-only models such as
 * LFM3-1.7B must never pick up false positives from fragments like "vl" inside
 * "vllm", and projectors must only pair with their own model.
 */
class ModelCapabilityHeuristicsTest {

    @Test
    fun `standalone vl and vision tokens indicate vision`() {
        assertTrue(ModelCapabilityHeuristics.nameSuggestsVision("Qwen3-VL-8B-Q4_K_M.gguf"))
        assertTrue(ModelCapabilityHeuristics.nameSuggestsVision("gemma-3-4b-vision-it"))
        assertTrue(ModelCapabilityHeuristics.nameSuggestsVision("LFM3-VL-1.7B"))
        assertTrue(ModelCapabilityHeuristics.nameSuggestsVision("moondream-2b-vision-q4"))
    }

    @Test
    fun `text-only and serving-framework names never match`() {
        // The reported false-positive class: "vl" embedded in other words.
        assertFalse(ModelCapabilityHeuristics.nameSuggestsVision("vllm-cortex-quant"))
        assertFalse(ModelCapabilityHeuristics.nameSuggestsVision("LFM3-1.7B-Q4_K_M.gguf"))
        assertFalse(ModelCapabilityHeuristics.nameSuggestsVision("Nanbeige4.3-3B-Q4_K_M.gguf"))
        assertFalse(ModelCapabilityHeuristics.nameSuggestsVision("Cyber-Tiel-Coder-35B-A3B"))
        assertFalse(ModelCapabilityHeuristics.nameSuggestsVision("evaluation-harness-q4"))
        // Fused names like "llava"/"internvl" carry no standalone token; they are
        // covered by pipeline_tag / repo tags / paired projectors instead.
        assertFalse(ModelCapabilityHeuristics.nameSuggestsVision("llava-v1.6-mistral-7b"))
        assertFalse(ModelCapabilityHeuristics.nameSuggestsVision("InternVL2.5-8B"))
    }

    @Test
    fun `significant tokens drop quantization and projector noise`() {
        assertEquals(setOf("gemma", "vl"), ModelCapabilityHeuristics.significantTokens("gemma-vl-Q4_K_M"))
        assertEquals(setOf("gemma"), ModelCapabilityHeuristics.significantTokens("mmproj-gemma-f16"))
        assertEquals(emptySet<String>(), ModelCapabilityHeuristics.significantTokens("mmproj-BF16"))
        assertEquals(setOf("qwen3", "4b"), ModelCapabilityHeuristics.significantTokens("Qwen3-4B-IQ4_XS"))
    }

    @Test
    fun `projector pairs only with its own model stem`() {
        // Same-family quantized model + precision-suffixed projector.
        assertTrue(
            ModelCapabilityHeuristics.projectorsMatch(
                "gemma-vl-Q4_K_M",
                "mmproj-gemma-f16",
            ),
        )
        assertTrue(
            ModelCapabilityHeuristics.projectorsMatch(
                "Qwen2.5-VL-7B-Instruct-Q4_K_M",
                "mmproj-Qwen2.5-VL-7B-Instruct-BF16",
            ),
        )
        // Sibling variant with different parameter count must NOT pair.
        assertFalse(
            ModelCapabilityHeuristics.projectorsMatch(
                "Qwen3-4B-Q4_K_M",
                "mmproj-Qwen3-30B-f16",
            ),
        )
        // Text-only model must not inherit a vision projector from a sibling.
        assertFalse(
            ModelCapabilityHeuristics.projectorsMatch(
                "LFM3-1.7B-Q4_K_M",
                "mmproj-LFM3-VL-f16",
            ),
        )
        // Generic projector names carry no identity and never name-match.
        assertFalse(ModelCapabilityHeuristics.projectorsMatch("Nanbeige4.3-3B-Q4_K_M", "mmproj-BF16"))
    }
}