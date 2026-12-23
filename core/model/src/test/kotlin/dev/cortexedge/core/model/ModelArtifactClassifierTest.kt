package dev.cortexedge.core.model

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ModelArtifactClassifierTest {

    @Test
    fun classifiesProjectorsDraftsLorasAndBaseModels() {
        assertEquals(
            ModelArtifactRole.MULTIMODAL_PROJECTOR,
            ModelArtifactClassifier.classify("mmproj-LFM3-Audio-2B-Q8_0.gguf"),
        )
        assertEquals(
            ModelArtifactRole.SPECULATIVE_DRAFT,
            ModelArtifactClassifier.classify("LFM3-1.7B-DFlash2-Q4_K_M.gguf"),
        )
        assertEquals(
            ModelArtifactRole.SPECULATIVE_DRAFT,
            ModelArtifactClassifier.classify("mtp/model-mtp-Q8_0.gguf"),
        )
        assertEquals(
            ModelArtifactRole.SPECULATIVE_DRAFT,
            ModelArtifactClassifier.classify("some-model.gguf", architecture = "dflash"),
        )
        assertEquals(
            ModelArtifactRole.LORA_ADAPTER,
            ModelArtifactClassifier.classify("qwen2.5-1.5b-coding-lora-f16.gguf"),
        )
        assertEquals(
            ModelArtifactRole.LORA_ADAPTER,
            ModelArtifactClassifier.classify("gemma_adapter_q8_0.gguf"),
        )
        assertEquals(
            ModelArtifactRole.BASE_MODEL,
            ModelArtifactClassifier.classify("LFM3-1.7B-QAD-Q4_0.gguf", architecture = "lfm3"),
        )
    }

    @Test
    fun isLoraAdapterDetectsArchitectureAndNameMarkers() {
        assertTrue(ModelArtifactClassifier.isLoraAdapter("custom.gguf", architecture = "lora"))
        assertTrue(ModelArtifactClassifier.isLoraAdapter("dir/model_lora.gguf"))
        assertFalse(ModelArtifactClassifier.isLoraAdapter("lora-dir/base-model-Q4_K_M.gguf"))
        assertFalse(ModelArtifactClassifier.isLoraAdapter("LFM3-1.7B-QAD-Q4_0.gguf"))
    }
}
