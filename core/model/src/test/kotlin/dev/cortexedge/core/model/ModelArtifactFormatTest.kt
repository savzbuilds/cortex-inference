package dev.cortexedge.core.model

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * The artifact classifier is the single gate between "a file exists on the Hub / on disk" and
 * "this engine can execute it", so the MediaPipe Web `.task` rejection and the LiteRT-LM label
 * fallback are pinned here as well as at the Hub-client boundary.
 */
class ModelArtifactFormatTest {

    @Test
    fun `web task is a MediaPipe kind with no local engine`() {
        assertEquals(
            ModelArtifactFormat.ArtifactKind.MEDIAPIPE_WEB_TASK,
            ModelArtifactFormat.kindOf("gemma-4-E4B-it-web.task"),
        )
        assertNull(ModelArtifactFormat.engineTypeFor("gemma-4-E4B-it-web.task"))
        assertFalse(ModelArtifactFormat.isAndroidLitertLm("gemma-4-E4B-it-web.task"))
        assertTrue(ModelArtifactFormat.isMediaPipeWebTask("gemma-4-E4B-it-web.task"))
    }

    @Test
    fun `litertlm maps to LiteRT-LM and its own label`() {
        assertEquals(ModelArtifactFormat.ArtifactKind.LITERT_LM, ModelArtifactFormat.kindOf("a/b/c.litertlm"))
        assertEquals(EngineType.LITERT_LM, ModelArtifactFormat.engineTypeFor("c.litertlm"))
        assertEquals("LiteRT-LM", ModelArtifactFormat.fallbackLabel("c.litertlm"))
    }

    @Test
    fun `gguf maps to llama cpp and keeps the GGUF fallback`() {
        assertEquals(ModelArtifactFormat.ArtifactKind.GGUF, ModelArtifactFormat.kindOf("c.gguf"))
        assertEquals(EngineType.LLAMA_CPP, ModelArtifactFormat.engineTypeFor("c.gguf"))
        assertEquals("GGUF", ModelArtifactFormat.fallbackLabel("c.gguf"))
    }

    @Test
    fun `extension matching is case insensitive and path tolerant`() {
        assertTrue(ModelArtifactFormat.isAndroidLitertLm("GEMMA.LiteRtLm"))
        assertTrue(ModelArtifactFormat.isGguf("/data/models/model.GGUF"))
        assertTrue(ModelArtifactFormat.isMediaPipeWebTask("MODEL.TASK"))
    }

    @Test
    fun `unknown extensions are unsupported`() {
        assertEquals(ModelArtifactFormat.ArtifactKind.UNSUPPORTED, ModelArtifactFormat.kindOf("README.md"))
        assertNull(ModelArtifactFormat.engineTypeFor("weights.bin"))
        assertEquals(ModelArtifactFormat.ArtifactKind.UNSUPPORTED, ModelArtifactFormat.kindOf("noextension"))
    }

    @Test
    fun `runnable check rejects a task bundle stored under LiteRT-LM`() {
        val taskBundle = ModelBundle(
            id = "disk:gemma-web",
            displayName = "gemma web",
            engineType = EngineType.LITERT_LM,
            primaryWeightPath = "/data/models/gemma-4-E4B-it-web.task",
            primarySizeBytes = 1L,
        )
        val litertBundle = taskBundle.copy(
            id = "disk:gemma",
            primaryWeightPath = "/data/models/gemma-4-E4B-it.litertlm",
        )

        assertFalse(ModelArtifactFormat.isRunnableOn(taskBundle, EngineType.LITERT_LM))
        assertTrue(ModelArtifactFormat.isRunnableOn(litertBundle, EngineType.LITERT_LM))
        assertFalse(ModelArtifactFormat.isRunnableOn(litertBundle, EngineType.LLAMA_CPP))
    }
}