package dev.cortexedge.core.inference.llama

import dev.cortexedge.core.common.DispatcherProvider
import dev.cortexedge.core.inference.api.BackendLoadConfig
import dev.cortexedge.core.inference.api.LoraAdapterSpec
import dev.cortexedge.core.inference.api.ModelProfilePresets
import dev.cortexedge.core.inference.api.SpeculativeDecodingMode
import dev.cortexedge.core.inference.api.SpeculativeDraftPreset
import dev.cortexedge.core.model.AcceleratorType
import kotlinx.coroutines.Dispatchers
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File

class LlamaCppBackendDraftSelectionTest {

    @TempDir
    lateinit var tempDir: File

    private val backend = LlamaCppBackend(
        dispatchers = object : DispatcherProvider {
            override val main = Dispatchers.Unconfined
            override val default = Dispatchers.Unconfined
            override val io = Dispatchers.Unconfined
            override val inference = Dispatchers.Unconfined
        },
    )

    @Test
    fun offModeNeverAutoPairsOrUsesExplicitDraft() {
        val target = File(tempDir, "LFM3-1.7B-QAD-Q4_0.gguf").apply { writeBytes(byteArrayOf(1)) }
        val draft = File(tempDir, "LFM3-1.7B-DFlash2-Q4_K_M.gguf").apply { writeBytes(byteArrayOf(2)) }
        val cfg = BackendLoadConfig(
            accelerator = AcceleratorType.ARM_CPU,
            speculativeMode = SpeculativeDecodingMode.OFF,
            draftModelPath = draft.absolutePath,
            speculativeMaxDraftTokens = 8,
        )

        assertNull(backend.resolveDraftModelPath(target, cfg))
        assertEquals(0, backend.resolveSpeculativeMaxDraftTokens(null, 8))
    }

    @Test
    fun manualModeUsesExplicitDraftAndNeverFallsBackToAutoPair() {
        val target = File(tempDir, "LFM3-1.7B-QAD-Q4_0.gguf").apply { writeBytes(byteArrayOf(1)) }
        val siblingDraft = File(tempDir, "LFM3-1.7B-DFlash2-Q4_K_M.gguf").apply { writeBytes(byteArrayOf(2)) }
        val missing = File(tempDir, "missing-draft.gguf")

        val withMissing = BackendLoadConfig(
            accelerator = AcceleratorType.ARM_CPU,
            speculativeMode = SpeculativeDecodingMode.MANUAL,
            draftModelPath = missing.absolutePath,
        )
        assertNull(backend.resolveDraftModelPath(target, withMissing))

        val withBlank = BackendLoadConfig(
            accelerator = AcceleratorType.ARM_CPU,
            speculativeMode = SpeculativeDecodingMode.MANUAL,
            draftModelPath = "   ",
        )
        assertNull(backend.resolveDraftModelPath(target, withBlank))

        val withExplicit = BackendLoadConfig(
            accelerator = AcceleratorType.ARM_CPU,
            speculativeMode = SpeculativeDecodingMode.MANUAL,
            draftModelPath = siblingDraft.absolutePath,
        )
        assertEquals(siblingDraft.absolutePath, backend.resolveDraftModelPath(target, withExplicit))
    }

    @Test
    fun autoModePairsMatchingSiblingDraft() {
        val target = File(tempDir, "LFM3-1.7B-QAD-Q4_0.gguf").apply { writeBytes(byteArrayOf(1)) }
        val draft = File(tempDir, "LFM3-1.7B-DFlash2-Q4_K_M.gguf").apply { writeBytes(byteArrayOf(2)) }
        val cfg = BackendLoadConfig(
            accelerator = AcceleratorType.ARM_CPU,
            speculativeMode = SpeculativeDecodingMode.AUTO,
            draftModelPath = null,
        )

        assertEquals(draft.absolutePath, backend.resolveDraftModelPath(target, cfg))
    }

    @Test
    fun maxDraftTokensDefaultsAndClampsToPresetBounds() {
        assertEquals(
            SpeculativeDraftPreset.DEFAULT_MAX_DRAFT_TOKENS,
            backend.resolveSpeculativeMaxDraftTokens("/tmp/d.gguf", 0),
        )
        assertEquals(
            SpeculativeDraftPreset.MIN_MAX_DRAFT_TOKENS,
            backend.resolveSpeculativeMaxDraftTokens("/tmp/d.gguf", 1),
        )
        assertEquals(
            SpeculativeDraftPreset.MAX_MAX_DRAFT_TOKENS,
            backend.resolveSpeculativeMaxDraftTokens("/tmp/d.gguf", 99),
        )
        assertEquals(6, backend.resolveSpeculativeMaxDraftTokens("/tmp/d.gguf", 6))
    }

    @Test
    fun enableMtpResolvesAndClampsDraftTokensWithoutExternalDraftPath() {
        val target = File(tempDir, "LFM3-1.7B-QAD-Q4_0.gguf").apply { writeBytes(byteArrayOf(1)) }
        val draft = File(tempDir, "LFM3-1.7B-DFlash2-Q4_K_M.gguf").apply { writeBytes(byteArrayOf(2)) }
        val cfgWithEnableMtpTrueAndAutoAndDraft = BackendLoadConfig(
            accelerator = AcceleratorType.ARM_CPU,
            speculativeMode = SpeculativeDecodingMode.AUTO,
            draftModelPath = draft.absolutePath,
            enableMtp = true,
        )

        assertNull(backend.resolveDraftModelPath(target, cfgWithEnableMtpTrueAndAutoAndDraft))
        assertEquals(
            ModelProfilePresets.QWEN4_MTP_MAX_DRAFT_TOKENS,
            backend.resolveSpeculativeMaxDraftTokens(null, 0, enableMtp = true),
        )
        assertEquals(1, backend.resolveSpeculativeMaxDraftTokens(null, 1, enableMtp = true))
        assertEquals(2, backend.resolveSpeculativeMaxDraftTokens(null, 2, enableMtp = true))
        assertEquals(
            LlamaCppBackend.MAX_MTP_DRAFT_TOKENS,
            backend.resolveSpeculativeMaxDraftTokens(null, 99, enableMtp = true),
        )
        assertEquals(0, backend.resolveSpeculativeMaxDraftTokens(null, 2, enableMtp = false))
    }

    @Test
    fun loraAdaptersFilterUnreadableAndClampScales() {
        val valid = File(tempDir, "style-lora-f16.gguf").apply { writeBytes(byteArrayOf(3)) }
        val missing = File(tempDir, "missing-lora.gguf")
        val cfg = BackendLoadConfig(
            accelerator = AcceleratorType.ARM_CPU,
            loraAdapters = listOf(
                LoraAdapterSpec(valid.absolutePath, scale = 5.0f),
                LoraAdapterSpec(missing.absolutePath, scale = 1.0f),
                LoraAdapterSpec("   ", scale = 1.0f),
            ),
        )
        val resolved = backend.resolveLoraAdapters(cfg)
        assertEquals(1, resolved.size)
        assertEquals(valid.absolutePath, resolved.single().path)
        assertEquals(LoraAdapterSpec.MAX_SCALE, resolved.single().scale)
    }
}
