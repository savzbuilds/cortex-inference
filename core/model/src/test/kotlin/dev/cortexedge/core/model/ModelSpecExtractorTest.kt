package dev.cortexedge.core.model

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class ModelSpecExtractorTest {

    @Test
    fun extractsParametersQuantTypeAndQuantizationCleanly() {
        val lfm = ModelSpecExtractor.extract("LFM3 1.7B QAD Q4 0", "Q4_0")
        assertEquals("LFM3", lfm.cleanTitle)
        assertEquals("1.7B", lfm.parameters)
        assertEquals("QAD", lfm.quantType)
        assertEquals("Q4_0", lfm.quantization)

        val uncensored = ModelSpecExtractor.extract("LFM3 1.7B Uncensored AD Q6 K", "Q6_K")
        assertEquals("LFM3 Uncensored", uncensored.cleanTitle)
        assertEquals("1.7B", uncensored.parameters)
        assertEquals("AD", uncensored.quantType)
        assertEquals("Q6_K", uncensored.quantization)

        val audio = ModelSpecExtractor.extract("LFM3 Audio 2B Q4 K M", "Q4_K_M")
        assertEquals("LFM3 Audio", audio.cleanTitle)
        assertEquals("2B", audio.parameters)
        assertEquals("K", audio.quantType)
        assertEquals("Q4_K_M", audio.quantization)

        val minico = ModelSpecExtractor.extract("Minico M2 1.7B Q8 0", "Q8_0")
        assertEquals("Minico M2", minico.cleanTitle)
        assertEquals("1.7B", minico.parameters)
        assertEquals(null, minico.quantType)
        assertEquals("Q8_0", minico.quantization)

        val qwen4 = ModelSpecExtractor.extract("Qwen4 35B A3B UD IQ1 S", "GGUF")
        assertEquals("Qwen4", qwen4.cleanTitle)
        assertEquals("35B-A3B", qwen4.parameters)
        assertEquals("UD", qwen4.quantType)
        assertEquals("IQ1_S", qwen4.quantization)

        val draft = ModelSpecExtractor.extract("LFM3-1.7B-DFlash2-Q4_K_M.gguf")
        assertEquals("LFM3 DFlash2", draft.cleanTitle)
        assertEquals("1.7B", draft.parameters)
        assertEquals("K", draft.quantType)
        assertEquals("Q4_K_M", draft.quantization)
    }

    @Test
    fun extractsFromParenthesizedDisplayNameWithFallbackPath() {
        val summary = ModelSpecExtractor.extract(
            "LFM3-VL-2B-GGUF (Q4_0)",
            fallbackPath = "/tmp/937838656_LFM3-VL-2B-QAD-Q4_0.gguf",
        )
        assertEquals("LFM3 VL GGUF", summary.cleanTitle)
        assertEquals("2B", summary.parameters)
        assertEquals("QAD", summary.quantType)
        assertEquals("Q4_0", summary.quantization)
    }

    @Test
    fun badgesPreserveSemanticOrder() {
        val summary = ModelSpecExtractor.extract("Qwen4 35B A3B UD IQ1 S", "GGUF")
        assertEquals(
            listOf(
                ModelSpecBadge(ModelBadgeKind.PARAMETERS, "35B-A3B"),
                ModelSpecBadge(ModelBadgeKind.QUANT_TYPE, "UD"),
                ModelSpecBadge(ModelBadgeKind.QUANTIZATION, "IQ1_S"),
            ),
            summary.badges,
        )
    }
}
