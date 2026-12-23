package dev.cortexedge.core.model

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Test

class ModelDisplayFormatTest {

    @Test
    fun omitsQuantWhenAlreadyInDisplayName() {
        assertNull(ModelDisplayFormat.distinctQuantLabel("LFM3 1.7B QAD Q4 0", "Q4_0"))
        assertNull(ModelDisplayFormat.distinctQuantLabel("LFM3 Audio 2B Q4 K M", "Q4_K_M"))
        assertNull(ModelDisplayFormat.distinctQuantLabel("qwen2.5 1.5b instruct q4 k m", "Q4_K_M"))
        assertNull(ModelDisplayFormat.distinctQuantLabel("Minico M2 1.7B Q8 0", "Q8_0"))
        assertNull(ModelDisplayFormat.distinctQuantLabel("Qwen4 35B A3B UD IQ1 S", "GGUF"))
    }

    @Test
    fun keepsQuantWhenDistinctFromDisplayName() {
        assertEquals("INT4", ModelDisplayFormat.distinctQuantLabel("Gemma 3n E4B", "INT4"))
        assertEquals("Q4_K_M", ModelDisplayFormat.distinctQuantLabel("Custom Model", "Q4_K_M"))
        assertEquals("GGUF", ModelDisplayFormat.distinctQuantLabel("Custom Model", "GGUF"))
    }

    @Test
    fun buildsCompactSubtitleWithoutRedundancy() {
        assertEquals(
            "1001 MiB",
            ModelDisplayFormat.metaSubtitle("LFM3 1.7B QAD Q4 0", "Q4_0", "1001 MiB"),
        )
        assertEquals(
            "LLAMA_CPP · 1,31 GiB",
            ModelDisplayFormat.metaSubtitle("LFM3 Audio 2B Q4 K M", "Q4_K_M", "1,31 GiB", "LLAMA_CPP"),
        )
        assertEquals(
            "LITERT_LM · INT4 · 2,10 GiB",
            ModelDisplayFormat.metaSubtitle("Gemma 3n E4B", "INT4", "2,10 GiB", "LITERT_LM"),
        )
    }
}
