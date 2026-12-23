package dev.cortexedge.core.model

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ModelThinkingPreferenceMapCodecTest {

    @Test
    fun `round-trips a map of preferences`() {
        val prefs = mapOf(
            "disk:alpha" to ModelThinkingPreference(enabled = true, effort = "high"),
            "disk:beta" to ModelThinkingPreference(enabled = false, effort = null),
        )

        val decoded = ModelThinkingPreferenceMapCodec.decode(
            ModelThinkingPreferenceMapCodec.encode(prefs),
        )

        assertEquals(prefs, decoded)
    }

    @Test
    fun `decode degrades to empty map on missing blank or corrupt input`() {
        assertTrue(ModelThinkingPreferenceMapCodec.decode(null).isEmpty())
        assertTrue(ModelThinkingPreferenceMapCodec.decode("").isEmpty())
        assertTrue(ModelThinkingPreferenceMapCodec.decode("   ").isEmpty())
        assertTrue(ModelThinkingPreferenceMapCodec.decode("{not json").isEmpty())
        assertTrue(ModelThinkingPreferenceMapCodec.decode("""{"version":1,"prefs":42}""").isEmpty())
    }

    @Test
    fun `normalize trims ids and drops blanks keeping insertion order`() {
        val normalized = ModelThinkingPreferenceMapCodec.normalize(
            linkedMapOf(
                " b " to ModelThinkingPreference(),
                "" to ModelThinkingPreference(),
                "a" to ModelThinkingPreference(effort = "low"),
            ),
        )

        assertEquals(listOf("b", "a"), normalized.keys.toList())
        assertEquals(ModelThinkingPreference(effort = "low"), normalized["a"])
    }

    @Test
    fun `merge replaces only the target model and ignores blank ids`() {
        val existing = mapOf("a" to ModelThinkingPreference(effort = "low"))

        val merged = ModelThinkingPreferenceMapCodec.merge(
            existing,
            "b",
            ModelThinkingPreference(enabled = false),
        )

        assertEquals(
            mapOf(
                "a" to ModelThinkingPreference(effort = "low"),
                "b" to ModelThinkingPreference(enabled = false),
            ),
            merged,
        )
        assertEquals(existing, ModelThinkingPreferenceMapCodec.merge(existing, "  ", ModelThinkingPreference()))
    }

    @Test
    fun `defaults are enabled with no effort`() {
        val pref = ModelThinkingPreference()

        assertTrue(pref.enabled)
        assertNull(pref.effort)
    }
}