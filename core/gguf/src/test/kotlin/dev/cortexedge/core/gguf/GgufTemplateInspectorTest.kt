package dev.cortexedge.core.gguf

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class GgufTemplateInspectorTest {

    /**
     * Minico-M2-style template: references `reasoning_effort` and quotes a graded subset of
     * effort literals (deliberately out of canonical order and with mixed quote styles).
     */
    @Test
    fun `graded effort template exposes quoted levels in canonical order`() {
        val template = """
            {% if reasoning_effort is defined and reasoning_effort in ["low", "high", "max"] %}
                {{- '<|thinking|>' if reasoning_effort == 'high' else '' }}
            {% endif %}
            {% set effort = reasoning_effort or "low" %}
        """.trimIndent()

        val caps = GgufTemplateInspector.inspect(template)

        assertTrue(caps.supportsThinking)
        // Canonical order: low < high < max, regardless of the order they appear in the template.
        assertEquals(listOf("low", "high", "max"), caps.reasoningEffortLevels)
    }

    /**
     * LFM3/Qwen3-style binary template: `enable_thinking` only, no effort ladder.
     */
    @Test
    fun `binary enable_thinking template supports thinking without effort levels`() {
        val template = """
            {% if enable_thinking %}{{- '<|think|>' }}{% endif %}
            {{- message.content }}
        """.trimIndent()

        val caps = GgufTemplateInspector.inspect(template)

        assertTrue(caps.supportsThinking)
        assertEquals(emptyList<String>(), caps.reasoningEffortLevels)
    }

    @Test
    fun `thinking tag template supports thinking without effort levels`() {
        val caps = GgufTemplateInspector.inspect("{{- '<think>' }}{{ message.content }}{{- '</think>' }}")

        assertTrue(caps.supportsThinking)
        assertEquals(emptyList<String>(), caps.reasoningEffortLevels)
    }

    @Test
    fun `reasoning_effort without quoted literals falls back to default levels`() {
        val caps = GgufTemplateInspector.inspect("{% if reasoning_effort %}{{ reasoning_effort }}{% endif %}")

        assertTrue(caps.supportsThinking)
        assertEquals(listOf("low", "medium", "high"), caps.reasoningEffortLevels)
    }

    @Test
    fun `plain non-thinking template reports no thinking support`() {
        val caps = GgufTemplateInspector.inspect(
            "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}{% endfor %}",
        )

        assertFalse(caps.supportsThinking)
        assertEquals(emptyList<String>(), caps.reasoningEffortLevels)
    }

    @Test
    fun `null and blank templates report no thinking support`() {
        assertFalse(GgufTemplateInspector.inspect(null).supportsThinking)
        assertFalse(GgufTemplateInspector.inspect("").supportsThinking)
        assertFalse(GgufTemplateInspector.inspect("   ").supportsThinking)
        assertEquals(emptyList<String>(), GgufTemplateInspector.inspect(null).reasoningEffortLevels)
    }

    @Test
    fun `quoted non-canonical effort literals are ignored`() {
        // "balanced" is not a canonical level; only canonical quoted literals are exposed.
        val caps = GgufTemplateInspector.inspect(
            "{% if reasoning_effort in [\"balanced\"] %}x{% endif %}",
        )

        assertTrue(caps.supportsThinking)
        // No canonical literal quoted -> default ladder.
        assertEquals(GgufTemplateInspector.DEFAULT_EFFORT_LEVELS, caps.reasoningEffortLevels)
    }
}