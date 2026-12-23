package dev.cortexedge.core.gguf

/**
 * What a GGUF chat template says about the model's thinking behaviour, derived purely from the
 * template text — never from model names or filenames.
 *
 * @property supportsThinking True when the template references any thinking mechanism
 *   (`enable_thinking`, `reasoning_effort`, thinking tags, or `reasoning_content`).
 * @property reasoningEffortLevels Canonical effort literals the template exposes when it
 *   references `reasoning_effort`, in canonical order (`minimal` < `low` < `medium` < `high` <
 *   `max` < `xhigh`). Empty for binary thinking templates (on/off only) and non-thinking models.
 */
data class TemplateThinkingCapabilities(
    val supportsThinking: Boolean,
    val reasoningEffortLevels: List<String>,
)

/**
 * Pure inspection of a GGUF `tokenizer.chat_template` string for thinking capabilities.
 *
 * The chat template is the only model-agnostic contract a GGUF ships for thinking: templates
 * that gate reasoning expose `enable_thinking` (binary) and/or `reasoning_effort` with quoted
 * effort literals (graded). This inspector reads exactly that contract, so installed models
 * automatically get accurate capabilities without any hardcoded model names.
 */
object GgufTemplateInspector {

    /** Canonical effort literals, ordered from least to most reasoning. */
    val CANONICAL_EFFORT_LEVELS: List<String> = listOf("minimal", "low", "medium", "high", "max", "xhigh")

    /** Effort levels assumed when a template references `reasoning_effort` without quoting any literal. */
    val DEFAULT_EFFORT_LEVELS: List<String> = listOf("low", "medium", "high")

    /** Template fragments that prove the template knows about reasoning at all. */
    private val THINKING_MARKERS: List<String> = listOf(
        "enable_thinking",
        "reasoning_effort",
        "<think>",
        "</think>",
        "<|thought|>",
        "reasoning_content",
    )

    /** Quote styles a template may wrap an effort literal in (`"low"`, `'low'`, ...). */
    private val QUOTE_PAIRS: List<Pair<Char, Char>> = listOf('"' to '"', '\'' to '\'')

    private const val EFFORT_MARKER = "reasoning_effort"

    /**
     * Inspects [chatTemplate] (a GGUF `tokenizer.chat_template` value, or null when the file
     * carries no template) and reports its thinking capabilities.
     */
    fun inspect(chatTemplate: String?): TemplateThinkingCapabilities {
        if (chatTemplate.isNullOrBlank()) {
            return TemplateThinkingCapabilities(supportsThinking = false, reasoningEffortLevels = emptyList())
        }
        val supportsThinking = THINKING_MARKERS.any { chatTemplate.contains(it) }
        if (!supportsThinking) {
            return TemplateThinkingCapabilities(supportsThinking = false, reasoningEffortLevels = emptyList())
        }
        if (!chatTemplate.contains(EFFORT_MARKER)) {
            return TemplateThinkingCapabilities(supportsThinking = true, reasoningEffortLevels = emptyList())
        }
        val quotedLevels = CANONICAL_EFFORT_LEVELS.filter { level ->
            QUOTE_PAIRS.any { (open, close) -> chatTemplate.contains("$open$level$close") }
        }
        return TemplateThinkingCapabilities(
            supportsThinking = true,
            reasoningEffortLevels = quotedLevels.ifEmpty { DEFAULT_EFFORT_LEVELS },
        )
    }
}