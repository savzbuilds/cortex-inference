package dev.cortexedge.core.model

/**
 * Pure UI formatting helpers that omit redundant quantization labels when the
 * model's display name or filename already spells them out (e.g.
 * `"LFM3 1.7B QAD Q4 0"` + `"Q4_0"` -> `"1001 MiB"` instead of `"Q4_0 · 1001 MiB"`).
 * Backend [ModelBundle.quantizationLabel] stays untouched.
 */
object ModelDisplayFormat {
    private val NORMALIZE_REGEX = Regex("[\\s_\\-.]+")
    private val QUANT_IN_NAME_REGEX = Regex("(i?q[1-8][\\s_]?[0-9a-z_]*|bf16|f16|int[48])", RegexOption.IGNORE_CASE)
    private const val GENERIC_GGUF_LABEL = "GGUF"

    fun normalize(value: String): String =
        NORMALIZE_REGEX.replace(value, "").lowercase()

    /** Returns [quantizationLabel] only when it adds information beyond [displayName]. */
    fun distinctQuantLabel(displayName: String, quantizationLabel: String?): String? {
        val raw = quantizationLabel?.trim()?.takeIf { it.isNotEmpty() } ?: return null
        val normName = normalize(displayName)
        val normQuant = normalize(raw)
        if (normQuant.isNotEmpty() && normName.contains(normQuant)) {
            return null
        }
        if (raw.equals(GENERIC_GGUF_LABEL, ignoreCase = true) && QUANT_IN_NAME_REGEX.containsMatchIn(displayName)) {
            return null
        }
        return raw
    }

    fun metaSubtitle(
        displayName: String,
        quantizationLabel: String?,
        sizeLabel: String,
        engineLabel: String? = null,
    ): String = listOfNotNull(
        engineLabel?.takeIf { it.isNotBlank() },
        distinctQuantLabel(displayName, quantizationLabel),
        sizeLabel.takeIf { it.isNotBlank() },
    ).joinToString(" · ")
}

fun ModelBundle.displayMetaSubtitle(includeEngine: Boolean = false): String =
    ModelDisplayFormat.metaSubtitle(
        displayName = displayName,
        quantizationLabel = quantizationLabel,
        sizeLabel = totalWeightBytes.formatHuman(),
        engineLabel = if (includeEngine) engineType.name else null,
    )
