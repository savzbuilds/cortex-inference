package dev.cortexedge.core.model

import kotlinx.serialization.Serializable

/** Semantic badge category so every view colors the same attribute identically. */
@Serializable
enum class ModelBadgeKind {
    /** Parameter count, e.g. `1.7B`, `2B`, `35B-A3B`. */
    PARAMETERS,

    /** Quantization method/variant, e.g. `UD`, `QAD`, `AD`, `K-Quant`, `IQ`, `FP`, `INT`. */
    QUANT_TYPE,

    /** Specific quantization precision/format, e.g. `Q4_0`, `Q4_K_M`, `Q6_K`, `Q8_0`, `IQ1_S`, `INT4`. */
    QUANTIZATION,
}

data class ModelSpecBadge(
    val kind: ModelBadgeKind,
    val label: String,
)

data class ModelSpecSummary(
    val cleanTitle: String,
    val parameters: String? = null,
    val quantType: String? = null,
    val quantization: String? = null,
) {
    val badges: List<ModelSpecBadge>
        get() = buildList {
            parameters?.let { add(ModelSpecBadge(ModelBadgeKind.PARAMETERS, it)) }
            quantType?.let { add(ModelSpecBadge(ModelBadgeKind.QUANT_TYPE, it)) }
            quantization?.let { add(ModelSpecBadge(ModelBadgeKind.QUANTIZATION, it)) }
        }
}

/**
 * Pure extractor deriving human-scannable model title, parameter count,
 * quantization type/method, and quantization precision from a model's name
 * or filename + fallback [rawQuantLabel]. Does NOT alter backend [ModelBundle]
 * fields.
 */
object ModelSpecExtractor {
    private val PARAMS_REGEX = Regex(
        """(?<![A-Za-z0-9])(\d+(?:\.\d+)?[BM])(?:[\s_-]+(A\d+(?:\.\d+)?[BM]))?(?![A-Za-z0-9])""",
        RegexOption.IGNORE_CASE,
    )
    private val QUANT_REGEX = Regex(
        """(?<![A-Za-z0-9])(I?Q[1-8][\s_][0-9A-Za-z](?:[\s_][0-9A-Za-z]+)?|BF16|FP16|F16|F32|INT[48])(?![A-Za-z0-9])""",
        RegexOption.IGNORE_CASE,
    )
    private val QUANT_TYPE_MARKER_REGEX = Regex(
        """(?<![A-Za-z0-9])(QAD|UD|AD|AWQ|GPTQ)(?![A-Za-z0-9])""",
        RegexOption.IGNORE_CASE,
    )
    private const val GENERIC_GGUF = "GGUF"
    private val SEPARATOR_REGEX = Regex("""[\s_-]+""")
    private val EMPTY_PARENS_REGEX = Regex("""\(\s*\)""")
    private val TRAILING_NOISE_REGEX = Regex("""\.gguf$|\.litertlm$|\.task$""", RegexOption.IGNORE_CASE)

    fun extract(
        displayName: String,
        rawQuantLabel: String? = null,
        fallbackPath: String? = null,
    ): ModelSpecSummary {
        val strippedName = TRAILING_NOISE_REGEX.replace(displayName.trim(), "")
        val fallbackLeaf = fallbackPath
            ?.substringAfterLast('/')
            ?.let { TRAILING_NOISE_REGEX.replace(it, "") }
            .orEmpty()
        val source = if (strippedName.isNotBlank()) strippedName else fallbackLeaf

        val paramsMatch = PARAMS_REGEX.find(source) ?: PARAMS_REGEX.find(fallbackLeaf)
        val parameters = paramsMatch?.let { m ->
            val base = m.groupValues[1].uppercase()
            val active = m.groupValues[2].takeIf { it.isNotEmpty() }?.uppercase()
            if (active != null) "$base-$active" else base
        }

        val quantMatch = QUANT_REGEX.find(source) ?: QUANT_REGEX.find(fallbackLeaf)
        val normalizedQuant = quantMatch?.groupValues?.get(1)
            ?.replace(Regex("""[\s-]+"""), "_")
            ?.uppercase()
            ?: rawQuantLabel?.trim()?.takeIf {
                it.isNotEmpty() && !it.equals(GENERIC_GGUF, ignoreCase = true)
            }?.uppercase()

        val markerMatch = QUANT_TYPE_MARKER_REGEX.find(source) ?: QUANT_TYPE_MARKER_REGEX.find(fallbackLeaf)
        val quantType = markerMatch?.groupValues?.get(1)?.uppercase()
            ?: deriveQuantType(normalizedQuant)

        // Build a clean title with the extracted tokens removed so nothing repeats.
        var cleaned = source
        paramsMatch?.takeIf { source.contains(it.value) }?.let { cleaned = cleaned.replace(it.value, " ") }
        quantMatch?.takeIf { source.contains(it.value) }?.let { cleaned = cleaned.replace(it.value, " ") }
        markerMatch?.takeIf { source.contains(it.value) }?.let { cleaned = cleaned.replace(it.value, " ") }
        cleaned = EMPTY_PARENS_REGEX.replace(cleaned, " ")
        cleaned = SEPARATOR_REGEX.replace(cleaned, " ").trim()
        val finalTitle = if (cleaned.isNotBlank()) cleaned else strippedName.ifBlank { fallbackLeaf }

        return ModelSpecSummary(
            cleanTitle = finalTitle,
            parameters = parameters,
            quantType = quantType,
            quantization = normalizedQuant,
        )
    }

    private fun deriveQuantType(quant: String?): String? = when {
        quant == null -> null
        quant.startsWith("IQ") -> "IQ"
        quant.contains("_K") -> "K"
        quant.startsWith("BF") || quant.startsWith("FP") || quant.startsWith("F16") || quant.startsWith("F32") -> "FP"
        quant.startsWith("INT") -> "INT"
        else -> null
    }
}

fun ModelBundle.specSummary(): ModelSpecSummary = ModelSpecExtractor.extract(
    displayName = displayName,
    rawQuantLabel = quantizationLabel,
    fallbackPath = primaryWeightPath,
)
