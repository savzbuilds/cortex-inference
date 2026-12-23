package dev.cortexedge.core.model

/**
 * Name-based capability signals shared by the on-disk model scanner and the
 * Hugging Face Hub client.
 *
 * Detection is deliberately conservative: a text-only model such as LFM3-1.7B
 * must never be flagged vision-capable because its name happens to contain a
 * fragment like "vl" (e.g. inside "vllm"), and a projector file for one model
 * must never be paired with a sibling text-only model. Stronger, authoritative
 * signals (server-advertised `input_modalities`, HF `pipeline_tag`, repo tags)
 * are checked by the callers first; this object only supplies the weak
 * name-based fallback.
 */
object ModelCapabilityHeuristics {

    /**
     * Matches standalone vision tokens ("vl", "vision") delimited by
     * non-alphanumerics, so "Qwen3-VL-8B" matches while "vllm" does not.
     */
    private val VISION_TOKEN = Regex("(^|[^a-z0-9])(vl|vision)([^a-z0-9]|$)")

    /** Quantization heads: Q2..Q8 (optionally IQ-prefixed), F16/F32, BF16, FP16. */
    private val QUANT_HEAD = Regex("^(i?q[2-8]|f(16|32)|bf16|fp16)$")

    /** Trailing components of quantization labels, e.g. the K/M in Q4_K_M. */
    private val QUANT_COMPONENTS = setOf("k", "m", "s", "l", "xl", "xs", "xxs", "xxxl")

    /** Projector plumbing tokens that carry no model-identity signal. */
    private val PROJECTOR_NOISE = setOf("mmproj", "proj", "projector")

    /**
     * True when the name contains a standalone vision token, e.g.
     * "Qwen3-VL-8B-Q4_K_M" or "llava-v1.6". Never matches "vllm" or "eval".
     */
    fun nameSuggestsVision(name: String): Boolean =
        VISION_TOKEN.containsMatchIn(name.lowercase())

    /**
     * Splits a file stem into significant identity tokens, dropping quantization
     * labels (Q4_K_M, IQ4_XS, F16, BF16, ...) and projector plumbing (mmproj, ...).
     * "mmproj-gemma-f16" -> {gemma}; "gemma-vl-Q4_K_M" -> {gemma, vl}.
     */
    fun significantTokens(stem: String): Set<String> {
        val tokens = stem.lowercase().split(Regex("[^a-z0-9]+")).filter { it.isNotBlank() }
        val result = linkedSetOf<String>()
        var i = 0
        while (i < tokens.size) {
            val token = tokens[i]
            if (QUANT_HEAD.matches(token)) {
                i++
                // Swallow the whole quantization run: Q4_K_M -> q4,k,m ; IQ4_XS -> iq4,xs ; Q8_0 -> q8,0
                while (i < tokens.size &&
                    (tokens[i] in QUANT_COMPONENTS || tokens[i].all { it.isDigit() })
                ) {
                    i++
                }
            } else if (token !in PROJECTOR_NOISE) {
                result.add(token)
                i++
            } else {
                i++
            }
        }
        return result.toSet()
    }

    /**
     * True when a projector stem references the model stem (or vice versa), e.g.
     * "mmproj-Qwen2.5-VL-7B-f16" with "Qwen2.5-VL-7B-Q4_K_M". Both token sets
     * must be non-empty and one must be a subset of the other, so a projector
     * for a sibling variant (Qwen3-30B vs Qwen3-4B) never pairs.
     */
    fun projectorsMatch(modelStem: String, projectorStem: String): Boolean {
        val model = significantTokens(modelStem)
        val projector = significantTokens(projectorStem)
        if (model.isEmpty() || projector.isEmpty()) return false
        return projector.containsAll(model) || model.containsAll(projector)
    }
}