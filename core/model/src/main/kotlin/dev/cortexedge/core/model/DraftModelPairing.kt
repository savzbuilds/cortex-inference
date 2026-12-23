package dev.cortexedge.core.model

/**
 * Name-based pairing of a target model with a speculative-decoding draft model.
 *
 * Draft models (e.g. `LFM3-1.7B-DFlash2-Q4_K_M.gguf`) share the target's
 * identity tokens but carry a draft marker (`dflash`, `draft`, ...) and a
 * quantization label of their own. Pairing therefore compares
 * [ModelCapabilityHeuristics.significantTokens] with draft-marker tokens
 * removed, rather than comparing raw file names.
 */
object DraftModelPairing {

    const val DFLASH_ARCH = "dflash"

    private val DRAFT_MARKERS = listOf("dflash", "draft")

    private val DRAFT_NOISE_TOKENS = setOf("dflash", "dflash2", "draft", "drafter")

    /**
     * Tokens dropped for the subset test only, but kept when scoring overlap:
     * a draft explicitly marked `QAD` is a better tie-breaker for a `QAD`
     * target than an otherwise-identical draft without the marker, even
     * though `QAD` alone should not prevent a plain draft from pairing.
     */
    private const val QAD_TOKEN = "qad"

    /** Target variants a generic draft must never be paired with. */
    private val CONFLICTING_VARIANT_TOKENS =
        setOf("audio", "omni", "vl", "vision", "uncensored")

    /**
     * True when [fileName] looks like a draft model, or the model reports the
     * `dflash` architecture.
     */
    fun isDraftModel(fileName: String, architecture: String? = null): Boolean =
        architecture?.equals(DFLASH_ARCH, ignoreCase = true) == true ||
            DRAFT_MARKERS.any { fileName.lowercase().contains(it) }

    /**
     * Finds the draft name in [candidateDraftNames] that belongs to
     * [targetFileName], or null when none matches.
     *
     * A candidate matches when every non-noise token of the draft (ignoring
     * `qad`, see [QAD_TOKEN]) is contained in the target's significant tokens
     * and the target carries no conflicting variant token (`audio`, `omni`,
     * `vl`, `vision`, `uncensored`) — so `LFM3-1.7B-DFlash2-Q4_K_M.gguf`
     * pairs with `LFM3-1.7B-QAD-Q4_0.gguf` but not with `LFM3-1.7B-Audio-*`.
     * When several candidates match, the one with the most overlapping tokens
     * (including `qad`) wins.
     */
    fun findMatchingDraftName(
        targetFileName: String,
        candidateDraftNames: List<String>,
    ): String? {
        val targetTokens = ModelCapabilityHeuristics.significantTokens(stemOf(targetFileName))
        if (targetTokens.isEmpty()) {
            return null
        }
        val targetVariants = targetTokens.intersect(CONFLICTING_VARIANT_TOKENS)

        return candidateDraftNames
            .filter { isDraftModel(it) }
            .mapNotNull { candidate ->
                val draftTokens =
                    ModelCapabilityHeuristics.significantTokens(stemOf(candidate)) -
                        DRAFT_NOISE_TOKENS
                if (draftTokens.isEmpty()) {
                    return@mapNotNull null
                }
                if (targetVariants != draftTokens.intersect(CONFLICTING_VARIANT_TOKENS)) {
                    return@mapNotNull null
                }
                val matchTokens = draftTokens - QAD_TOKEN
                if (matchTokens.isEmpty() || !targetTokens.containsAll(matchTokens)) {
                    return@mapNotNull null
                }
                candidate to draftTokens.count { it in targetTokens }
            }
            .maxByOrNull { it.second }
            ?.first
    }

    private fun stemOf(fileName: String): String =
        fileName.substringBeforeLast('.', fileName)
}
