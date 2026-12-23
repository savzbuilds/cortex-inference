package dev.cortexedge.core.model

import kotlinx.serialization.Serializable

/**
 * Role of a downloadable artifact from a Hugging Face repository.
 *
 * Only [BASE_MODEL] artifacts are runnable on their own and are registered in
 * Room as standalone models. The other roles are add-on weights that ship
 * next to a base model: speculative-decoding drafts, LoRA adapters and
 * multimodal projectors. They are still downloadable, but land on disk under
 * their clean original filename without becoming runnable bundles.
 */
@Serializable
enum class ModelArtifactRole {
    BASE_MODEL,
    SPECULATIVE_DRAFT,
    LORA_ADAPTER,
    MULTIMODAL_PROJECTOR,
}

/**
 * Pure, name-based classification of repository files into [ModelArtifactRole]s.
 *
 * Precedence matters: a projector is recognised before draft/LoRA markers, and
 * drafts are recognised before LoRAs, so a file carrying several markers lands
 * in the most specific runnable-adjacent bucket first.
 */
object ModelArtifactClassifier {

    /** Multimodal projector marker, e.g. `mmproj-Qwen2.5-VL-7B-f16.gguf`. */
    const val PROJECTOR_MARKER = "mmproj"

    /** Name tokens marking a GGUF as a LoRA adapter. */
    private val LORA_MARKERS = listOf("-lora", "_lora", "lora-", ".lora", "adapter")

    /** Path/name tokens marking a multi-token-prediction (MTP) draft. */
    private val MTP_MARKERS = listOf("/mtp/", "mtp-")

    /**
     * True when [fileName] is a LoRA adapter: either the model reports a
     * `lora` architecture, or its leaf name carries a LoRA/adapter marker.
     */
    fun isLoraAdapter(fileName: String, architecture: String? = null): Boolean =
        architecture?.contains("lora", ignoreCase = true) == true ||
            LORA_MARKERS.any {
                fileName.substringAfterLast('/').lowercase().contains(it)
            }

    /** True when the leaf name of [path] is a multimodal projector. */
    fun isProjector(path: String): Boolean =
        path.substringAfterLast('/').contains(PROJECTOR_MARKER, ignoreCase = true)

    /** Classifies [path] into its [ModelArtifactRole]. */
    fun classify(path: String, architecture: String? = null): ModelArtifactRole = when {
        isProjector(path) -> ModelArtifactRole.MULTIMODAL_PROJECTOR
        DraftModelPairing.isDraftModel(path.substringAfterLast('/'), architecture) ||
            MTP_MARKERS.any { path.contains(it, ignoreCase = true) } ->
            ModelArtifactRole.SPECULATIVE_DRAFT
        isLoraAdapter(path, architecture) -> ModelArtifactRole.LORA_ADAPTER
        else -> ModelArtifactRole.BASE_MODEL
    }
}
