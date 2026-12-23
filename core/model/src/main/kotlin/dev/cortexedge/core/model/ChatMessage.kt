package dev.cortexedge.core.model

import kotlinx.serialization.Serializable

@Serializable
enum class ChatRole {
    SYSTEM,
    USER,
    ASSISTANT,
    TOOL,
}

@Serializable
sealed interface ContentPart {
    @Serializable
    data class Text(val text: String) : ContentPart

    @Serializable
    data class ImageUri(
        val uri: String,
        val mimeType: String = "image/jpeg",
    ) : ContentPart

    @Serializable
    data class AudioPcm16(
        val sampleRateHz: Int = 16_000,
        val pathOrId: String,
    ) : ContentPart

    /**
     * Agent-generated A2UI surfaces attached to an assistant turn.
     *
     * The wire messages are kept verbatim (JSON strings) so the A2UI runtime can replay them into
     * a fresh message processor when the conversation is restored from the database. They are UI
     * metadata only and are never sent back to the model as text.
     */
    @Serializable
    data class A2uiSurface(
        val messagesJson: List<String>,
    ) : ContentPart
}

@Serializable
data class ToolCallRecord(
    val callId: String,
    val toolName: String,
    val argumentsJson: String,
    val resultJson: String? = null,
    val isError: Boolean = false,
)

@Serializable
data class ChatMessage(
    val id: String,
    val role: ChatRole,
    val parts: List<ContentPart>,
    val thinkingTrace: String? = null,
    val toolCalls: List<ToolCallRecord> = emptyList(),
    val createdAtEpochMs: Long = 0L,
) {
    val plainText: String
        get() = parts.filterIsInstance<ContentPart.Text>().joinToString("\n") { it.text }
}
