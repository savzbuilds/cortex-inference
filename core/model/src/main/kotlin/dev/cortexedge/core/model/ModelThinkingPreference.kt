package dev.cortexedge.core.model

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * The user's per-model thinking choice: whether the model may reason at all ([enabled]) and,
 * for graded models, which reasoning-effort level to request ([effort], a canonical literal
 * such as `low`/`high`/`max`, or null for the model's default).
 *
 * Lives in `core/model` (pure, Android-free) so the settings DataStore wrapper and the Chat
 * feature can share the exact same type without a feature-to-feature dependency.
 */
@Serializable
data class ModelThinkingPreference(
    val enabled: Boolean = true,
    val effort: String? = null,
)

/**
 * Pure (Android-free) JSON codec and map helpers for per-model thinking preferences.
 *
 * The DataStore wrapper in `feature/settings` owns the Android storage layer; everything that
 * can be reasoned about without a `Context` (encode/decode, normalization, per-model merge)
 * lives here so it is covered by plain JVM tests. Mirrors `ModelTuningPolicyMapCodec`.
 */
object ModelThinkingPreferenceMapCodec {

    /** Bump when the persisted envelope gains an incompatible change and a migration is needed. */
    const val CURRENT_VERSION = 1

    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    /**
     * Versioned envelope persisted for the per-model thinking preferences. Keeping a wrapper
     * (instead of a bare JSON object of model id -> [ModelThinkingPreference]) leaves room for
     * future migrations without guessing the shape of the stored value.
     */
    @Serializable
    internal data class Envelope(
        val version: Int = CURRENT_VERSION,
        val prefs: Map<String, ModelThinkingPreference> = emptyMap(),
    )

    /** Serializes [prefs] into the versioned envelope written to DataStore. */
    fun encode(prefs: Map<String, ModelThinkingPreference>): String =
        json.encodeToString(
            Envelope.serializer(),
            Envelope(version = CURRENT_VERSION, prefs = normalize(prefs)),
        )

    /**
     * Decodes previously stored JSON. Never throws: missing, blank, malformed, or partially
     * corrupted values degrade to an empty map, so a bad preference can never crash Settings,
     * Chat, or app startup.
     */
    fun decode(raw: String?): Map<String, ModelThinkingPreference> {
        if (raw.isNullOrBlank()) return emptyMap()
        val envelope = runCatching {
            json.decodeFromString(Envelope.serializer(), raw)
        }.getOrNull() ?: return emptyMap()
        return normalize(envelope.prefs)
    }

    /**
     * Trims model ids and drops blank ones, keeping insertion order (last write wins for a
     * duplicate id while keeping the first position).
     */
    fun normalize(prefs: Map<String, ModelThinkingPreference>): Map<String, ModelThinkingPreference> {
        val byId = LinkedHashMap<String, ModelThinkingPreference>()
        for ((rawId, pref) in prefs) {
            val id = rawId.trim()
            if (id.isEmpty()) continue
            byId[id] = pref
        }
        return byId
    }

    /**
     * Inserts [pref] under [modelId] or replaces that model's entry, leaving every other model's
     * preference untouched — the isolation guarantee that lets each model keep its own thinking
     * configuration. A blank [modelId] is a no-op.
     */
    fun merge(
        prefs: Map<String, ModelThinkingPreference>,
        modelId: String,
        pref: ModelThinkingPreference,
    ): Map<String, ModelThinkingPreference> {
        val id = modelId.trim()
        if (id.isEmpty()) return normalize(prefs)
        val merged = LinkedHashMap(normalize(prefs))
        merged[id] = pref
        return merged
    }
}