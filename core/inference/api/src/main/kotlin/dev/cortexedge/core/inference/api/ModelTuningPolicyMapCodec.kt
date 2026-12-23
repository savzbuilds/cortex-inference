package dev.cortexedge.core.inference.api

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * Versioned envelope persisted by Settings for the per-model tuning policies. Keeping a wrapper
 * (instead of a bare JSON object of model id -> [RuntimeTuningPolicy]) leaves room for future
 * migrations without guessing the shape of the stored value.
 */
@Serializable
internal data class PerModelTuningPolicyEnvelope(
    val version: Int = ModelTuningPolicyMapCodec.CURRENT_VERSION,
    val policies: Map<String, RuntimeTuningPolicy> = emptyMap(),
)

/**
 * Pure (Android-free) JSON codec and map helpers for the per-model optimal tuning policies
 * written by the one-click auto-optimizer.
 *
 * The DataStore wrapper in `feature/settings` owns the Android storage layer; everything that can
 * be reasoned about without a `Context` (encode/decode, normalization, per-model merge/remove)
 * lives here so it is covered by plain JVM tests.
 */
object ModelTuningPolicyMapCodec {

    /** Bump when the persisted envelope gains an incompatible change and a migration is needed. */
    const val CURRENT_VERSION = 1

    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    /** Serializes [policies] into the versioned envelope written to DataStore. */
    fun encode(policies: Map<String, RuntimeTuningPolicy>): String =
        json.encodeToString(
            PerModelTuningPolicyEnvelope.serializer(),
            PerModelTuningPolicyEnvelope(version = CURRENT_VERSION, policies = normalize(policies)),
        )

    /**
     * Decodes previously stored JSON. Never throws: missing, blank, malformed, or partially
     * corrupted values degrade to an empty map, so a bad preference can never crash Settings or
     * app startup.
     */
    fun decode(raw: String?): Map<String, RuntimeTuningPolicy> {
        if (raw.isNullOrBlank()) return emptyMap()
        val envelope = runCatching {
            json.decodeFromString(PerModelTuningPolicyEnvelope.serializer(), raw)
        }.getOrNull() ?: return emptyMap()
        return normalize(envelope.policies)
    }

    /**
     * Trims model ids and drops blank ones, keeping insertion order (last write wins for a
     * duplicate id while keeping the first position).
     */
    fun normalize(policies: Map<String, RuntimeTuningPolicy>): Map<String, RuntimeTuningPolicy> {
        val byId = LinkedHashMap<String, RuntimeTuningPolicy>()
        for ((rawId, policy) in policies) {
            val id = rawId.trim()
            if (id.isEmpty()) continue
            byId[id] = policy
        }
        return byId
    }

    /**
     * Inserts [policy] under [modelId] or replaces that model's entry, leaving every other
     * model's policy untouched — the isolation guarantee that lets model A and model B each keep
     * their own winning configuration. A blank [modelId] is a no-op.
     */
    fun merge(
        policies: Map<String, RuntimeTuningPolicy>,
        modelId: String,
        policy: RuntimeTuningPolicy,
    ): Map<String, RuntimeTuningPolicy> {
        val id = modelId.trim()
        if (id.isEmpty()) return normalize(policies)
        val merged = LinkedHashMap(normalize(policies))
        merged[id] = policy
        return merged
    }

    /**
     * Removes the entry for [modelId] (Reset Defaults on the selected model); an unknown or blank
     * id is a no-op.
     */
    fun remove(
        policies: Map<String, RuntimeTuningPolicy>,
        modelId: String,
    ): Map<String, RuntimeTuningPolicy> {
        val id = modelId.trim()
        if (id.isEmpty()) return normalize(policies)
        return normalize(policies).filterKeys { it != id }
    }
}
