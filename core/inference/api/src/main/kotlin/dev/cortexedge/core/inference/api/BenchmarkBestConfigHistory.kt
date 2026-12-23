package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.EngineType
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** Where a [BenchmarkBestEntry] was captured from. */
@Serializable
enum class BenchmarkConfigSource {
    BENCHMARK,
    AUTO_OPTIMIZER,
    MANUAL_IMPORT,
}

/** Outcome of attempting to record a benchmark result as a model's new best. */
enum class BenchmarkRecordOutcome {
    NEW_BEST,
    NOT_AN_IMPROVEMENT,
}

/**
 * One recorded best configuration for a model: the winning benchmark result together with the
 * [RuntimeTuningPolicy] that produced it, so the exact setup can be restored later.
 */
@Serializable
data class BenchmarkBestEntry(
    val id: String,
    val modelId: String,
    val modelDisplayName: String,
    val engineType: EngineType,
    val accelerator: AcceleratorType,
    val quantization: String,
    val contextTokens: Int,
    val decodeTokensPerSec: Double,
    val prefillTokensPerSec: Double,
    val ttftMs: Long,
    val peakRssBytes: Long,
    val recordedAtEpochMs: Long,
    val tuningPolicy: RuntimeTuningPolicy,
    val source: BenchmarkConfigSource = BenchmarkConfigSource.BENCHMARK,
    val engineTag: String = DEFAULT_ENGINE_TAG,
) {
    companion object {
        const val CORTEX_ENGINE_TAG = "Cortex Inference"
        const val DEFAULT_ENGINE_TAG = "llama.cpp"
    }
}

/**
 * All recorded best entries for one model, best-first: [entries] is ranked descending by
 * decode throughput, so index 0 is the current #1 best and index 1 is the previous #2.
 */
data class ModelBenchmarkHistoryGroup(
    val modelId: String,
    val modelDisplayName: String,
    val entries: List<BenchmarkBestEntry>,
) {
    val bestEntry: BenchmarkBestEntry?
        get() = entries.firstOrNull()
}

/**
 * High-abstraction persistence contract for best-config benchmark history. Implementations own
 * storage (e.g. DataStore in `feature/benchmark`); the pure ranking/cap rules live in
 * [BenchmarkBestHistoryCodec] so they can be tested without a `Context`.
 */
interface BenchmarkHistoryStore {
    val historyFlow: Flow<List<BenchmarkBestEntry>>

    suspend fun recordIfImprovement(candidate: BenchmarkBestEntry): BenchmarkRecordOutcome

    suspend fun removeEntry(entryId: String)

    suspend fun clearModelHistory(modelId: String)
}

/** Safe default store: no persistence, never records an improvement. */
object NoOpBenchmarkHistoryStore : BenchmarkHistoryStore {
    override val historyFlow: Flow<List<BenchmarkBestEntry>> = flowOf(emptyList())

    override suspend fun recordIfImprovement(candidate: BenchmarkBestEntry): BenchmarkRecordOutcome =
        BenchmarkRecordOutcome.NOT_AN_IMPROVEMENT

    override suspend fun removeEntry(entryId: String) = Unit

    override suspend fun clearModelHistory(modelId: String) = Unit
}

/**
 * Versioned envelope persisted for the best-config benchmark history. Keeping a wrapper (instead
 * of a bare JSON array) leaves room for future migrations without guessing the stored shape.
 */
@Serializable
internal data class BenchmarkBestHistoryEnvelope(
    val version: Int = BenchmarkBestHistoryCodec.CURRENT_VERSION,
    val entries: List<BenchmarkBestEntry> = emptyList(),
)

/**
 * Pure (Android-free) JSON codec and ranking helpers for best-config benchmark history.
 *
 * The storage wrapper owns the Android persistence layer; everything that can be reasoned about
 * without a `Context` (encode/decode, improvement rules, ranking, caps, grouping) lives here so
 * it is covered by plain JVM tests.
 */
object BenchmarkBestHistoryCodec {

    /** Bump when the persisted envelope gains an incompatible change and a migration is needed. */
    const val CURRENT_VERSION = 1

    /** Maximum entries retained per model; older/lowest entries are trimmed beyond this. */
    const val MAX_ENTRIES_PER_MODEL = 10

    /**
     * Minimum decode-throughput delta (tokens/sec) that counts as a real improvement, so
     * measurement noise does not churn the history. A decode tie within this epsilon can still
     * count when prefill improves by more than the epsilon.
     */
    const val MIN_IMPROVEMENT_EPSILON_TPS = 0.05

    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    /** Best-first ordering: decode, then prefill, then most recent. */
    private val entryOrdering: Comparator<BenchmarkBestEntry> =
        compareByDescending<BenchmarkBestEntry> { it.decodeTokensPerSec }
            .thenByDescending { it.prefillTokensPerSec }
            .thenByDescending { it.recordedAtEpochMs }

    /** Serializes [entries] into the versioned envelope written to storage. */
    fun encode(entries: List<BenchmarkBestEntry>): String =
        json.encodeToString(
            BenchmarkBestHistoryEnvelope.serializer(),
            BenchmarkBestHistoryEnvelope(version = CURRENT_VERSION, entries = entries),
        )

    /**
     * Decodes previously stored JSON. Never throws: missing, blank, malformed, or partially
     * corrupted values degrade to an empty list, so a bad preference can never crash startup.
     */
    fun decode(raw: String?): List<BenchmarkBestEntry> {
        if (raw.isNullOrBlank()) return emptyList()
        val envelope = runCatching {
            json.decodeFromString(BenchmarkBestHistoryEnvelope.serializer(), raw)
        }.getOrNull() ?: return emptyList()
        return envelope.entries
    }

    /**
     * Whether [candidate] beats the current best in [existingForModel] (assumed to contain only
     * entries for the candidate's model). A first entry for a model always counts, provided the
     * candidate has a usable model id and a positive decode throughput.
     */
    fun isImprovement(
        candidate: BenchmarkBestEntry,
        existingForModel: List<BenchmarkBestEntry>,
    ): Boolean {
        if (candidate.modelId.isBlank() || candidate.decodeTokensPerSec <= 0.0) return false
        if (existingForModel.isEmpty()) return true
        val currentBest = existingForModel.maxWith(
            compareBy<BenchmarkBestEntry> { it.decodeTokensPerSec }
                .thenBy { it.prefillTokensPerSec }
                .thenBy { it.recordedAtEpochMs },
        )
        return candidate.decodeTokensPerSec > currentBest.decodeTokensPerSec + MIN_IMPROVEMENT_EPSILON_TPS ||
            (
                kotlin.math.abs(candidate.decodeTokensPerSec - currentBest.decodeTokensPerSec) <=
                    MIN_IMPROVEMENT_EPSILON_TPS &&
                    candidate.prefillTokensPerSec >
                    currentBest.prefillTokensPerSec + MIN_IMPROVEMENT_EPSILON_TPS
                )
    }

    /**
     * Records [candidate] against [existing] when it is an improvement for its model, keeping all
     * previous entries for that model (the old #1 becomes #2) ranked best-first and capped at
     * [MAX_ENTRIES_PER_MODEL] per model. Entries for other models are never touched, and a
     * non-improvement returns the input list unchanged.
     */
    fun recordIfImprovement(
        existing: List<BenchmarkBestEntry>,
        candidate: BenchmarkBestEntry,
    ): Pair<List<BenchmarkBestEntry>, BenchmarkRecordOutcome> {
        val normalizedId = candidate.modelId.trim()
        if (normalizedId.isEmpty()) {
            return existing to BenchmarkRecordOutcome.NOT_AN_IMPROVEMENT
        }
        val existingForModel = existing.filter { it.modelId.trim() == normalizedId }
        if (!isImprovement(candidate, existingForModel)) {
            return existing to BenchmarkRecordOutcome.NOT_AN_IMPROVEMENT
        }
        val updatedForModel =
            (existingForModel + candidate).sortedWith(entryOrdering).take(MAX_ENTRIES_PER_MODEL)
        // Keep the model's block at the position of its first existing entry; append when new.
        val result = ArrayList<BenchmarkBestEntry>(existing.size + 1)
        var inserted = false
        for (entry in existing) {
            if (entry.modelId.trim() == normalizedId) {
                if (!inserted) {
                    result.addAll(updatedForModel)
                    inserted = true
                }
            } else {
                result.add(entry)
            }
        }
        if (!inserted) result.addAll(updatedForModel)
        return result to BenchmarkRecordOutcome.NEW_BEST
    }

    /**
     * Groups [entries] by normalized (trimmed) model id, ranking each group's entries best-first
     * so index 0 is always #1. Groups are sorted alphabetically by display name (case-insensitive),
     * taking the name from the group's best entry. Entries with a blank model id are dropped.
     */
    fun groupByModel(entries: List<BenchmarkBestEntry>): List<ModelBenchmarkHistoryGroup> {
        val groups = LinkedHashMap<String, MutableList<BenchmarkBestEntry>>()
        for (entry in entries) {
            val normalizedId = entry.modelId.trim()
            if (normalizedId.isEmpty()) continue
            groups.getOrPut(normalizedId) { mutableListOf() }.add(entry)
        }
        return groups.values
            .map { modelEntries ->
                val sorted = modelEntries.sortedWith(entryOrdering)
                ModelBenchmarkHistoryGroup(
                    modelId = sorted.first().modelId.trim(),
                    modelDisplayName = sorted.first().modelDisplayName,
                    entries = sorted,
                )
            }
            .sortedBy { it.modelDisplayName.lowercase() }
    }

    /** Removes the entry with [entryId]; an unknown or blank id is a no-op. */
    fun removeEntry(entries: List<BenchmarkBestEntry>, entryId: String): List<BenchmarkBestEntry> {
        if (entryId.isBlank()) return entries
        return entries.filter { it.id != entryId }
    }

    /** Removes every entry for [modelId] (trimmed match); a blank id is a no-op. */
    fun clearModel(entries: List<BenchmarkBestEntry>, modelId: String): List<BenchmarkBestEntry> {
        if (modelId.isBlank()) return entries
        val normalizedId = modelId.trim()
        return entries.filter { it.modelId.trim() != normalizedId }
    }
}
