package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.KvCacheQuantization
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Covers the pure best-config benchmark history codec: first-entry recording, improvement
 * epsilon/tie-breaks, keeping previous bests ranked, per-model isolation, the per-model cap,
 * grouping, encode/decode resilience, and remove/clear isolation.
 */
class BenchmarkBestHistoryCodecTest {

    private val policyA = RuntimeTuningPolicy(
        decodeThreadsOverride = 4,
        prefillThreadsOverride = 4,
        flashAttention = false,
        kvCacheQuantOverride = KvCacheQuantization.Q8_0,
        preferredAccelerator = AcceleratorType.ARM_CPU,
        contextTokens = 4096,
    )

    private val policyB = RuntimeTuningPolicy(
        decodeThreadsOverride = 6,
        gpuLayersOverride = -1,
        defaultTemperature = 0.3f,
        technicalMode = true,
    )

    private fun entry(
        id: String,
        modelId: String = "model-a",
        modelDisplayName: String = "Model A",
        decodeTokensPerSec: Double = 42.0,
        prefillTokensPerSec: Double = 120.0,
        recordedAtEpochMs: Long = 1_000L,
        tuningPolicy: RuntimeTuningPolicy = policyA,
        engineType: EngineType = EngineType.entries.first(),
        accelerator: AcceleratorType = AcceleratorType.ARM_CPU,
        quantization: String = "Q4_K_M",
        contextTokens: Int = 4096,
        source: BenchmarkConfigSource = BenchmarkConfigSource.BENCHMARK,
        engineTag: String = BenchmarkBestEntry.DEFAULT_ENGINE_TAG,
    ): BenchmarkBestEntry =
        BenchmarkBestEntry(
            id = id,
            modelId = modelId,
            modelDisplayName = modelDisplayName,
            engineType = engineType,
            accelerator = accelerator,
            quantization = quantization,
            contextTokens = contextTokens,
            decodeTokensPerSec = decodeTokensPerSec,
            prefillTokensPerSec = prefillTokensPerSec,
            ttftMs = 250L,
            peakRssBytes = 2_147_483_648L,
            recordedAtEpochMs = recordedAtEpochMs,
            tuningPolicy = tuningPolicy,
            source = source,
            engineTag = engineTag,
        )

    @Test
    fun `first benchmark for a model is recorded as NEW_BEST`() {
        val candidate = entry(id = "a1", decodeTokensPerSec = 30.0)

        val (result, outcome) =
            BenchmarkBestHistoryCodec.recordIfImprovement(emptyList(), candidate)

        assertEquals(BenchmarkRecordOutcome.NEW_BEST, outcome)
        assertEquals(listOf(candidate), result)
        assertTrue(BenchmarkBestHistoryCodec.isImprovement(candidate, emptyList()))
    }

    @Test
    fun `entry defaults to BENCHMARK source and default engine tag`() {
        val entry = entry(id = "a1")
        assertEquals(BenchmarkConfigSource.BENCHMARK, entry.source)
        assertEquals("llama.cpp", entry.engineTag)
        assertEquals(BenchmarkBestEntry.DEFAULT_ENGINE_TAG, entry.engineTag)
    }

    @Test
    fun `slower run returns NOT_AN_IMPROVEMENT and does not alter stored entries`() {
        val existing = listOf(entry(id = "a1", decodeTokensPerSec = 42.0, prefillTokensPerSec = 120.0))
        val slower = entry(id = "a2", decodeTokensPerSec = 38.0, prefillTokensPerSec = 130.0)

        val (result, outcome) = BenchmarkBestHistoryCodec.recordIfImprovement(existing, slower)

        assertEquals(BenchmarkRecordOutcome.NOT_AN_IMPROVEMENT, outcome)
        assertEquals(existing, result)
        assertFalse(BenchmarkBestHistoryCodec.isImprovement(slower, existing))
    }

    @Test
    fun `faster run becomes number one and keeps previous best as number two`() {
        val previous = entry(
            id = "a1",
            decodeTokensPerSec = 30.0,
            prefillTokensPerSec = 100.0,
            recordedAtEpochMs = 1_000L,
            tuningPolicy = policyA,
        )
        val faster = entry(
            id = "a2",
            decodeTokensPerSec = 36.0,
            prefillTokensPerSec = 110.0,
            recordedAtEpochMs = 2_000L,
            tuningPolicy = policyB,
            source = BenchmarkConfigSource.AUTO_OPTIMIZER,
        )

        val (result, outcome) =
            BenchmarkBestHistoryCodec.recordIfImprovement(listOf(previous), faster)

        assertEquals(BenchmarkRecordOutcome.NEW_BEST, outcome)
        assertEquals(listOf(faster, previous), result)
        // Both winning configurations are preserved, not overwritten.
        assertEquals(policyB, result[0].tuningPolicy)
        assertEquals(policyA, result[1].tuningPolicy)
        assertEquals(BenchmarkConfigSource.AUTO_OPTIMIZER, result[0].source)
    }

    @Test
    fun `decode tie within epsilon can be an improvement via prefill`() {
        val existing = listOf(
            entry(id = "a1", decodeTokensPerSec = 42.0, prefillTokensPerSec = 100.0),
        )
        val tieBetterPrefill =
            entry(id = "a2", decodeTokensPerSec = 42.04, prefillTokensPerSec = 110.0)
        val tieNoPrefillGain =
            entry(id = "a3", decodeTokensPerSec = 42.04, prefillTokensPerSec = 100.01)
        // Exactly one epsilon faster in decode is not strictly greater than best + epsilon.
        val exactlyEpsilonFaster =
            entry(id = "a4", decodeTokensPerSec = 42.05, prefillTokensPerSec = 100.0)

        assertTrue(BenchmarkBestHistoryCodec.isImprovement(tieBetterPrefill, existing))
        assertFalse(BenchmarkBestHistoryCodec.isImprovement(tieNoPrefillGain, existing))
        assertFalse(BenchmarkBestHistoryCodec.isImprovement(exactlyEpsilonFaster, existing))
    }

    @Test
    fun `blank model id and non-positive decode are never improvements`() {
        assertFalse(
            BenchmarkBestHistoryCodec.isImprovement(entry(id = "x", modelId = "  "), emptyList()),
        )
        assertFalse(
            BenchmarkBestHistoryCodec.isImprovement(
                entry(id = "x", decodeTokensPerSec = 0.0),
                emptyList(),
            ),
        )
        val existing = listOf(entry(id = "a1", decodeTokensPerSec = 42.0))
        val (result, outcome) =
            BenchmarkBestHistoryCodec.recordIfImprovement(
                existing,
                entry(id = "x", modelId = "", decodeTokensPerSec = 99.0),
            )
        assertEquals(BenchmarkRecordOutcome.NOT_AN_IMPROVEMENT, outcome)
        assertEquals(existing, result)
    }

    @Test
    fun `models are isolated when recording`() {
        val modelA = entry(id = "a1", modelId = "model-a", decodeTokensPerSec = 50.0)
        val modelB = entry(
            id = "b1",
            modelId = "model-b",
            modelDisplayName = "Model B",
            decodeTokensPerSec = 20.0,
        )

        // Faster than B's best but slower than A's: still an improvement for B only.
        val fasterB = entry(
            id = "b2",
            modelId = "model-b",
            modelDisplayName = "Model B",
            decodeTokensPerSec = 30.0,
        )
        val (result, outcome) =
            BenchmarkBestHistoryCodec.recordIfImprovement(listOf(modelA, modelB), fasterB)
        assertEquals(BenchmarkRecordOutcome.NEW_BEST, outcome)
        assertEquals(listOf(modelA, fasterB, modelB), result)

        // Faster than B's best but slower than A's: not an improvement for A.
        val slowerA = entry(id = "a2", modelId = "model-a", decodeTokensPerSec = 49.0)
        val (unchanged, secondOutcome) =
            BenchmarkBestHistoryCodec.recordIfImprovement(result, slowerA)
        assertEquals(BenchmarkRecordOutcome.NOT_AN_IMPROVEMENT, secondOutcome)
        assertEquals(result, unchanged)
    }

    @Test
    fun `groupByModel ranks entries best-first and sorts groups alphabetically`() {
        val entries = listOf(
            entry(id = "b-slow", modelId = "model-b", modelDisplayName = "Beta Model", decodeTokensPerSec = 20.0),
            entry(id = "a-slow", modelId = "model-a", modelDisplayName = "Alpha Model", decodeTokensPerSec = 10.0),
            entry(id = "a-fast", modelId = "model-a", modelDisplayName = "Alpha Model", decodeTokensPerSec = 42.0),
            entry(id = "b-fast", modelId = "model-b", modelDisplayName = "Beta Model", decodeTokensPerSec = 25.0),
        )

        val groups = BenchmarkBestHistoryCodec.groupByModel(entries)

        assertEquals(listOf("Alpha Model", "Beta Model"), groups.map { it.modelDisplayName })
        assertEquals(listOf("a-fast", "a-slow"), groups[0].entries.map { it.id })
        assertEquals(listOf("b-fast", "b-slow"), groups[1].entries.map { it.id })
        assertEquals("a-fast", groups[0].bestEntry?.id)
        assertEquals("b-fast", groups[1].bestEntry?.id)
        assertTrue(BenchmarkBestHistoryCodec.groupByModel(emptyList()).isEmpty())
    }

    @Test
    fun `groupByModel normalizes model ids and uses best entry display name`() {
        val entries = listOf(
            entry(id = "a1", modelId = " model-a ", modelDisplayName = "Old Name", decodeTokensPerSec = 20.0),
            entry(id = "a2", modelId = "model-a", modelDisplayName = "Model A", decodeTokensPerSec = 42.0),
        )

        val groups = BenchmarkBestHistoryCodec.groupByModel(entries)

        assertEquals(1, groups.size)
        assertEquals("model-a", groups.single().modelId)
        assertEquals("Model A", groups.single().modelDisplayName)
        assertEquals(listOf("a2", "a1"), groups.single().entries.map { it.id })
    }

    @Test
    fun `cap trims oldest and lowest entries beyond MAX_ENTRIES_PER_MODEL`() {
        var entries = emptyList<BenchmarkBestEntry>()
        repeat(12) { index ->
            val (next, outcome) = BenchmarkBestHistoryCodec.recordIfImprovement(
                entries,
                entry(
                    id = "a$index",
                    decodeTokensPerSec = 10.0 + index.toDouble(),
                    prefillTokensPerSec = 100.0 + index.toDouble(),
                    recordedAtEpochMs = (index + 1) * 1_000L,
                ),
            )
            assertEquals(BenchmarkRecordOutcome.NEW_BEST, outcome)
            entries = next
        }

        assertEquals(BenchmarkBestHistoryCodec.MAX_ENTRIES_PER_MODEL, entries.size)
        // Highest decode first; the two lowest (10.0 and 11.0) were trimmed.
        assertEquals(21.0, entries.first().decodeTokensPerSec)
        assertEquals(12.0, entries.last().decodeTokensPerSec)
        assertEquals(
            (2..11).reversed().map { "a$it" },
            entries.map { it.id },
        )
    }

    @Test
    fun `cap applies per model and leaves other models untouched`() {
        val other = entry(
            id = "other-1",
            modelId = "model-z",
            modelDisplayName = "Zeta Model",
            decodeTokensPerSec = 5.0,
        )
        var entries = listOf(other)
        repeat(11) { index ->
            val (next, _) = BenchmarkBestHistoryCodec.recordIfImprovement(
                entries,
                entry(id = "a$index", decodeTokensPerSec = 10.0 + index.toDouble()),
            )
            entries = next
        }

        assertEquals(BenchmarkBestHistoryCodec.MAX_ENTRIES_PER_MODEL + 1, entries.size)
        assertEquals(other, entries.first { it.modelId == "model-z" })
        assertEquals(
            BenchmarkBestHistoryCodec.MAX_ENTRIES_PER_MODEL,
            entries.count { it.modelId == "model-a" },
        )
    }

    @Test
    fun `encode decode round-trips entries`() {
        val entries = listOf(
            entry(id = "a1", decodeTokensPerSec = 42.0, tuningPolicy = policyA),
            entry(
                id = "a2",
                decodeTokensPerSec = 36.0,
                recordedAtEpochMs = 2_000L,
                tuningPolicy = policyB,
                source = BenchmarkConfigSource.MANUAL_IMPORT,
                engineTag = "llama.cpp-9.9",
            ),
            entry(
                id = "b1",
                modelId = "model-b",
                modelDisplayName = "Model B",
                decodeTokensPerSec = 20.0,
            ),
        )

        assertEquals(
            entries,
            BenchmarkBestHistoryCodec.decode(BenchmarkBestHistoryCodec.encode(entries)),
        )
        assertEquals(
            emptyList<BenchmarkBestEntry>(),
            BenchmarkBestHistoryCodec.decode(BenchmarkBestHistoryCodec.encode(emptyList())),
        )
    }

    @Test
    fun `decode degrades to empty list on corrupt input`() {
        assertTrue(BenchmarkBestHistoryCodec.decode(null).isEmpty())
        assertTrue(BenchmarkBestHistoryCodec.decode("").isEmpty())
        assertTrue(BenchmarkBestHistoryCodec.decode("   ").isEmpty())
        assertTrue(BenchmarkBestHistoryCodec.decode("not json at all").isEmpty())
        // Truncated envelope.
        assertTrue(BenchmarkBestHistoryCodec.decode("""{"version":1,"entries":""").isEmpty())
        // Wrong field type inside an otherwise valid envelope.
        assertTrue(
            BenchmarkBestHistoryCodec.decode("""{"version":1,"entries":{"not":"a list"}}""")
                .isEmpty(),
        )
    }

    @Test
    fun `decode ignores unknown envelope fields for forward compatibility`() {
        val encoded = BenchmarkBestHistoryCodec.encode(listOf(entry(id = "a1")))
        val withFutureField = encoded.dropLast(1) + ",\"futureField\":true}"

        assertEquals(
            listOf(entry(id = "a1")),
            BenchmarkBestHistoryCodec.decode(withFutureField),
        )
    }

    @Test
    fun `removeEntry removes only the requested entry`() {
        val entries = listOf(
            entry(id = "a1", modelId = "model-a"),
            entry(id = "a2", modelId = "model-a", decodeTokensPerSec = 36.0),
            entry(id = "b1", modelId = "model-b", modelDisplayName = "Model B"),
        )

        assertEquals(
            listOf(entries[1], entries[2]),
            BenchmarkBestHistoryCodec.removeEntry(entries, "a1"),
        )
        // Unknown and blank ids are no-ops.
        assertEquals(entries, BenchmarkBestHistoryCodec.removeEntry(entries, "missing"))
        assertEquals(entries, BenchmarkBestHistoryCodec.removeEntry(entries, ""))
    }

    @Test
    fun `clearModel removes only the requested model`() {
        val entries = listOf(
            entry(id = "a1", modelId = "model-a"),
            entry(id = "a2", modelId = "model-a", decodeTokensPerSec = 36.0),
            entry(id = "b1", modelId = "model-b", modelDisplayName = "Model B"),
            entry(id = "c1", modelId = "model-c", modelDisplayName = "Model C"),
        )

        assertEquals(
            listOf(entries[2], entries[3]),
            BenchmarkBestHistoryCodec.clearModel(entries, "model-a"),
        )
        // Trimmed lookup removes the same model.
        assertEquals(
            listOf(entries[2], entries[3]),
            BenchmarkBestHistoryCodec.clearModel(entries, " model-a "),
        )
        // Unknown and blank ids are no-ops.
        assertEquals(entries, BenchmarkBestHistoryCodec.clearModel(entries, "model-z"))
        assertEquals(entries, BenchmarkBestHistoryCodec.clearModel(entries, "  "))
    }

    @Test
    fun `NoOpBenchmarkHistoryStore never records and exposes empty history`() = runBlocking {
        val store: BenchmarkHistoryStore = NoOpBenchmarkHistoryStore

        assertTrue(store.historyFlow.first().isEmpty())
        assertEquals(
            BenchmarkRecordOutcome.NOT_AN_IMPROVEMENT,
            store.recordIfImprovement(entry(id = "a1", decodeTokensPerSec = 99.0)),
        )
        // Removal operations are safe no-ops.
        store.removeEntry("a1")
        store.clearModelHistory("model-a")
        assertTrue(store.historyFlow.first().isEmpty())
    }

    @Test
    fun `non-improvement returns the identical input list`() {
        val existing = listOf(entry(id = "a1", decodeTokensPerSec = 42.0))
        val (result, _) = BenchmarkBestHistoryCodec.recordIfImprovement(
            existing,
            entry(id = "a2", decodeTokensPerSec = 10.0),
        )
        assertSame(existing, result)
    }
}
