package dev.cortexedge.core.inference.api

import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.KvCacheQuantization
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Covers the pure per-model policy map codec: round-trip fidelity, corrupt-JSON degradation,
 * and the multi-model isolation/merge/remove rules the DataStore wrapper relies on.
 */
class ModelTuningPolicyMapCodecTest {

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

    @Test
    fun `encode decode round-trips every model policy`() {
        val map = mapOf("model-a" to policyA, "model-b" to policyB)
        assertEquals(map, ModelTuningPolicyMapCodec.decode(ModelTuningPolicyMapCodec.encode(map)))
    }

    @Test
    fun `decode degrades to empty map on corrupt input`() {
        assertTrue(ModelTuningPolicyMapCodec.decode(null).isEmpty())
        assertTrue(ModelTuningPolicyMapCodec.decode("").isEmpty())
        assertTrue(ModelTuningPolicyMapCodec.decode("   ").isEmpty())
        assertTrue(ModelTuningPolicyMapCodec.decode("not json at all").isEmpty())
        // Truncated envelope.
        assertTrue(ModelTuningPolicyMapCodec.decode("""{"version":1,"policies":""").isEmpty())
        // Wrong field type inside an otherwise valid envelope: the whole value is untrustworthy.
        assertTrue(
            ModelTuningPolicyMapCodec.decode(
                """{"version":1,"policies":{"model-a":{"contextTokens":"oops"}}}""",
            ).isEmpty(),
        )
    }

    @Test
    fun `decode ignores unknown envelope fields for forward compatibility`() {
        val decoded = ModelTuningPolicyMapCodec.decode(
            """{"version":1,"policies":{},"futureField":{"anything":true}}""",
        )
        assertTrue(decoded.isEmpty())
    }

    @Test
    fun `merge isolates models and overwrites only the target`() {
        var map = ModelTuningPolicyMapCodec.merge(emptyMap(), "model-a", policyA)
        map = ModelTuningPolicyMapCodec.merge(map, "model-b", policyB)
        assertEquals(setOf("model-a", "model-b"), map.keys)
        assertEquals(policyA, map["model-a"])
        assertEquals(policyB, map["model-b"])

        // Re-tuning model A must never touch model B's winning configuration.
        val policyA2 = policyA.copy(contextTokens = 8192)
        map = ModelTuningPolicyMapCodec.merge(map, "model-a", policyA2)
        assertEquals(policyA2, map["model-a"])
        assertEquals(policyB, map["model-b"])
    }

    @Test
    fun `merge ignores blank model ids`() {
        assertTrue(ModelTuningPolicyMapCodec.merge(emptyMap(), "", policyA).isEmpty())
        assertTrue(ModelTuningPolicyMapCodec.merge(emptyMap(), "   ", policyA).isEmpty())
    }

    @Test
    fun `remove drops only the requested model`() {
        val map = mapOf("model-a" to policyA, "model-b" to policyB)
        assertEquals(mapOf("model-b" to policyB), ModelTuningPolicyMapCodec.remove(map, "model-a"))
        // Unknown and blank ids are no-ops.
        assertEquals(map, ModelTuningPolicyMapCodec.remove(map, "model-c"))
        assertEquals(map, ModelTuningPolicyMapCodec.remove(map, ""))
    }

    @Test
    fun `normalize trims ids and drops blanks`() {
        val map = mapOf(" model-a " to policyA, "" to policyB, "  " to policyA)
        assertEquals(mapOf("model-a" to policyA), ModelTuningPolicyMapCodec.normalize(map))
    }

    @Test
    fun `encoded map survives merge and remove round-trip`() {
        val map = ModelTuningPolicyMapCodec.merge(
            ModelTuningPolicyMapCodec.merge(emptyMap(), "model-a", policyA),
            "model-b",
            policyB,
        )
        val decoded = ModelTuningPolicyMapCodec.decode(ModelTuningPolicyMapCodec.encode(map))
        assertEquals(map, decoded)
        assertEquals(
            mapOf("model-b" to policyB),
            ModelTuningPolicyMapCodec.remove(decoded, "model-a"),
        )
    }
}
