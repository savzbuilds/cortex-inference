package dev.cortexedge.core.inference.api

import kotlinx.serialization.decodeFromString
import dev.cortexedge.core.model.AcceleratorType
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class LazyLoadModeTest {

    private val json = Json { ignoreUnknownKeys = true }

    @Test
    fun nativeValues() {
        assertEquals(0, LazyLoadMode.OFF.nativeValue)
        assertEquals(1, LazyLoadMode.AUTO.nativeValue)
        assertEquals(2, LazyLoadMode.ON.nativeValue)
    }

    @Test
    fun defaultsAreAuto() {
        assertEquals(LazyLoadMode.AUTO, RuntimeTuningPolicy().lazyLoadMode)
        assertEquals(LazyLoadMode.AUTO, BackendLoadConfig(accelerator = AcceleratorType.ARM_CPU).lazyLoadMode)
    }

    @Test
    fun jsonRoundtripPreservesOn() {
        val encoded = json.encodeToString(
            RuntimeTuningPolicy(lazyLoadMode = LazyLoadMode.ON),
        )
        val decoded = json.decodeFromString<RuntimeTuningPolicy>(encoded)
        assertEquals(LazyLoadMode.ON, decoded.lazyLoadMode)
    }

    @Test
    fun decodingEmptyObjectDefaultsToAuto() {
        val decoded = json.decodeFromString<RuntimeTuningPolicy>("{}")
        assertEquals(LazyLoadMode.AUTO, decoded.lazyLoadMode)
    }
}
