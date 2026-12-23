package dev.cortexedge.core.inference.api

import dev.cortexedge.core.common.MemoryBytes
import dev.cortexedge.core.model.AcceleratorType
import dev.cortexedge.core.model.CpuCoreSpec
import dev.cortexedge.core.model.CpuCoreTier
import dev.cortexedge.core.model.EngineType
import dev.cortexedge.core.model.HardwareProfile
import dev.cortexedge.core.model.ModelBundle
import dev.cortexedge.core.model.ModelCapabilityProfile
import dev.cortexedge.core.model.SystemMemorySnapshot
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Covers the pure MoE / dense hybrid-offload candidate generator that feeds
 * [InferenceAutoOptimizer.optimize]: MoE bundles must get routed-expert split probes plus
 * active-expert GPU cache probes, while small dense bundles must contribute nothing.
 *
 * The default fixture device has ~3.75 GiB of effective headroom (min(4.5 GiB available,
 * 4.0 GiB cgroup - 256 MiB RSS)), which is deliberately below both the 4 GiB "large cache"
 * threshold and the size of the MoE fixture, so the withheld probes stay observable.
 */
class MoEHybridCandidatesTest {

    private fun hardware(
        availableGiB: Double = 4.5,
        cgroupGiB: Double? = 4.0,
        hasVulkan: Boolean = true,
    ): HardwareProfile = HardwareProfile(
        deviceModel = "Samsung SM-S928B",
        socManufacturer = "Qualcomm",
        socModel = "SM8650-AC",
        androidRelease = "17",
        sdkInt = 37,
        pageSizeBytes = 16384,
        hasHexagonNpu = true,
        hasAdrenoOpenCl = true,
        hasVulkan = hasVulkan,
        cpuCores = listOf(
            CpuCoreSpec(0, 2_265_600, CpuCoreTier.EFFICIENCY),
            CpuCoreSpec(7, 3_398_400, CpuCoreTier.PRIME),
        ),
        memory = SystemMemorySnapshot(
            totalDeviceBytes = MemoryBytes.ofGiB(12.0).bytes,
            availableDeviceBytes = MemoryBytes.ofGiB(availableGiB).bytes,
            cgroupLimitBytes = cgroupGiB?.let { MemoryBytes.ofGiB(it).bytes },
            currentProcessRssBytes = MemoryBytes.ofMiB(256).bytes,
        ),
    )

    private fun bundle(
        id: String = "moe-bundle",
        sizeGiB: Double = 9.0,
        layerCount: Int = 48,
        expertCount: Int? = null,
        activeExpertCount: Int? = null,
        totalLayers: Int? = null,
    ): ModelBundle = ModelBundle(
        id = id,
        displayName = id,
        engineType = EngineType.LLAMA_CPP,
        primaryWeightPath = "/models/$id.gguf",
        primarySizeBytes = MemoryBytes.ofGiB(sizeGiB).bytes,
        layerCount = layerCount,
        capabilities = ModelCapabilityProfile(
            totalLayers = totalLayers,
            expertCount = expertCount,
            activeExpertCount = activeExpertCount,
            supportedAccelerators = setOf(AcceleratorType.VULKAN_GPU, AcceleratorType.ARM_CPU),
        ),
    )

    private fun moeBundle(sizeGiB: Double = 9.0, layerCount: Int = 48): ModelBundle =
        bundle(
            id = "moe-48l",
            sizeGiB = sizeGiB,
            layerCount = layerCount,
            expertCount = 128,
            activeExpertCount = 8,
            totalLayers = layerCount,
        )

    private fun denseBundle(sizeGiB: Double = 2.0, layerCount: Int = 32): ModelBundle =
        bundle(id = "dense-32l", sizeGiB = sizeGiB, layerCount = layerCount)

    @Test
    fun `MoE bundle with Vulkan gets the expert split ladder plus cache probes`() {
        val levers = MoEHybridCandidates.levers(moeBundle(), hardware())

        // 4 splits (all RAM, 3/4, 1/2, 1/4) + 3 cache presets (off/256/512). The 9 GiB bundle
        // does not fit the ~3.75 GiB headroom, so "all on GPU" is correctly withheld.
        assertEquals(7, levers.size)

        val splitLevers = levers.filter { it.name.startsWith("MoE experts:") }
        assertEquals(4, splitLevers.size)
        assertEquals(
            listOf(-1, 36, 24, 12),
            splitLevers.map { it.apply(RuntimeTuningPolicy())?.cpuMoeLayers },
        )
        // Every split also pins the backend to Vulkan with all dense layers on GPU.
        splitLevers.forEach { lever ->
            val candidate = lever.apply(RuntimeTuningPolicy())
            assertNotNull(candidate)
            assertEquals(AcceleratorType.VULKAN_GPU, candidate!!.preferredAccelerator)
            assertEquals(GpuLayerOffload.ALL, candidate.gpuLayersOverride)
        }

        val cacheLevers = levers.filter { it.name.startsWith("MoE expert cache:") }
        assertEquals(3, cacheLevers.size)
        assertEquals(
            listOf(
                "MoE expert cache: off",
                "MoE expert cache: 256 MiB",
                "MoE expert cache: 512 MiB",
            ),
            cacheLevers.map { it.name },
        )
    }

    @Test
    fun `MoE cache probes only apply while experts reside in RAM on Vulkan`() {
        val cacheLever = MoEHybridCandidates.levers(moeBundle(), hardware())
            .first { it.name == "MoE expert cache: 512 MiB" }

        // Experts fully on GPU -> the cache is meaningless, lever declines.
        assertNull(cacheLever.apply(RuntimeTuningPolicy(cpuMoeLayers = MoeExpertOffload.ALL_ON_GPU)))
        // Auto (dense-like) placement -> declines.
        assertNull(cacheLever.apply(RuntimeTuningPolicy()))
        // Non-Vulkan backend -> declines.
        assertNull(
            cacheLever.apply(
                RuntimeTuningPolicy(
                    preferredAccelerator = AcceleratorType.ARM_CPU,
                    cpuMoeLayers = MoeExpertOffload.ALL_ON_CPU,
                ),
            ),
        )
        // All experts in RAM on Vulkan -> applies.
        assertEquals(
            MoeCachePreset.MEDIUM_MIB,
            cacheLever.apply(
                RuntimeTuningPolicy(
                    preferredAccelerator = AcceleratorType.VULKAN_GPU,
                    cpuMoeLayers = MoeExpertOffload.ALL_ON_CPU,
                ),
            )?.moeCacheMib,
        )
        // Partially offloaded experts on Vulkan -> applies.
        assertEquals(
            MoeCachePreset.MEDIUM_MIB,
            cacheLever.apply(
                RuntimeTuningPolicy(
                    preferredAccelerator = AcceleratorType.VULKAN_GPU,
                    cpuMoeLayers = 24,
                ),
            )?.moeCacheMib,
        )
    }

    @Test
    fun `large headroom adds the largest cache preset and a fitting MoE gets all-on-GPU`() {
        val roomy = hardware(availableGiB = 11.0, cgroupGiB = null)
        // 2 GiB bundle fits comfortably inside ~11 GiB of headroom.
        val levers = MoEHybridCandidates.levers(moeBundle(sizeGiB = 2.0), roomy)

        assertTrue(levers.any { it.name == "MoE experts: all on GPU" })
        assertTrue(levers.any { it.name == "MoE expert cache: 1024 MiB" })
        assertEquals(
            MoeExpertOffload.ALL_ON_GPU,
            levers.first { it.name == "MoE experts: all on GPU" }
                .apply(RuntimeTuningPolicy())?.cpuMoeLayers,
        )
    }

    @Test
    fun `small dense bundle contributes no MoE or split probes`() {
        // 2 GiB dense bundle fits inside ~3.75 GiB headroom: nothing to probe.
        assertTrue(MoEHybridCandidates.levers(denseBundle(sizeGiB = 2.0), hardware()).isEmpty())
    }

    @Test
    fun `large dense bundle gets the partial GPU split ladder`() {
        // 9 GiB dense bundle > 0.75 * ~3.75 GiB headroom -> probe partial GPU splits.
        val levers = MoEHybridCandidates.levers(denseBundle(sizeGiB = 9.0, layerCount = 32), hardware())

        assertEquals(3, levers.size)
        assertEquals(
            listOf(16, 24, GpuLayerOffload.ALL),
            levers.map { it.apply(RuntimeTuningPolicy())?.gpuLayersOverride },
        )
        assertTrue(levers.none { it.name.startsWith("MoE") })
    }

    @Test
    fun `CPU-only device never gets hybrid offload probes`() {
        assertTrue(MoEHybridCandidates.levers(moeBundle(), hardware(hasVulkan = false)).isEmpty())
        assertTrue(
            MoEHybridCandidates.levers(denseBundle(sizeGiB = 9.0), hardware(hasVulkan = false)).isEmpty(),
        )
    }

    @Test
    fun `totalLayers falls back to bundle layerCount then the conservative default`() {
        assertEquals(48, MoEHybridCandidates.totalLayers(moeBundle(layerCount = 48)))
        assertEquals(
            28,
            MoEHybridCandidates.totalLayers(bundle(id = "no-header", layerCount = 28, totalLayers = null)),
        )
        assertEquals(
            MoEHybridCandidates.FALLBACK_TOTAL_LAYERS,
            MoEHybridCandidates.totalLayers(bundle(id = "zero", layerCount = 0, totalLayers = null)),
        )
    }

    @Test
    fun `expert split ladder is derived from the bundle layer count, not a constant`() {
        // A 24-layer MoE must get 18/12/6, proving the ladder is proportional.
        val levers = MoEHybridCandidates.levers(moeBundle(layerCount = 24), hardware())
        assertEquals(
            listOf(-1, 18, 12, 6),
            levers.filter { it.name.startsWith("MoE experts:") }
                .map { it.apply(RuntimeTuningPolicy())?.cpuMoeLayers },
        )
    }

    @Test
    fun `named sentinels round-trip through the JNI wire encoding`() {
        assertNull(MoeExpertOffload.fromWireValue(MoeExpertOffload.toWireValue(null)))
        assertEquals(
            MoeExpertOffload.ALL_ON_CPU,
            MoeExpertOffload.fromWireValue(MoeExpertOffload.toWireValue(-1)),
        )
        assertEquals(
            MoeExpertOffload.ALL_ON_GPU,
            MoeExpertOffload.fromWireValue(MoeExpertOffload.toWireValue(0)),
        )
        assertEquals(24, MoeExpertOffload.fromWireValue(MoeExpertOffload.toWireValue(24)))
        assertEquals(24, MoeExpertOffload.halfRamLayers(48))
    }

    @Test
    fun `capability profile detects MoE purely from expert count`() {
        assertTrue(ModelCapabilityProfile(expertCount = 2).isMoe)
        assertTrue(ModelCapabilityProfile(expertCount = 128).isMoe)
        assertFalse(ModelCapabilityProfile(expertCount = 1).isMoe)
        assertFalse(ModelCapabilityProfile().isMoe)
    }
}