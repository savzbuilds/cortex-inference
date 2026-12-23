package dev.cortexedge.core.inference.llama

/**
 * Callback invoked from native C++20 decode loop for each streamed token piece.
 * Returning `false` signals cooperative cancellation back into C++.
 */
interface NativeTokenCallback {
    fun onToken(piece: String, isThinking: Boolean): Boolean
    fun onAudioPcm(samples: FloatArray, sampleRateHz: Int): Boolean = true
    fun onTelemetry(
        promptTokens: Int,
        generatedTokens: Int,
        ttftMs: Double,
        prefillTps: Double,
        decodeTps: Double,
        peakRssBytes: Long,
    )
    fun onError(message: String) {}
}

/**
 * Callback used by one native embedding batch. `onVector` runs synchronously
 * on the inference thread, so implementations must only append/copy values.
 */
interface NativeEmbeddingCallback {
    fun onVector(values: FloatArray)
    fun onError(message: String)
}

/**
 * Low-level JNI bridge to `libcortex_llama.so`.
 * Loads `libc++_shared.so` first to guarantee a single C++ runtime across native modules.
 */
// Public so app startup (CortexApplication) and instrumentation tests can
// configure runtime dirs before the first model load; see configureRuntimeDirs().
object LlamaNativeBridge {

    @Volatile
    private var nativeLoaded: Boolean = false

    @Volatile
    private var loadError: Throwable? = null

    fun ensureLoaded(): Result<Unit> {
        if (nativeLoaded) return Result.success(Unit)
        synchronized(this) {
            if (nativeLoaded) return Result.success(Unit)
            return runCatching {
                try {
                    System.loadLibrary("c++_shared")
                } catch (_: UnsatisfiedLinkError) {
                    // Bundled or system libc++ already loaded.
                }
                System.loadLibrary("cortex_llama")
                nativeLoaded = true
            }.onFailure { err ->
                loadError = err
            }
        }
    }

    /**
     * Sets ADSP/CDSP library paths and the GGML OpenCL kernel cache dir from
     * [nativeLibDir]/[cacheDir] before the first `llama_backend_init()`.
     * Idempotent (native side) and never overwrites already-set env vars.
     * Prefer [configureRuntimeDirs], which loads the native library first.
     */
    external fun nativeConfigureRuntimeDirs(nativeLibDir: String, cacheDir: String)

    /** Loads the native library, then calls [nativeConfigureRuntimeDirs] best-effort. */
    fun configureRuntimeDirs(nativeLibDir: String, cacheDir: String): Result<Unit> =
        ensureLoaded().onSuccess {
            nativeConfigureRuntimeDirs(nativeLibDir, cacheDir)
        }

    external fun nativeLoadModel(
        modelPath: String,
        projectorPath: String?,
        chatTemplateOverride: String?,
        contextTokens: Int,
        decodeThreads: Int,
        prefillThreads: Int,
        gpuLayers: Int,
        kvQuantMode: Int,
        acceleratorMode: Int,
        useMmap: Boolean,
        /** Lazy tensor paging: 0=OFF, 1=AUTO, 2=ON. */
        lazyMode: Int = 1,
        batchSize: Int,
        ubatchSize: Int,
        flashAttention: Boolean,
        /**
         * MoE routed-expert placement; [dev.cortexedge.core.inference.api.MoeExpertOffload.AUTO_WIRE_VALUE]
         * encodes "no override" because JNI can only carry primitives.
         */
        cpuMoeLayers: Int,
        /** Active-expert GPU cache size in MiB; zero disables it. */
        moeCacheMib: Int,
        /** Keeps large per-layer token embeddings in CPU/RAM on GPU accelerators. */
        offloadLargeEmbeddingsToCpu: Boolean,
        draftModelPath: String? = null,
        speculativeMaxDraftTokens: Int = 0,
        loraPaths: Array<String>? = null,
        loraScales: FloatArray? = null,
        enableMtp: Boolean = false,
        memoryHintMode: Int = 0,
    ): Long

    external fun nativeGenerate(
        handle: Long,
        prompt: String,
        roles: Array<String>,
        contents: Array<String>,
        reasoningContents: Array<String>,
        partTypes: Array<Array<String>>,
        partTexts: Array<Array<String>>,
        enableThinking: Boolean,
        maxNewTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        minP: Float,
        repeatPenalty: Float,
        gbnfGrammar: String?,
        reasoningEffort: String?,
        requestAudioOutput: Boolean,
        callback: NativeTokenCallback,
    ): Int

    external fun nativeSupportsNativeAudioOut(handle: Long): Boolean

    external fun nativeEmbed(
        handle: Long,
        inputs: Array<String>,
        callback: NativeEmbeddingCallback,
    ): Boolean

    external fun nativeCancel(handle: Long)

    external fun nativeClearKvCache(handle: Long)

    external fun nativeUnload(handle: Long)

    external fun nativeRuntimePageSize(): Long

    external fun nativeHasLlamaCppLinked(): Boolean
}
