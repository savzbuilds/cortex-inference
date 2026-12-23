package dev.cortexedge.core.model

/**
 * Single source of truth for "which local engine can actually execute this artifact file".
 *
 * LiteRT-LM on Android only runs Google AI Edge `.litertlm` bundles. MediaPipe ships browser
 * WebGPU graphs under the same `.task` extension (e.g. `gemma-4-E4B-it-web.task`); those are
 * WebAssembly/WebGPU graphs that Android LiteRT-LM — and therefore the Hexagon NPU backend —
 * cannot load. The Hugging Face Hub client, the on-disk bundle scanner and the benchmark model
 * selector all classify through this object so a Web bundle can never be offered, downloaded or
 * run as an Android LiteRT-LM model.
 */
object ModelArtifactFormat {

    /** Google AI Edge LiteRT-LM Android bundle extension. */
    const val LITERT_LM_EXTENSION = "litertlm"

    /** llama.cpp quantized weights extension. */
    const val GGUF_EXTENSION = "gguf"

    /** MediaPipe task-graph extension; `-web.task` is the browser/WebGPU flavour. */
    const val MEDIAPIPE_TASK_EXTENSION = "task"

    /** Format label for a `.litertlm` bundle whose name carries no quantization token. */
    const val LITERT_LM_LABEL = "LiteRT-LM"

    /** Format label for a `.gguf` bundle whose name carries no quantization token. */
    const val GGUF_LABEL = "GGUF"

    /** Loadable artifact kinds, plus the two kinds no local engine can execute. */
    enum class ArtifactKind {
        /** Android LiteRT-LM bundle — the only LiteRT-LM artifact Android can load. */
        LITERT_LM,

        /** llama.cpp quantized weights. */
        GGUF,

        /** MediaPipe browser/WebGPU task graph — not loadable by Android LiteRT-LM. */
        MEDIAPIPE_WEB_TASK,

        /** Neither of the above; never offered as a downloadable model artifact. */
        UNSUPPORTED,
    }

    /** Classifies [fileName] (a path or bare name) into its [ArtifactKind]. */
    fun kindOf(fileName: String): ArtifactKind = when (extensionOf(fileName)) {
        LITERT_LM_EXTENSION -> ArtifactKind.LITERT_LM
        GGUF_EXTENSION -> ArtifactKind.GGUF
        MEDIAPIPE_TASK_EXTENSION -> ArtifactKind.MEDIAPIPE_WEB_TASK
        else -> ArtifactKind.UNSUPPORTED
    }

    /** Lowercase file extension of [fileName], without the leading dot. */
    fun extensionOf(fileName: String): String =
        fileName.substringAfterLast('.', "").lowercase()

    /** True for genuine Android LiteRT-LM `.litertlm` bundles. */
    fun isAndroidLitertLm(fileName: String): Boolean =
        kindOf(fileName) == ArtifactKind.LITERT_LM

    /** True for llama.cpp `.gguf` weights. */
    fun isGguf(fileName: String): Boolean =
        kindOf(fileName) == ArtifactKind.GGUF

    /** True for MediaPipe browser/WebGPU `.task` graphs (incompatible with Android LiteRT-LM). */
    fun isMediaPipeWebTask(fileName: String): Boolean =
        kindOf(fileName) == ArtifactKind.MEDIAPIPE_WEB_TASK

    /**
     * The engine that can execute [fileName], or `null` when no local engine supports it.
     * MediaPipe Web `.task` graphs deliberately map to `null` so they are never classified
     * as an Android LiteRT-LM artifact.
     */
    fun engineTypeFor(fileName: String): EngineType? = when (kindOf(fileName)) {
        ArtifactKind.LITERT_LM -> EngineType.LITERT_LM
        ArtifactKind.GGUF -> EngineType.LLAMA_CPP
        ArtifactKind.MEDIAPIPE_WEB_TASK, ArtifactKind.UNSUPPORTED -> null
    }

    /**
     * True when [bundle] is loadable by [engineType]: the bundle declares that engine *and*
     * its weight file is an artifact that engine can actually execute. A legacy `.task`
     * bundle stored under [EngineType.LITERT_LM] is therefore not runnable.
     */
    fun isRunnableOn(bundle: ModelBundle, engineType: EngineType): Boolean =
        bundle.engineType == engineType && engineTypeFor(bundle.primaryWeightPath) == engineType

    /**
     * Format label used when a file name carries no explicit quantization token. Keeps
     * `.litertlm` artifacts labelled "LiteRT-LM" instead of falling back to "GGUF".
     */
    fun fallbackLabel(fileName: String): String =
        if (isAndroidLitertLm(fileName)) LITERT_LM_LABEL else GGUF_LABEL
}