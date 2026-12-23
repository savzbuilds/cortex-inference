package dev.cortexedge.core.gguf

import java.io.ByteArrayInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.Channels
import java.nio.channels.ReadableByteChannel

/**
 * Raised when a GGUF stream is malformed: bad magic, unsupported version,
 * truncated data, unknown metadata value type, or a length that exceeds the
 * defensive caps used to protect low-memory devices.
 */
class GgufFormatException(message: String) : IOException(message)

/**
 * Summary of a GGUF v2/v3 header: tensor count, KV metadata count and the
 * handful of fields a loader needs before allocating weights.
 *
 * @property rawScalars scalar (non-array) metadata entries rendered as strings,
 *   in file order. Arrays are intentionally omitted so that tokenizer vocab
 *   tables and similar giant arrays never reach the heap.
 * @property expertCount total routed experts per MoE layer
 *   (`<arch>.expert_count`); null for dense models and for files that predate
 *   the key. Appended last (with a default) so existing positional callers keep
 *   compiling.
 * @property expertUsedCount experts activated per token (`<arch>.expert_used_count`);
 *   null when the file does not declare it.
 */
data class GgufHeaderMetadata(
    val version: Int,
    val tensorCount: Long,
    val metadataKvCount: Long,
    val architecture: String?,
    val modelName: String?,
    val fileType: Int?,
    val contextLength: Int?,
    val blockCount: Int?,
    val headCountKv: Int?,
    val embeddingLength: Int?,
    val chatTemplate: String?,
    val rawScalars: Map<String, String>,
    val expertCount: Int? = null,
    val expertUsedCount: Int? = null,
) {
    /**
     * True when the header declares more than one routed expert per layer, i.e. the
     * bundle is a Mixture-of-Experts model. Derived purely from GGUF metadata —
     * never from a model name — so dense files stay `false`.
     */
    val isMoe: Boolean
        get() = (expertCount ?: 0) >= MOE_MIN_EXPERT_COUNT

    companion object {
        /** Smallest expert count that still counts as Mixture-of-Experts. */
        const val MOE_MIN_EXPERT_COUNT: Int = 2
    }
}

/**
 * Pure-JVM, allocation-light GGUF v2/v3 header parser.
 *
 * Everything is read through a [ReadableByteChannel] with a small fixed
 * 8 KiB little-endian window, so parsing cost is O(header) in time and
 * O(1) in memory regardless of how large the metadata arrays are.
 */
object GgufHeaderReader {

    /** Little-endian magic `0x46554747` == "GGUF". */
    const val MAGIC: Long = 0x4655_4747L

    const val SUPPORTED_VERSION: Int = 3
    const val MIN_SUPPORTED_VERSION: Int = 2

    /** GGUF metadata value type ids. */
    const val TYPE_UINT8: Int = 0
    const val TYPE_INT8: Int = 1
    const val TYPE_UINT16: Int = 2
    const val TYPE_INT16: Int = 3
    const val TYPE_UINT32: Int = 4
    const val TYPE_INT32: Int = 5
    const val TYPE_FLOAT32: Int = 6
    const val TYPE_BOOL: Int = 7
    const val TYPE_STRING: Int = 8
    const val TYPE_ARRAY: Int = 9
    const val TYPE_UINT64: Int = 10
    const val TYPE_INT64: Int = 11
    const val TYPE_FLOAT64: Int = 12

    /** Hard cap for a single metadata string (value or key), corrupt-header guard. */
    const val MAX_STRING_BYTES: Int = 256 * 1024

    /** Hard cap for a metadata key. */
    const val MAX_KEY_BYTES: Int = 8 * 1024

    /** Upper bound on how many scalar entries are kept in [GgufHeaderMetadata.rawScalars]. */
    const val MAX_SUMMARY_ENTRIES: Int = 2048

    /** Upper bound on nested array depth. */
    const val MAX_ARRAY_DEPTH: Int = 8

    private const val BUFFER_SIZE: Int = 8 * 1024

    /**
     * Parses the GGUF header and KV metadata from [channel].
     *
     * The channel is never closed by this function; the caller owns it.
     *
     * @throws GgufFormatException on bad magic, unsupported version, unknown
     *   value type, oversized lengths or a truncated stream.
     */
    @Throws(IOException::class)
    fun read(channel: ReadableByteChannel): GgufHeaderMetadata {
        val reader = LittleEndianReader(channel)

        val magic = reader.readU32()
        if (magic != MAGIC) {
            throw GgufFormatException(
                "invalid GGUF magic: 0x%08X (expected 0x%08X)".format(magic, MAGIC)
            )
        }

        val versionRaw = reader.readU32()
        if (versionRaw != MIN_SUPPORTED_VERSION.toLong() && versionRaw != SUPPORTED_VERSION.toLong()) {
            throw GgufFormatException(
                "unsupported GGUF version $versionRaw (supported: $MIN_SUPPORTED_VERSION..$SUPPORTED_VERSION)"
            )
        }
        val version = versionRaw.toInt()

        val tensorCount = reader.readU64()
        if (tensorCount < 0L) {
            throw GgufFormatException("invalid tensor count: $tensorCount")
        }

        val metadataKvCount = reader.readU64()
        if (metadataKvCount < 0L) {
            throw GgufFormatException("invalid metadata KV count: $metadataKvCount")
        }

        val scalars = readMetadata(reader, metadataKvCount)

        val architecture = scalars["general.architecture"] as? String
        val modelName = scalars["general.name"] as? String
        val fileType = asInt(scalars["general.file_type"])
        val contextLength = asInt(lookup(scalars, architecture, ".context_length"))
        val blockCount = asInt(lookup(scalars, architecture, ".block_count"))
        val headCountKv = asInt(lookup(scalars, architecture, ".attention.head_count_kv"))
        val embeddingLength = asInt(lookup(scalars, architecture, ".embedding_length"))
        val chatTemplate = scalars["tokenizer.chat_template"] as? String
        val expertCount = asInt(lookup(scalars, architecture, ".expert_count"))
        val expertUsedCount = asInt(lookup(scalars, architecture, ".expert_used_count"))

        val summary = LinkedHashMap<String, String>(minOf(scalars.size, MAX_SUMMARY_ENTRIES))
        for ((key, value) in scalars) {
            if (summary.size >= MAX_SUMMARY_ENTRIES) break
            summary[key] = format(value)
        }

        return GgufHeaderMetadata(
            version = version,
            tensorCount = tensorCount,
            metadataKvCount = metadataKvCount,
            architecture = architecture,
            modelName = modelName,
            fileType = fileType,
            contextLength = contextLength,
            blockCount = blockCount,
            headCountKv = headCountKv,
            embeddingLength = embeddingLength,
            chatTemplate = chatTemplate,
            rawScalars = summary,
            expertCount = expertCount,
            expertUsedCount = expertUsedCount,
        )
    }

    /** Convenience overload for already-materialized headers/buffers. */
    @Throws(IOException::class)
    fun read(bytes: ByteArray): GgufHeaderMetadata {
        val channel: ReadableByteChannel = Channels.newChannel(ByteArrayInputStream(bytes))
        return try {
            read(channel)
        } finally {
            try { channel.close() } catch (_: Exception) { /* best-effort close */ }
        }
    }

    // ------------------------------------------------------------------
    // KV metadata
    // ------------------------------------------------------------------

    /**
     * Reads [kvCount] key/value pairs, keeping scalars and streaming past
     * arrays (which are never materialized, so a 128k-token vocab table costs
     * nothing but a few seeks).
     */
    private fun readMetadata(reader: LittleEndianReader, kvCount: Long): Map<String, Any> {
        val scalars = LinkedHashMap<String, Any>(minOf(kvCount.coerceAtMost(64L).toInt(), 4096))
        var index = 0L
        while (index < kvCount) {
            val key = reader.readString(MAX_KEY_BYTES)
            val typeRaw = reader.readU32()
            if (typeRaw < 0L || typeRaw > TYPE_FLOAT64.toLong()) {
                throw GgufFormatException("unknown metadata value type $typeRaw for key '$key'")
            }
            val type = typeRaw.toInt()

            if (type == TYPE_ARRAY) {
                val elementTypeRaw = reader.readU32()
                if (elementTypeRaw < 0L || elementTypeRaw > TYPE_FLOAT64.toLong()) {
                    throw GgufFormatException("unknown array element type $elementTypeRaw for key '$key'")
                }
                val length = reader.readU64()
                skipArray(reader, elementTypeRaw.toInt(), length, 1)
            } else if (scalars.size < MAX_SUMMARY_ENTRIES) {
                scalars[key] = readScalar(reader, type)
            } else {
                skipScalar(reader, type)
            }
            index++
        }
        return scalars
    }

    private fun readScalar(reader: LittleEndianReader, type: Int): Any = when (type) {
        TYPE_UINT8 -> reader.readU8().toLong()
        TYPE_INT8 -> reader.readI8().toLong()
        TYPE_UINT16 -> reader.readU16().toLong()
        TYPE_INT16 -> reader.readI16().toLong()
        TYPE_UINT32 -> reader.readU32()
        TYPE_INT32 -> reader.readI32().toLong()
        TYPE_FLOAT32 -> reader.readF32()
        TYPE_BOOL -> reader.readU8() != 0
        TYPE_STRING -> reader.readString(MAX_STRING_BYTES)
        TYPE_UINT64 -> reader.readU64()
        TYPE_INT64 -> reader.readI64()
        TYPE_FLOAT64 -> reader.readF64()
        else -> throw GgufFormatException("unknown metadata value type $type")
    }

    private fun skipScalar(reader: LittleEndianReader, type: Int) {
        if (type == TYPE_STRING) {
            val length = reader.readU64()
            if (length < 0L || length > MAX_STRING_BYTES.toLong()) {
                throw GgufFormatException("string length $length exceeds cap of $MAX_STRING_BYTES bytes")
            }
            reader.skip(length)
            return
        }
        val size = scalarSize(type) ?: throw GgufFormatException("unknown metadata value type $type")
        reader.skip(size.toLong())
    }

    /**
     * Streams past an array of [count] elements of [elementType] without
     * allocating per-element storage.
     */
    private fun skipArray(reader: LittleEndianReader, elementType: Int, count: Long, depth: Int) {
        if (depth > MAX_ARRAY_DEPTH) {
            throw GgufFormatException("metadata array nested deeper than $MAX_ARRAY_DEPTH levels")
        }
        if (count < 0L) throw GgufFormatException("invalid array length: $count")
        if (count == 0L) return

        when (elementType) {
            TYPE_ARRAY -> for (i in 0L until count) {
                val nestedTypeRaw = reader.readU32()
                if (nestedTypeRaw < 0L || nestedTypeRaw > TYPE_FLOAT64.toLong()) {
                    throw GgufFormatException("unknown nested array element type $nestedTypeRaw")
                }
                val nestedLength = reader.readU64()
                skipArray(reader, nestedTypeRaw.toInt(), nestedLength, depth + 1)
            }

            TYPE_STRING -> for (i in 0L until count) {
                val length = reader.readU64()
                if (length < 0L || length > MAX_STRING_BYTES.toLong()) {
                    throw GgufFormatException(
                        "array string length $length exceeds cap of $MAX_STRING_BYTES bytes"
                    )
                }
                reader.skip(length)
            }

            else -> {
                val size = scalarSize(elementType)
                    ?: throw GgufFormatException("unknown array element type $elementType")
                if (count > Long.MAX_VALUE / size) {
                    throw GgufFormatException("array of $count x $size bytes overflows the stream")
                }
                reader.skip(count * size)
            }
        }
    }

    private fun scalarSize(type: Int): Int? = when (type) {
        TYPE_UINT8, TYPE_INT8, TYPE_BOOL -> 1
        TYPE_UINT16, TYPE_INT16 -> 2
        TYPE_UINT32, TYPE_INT32, TYPE_FLOAT32 -> 4
        TYPE_UINT64, TYPE_INT64, TYPE_FLOAT64 -> 8
        else -> null
    }

    // ------------------------------------------------------------------
    // Field helpers
    // ------------------------------------------------------------------

    private fun lookup(scalars: Map<String, Any>, architecture: String?, suffix: String): Any? {
        if (architecture != null) {
            scalars[architecture + suffix]?.let { return it }
        }
        // Fall back to the first architecture-prefixed key (e.g. "qwen2.context_length").
        for ((key, value) in scalars) {
            if (key.endsWith(suffix)) return value
        }
        return null
    }

    private fun asInt(value: Any?): Int? {
        val long = when (value) {
            is Long -> value
            is Int -> value.toLong()
            is Float -> value.toLong()
            is Double -> value.toLong()
            is String -> value.toLongOrNull() ?: return null
            else -> return null
        }
        return if (long in 0..Int.MAX_VALUE.toLong()) long.toInt() else null
    }

    private fun format(value: Any): String = when (value) {
        is Float -> value.toString()
        is Double -> value.toString()
        else -> value.toString()
    }

    // ------------------------------------------------------------------
    // Little-endian channel reader
    // ------------------------------------------------------------------

    /**
     * Fixed-window little-endian reader. Never grows, never buffers more than
     * [BUFFER_SIZE] bytes, and reports truncation as [GgufFormatException].
     */
    private class LittleEndianReader(private val channel: ReadableByteChannel) {

        private val buffer: ByteBuffer = ByteBuffer.allocate(BUFFER_SIZE).order(ByteOrder.LITTLE_ENDIAN)
        private var pos: Int = 0
        private var limit: Int = 0

        fun readU8(): Int {
            ensure(1)
            return buffer.get(pos++).toInt() and 0xFF
        }

        fun readI8(): Int {
            ensure(1)
            return buffer.get(pos++).toInt()
        }

        fun readU16(): Int {
            ensure(2)
            val value = buffer.getShort(pos).toInt() and 0xFFFF
            pos += 2
            return value
        }

        fun readI16(): Int {
            ensure(2)
            val value = buffer.getShort(pos).toInt()
            pos += 2
            return value
        }

        fun readU32(): Long {
            ensure(4)
            val value = buffer.getInt(pos).toLong() and 0xFFFF_FFFFL
            pos += 4
            return value
        }

        fun readI32(): Int {
            ensure(4)
            val value = buffer.getInt(pos)
            pos += 4
            return value
        }

        fun readU64(): Long {
            ensure(8)
            val value = buffer.getLong(pos)
            pos += 8
            return value
        }

        fun readI64(): Long = readU64()

        fun readF32(): Float {
            ensure(4)
            val value = buffer.getFloat(pos)
            pos += 4
            return value
        }

        fun readF64(): Double {
            ensure(8)
            val value = buffer.getDouble(pos)
            pos += 8
            return value
        }

        /** Reads a length-prefixed UTF-8 string, capped at [maxBytes]. */
        fun readString(maxBytes: Int): String {
            val length = readU64()
            if (length < 0L || length > maxBytes.toLong()) {
                throw GgufFormatException(
                    "string length $length exceeds cap of $maxBytes bytes (corrupt header?)"
                )
            }
            val size = length.toInt()
            val bytes = ByteArray(size)
            readBytes(bytes)
            return String(bytes, Charsets.UTF_8)
        }

        fun skip(count: Long) {
            var remaining = count
            while (remaining > 0) {
                val available = limit - pos
                if (available <= 0) {
                    refill()
                    continue
                }
                val take = if (remaining >= available.toLong()) available else remaining.toInt()
                pos += take
                remaining -= take
            }
        }

        private fun readBytes(out: ByteArray) {
            var offset = 0
            while (offset < out.size) {
                val available = limit - pos
                if (available <= 0) {
                    refill()
                    continue
                }
                val take = minOf(out.size - offset, available)
                System.arraycopy(buffer.array(), pos, out, offset, take)
                pos += take
                offset += take
            }
        }

        private fun ensure(count: Int) {
            if (count > buffer.capacity()) {
                throw GgufFormatException("value of $count bytes exceeds reader window")
            }
            if (limit - pos >= count) return
            val remaining = limit - pos
            if (pos > 0 && remaining > 0) {
                System.arraycopy(buffer.array(), pos, buffer.array(), 0, remaining)
            }
            pos = 0
            limit = remaining
            while (limit < count) {
                // Append directly after the preserved tail bytes; calling refill() from
                // offset 0 would overwrite any bytes straddling an 8 KiB window boundary.
                buffer.position(limit)
                buffer.limit(buffer.capacity())
                val read = channel.read(buffer)
                if (read <= 0) {
                    throw GgufFormatException("unexpected end of stream: header truncated")
                }
                limit = buffer.position()
            }
        }

        private fun refill() {
            pos = 0
            limit = 0
            buffer.position(0)
            buffer.limit(buffer.capacity())
            val read = channel.read(buffer)
            if (read <= 0) {
                throw GgufFormatException("unexpected end of stream: header truncated")
            }
            limit = buffer.position()
        }
    }
}
