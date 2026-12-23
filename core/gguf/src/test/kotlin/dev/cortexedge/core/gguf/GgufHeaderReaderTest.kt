package dev.cortexedge.core.gguf

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class GgufHeaderReaderTest {

    @Test
    fun `parses valid GGUF v3 header and skips large tokenizer array without OOM`() {
        val bytes = buildSyntheticGgufV3(
            tensorCount = 291L,
            includeLargeArray = true,
        )

        val meta = GgufHeaderReader.read(bytes)
        assertEquals(3, meta.version)
        assertEquals(291L, meta.tensorCount)
        assertEquals("qwen2", meta.architecture)
        assertEquals("Qwen4-7B-Instruct-Q4_K_M", meta.modelName)
        assertEquals(15, meta.fileType)
        assertEquals(32768, meta.contextLength)
        assertEquals(28, meta.blockCount)
        assertEquals(4, meta.headCountKv)
        assertEquals(3584, meta.embeddingLength)
        assertTrue(meta.chatTemplate?.contains("<|im_start|>") == true)
    }

    @Test
    fun `rejects invalid GGUF magic`() {
        val bad = byteArrayOf(0x00, 0x01, 0x02, 0x03, 0x03, 0x00, 0x00, 0x00)
        assertThrows(GgufFormatException::class.java) {
            GgufHeaderReader.read(bad)
        }
    }

    @Test
    fun `rejects unsupported GGUF version`() {
        val out = ByteArrayOutputStream()
        fun writeLeInt(v: Int) = out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array())
        fun writeLeLong(v: Long) = out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array())

        writeLeInt(0x46554747)
        writeLeInt(99) // unsupported version
        writeLeLong(0L)
        writeLeLong(0L)

        assertThrows(GgufFormatException::class.java) {
            GgufHeaderReader.read(out.toByteArray())
        }
    }

    @Test
    fun `parses MoE expert metadata and flags isMoe`() {
        val bytes = buildSyntheticGgufV3(
            tensorCount = 512L,
            includeLargeArray = false,
            expertCount = 128,
            expertUsedCount = 8,
        )

        val meta = GgufHeaderReader.read(bytes)
        assertEquals(128, meta.expertCount)
        assertEquals(8, meta.expertUsedCount)
        assertTrue(meta.isMoe)
        // Layer geometry stays available alongside the new MoE fields.
        assertEquals(28, meta.blockCount)
    }

    @Test
    fun `dense GGUF without expert keys reports null counts and isMoe false`() {
        val meta = GgufHeaderReader.read(
            buildSyntheticGgufV3(tensorCount = 291L, includeLargeArray = false),
        )
        assertNull(meta.expertCount)
        assertNull(meta.expertUsedCount)
        assertFalse(meta.isMoe)
    }

    @Test
    fun `single-expert GGUF is not MoE`() {
        val meta = GgufHeaderReader.read(
            buildSyntheticGgufV3(
                tensorCount = 64L,
                includeLargeArray = false,
                expertCount = 1,
                expertUsedCount = 1,
            ),
        )
        assertEquals(1, meta.expertCount)
        assertFalse(meta.isMoe)
    }

    @Test
    fun `MoE metadata survives alongside a large skipped tokenizer array`() {
        val meta = GgufHeaderReader.read(
            buildSyntheticGgufV3(
                tensorCount = 512L,
                includeLargeArray = true,
                expertCount = 60,
                expertUsedCount = 4,
            ),
        )
        assertEquals(60, meta.expertCount)
        assertEquals(4, meta.expertUsedCount)
        assertTrue(meta.isMoe)
    }

    @Test
    fun `reads chat_template and scalars after multi-window tokenizer array exceeding 8 KiB`() {
        val out = ByteArrayOutputStream()
        fun u32(v: Int) = out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array())
        fun u64(v: Long) = out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array())
        fun str(s: String) {
            val b = s.toByteArray(Charsets.UTF_8)
            u64(b.size.toLong())
            out.write(b)
        }
        u32(0x46554747)
        u32(3)
        u64(100L)
        u64(4L)

        str("general.architecture"); u32(GgufHeaderReader.TYPE_STRING); str("lfm3")
        str("lfm3.block_count"); u32(GgufHeaderReader.TYPE_UINT32); u32(24)
        // ~35 KB tokenizer array crossing multiple 8 KiB reader windows before chat_template.
        str("tokenizer.ggml.tokens")
        u32(GgufHeaderReader.TYPE_ARRAY)
        u32(GgufHeaderReader.TYPE_STRING)
        u64(2500L)
        repeat(2500) { idx -> str("token_entry_$idx") }
        val expectedTemplate =
            "{% if reasoning_effort == 'low' %}L{% elif reasoning_effort == 'high' %}H{% elif reasoning_effort == 'max' %}M{% endif %}"
        str("tokenizer.chat_template"); u32(GgufHeaderReader.TYPE_STRING); str(expectedTemplate)

        val meta = GgufHeaderReader.read(out.toByteArray())
        assertEquals("lfm3", meta.architecture)
        assertEquals(24, meta.blockCount)
        assertEquals(expectedTemplate, meta.chatTemplate)
    }

    private fun buildSyntheticGgufV3(
        tensorCount: Long,
        includeLargeArray: Boolean,
        expertCount: Int? = null,
        expertUsedCount: Int? = null,
    ): ByteArray {
        val out = ByteArrayOutputStream()
        fun u32(v: Int) = out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array())
        fun u64(v: Long) = out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array())
        fun str(s: String) {
            val b = s.toByteArray(Charsets.UTF_8)
            u64(b.size.toLong())
            out.write(b)
        }
        fun kvString(key: String, value: String) {
            str(key)
            u32(GgufHeaderReader.TYPE_STRING)
            str(value)
        }
        fun kvU32(key: String, value: Int) {
            str(key)
            u32(GgufHeaderReader.TYPE_UINT32)
            u32(value)
        }

        var kvCount = if (includeLargeArray) 9L else 8L
        if (expertCount != null) kvCount++
        if (expertUsedCount != null) kvCount++
        u32(0x46554747) // GGUF
        u32(3)          // version 3
        u64(tensorCount)
        u64(kvCount)

        kvString("general.architecture", "qwen2")
        kvString("general.name", "Qwen4-7B-Instruct-Q4_K_M")
        kvU32("general.file_type", 15)
        kvU32("qwen2.context_length", 32768)
        kvU32("qwen2.block_count", 28)
        kvU32("qwen2.attention.head_count_kv", 4)
        kvU32("qwen2.embedding_length", 3584)
        if (expertCount != null) kvU32("qwen2.expert_count", expertCount)
        if (expertUsedCount != null) kvU32("qwen2.expert_used_count", expertUsedCount)
        kvString("tokenizer.chat_template", "{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}")

        if (includeLargeArray) {
            // Simulate a 256-entry tokenizer token array skipped without loading into rawScalars
            str("tokenizer.ggml.tokens")
            u32(GgufHeaderReader.TYPE_ARRAY)
            u32(GgufHeaderReader.TYPE_STRING)
            u64(256L)
            repeat(256) { idx -> str("tok_$idx") }
        }

        return out.toByteArray()
    }
}
