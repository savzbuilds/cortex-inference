package dev.cortexedge.core.common

import kotlin.math.roundToLong

@JvmInline
value class MemoryBytes(val bytes: Long) : Comparable<MemoryBytes> {
    init {
        require(bytes >= 0L) { "MemoryBytes cannot be negative: $bytes" }
    }

    val kib: Double get() = bytes / 1024.0
    val mib: Double get() = bytes / (1024.0 * 1024.0)
    val gib: Double get() = bytes / (1024.0 * 1024.0 * 1024.0)

    operator fun plus(other: MemoryBytes): MemoryBytes = MemoryBytes(bytes + other.bytes)

    operator fun minus(other: MemoryBytes): MemoryBytes =
        MemoryBytes((bytes - other.bytes).coerceAtLeast(0L))

    operator fun times(factor: Double): MemoryBytes =
        MemoryBytes((bytes * factor).roundToLong().coerceAtLeast(0L))

    override fun compareTo(other: MemoryBytes): Int = bytes.compareTo(other.bytes)

    fun formatHuman(): String = when {
        bytes >= 1024L * 1024L * 1024L -> "%.2f GiB".format(gib)
        bytes >= 1024L * 1024L -> "%.0f MiB".format(mib)
        bytes >= 1024L -> "%.0f KiB".format(kib)
        else -> "$bytes B"
    }

    companion object {
        val ZERO = MemoryBytes(0L)
        fun ofMiB(mib: Long): MemoryBytes = MemoryBytes(mib * 1024L * 1024L)
        fun ofGiB(gib: Double): MemoryBytes = MemoryBytes((gib * 1024.0 * 1024.0 * 1024.0).roundToLong())
    }
}
