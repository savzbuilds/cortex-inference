package dev.cortexedge.core.common

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers

/**
 * Provides explicitly partitioned dispatchers.
 *
 * Blocking native inference decode MUST run on [inference] (a dedicated single-thread
 * executor with DISPLAY priority / ADPF hint), never on [default], which is shared
 * with Jetpack Compose, Ktor CIO, and general coroutines.
 */
interface DispatcherProvider {
    val main: CoroutineDispatcher
    val default: CoroutineDispatcher
    val io: CoroutineDispatcher
    val inference: CoroutineDispatcher
}

class DefaultDispatcherProvider(
    override val main: CoroutineDispatcher = Dispatchers.Main,
    override val default: CoroutineDispatcher = Dispatchers.Default,
    override val io: CoroutineDispatcher = Dispatchers.IO,
    override val inference: CoroutineDispatcher = Dispatchers.IO.limitedParallelism(1),
) : DispatcherProvider
