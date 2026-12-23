package dev.cortexedge.core.common

sealed interface AppResult<out T> {
    data class Success<T>(val value: T) : AppResult<T>
    data class Failure(val error: AppError) : AppResult<Nothing>
}

sealed interface AppError {
    val message: String
    val cause: Throwable? get() = null

    data class OutOfMemory(
        override val message: String,
        val requestedBytes: Long? = null,
        val availableBytes: Long? = null,
        override val cause: Throwable? = null,
    ) : AppError

    data class ThermalThrottled(
        override val message: String,
        val headroom: Float? = null,
    ) : AppError

    data class BackendUnavailable(
        val backendName: String,
        override val message: String,
        override val cause: Throwable? = null,
    ) : AppError

    data class ModelInvalid(
        override val message: String,
        override val cause: Throwable? = null,
    ) : AppError

    data class Cancelled(override val message: String = "Operation cancelled") : AppError

    data class Unknown(
        override val message: String,
        override val cause: Throwable? = null,
    ) : AppError
}

inline fun <T, R> AppResult<T>.map(transform: (T) -> R): AppResult<R> = when (this) {
    is AppResult.Success -> AppResult.Success(transform(value))
    is AppResult.Failure -> this
}

inline fun <T> AppResult<T>.getOrElse(fallback: (AppError) -> T): T = when (this) {
    is AppResult.Success -> value
    is AppResult.Failure -> fallback(error)
}
