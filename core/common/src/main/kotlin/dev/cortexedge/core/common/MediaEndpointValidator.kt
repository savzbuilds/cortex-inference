package dev.cortexedge.core.common

import java.net.URI

enum class MediaEndpointUrlError {
    BLANK,
    HAS_WHITESPACE,
    INVALID_SCHEME,
    MISSING_HOST,
    HAS_CREDENTIALS,
}

object MediaEndpointValidator {
    private const val SCHEME_HTTP = "http"
    private const val SCHEME_HTTPS = "https"

    fun normalize(raw: String): String = raw.trim().trimEnd('/')

    fun validate(raw: String): MediaEndpointUrlError? {
        if (raw.any { it.isISOControl() }) return MediaEndpointUrlError.HAS_WHITESPACE
        val trimmed = raw.trim()
        if (trimmed.isBlank()) return MediaEndpointUrlError.BLANK
        if (trimmed.any { it.isWhitespace() }) {
            return MediaEndpointUrlError.HAS_WHITESPACE
        }
        val uri = runCatching { URI.create(trimmed) }
            .getOrElse { return MediaEndpointUrlError.INVALID_SCHEME }
        if (uri.isOpaque || (uri.scheme?.equals(SCHEME_HTTP, ignoreCase = true) != true &&
            uri.scheme?.equals(SCHEME_HTTPS, ignoreCase = true) != true)
        ) {
            return MediaEndpointUrlError.INVALID_SCHEME
        }
        if (uri.rawUserInfo != null) return MediaEndpointUrlError.HAS_CREDENTIALS
        if (uri.host.isNullOrBlank()) return MediaEndpointUrlError.MISSING_HOST
        if (uri.port != -1 && uri.port !in 1..65535) return MediaEndpointUrlError.INVALID_SCHEME
        return null
    }
}
