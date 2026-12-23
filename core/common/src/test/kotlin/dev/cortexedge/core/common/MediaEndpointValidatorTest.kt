package dev.cortexedge.core.common

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Test

class MediaEndpointValidatorTest {

    @Test
    fun `accepts valid http and https urls and normalizes trailing slashes`() {
        assertNull(MediaEndpointValidator.validate("http://192.168.1.10:8188"))
        assertNull(MediaEndpointValidator.validate("https://api.openai.com/v1/"))
        assertEquals("http://192.168.1.10:8188", MediaEndpointValidator.normalize("  http://192.168.1.10:8188/// "))
    }

    @Test
    fun `rejects blank whitespace invalid scheme credentials and missing host`() {
        assertEquals(MediaEndpointUrlError.BLANK, MediaEndpointValidator.validate("   "))
        assertEquals(MediaEndpointUrlError.HAS_WHITESPACE, MediaEndpointValidator.validate("http://host:8188/a b"))
        assertEquals(MediaEndpointUrlError.HAS_WHITESPACE, MediaEndpointValidator.validate("http://host:8188\n"))
        assertEquals(MediaEndpointUrlError.INVALID_SCHEME, MediaEndpointValidator.validate("ftp://host:21"))
        assertEquals(MediaEndpointUrlError.INVALID_SCHEME, MediaEndpointValidator.validate("192.168.1.10:8188"))
        assertEquals(MediaEndpointUrlError.INVALID_SCHEME, MediaEndpointValidator.validate("http://host:99999"))
        assertEquals(MediaEndpointUrlError.HAS_CREDENTIALS, MediaEndpointValidator.validate("https://user:pass@host/v1"))
        assertEquals(MediaEndpointUrlError.MISSING_HOST, MediaEndpointValidator.validate("http:///path"))
    }
}
