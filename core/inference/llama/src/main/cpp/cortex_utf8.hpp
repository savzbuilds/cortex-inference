#ifndef CORTEX_UTF8_HPP_
#define CORTEX_UTF8_HPP_

// Header-only UTF-8 <-> UTF-16 codec for the JNI boundary.
//
// JNI's GetStringUTFChars/NewStringUTF use *modified* UTF-8 (supplementary
// characters travel as surrogate pairs of 3-byte sequences, NUL is 0xC0 0x80),
// while llama.cpp speaks standard UTF-8 (4-byte sequences for supplementary
// planes). Routing chat text through the modified-UTF-8 APIs corrupts emoji and
// CJK ext-B characters in both directions. Converting via UTF-16 code units
// (jchar is uint16_t by JNI spec) is representation-exact in both directions.
//
// Kept free of <jni.h> so it can be unit-tested on the host.

#include <cstdint>
#include <string>
#include <vector>

namespace cortex::utf8 {

// Encode UTF-16 code units (combining surrogate pairs into code points) into
// standard UTF-8. Unpaired surrogates are encoded as U+FFFD.
inline std::string encode(const uint16_t* data, size_t len) {
    std::string out;
    out.reserve(len * 3);
    for (size_t i = 0; i < len; ++i) {
        uint32_t cp = static_cast<uint32_t>(data[i]);
        if (cp >= 0xD800u && cp <= 0xDBFFu && i + 1 < len) {
            const uint32_t lo = static_cast<uint32_t>(data[i + 1]);
            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                ++i;
            }
        }
        if (cp >= 0xD800u && cp <= 0xDFFFu) {  // unpaired surrogate
            cp = 0xFFFDu;
        }
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
    return out;
}

// Decode standard UTF-8 into UTF-16 code units (surrogate pairs for
// supplementary planes). Invalid/truncated sequences and surrogate code points
// decode as U+FFFD, mirroring WTF-8-tolerant JVM behavior.
inline std::vector<uint16_t> decode(const std::string& utf8) {
    std::vector<uint16_t> out;
    out.reserve(utf8.size());
    size_t i = 0;
    while (i < utf8.size()) {
        const unsigned char c = static_cast<unsigned char>(utf8[i]);
        uint32_t cp = 0;
        size_t extra = 0;
        if (c < 0x80u) {
            cp = c;
            extra = 0;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < utf8.size()) {
            cp = c & 0x1Fu;
            extra = 1;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < utf8.size()) {
            cp = c & 0x0Fu;
            extra = 2;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < utf8.size()) {
            cp = c & 0x07u;
            extra = 3;
        } else {
            out.push_back(0xFFFDu);
            ++i;
            continue;
        }
        bool valid = true;
        for (size_t k = 1; k <= extra; ++k) {
            const unsigned char cc = static_cast<unsigned char>(utf8[i + k]);
            if ((cc & 0xC0u) != 0x80u) {
                valid = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        if (!valid || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            out.push_back(0xFFFDu);
            ++i;
            continue;
        }
        i += extra + 1;
        if (cp < 0x10000u) {
            out.push_back(static_cast<uint16_t>(cp));
        } else {
            const uint32_t v = cp - 0x10000u;
            out.push_back(static_cast<uint16_t>(0xD800u + (v >> 10)));
            out.push_back(static_cast<uint16_t>(0xDC00u + (v & 0x3FFu)));
        }
    }
    return out;
}

}  // namespace cortex::utf8

#endif  // CORTEX_UTF8_HPP_