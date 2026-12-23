#include "llama_memory_hints.hpp"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace cortex::llama_engine {
namespace {

#if defined(__linux__) || defined(__ANDROID__)

// 4 GiB: only huge non-shard-1 mappings are eligible via the size fallback
// (the `-of-` auxiliary-shard check below is the primary criterion).
constexpr uint64_t kPleShardMinBytes = 1ULL << 32;

[[nodiscard]] std::string trim_leading_whitespace(std::string value) {
    const size_t first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    return value.substr(first);
}

[[nodiscard]] bool parse_hex_address(const std::string& text, uint64_t& out) {
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text.c_str(), &end, 16);
    if (end == text.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(parsed);
    return true;
}

[[nodiscard]] size_t runtime_page_size_or_default() noexcept {
    const long page = ::sysconf(_SC_PAGESIZE);
    return page > 0 ? static_cast<size_t>(page) : 4096U;
}

// Extracts the basename after the last '/'.
[[nodiscard]] std::string extract_filename(const std::string& path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// Derives the filename stem prefix from a shard-1 filename such as
// `foo-00001-of-00002.gguf` -> `foo`. Returns an empty string when the
// filename does not name a shard-1 file. Matching by basename avoids missing
// `/proc/self/maps` entries when Android resolves `/data/user/0/...` to
// `/data/data/...` (or any equivalent bind/symlink mount).
[[nodiscard]] std::string derive_split_filename_prefix(const std::string& primary_filename) {
    const size_t marker = primary_filename.find("-00001-of-");
    if (marker != std::string::npos) {
        return primary_filename.substr(0, marker);
    }

    // Generic shard-1 fallback: `-<digits>-of-...` with digits == 1.
    const size_t of_pos = primary_filename.find("-of-");
    if (of_pos != std::string::npos && of_pos > 0) {
        const size_t dash = primary_filename.rfind('-', of_pos - 1);
        if (dash != std::string::npos && dash + 1 < of_pos) {
            bool all_digits = true;
            for (size_t i = dash + 1; i < of_pos; ++i) {
                if (primary_filename[i] < '0' || primary_filename[i] > '9') {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits && std::strtoull(primary_filename.c_str() + dash + 1, nullptr, 10) == 1ULL) {
                return primary_filename.substr(0, dash);
            }
        }
    }
    return {};
}

[[nodiscard]] bool ends_with_gguf(const std::string& path) noexcept {
    constexpr std::string_view kSuffix = ".gguf";
    return path.size() >= kSuffix.size() &&
           path.compare(path.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0;
}

#endif  // defined(__linux__) || defined(__ANDROID__)

}  // namespace

MemoryHintResult apply_ple_memory_hints(
    const std::string& primary_model_path, MemoryHintMode mode) noexcept {
    if (mode != MEM_HINT_PLE_RANDOM) {
        return {};
    }
#if !defined(__linux__) && !defined(__ANDROID__)
    return {};
#else
    MemoryHintResult result{};
    try {
        if (primary_model_path.empty()) {
            return {};
        }

        // Single non-split GGUF: there is no split auxiliary shard (such as
        // `*-00002-of-00002.gguf` holding `per_layer_token_embd.weight`) to
        // advise, and the whole primary file must never be marked random.
        if (primary_model_path.find("-of-") == std::string::npos) {
            return {};
        }

        const std::string primary_filename = extract_filename(primary_model_path);
        const std::string filename_prefix = derive_split_filename_prefix(primary_filename);
        if (filename_prefix.empty()) {
            return {};
        }

        const size_t page_size = runtime_page_size_or_default();
        const size_t page_mask = page_size - 1;

        std::ifstream maps("/proc/self/maps");
        if (!maps.good()) {
            return {};
        }

        std::string line;
        while (std::getline(maps, line)) {
            std::istringstream iss(line);
            std::string addr_range;
            std::string perms;
            if (!(iss >> addr_range >> perms)) {
                continue;
            }
            const size_t dash_pos = addr_range.find('-');
            if (dash_pos == std::string::npos || dash_pos == 0 || dash_pos + 1 >= addr_range.size()) {
                continue;
            }
            const std::string start_text = addr_range.substr(0, dash_pos);
            const std::string end_text = addr_range.substr(dash_pos + 1);
            // Read-only only: `r--` / `r-x` (write bit unset). Writable
            // mappings are not flash-streamed model data.
            if (perms.size() < 2 || perms[0] != 'r' || perms[1] != '-') {
                continue;
            }
            std::string offset;
            std::string dev;
            std::string inode;
            iss >> offset >> dev >> inode;
            std::string path = trim_leading_whitespace(std::string{std::istreambuf_iterator<char>(iss),
                                                                   std::istreambuf_iterator<char>()});
            // File-backed only: anonymous / pseudo mappings have no path or
            // a `[anon:...]`-style name.
            if (path.empty() || path.front() == '[') {
                continue;
            }
            if (!ends_with_gguf(path)) {
                continue;
            }
            const std::string mapped_filename = extract_filename(path);
            if (!mapped_filename.starts_with(filename_prefix)) {
                continue;
            }
            if (mapped_filename == primary_filename) {
                continue;  // Never advise shard 1 (the primary model file).
            }

            uint64_t start = 0;
            uint64_t end = 0;
            if (!parse_hex_address(start_text, start) || !parse_hex_address(end_text, end) ||
                end <= start) {
                continue;
            }

            const bool is_split_auxiliary =
                mapped_filename.find("-of-") != std::string::npos && mapped_filename != primary_filename;
            const bool is_huge_other =
                (end - start) >= kPleShardMinBytes && mapped_filename != primary_filename;
            if (!is_split_auxiliary && !is_huge_other) {
                continue;
            }

            // /proc/self/maps ranges are page-aligned, but align explicitly
            // so the madvise() length is always a whole number of pages.
            const uint64_t aligned_start =
                static_cast<uint64_t>(start & static_cast<uint64_t>(~page_mask));
            const uint64_t aligned_end =
                static_cast<uint64_t>((end + page_mask) & static_cast<uint64_t>(~page_mask));
            if (aligned_end <= aligned_start) {
                continue;
            }
            if (::madvise(reinterpret_cast<void*>(aligned_start),
                          static_cast<size_t>(aligned_end - aligned_start),
                          MADV_RANDOM) == 0) {
                ++result.regions_advised;
                result.bytes_advised += aligned_end - aligned_start;
            }
        }
    } catch (...) {
        // noexcept contract: a failed hint must never fail a model load.
    }
    return result;
#endif
}

}  // namespace cortex::llama_engine
