#pragma once

#include "llama_session.hpp"

#include <cstdint>
#include <string>

namespace cortex::llama_engine {

struct MemoryHintResult {
    int32_t regions_advised = 0;
    uint64_t bytes_advised = 0;
};

/**
 * Advises the kernel that auxiliary (non-shard-1) GGUF mappings for a split
 * model -- e.g. the huge flash-streamed PLE shard holding
 * `per_layer_token_embd.weight`, such as `*-00002-of-00002.gguf` -- are
 * accessed randomly, so `MADV_RANDOM` disables readahead that would thrash
 * the page cache on flash storage.
 *
 * Zero-patch: this only inspects `/proc/self/maps` and calls `madvise()` on
 * already-mapped regions; it does not modify third_party/llama.cpp.
 *
 * Returns an empty result when `mode != MEM_HINT_PLE_RANDOM`, on
 * non-POSIX builds, for a single non-split GGUF (there is no split
 * auxiliary shard to advise), or when no matching mapping is found.
 */
[[nodiscard]] MemoryHintResult apply_ple_memory_hints(
    const std::string& primary_model_path, MemoryHintMode mode) noexcept;

}  // namespace cortex::llama_engine
