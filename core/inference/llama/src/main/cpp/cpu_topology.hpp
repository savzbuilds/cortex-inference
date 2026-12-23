#pragma once

#include <cstdint>
#include <vector>

namespace cortex::llama_engine {

struct CpuTopology {
    std::vector<int32_t> prime_cores;
    std::vector<int32_t> performance_cores;
    std::vector<int32_t> efficiency_cores;

    [[nodiscard]] int32_t recommended_prefill_threads() const noexcept;
    [[nodiscard]] int32_t recommended_decode_threads() const noexcept;
};

/**
 * Probes `/sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq` dynamically at runtime.
 * Never hardcodes core indices; isolates Prime (X4) and Performance (A720) cores from
 * Efficiency (A520) cores to avoid ggml barrier stalls.
 */
[[nodiscard]] CpuTopology probe_cpu_topology() noexcept;

/**
 * Restricts the calling thread to the performance+prime mask (excluding efficiency cores).
 * Returns true if affinity was updated cleanly; safe no-op if the kernel denies restriction.
 */
bool restrict_to_non_efficiency_cores(const CpuTopology& topology) noexcept;

/**
 * Reads current process VmRSS in bytes from `/proc/self/status` (0 if unavailable).
 */
[[nodiscard]] uint64_t read_process_rss_bytes() noexcept;

}  // namespace cortex::llama_engine
