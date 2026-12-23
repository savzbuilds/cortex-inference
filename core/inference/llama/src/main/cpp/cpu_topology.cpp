#include "cpu_topology.hpp"

#include <algorithm>
#include <fstream>
#include <sched.h>
#include <string>
#include <thread>
#include <utility>

namespace cortex::llama_engine {

namespace {
constexpr int32_t kMinThreads = 2;
constexpr int32_t kMaxPerfPoolThreads = 6;
constexpr int32_t kMaxDecodeThreads = 5;
}  // namespace

int32_t CpuTopology::recommended_prefill_threads() const noexcept {
    const auto pool = static_cast<int32_t>(prime_cores.size() + performance_cores.size());
    if (pool <= 0) {
        const auto hw = static_cast<int32_t>(std::thread::hardware_concurrency());
        return std::clamp(hw > kMinThreads ? hw - 2 : hw, kMinThreads, kMaxPerfPoolThreads);
    }
    return std::clamp(pool, kMinThreads, kMaxPerfPoolThreads);
}

int32_t CpuTopology::recommended_decode_threads() const noexcept {
    const auto perf = static_cast<int32_t>(performance_cores.size());
    if (perf >= kMinThreads) {
        return std::clamp(perf, kMinThreads, kMaxDecodeThreads);
    }
    return std::clamp(recommended_prefill_threads(), kMinThreads, kMaxDecodeThreads);
}

CpuTopology probe_cpu_topology() noexcept {
    CpuTopology topo{};
    const auto num_cpus = static_cast<int32_t>(std::thread::hardware_concurrency());
    if (num_cpus <= 0) {
        return topo;
    }

    std::vector<std::pair<int32_t, int64_t>> freqs;
    freqs.reserve(static_cast<size_t>(num_cpus));

    int64_t max_freq = 0;
    int64_t min_freq = INT64_MAX;

    for (int32_t cpu = 0; cpu < num_cpus; ++cpu) {
        const std::string path =
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq";
        std::ifstream file(path);
        int64_t freq = 0;
        if (file && (file >> freq) && freq > 0) {
            max_freq = std::max(max_freq, freq);
            min_freq = std::min(min_freq, freq);
        }
        freqs.emplace_back(cpu, freq);
    }

    if (max_freq == 0 || max_freq == min_freq) {
        for (const auto& [cpu, _] : freqs) {
            topo.performance_cores.push_back(cpu);
        }
        return topo;
    }

    const auto max_count = std::count_if(
        freqs.begin(), freqs.end(), [max_freq](const auto& kv) { return kv.second == max_freq; });

    for (const auto& [cpu, freq] : freqs) {
        if (freq == max_freq && max_count <= 2) {
            topo.prime_cores.push_back(cpu);
        } else if (freq == min_freq) {
            topo.efficiency_cores.push_back(cpu);
        } else {
            topo.performance_cores.push_back(cpu);
        }
    }

    return topo;
}

bool restrict_to_non_efficiency_cores(const CpuTopology& topology) noexcept {
    if (topology.prime_cores.empty() && topology.performance_cores.empty()) {
        return false;
    }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int32_t id : topology.prime_cores) {
        if (id >= 0 && id < CPU_SETSIZE) CPU_SET(id, &cpuset);
    }
    for (int32_t id : topology.performance_cores) {
        if (id >= 0 && id < CPU_SETSIZE) CPU_SET(id, &cpuset);
    }
    return sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == 0;
}

uint64_t read_process_rss_bytes() noexcept {
    std::ifstream status("/proc/self/status");
    if (!status) {
        return 0;
    }
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            const auto pos = line.find_first_of("0123456789");
            if (pos != std::string::npos) {
                try {
                    const uint64_t kib = std::stoull(line.substr(pos));
                    return kib * 1024ULL;
                } catch (...) {
                    return 0;
                }
            }
            break;
        }
    }
    return 0;
}

}  // namespace cortex::llama_engine
