#include "llama_session.hpp"

#include "cpu_topology.hpp"
#include "llama_memory_hints.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <vector>

#ifdef __ANDROID__
#include <android/log.h>
#include <iostream>
#include <sys/system_properties.h>
#endif

#ifdef CORTEX_HAS_LLAMA_CPP
#include "llama.h"
#include "llama_speculative.hpp"
#ifdef CORTEX_HAS_LLAMA_COMMON
#include "chat.h"
#include "chat-auto-parser.h"
#include "common.h"
#include "sampling.h"
#endif
#ifdef CORTEX_HAS_LLAMA_MTMD
#include "mtmd-helper.h"
#include "mtmd.h"
#endif
#endif

namespace cortex::llama_engine {

#ifdef CORTEX_HAS_LLAMA_COMMON
namespace {

// Template-derived reasoning delimiters used only when upstream deliberately
// returns pure content. The tags come from llama.cpp's own template analysis,
// so this stays model-agnostic across GGUF chat templates.
std::string trim_ascii_whitespace(std::string_view value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin])) != 0) {
        ++begin;
    }
    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) {
        --end;
    }
    return std::string(value.substr(begin, end - begin));
}

struct ReasoningDelimiters {
    std::string start;
    std::string end;
};

ReasoningDelimiters template_reasoning_delimiters(const common_chat_templates_ptr& templates) {
    if (!templates) {
        return {};
    }
    const std::string source = common_chat_templates_source(templates.get());
    common_chat_template tmpl(source, "", "");
    ReasoningDelimiters delimiters;
    if (tmpl.analysis) {
        delimiters.start = trim_ascii_whitespace(tmpl.analysis->reasoning.start);
        delimiters.end = trim_ascii_whitespace(tmpl.analysis->reasoning.end);
    }
    if (!delimiters.start.empty() || !delimiters.end.empty()) {
        return delimiters;
    }

    // Some templates encode reasoning only in the generation prompt, so the
    // differential analyzer leaves both delimiters empty. Derive them by
    // rendering the same probe with thinking on and off. This remains fully
    // template-derived: no model or tag name is hardcoded here.
    autoparser::generation_params probe;
    probe.messages = common_json::array({
        common_json{{"role", "user"}, {"content", "test"}},
    });
    probe.add_generation_prompt = true;
    probe.enable_thinking = true;
    const std::string thinking_prompt = common_chat_template_generation_prompt(tmpl, probe);
    probe.enable_thinking = false;
    const std::string plain_prompt = common_chat_template_generation_prompt(tmpl, probe);

    if (thinking_prompt == plain_prompt) {
        return delimiters;
    }

    // The common prefix is the assistant header. The remaining suffix differs
    // only by the reasoning framing (for example "<think>" versus an empty
    // "<think></think>" prefill), so split it into marker-delimited segments
    // and keep the first/last non-whitespace marker from each rendering.
    const auto segments_for = [&thinking_prompt](const std::string& prompt) {
        size_t common_prefix = 0;
        const size_t max_prefix = std::min(prompt.size(), thinking_prompt.size());
        while (common_prefix < max_prefix && prompt[common_prefix] == thinking_prompt[common_prefix]) {
            ++common_prefix;
        }
        return trim_ascii_whitespace(prompt.substr(common_prefix));
    };
    const std::string thinking_suffix = segments_for(thinking_prompt);
    const std::string plain_suffix = segments_for(plain_prompt);
    const auto first_marker = [](const std::string& value) {
        const size_t begin = value.find_first_of("<[|");
        if (begin == std::string::npos) {
            return std::string{};
        }
        const size_t end = value.find_first_of(">]|", begin);
        return end == std::string::npos ? std::string{} : value.substr(begin, end - begin + 1);
    };
    const auto last_marker = [](const std::string& value) {
        const size_t end = value.find_last_of(">]|");
        if (end == std::string::npos) {
            return std::string{};
        }
        const size_t begin = value.find_last_of("<[|", end);
        return begin == std::string::npos ? std::string{} : value.substr(begin, end - begin + 1);
    };

    delimiters.start = first_marker(thinking_suffix);
    delimiters.end = last_marker(plain_suffix);
    if (delimiters.end.empty()) {
        delimiters.end = last_marker(thinking_suffix);
    }
    return delimiters;
}

// Returns true when the rendered generation prompt ends with an unclosed opening
// reasoning delimiter (for example `<think>\n`), meaning token 0 is already inside
// the reasoning channel. Fully template-derived: no model or tag name is hardcoded.
bool prompt_opens_reasoning(
    std::string_view prompt_text,
    std::string_view start_delim,
    std::string_view end_delim) {
    if (start_delim.empty()) {
        return false;
    }
    size_t trimmed_end = prompt_text.size();
    while (trimmed_end > 0 &&
           std::isspace(static_cast<unsigned char>(prompt_text[trimmed_end - 1])) != 0) {
        --trimmed_end;
    }
    const std::string_view trimmed = prompt_text.substr(0, trimmed_end);
    if (!end_delim.empty() && trimmed.ends_with(end_delim)) {
        return false;
    }
    return trimmed.ends_with(start_delim);
}

// Length of the longest proper suffix of `text` that matches a prefix of `delim`,
// so delimiters split across consecutive token boundaries are never missed or leaked.
size_t longest_delimiter_prefix_suffix(std::string_view text, std::string_view delim) {
    if (delim.size() <= 1 || text.empty()) {
        return 0;
    }
    const size_t max_len = std::min(text.size(), delim.size() - 1);
    for (size_t len = max_len; len > 0; --len) {
        if (text.substr(text.size() - len) == delim.substr(0, len)) {
            return len;
        }
    }
    return 0;
}

}  // namespace
#endif

#ifdef CORTEX_HAS_LLAMA_MTMD
namespace {

// Contract with dev.cortexedge.core.audio.FileAudioBlobWriter: headerless little-endian
// IEEE-754 float32, mono, normalised to [-1, 1], sampled at 16 kHz. Only the raw PCM is
// stored (no RIFF container), because the pipeline already has float samples in memory and
// mtmd consumes PCM F32 directly.
constexpr int32_t kCortexAudioFileSampleRateHz = 16000;

/** Reads a raw f32le mono PCM file into [samples_out]; [error_out] is user-facing. */
bool read_f32le_mono_pcm(const std::string& path, std::vector<float>& samples_out, std::string& error_out) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.good()) {
        error_out = "cannot open audio file";
        return false;
    }
    const std::streamoff size_bytes = file.tellg();
    if (size_bytes <= 0) {
        error_out = "audio file is empty";
        return false;
    }
    if (size_bytes % static_cast<std::streamoff>(sizeof(float)) != 0) {
        error_out = "audio file size is not a multiple of 4 bytes";
        return false;
    }
    file.seekg(0, std::ios::beg);
    std::vector<float> samples(static_cast<size_t>(size_bytes) / sizeof(float));
    if (!file.read(reinterpret_cast<char*>(samples.data()), size_bytes)) {
        error_out = "failed to read audio file";
        return false;
    }
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    for (float& sample : samples) {
        uint32_t bits = 0;
        std::memcpy(&bits, &sample, sizeof(bits));
        bits = __builtin_bswap32(bits);
        std::memcpy(&sample, &bits, sizeof(bits));
    }
#endif
    samples_out = std::move(samples);
    return true;
}

/**
 * Linear-interpolation resampler that mirrors LinearPcmResampler in core/audio-pipeline.
 * Both endpoints are preserved (input position = i * (n_in - 1) / (n_out - 1)), so a
 * matching source rate is a no-op and a constant signal keeps its DC level.
 */
std::vector<float> resample_mono_linear(
    const std::vector<float>& samples, int32_t from_rate_hz, int32_t to_rate_hz) {
    if (samples.empty() || from_rate_hz <= 0 || to_rate_hz <= 0 || from_rate_hz == to_rate_hz) {
        return samples;
    }
    const double exact_count =
        static_cast<double>(samples.size()) * static_cast<double>(to_rate_hz) / static_cast<double>(from_rate_hz);
    size_t out_count = static_cast<size_t>(std::max<long long>(1, std::llround(exact_count)));
    if (out_count == 1) {
        return std::vector<float>{samples.front()};
    }
    if (samples.size() == 1) {
        return std::vector<float>(out_count, samples.front());
    }
    const double step = static_cast<double>(samples.size() - 1) / static_cast<double>(out_count - 1);
    std::vector<float> out(out_count);
    for (size_t i = 0; i < out_count; ++i) {
        const double position = static_cast<double>(i) * step;
        const size_t left = std::min(
            static_cast<size_t>(std::floor(position)), samples.size() - 1);
        const size_t right = std::min(left + 1, samples.size() - 1);
        const float fraction = static_cast<float>(position - static_cast<double>(left));
        out[i] = (left == right) ? samples[left] : samples[left] + (samples[right] - samples[left]) * fraction;
    }
    return out;
}

// One marker in the rendered prompt and the bitmap that must replace it, in prompt order.
// mtmd_tokenize_from_parts requires the media parts to line up one-to-one with the
// markers, so mixed image/audio turns keep a single ordered list.
struct MediaInput {
    bool is_audio = false;
    std::string path;
};

}  // namespace
#endif

#ifdef CORTEX_HAS_LLAMA_CPP
namespace {

static constexpr const char* kMoeOffloadLogTag = "CortexMoeOffload";
static constexpr const char* kMetaGeneralArch = "general.architecture";
static constexpr const char* kMetaExpertCountSuffix = ".expert_count";
static constexpr size_t kMetaValueBufferSize = 256;

// True iff the model's GGUF metadata declares a positive expert count for
// its architecture ("<arch>.expert_count"), i.e. it is a MoE model. Dense
// models have no such key, so they correctly report false.
static bool model_is_moe(const llama_model* model) {
    if (model == nullptr) {
        return false;
    }
    char arch_buf[kMetaValueBufferSize] = {};
    if (llama_model_meta_val_str(model, kMetaGeneralArch, arch_buf, sizeof(arch_buf)) <= 0) {
        return false;
    }
    const std::string key = std::string(arch_buf) + kMetaExpertCountSuffix;
    char val_buf[kMetaValueBufferSize] = {};
    if (llama_model_meta_val_str(model, key.c_str(), val_buf, sizeof(val_buf)) <= 0) {
        return false;
    }
    return std::strtol(val_buf, nullptr, 10) > 0;
}

const char* accelerator_mode_name(AcceleratorMode mode) {
    switch (mode) {
        case CPU: return "CPU";
        case OPENCL: return "OPENCL";
        case VULKAN: return "VULKAN";
        case HEXAGON: return "HEXAGON";
    }
    return "CPU";
}

namespace {

bool ascii_starts_with_ci(std::string_view value, std::string_view prefix) {
    if (value.size() < prefix.size()) {
        return false;
    }
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(value[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

bool ascii_contains_ci(std::string_view value, std::string_view needle) {
    if (needle.empty() || value.size() < needle.size()) {
        return false;
    }
    for (size_t i = 0; i + needle.size() <= value.size(); ++i) {
        if (ascii_starts_with_ci(value.substr(i), needle)) {
            return true;
        }
    }
    return false;
}

}  // namespace

bool resolve_accelerator_devices(AcceleratorMode mode, std::vector<ggml_backend_dev_t>& out) {
    out.clear();
    if (mode == CPU) {
        out = {nullptr};
        return true;
    }
    static constexpr const char* kVulkanPrefix = "Vulkan";
    static constexpr const char* kOpenClName = "OpenCL";
    static constexpr const char* kHexagonPrefix = "HTP";
    const size_t count = ggml_backend_dev_count();
    for (size_t i = 0; i < count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev == nullptr) {
            continue;
        }
        const char* name = ggml_backend_dev_name(dev);
        if (name == nullptr || name[0] == '\0') {
            continue;
        }
        const std::string_view device_name(name);
        bool matches = false;
        switch (mode) {
            case VULKAN: matches = ascii_starts_with_ci(device_name, kVulkanPrefix); break;
            case OPENCL: matches = ascii_contains_ci(device_name, kOpenClName); break;
            case HEXAGON: matches = ascii_starts_with_ci(device_name, kHexagonPrefix); break;
            case CPU: break;
        }
        if (matches) {
            out.push_back(dev);
        }
    }
    out.push_back(nullptr);
    return out.size() > 1;
}

}  // namespace
#endif

namespace {

constexpr const char* kRuntimeDirsLogTag = "CortexLoad";
constexpr const char* kEnvAdspLibraryPath = "ADSP_LIBRARY_PATH";
constexpr const char* kEnvCdspLibraryPath = "CDSP_LIBRARY_PATH";
constexpr const char* kEnvOpenClKernelCacheDir = "GGML_OPENCL_KERNEL_CACHE_DIR";
constexpr const char* kAdspVendorPaths = ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
constexpr const char* kOpenClCacheSubdir = "/cl-cache";

std::mutex& runtime_dirs_mutex() {
    static std::mutex mutex;
    return mutex;
}
bool& runtime_dirs_configured() {
    static bool configured = false;
    return configured;
}
std::string& stored_native_lib_dir() {
    static std::string dir;
    return dir;
}
std::string& stored_cache_dir() {
    static std::string dir;
    return dir;
}

}  // namespace

void LlamaSession::configure_runtime_dirs(const std::string& native_lib_dir,
                                           const std::string& cache_dir) {
    std::lock_guard<std::mutex> lock(runtime_dirs_mutex());
    if (runtime_dirs_configured()) {
        return;
    }
    runtime_dirs_configured() = true;
    stored_native_lib_dir() = native_lib_dir;
    stored_cache_dir() = cache_dir;
    if (!native_lib_dir.empty()) {
        const std::string dsp_path = native_lib_dir + kAdspVendorPaths;
        setenv(kEnvAdspLibraryPath, dsp_path.c_str(), 0);
        setenv(kEnvCdspLibraryPath, dsp_path.c_str(), 0);
    }
    if (!cache_dir.empty()) {
        (void)::mkdir((cache_dir + kOpenClCacheSubdir).c_str(), 0700);
        setenv(kEnvOpenClKernelCacheDir, (cache_dir + kOpenClCacheSubdir).c_str(), 0);
    }
#ifdef __ANDROID__
    __android_log_print(ANDROID_LOG_INFO, kRuntimeDirsLogTag,
                        "configure_runtime_dirs native_lib_dir=%s cache_dir=%s",
                        native_lib_dir.c_str(), cache_dir.c_str());
#endif
}

struct LlamaSession::Impl {
    LoadOptions options{};
    CpuTopology topology{};
    bool loaded = false;

#ifdef CORTEX_HAS_LLAMA_CPP
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;
    std::vector<llama_adapter_lora*> lora_adapters;
#ifdef CORTEX_HAS_LLAMA_COMMON
    common_chat_templates_ptr chat_templates;
    std::unique_ptr<SpeculativeSession> speculative;
#endif
#ifdef CORTEX_HAS_LLAMA_MTMD
    mtmd_context* mtmd_ctx = nullptr;
    mtmd_helper::gen_audio audio_gen;
    bool vision_supported = false;
    bool audio_supported = false;
    bool audio_out_supported = false;
    int32_t audio_out_sample_rate = 0;
#endif

    ~Impl() {
#ifdef CORTEX_HAS_LLAMA_MTMD
        audio_gen.ctx.reset();
        if (mtmd_ctx != nullptr) {
            mtmd_free(mtmd_ctx);
            mtmd_ctx = nullptr;
        }
#endif
#ifdef CORTEX_HAS_LLAMA_COMMON
        // Free the draft model/context before the target context it was
        // paired with: SpeculativeSession queried the target's seq-rm
        // capability against it at creation time.
        speculative.reset();
#endif
        if (ctx != nullptr) {
            llama_free(ctx);
            ctx = nullptr;
        }
        for (llama_adapter_lora* adapter : lora_adapters) {
            if (adapter != nullptr) {
                llama_adapter_lora_free(adapter);
            }
        }
        lora_adapters.clear();
        if (model != nullptr) {
            llama_model_free(model);
            model = nullptr;
        }
    }
#endif
};

LlamaSession::~LlamaSession() = default;

LlamaSession::LlamaSession(LlamaSession&& other) noexcept
    : impl_(std::move(other.impl_)),
      cancel_requested_(other.cancel_requested_.load(std::memory_order_acquire)) {}

LlamaSession& LlamaSession::operator=(LlamaSession&& other) noexcept {
    if (this != &other) {
        impl_ = std::move(other.impl_);
        cancel_requested_.store(
            other.cancel_requested_.load(std::memory_order_acquire),
            std::memory_order_release);
    }
    return *this;
}

std::unique_ptr<LlamaSession> LlamaSession::create(const LoadOptions& opts, std::string& error_out) {
    if (opts.model_path.empty()) {
        error_out = "model_path must not be empty";
        return nullptr;
    }

    std::ifstream probe(opts.model_path, std::ios::binary);
    if (!probe.good()) {
        error_out = "GGUF file is missing or unreadable: " + opts.model_path;
        return nullptr;
    }

    auto session = std::make_unique<LlamaSession>();
    session->impl_ = std::make_unique<Impl>();
    session->impl_->options = opts;
    session->impl_->topology = probe_cpu_topology();

#ifdef CORTEX_HAS_LLAMA_CPP
    static const bool backend_inited = []() {
        static constexpr const char* kLlamaLogTag = "CortexLlama";
        static constexpr const char* kVulkanLogTag = "CortexVulkan";
        static constexpr const char* kHexagonLogTag = "CortexHexagon";
#ifdef __ANDROID__
        // ggml-vulkan reports failures (e.g. "compute pipeline creation failed for ...")
        // via std::cerr, bypassing llama_log_set, so route stderr to logcat too. The
        // function-local static buffer lives for the process lifetime; a mutex
        // serialises accumulation while __android_log_print stays thread-safe.
        class LogcatErrBuf : public std::streambuf {
         public:
            void emit_line() {
                if (!line_.empty()) {
                    __android_log_print(ANDROID_LOG_ERROR, kLlamaLogTag, "%s", line_.c_str());
                    line_.clear();
                }
            }
         protected:
            int_type overflow(int_type c) override {
                std::lock_guard<std::mutex> lock(mutex_);
                if (c != traits_type::eof()) {
                    if (traits_type::to_char_type(c) == '\n') emit_line();
                    else line_.push_back(traits_type::to_char_type(c));
                }
                return traits_type::not_eof(c);
            }
            std::streamsize xsputn(const char* s, std::streamsize n) override {
                std::lock_guard<std::mutex> lock(mutex_);
                for (std::streamsize i = 0; i < n; ++i) {
                    if (s[i] == '\n') emit_line(); else line_.push_back(s[i]);
                }
                return n;
            }
            int sync() override {
                std::lock_guard<std::mutex> lock(mutex_);
                emit_line();
                return 0;
            }
         private:
            std::mutex mutex_;
            std::string line_;
        };
        static LogcatErrBuf logcat_err_buf;
        std::cerr.rdbuf(&logcat_err_buf);
        // Shared debug.* -> env bridge for per-device accelerator tuning,
        // applied before llama_backend_init() reads the GGML_* env vars.
        // Debug-only: release builds have zero debug-prop overhead.
        static constexpr const char* kPropHardwareVulkan = "ro.hardware.vulkan";
        static constexpr const char* kAdrenoVulkanHardware = "adreno";
        static constexpr const char* kEnvForceMmvq = "GGML_VK_FORCE_MMVQ";
        static constexpr const char* kEnvDisableMmvq = "GGML_VK_DISABLE_MMVQ";
        static constexpr const char* kEnvFlagEnabled = "1";
#if defined(__ANDROID__) && defined(CORTEX_ENABLE_DEBUG_PROPS)
        struct EnvPropMapping { const char* prop; const char* env; };
        auto apply_env_prop_mappings =
            [](const EnvPropMapping* mappings, size_t count, const char* log_tag) {
                char value[PROP_VALUE_MAX];
                for (size_t i = 0; i < count; ++i) {
                    const EnvPropMapping& mapping = mappings[i];
                    if (__system_property_get(mapping.prop, value) > 0 && value[0] != '\0' &&
                        setenv(mapping.env, value, 1) == 0) {
                        __android_log_print(ANDROID_LOG_INFO, log_tag,
                                            "applying %s=%s -> %s", mapping.prop, value, mapping.env);
                    }
                }
            };
        static constexpr EnvPropMapping kVulkanMappings[] = {
            {"debug.cortex.vk.disable_idot", "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT"},
            {"debug.cortex.vk.disable_fusion", "GGML_VK_DISABLE_FUSION"},
            {"debug.cortex.vk.disable_gdn_chunked", "GGML_VK_DISABLE_GDN_CHUNKED"},
            {"debug.cortex.vk.disable_fa_sparse", "GGML_VK_FA_SPARSE_DISABLE"},
            {"debug.cortex.vk.disable_f16", "GGML_VK_DISABLE_F16"},
            {"debug.cortex.vk.disable_async", "GGML_VK_DISABLE_ASYNC"},
            {"debug.cortex.vk.disable_coopmat", "GGML_VK_DISABLE_COOPMAT"},
            {"debug.cortex.vk.disable_mmvq", kEnvDisableMmvq},
            {"debug.cortex.vk.force_mmvq", kEnvForceMmvq},
            {"debug.cortex.vk.disable_codegen", "GGML_VK_DISABLE_CODEGEN"},
            {"debug.cortex.vk.max_nodes", "GGML_VK_MAX_NODES_PER_SUBMIT"},
        };
        static constexpr EnvPropMapping kHexagonMappings[] = {
            {"debug.cortex.hex.profile", "GGML_HEXAGON_PROFILE"},
            {"debug.cortex.hex.verbose", "GGML_HEXAGON_VERBOSE"},
            {"debug.cortex.hex.oppoll", "GGML_HEXAGON_OPPOLL"},
            {"debug.cortex.hex.opbatch", "GGML_HEXAGON_OPBATCH"},
            {"debug.cortex.hex.opqueue", "GGML_HEXAGON_OPQUEUE"},
            {"debug.cortex.hex.opfusion", "GGML_HEXAGON_OPFUSION"},
            {"debug.cortex.hex.oplower", "GGML_HEXAGON_OPLOWER"},
            {"debug.cortex.hex.rt_repack", "GGML_HEXAGON_RT_REPACK"},
            {"debug.cortex.hex.power_mode", "GGML_HEXAGON_POWER_MODE"},
            {"debug.cortex.hex.mm_select", "GGML_HEXAGON_MM_SELECT"},
            {"debug.cortex.hex.fa_select", "GGML_HEXAGON_FA_SELECT"},
            {"debug.cortex.hex.gdn_select", "GGML_HEXAGON_GDN_SELECT"},
            {"debug.cortex.hex.ssm_select", "GGML_HEXAGON_SSM_SELECT"},
            {"debug.cortex.hex.nhvx", "GGML_HEXAGON_NHVX"},
            {"debug.cortex.hex.nhmx", "GGML_HEXAGON_NHMX"},
            {"debug.cortex.hex.vtcm_size", "GGML_HEXAGON_VTCM_SIZE"},
            {"debug.cortex.hex.hostbuf", "GGML_HEXAGON_HOSTBUF"},
            {"debug.cortex.hex.mbuf", "GGML_HEXAGON_MBUF"},
            {"debug.cortex.hex.opfilter", "GGML_HEXAGON_OPFILTER"},
        };
        static constexpr EnvPropMapping kMoeCacheMappings[] = {
            {"debug.cortex.moe.trace", "LLAMA_MOE_CACHE_TRACE"},
            {"debug.cortex.moe.direct_io", "LLAMA_MOE_CACHE_DIRECT_IO"},
            {"debug.cortex.moe.in_graph", "LLAMA_MOE_CACHE_IN_GRAPH"},
            {"debug.cortex.moe.warm_mib", "LLAMA_MOE_CACHE_WARM_MIB"},
            {"debug.cortex.moe.hot_file", "LLAMA_MOE_CACHE_HOT_FILE"},
        };
#endif
        auto apply_android_vulkan_debug_props = [&]() {
            char value[PROP_VALUE_MAX];
#ifdef CORTEX_ENABLE_DEBUG_PROPS
            apply_env_prop_mappings(kVulkanMappings,
                                    sizeof(kVulkanMappings) / sizeof(kVulkanMappings[0]),
                                    kVulkanLogTag);
#endif
            // Adreno workaround (all builds): force MMVQ by default unless either
            // MMVQ env var is already set (via debug props in debug builds, or directly).
            if (__system_property_get(kPropHardwareVulkan, value) > 0 &&
                std::strcmp(value, kAdrenoVulkanHardware) == 0 &&
                std::getenv(kEnvDisableMmvq) == nullptr &&
                std::getenv(kEnvForceMmvq) == nullptr &&
                setenv(kEnvForceMmvq, kEnvFlagEnabled, 0) == 0) {
#ifdef CORTEX_ENABLE_DEBUG_PROPS
                __android_log_print(ANDROID_LOG_INFO, kVulkanLogTag,
                                    "Adreno Vulkan: enabling GGML_VK_FORCE_MMVQ=1 by default to "
                                    "avoid Adreno shader-link failure on "
                                    "mul_mat_vec_q4_k_f32_f32 "
                                    "(overridable via debug.cortex.vk.disable_mmvq=1)");
#else
                __android_log_print(ANDROID_LOG_INFO, kVulkanLogTag,
                                    "Adreno Vulkan: enabling GGML_VK_FORCE_MMVQ=1 by default to "
                                    "avoid Adreno shader-link failure on "
                                    "mul_mat_vec_q4_k_f32_f32");
#endif
            }
        };
        auto apply_android_hexagon_debug_props = [&]() {
#ifdef CORTEX_ENABLE_DEBUG_PROPS
            apply_env_prop_mappings(kHexagonMappings,
                                    sizeof(kHexagonMappings) / sizeof(kHexagonMappings[0]),
                                    kHexagonLogTag);
#endif
        };
        auto apply_android_backend_debug_props = [&]() {
            apply_android_vulkan_debug_props();
            apply_android_hexagon_debug_props();
#ifdef CORTEX_ENABLE_DEBUG_PROPS
            apply_env_prop_mappings(kMoeCacheMappings,
                                    sizeof(kMoeCacheMappings) / sizeof(kMoeCacheMappings[0]),
                                    kHexagonLogTag);
#endif
        };
        apply_android_backend_debug_props();
#endif
        // Route ggml/llama.cpp diagnostics to logcat so load/init failures are
        // debuggable on-device instead of vanishing into stderr. Register
        // before llama_backend_init() so early ggml_opencl / ggml_vk /
        // ggml_hex probe logs are captured too.
        llama_log_set([](enum ggml_log_level level, const char* text, void*) {
            if (!text || text[0] == '\0') return;
            android_LogPriority prio;
            switch (level) {
                case GGML_LOG_LEVEL_ERROR: prio = ANDROID_LOG_ERROR; break;
                case GGML_LOG_LEVEL_WARN:  prio = ANDROID_LOG_WARN;  break;
                case GGML_LOG_LEVEL_INFO:
                case GGML_LOG_LEVEL_CONT:  prio = ANDROID_LOG_INFO;  break;
                default:                   prio = ANDROID_LOG_DEBUG; break;
            }
            __android_log_print(prio, kLlamaLogTag, "%s", text);
        }, nullptr);
        llama_backend_init();
        // Log every registered backend once so logcat shows the exact
        // Vulkan/OpenCL/HTP device names resolve_accelerator_devices() matches.
        {
            static constexpr const char* kLoadLogTag = "CortexLoad";
            const size_t dev_count = ggml_backend_dev_count();
            __android_log_print(ANDROID_LOG_INFO, kLoadLogTag,
                                "registered backend devices: count=%zu", dev_count);
            for (size_t i = 0; i < dev_count; ++i) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                const char* name = dev != nullptr ? ggml_backend_dev_name(dev) : nullptr;
                __android_log_print(ANDROID_LOG_INFO, kLoadLogTag,
                                    "registered backend device %zu: %s",
                                    i, (name != nullptr && name[0] != '\0') ? name : "(unnamed)");
            }
        }
        return true;
    }();
    (void)backend_inited;

#if defined(__ANDROID__) && defined(CORTEX_ENABLE_DEBUG_PROPS)
    // Debug-only Hexagon bool overrides ("0"/"1"), read on every create() so
    // HTP behaviour can be benchmarked live on-device without rebuilding.
    // Returns 0/1 for a valid value, -1 when unset or invalid (default kept).
    static constexpr const char* kHexagonLogTag = "CortexHexagon";
    static constexpr const char* kHexPropOpOffload = "debug.cortex.hex.op_offload";
    static constexpr const char* kHexPropOffloadKqv = "debug.cortex.hex.offload_kqv";
    static constexpr const char* kHexPropCpuMoeAll = "debug.cortex.hex.cpu_moe_all";
    static constexpr const char* kHexBoolZero = "0";
    static constexpr const char* kHexBoolOne = "1";
    auto hexagon_bool_prop = [](const char* prop) -> int {
        char value[PROP_VALUE_MAX];
        if (__system_property_get(prop, value) <= 0 || value[0] == '\0') {
            return -1;
        }
        if (std::strcmp(value, kHexBoolZero) == 0) return 0;
        if (std::strcmp(value, kHexBoolOne) == 0) return 1;
        __android_log_print(ANDROID_LOG_WARN, kHexagonLogTag,
                            "ignoring invalid %s=%s (expected 0 or 1)", prop, value);
        return -1;
    };
    static constexpr const char* kHexPropNoCpuRepack = "debug.cortex.hex.no_cpu_repack";
    auto moe_float_prop = [](const char* prop, float lo, float hi) -> float {
        char value[PROP_VALUE_MAX];
        if (__system_property_get(prop, value) <= 0 || value[0] == '\0') {
            return -1.0f;
        }
        char* end = nullptr;
        const float parsed = std::strtof(value, &end);
        if (end == value || end == nullptr || *end != '\0' || !(parsed >= lo && parsed <= hi)) {
            __android_log_print(ANDROID_LOG_WARN, kHexagonLogTag,
                                "ignoring invalid %s=%s (expected %.2f..%.2f)", prop, value, lo, hi);
            return -1.0f;
        }
        return parsed;
    };
#endif

    llama_model_params mparams = llama_model_default_params();
    mparams.load_mode = opts.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    // Lazy tensor paging: read rows of architecture-marked tensors on demand instead of
    // materialising them up front. LAZY_OFF and LAZY_ON are explicit (ON is independent of mmap);
    // LAZY_AUTO (the default) preserves the prior mmap-gated behaviour.
    switch (opts.lazy_mode) {
        case LAZY_OFF:
            mparams.lazy_mode = LLAMA_LAZY_MODE_OFF;
            break;
        case LAZY_ON:
            mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
            break;
        case LAZY_AUTO:
        default:
            mparams.lazy_mode = opts.use_mmap ? LLAMA_LAZY_MODE_ON : LLAMA_LAZY_MODE_OFF;
            break;
    }
    mparams.n_gpu_layers = (opts.accelerator == CPU) ? 0 : opts.gpu_layers;
    mparams.load_mtp = opts.enable_mtp;
    bool no_cpu_repack = opts.accelerator == HEXAGON && opts.moe_cache_mib > 0;
#if defined(__ANDROID__) && defined(CORTEX_ENABLE_DEBUG_PROPS)
    if (const int prop_no_cpu_repack = hexagon_bool_prop(kHexPropNoCpuRepack); prop_no_cpu_repack == 1) {
        no_cpu_repack = true;
    } else if (prop_no_cpu_repack == 0) {
        no_cpu_repack = false;
    }
#endif
    if (no_cpu_repack) {
        mparams.use_extra_bufts = false;
        __android_log_print(ANDROID_LOG_INFO, kHexagonLogTag,
                            "MoE cache on Hexagon: mparams.use_extra_bufts=false (expert tensors stay in plain host memory)");
    }
    // Isolate the requested accelerator: restrict mparams.devices to only
    // matching backends (CPU-only, Vulkan-only, OpenCL-only, or HTP-only)
    // so co-built Vulkan/OpenCL/Hexagon backends cannot leak into each
    // other's loads. selected_devices must outlive llama_model_load_from_file.
    std::vector<ggml_backend_dev_t> selected_devices;
    if (!resolve_accelerator_devices(opts.accelerator, selected_devices)) {
        error_out = std::string("Requested accelerator ") + accelerator_mode_name(opts.accelerator) +
                    " is unavailable in this build or device";
        return nullptr;
    }
    mparams.devices = selected_devices.data();

    __android_log_print(
        ANDROID_LOG_INFO,
        "CortexLoad",
        "model load: mmap=%d lazy_mode=%d path=%s",
        opts.use_mmap ? 1 : 0,
        static_cast<int>(mparams.lazy_mode),
        opts.model_path.c_str());

    // -----------------------------------------------------------------------
    // Hybrid GPU/RAM offload (MoE-aware)
    //
    // Places specific tensors on the CPU buffer type while the rest of the model stays on
    // the accelerator. Only meaningful on GPU accelerators: on CPU everything is already in
    // RAM, and dense models match none of the patterns, so they load exactly as before.
    //
    // Lifetime rule: llama_model_load_from_file walks mparams.tensor_buft_overrides and
    // dereferences each `pattern` pointer, so every std::string backing a pattern must out
    // live the load call. pattern_storage is reserved up front and never grows afterwards,
    // which keeps the c_str() pointers stable for the whole table.
    // -----------------------------------------------------------------------
    std::vector<llama_model_tensor_buft_override> tensor_buft_overrides;
    std::vector<std::string> pattern_storage;
#if defined(__ANDROID__) && defined(CORTEX_ENABLE_DEBUG_PROPS)
    // debug.cortex.hex.cpu_moe_all=0 on HEXAGON: skip the all-experts-on-CPU
    // override so HTP claims HTP-native experts/MTP block on-device (no rebuild).
    const bool hexagon_cpu_moe_all_disabled =
        opts.accelerator == HEXAGON && hexagon_bool_prop(kHexPropCpuMoeAll) == 0;
    if (hexagon_cpu_moe_all_disabled) {
        __android_log_print(ANDROID_LOG_INFO, kHexagonLogTag,
                            "debug.cortex.hex.cpu_moe_all=0: skipping all-experts-on-CPU override");
    }
#else
    const bool hexagon_cpu_moe_all_disabled = false;
#endif
    if (opts.accelerator != CPU) {
        if (opts.offload_large_embeddings_to_cpu) {
            tensor_buft_overrides.push_back(
                {kPerLayerTokenEmbdPattern, ggml_backend_cpu_buffer_type()});
        }

        if (opts.cpu_moe_layers == kCpuMoeLayersAllOnCpu && !hexagon_cpu_moe_all_disabled) {
            // Every routed expert in RAM: one global FFN-expert pattern covers all layers.
#ifdef CORTEX_HAS_LLAMA_COMMON
            tensor_buft_overrides.push_back(llm_ffn_exps_cpu_override());
#else
            tensor_buft_overrides.push_back(
                {kFfnExpertsCpuPattern, ggml_backend_cpu_buffer_type()});
#endif
        } else if (opts.cpu_moe_layers > kCpuMoeLayersAllOnGpu) {
            // First N layers' routed experts in RAM. Clamp to what llama.cpp will actually
            // walk so a huge n-cpu-moe can never overflow the override table.
            const int32_t max_overrides =
                static_cast<int32_t>(llama_max_tensor_buft_overrides());
            const int32_t layer_count = std::min(opts.cpu_moe_layers, max_overrides);
            pattern_storage.reserve(static_cast<size_t>(layer_count));
            for (int32_t layer = 0; layer < layer_count; ++layer) {
                pattern_storage.push_back(std::string(kBlockLayerPatternPrefix) +
                                          std::to_string(layer) + kFfnExpertsCpuPattern);
                tensor_buft_overrides.push_back(
                    {pattern_storage.back().c_str(), ggml_backend_cpu_buffer_type()});
            }
        }

        if (!tensor_buft_overrides.empty()) {
            // llama_model_loader stops at the first entry whose pattern is null.
            tensor_buft_overrides.push_back({nullptr, nullptr});
            mparams.tensor_buft_overrides = tensor_buft_overrides.data();
        }

        __android_log_print(
            ANDROID_LOG_INFO,
            kMoeOffloadLogTag,
            "hybrid offload: accel=%d cpu_moe_layers=%d moe_cache_mib=%d embeddings_cpu=%d overrides=%zu",
            static_cast<int>(opts.accelerator),
            opts.cpu_moe_layers,
            opts.moe_cache_mib,
            opts.offload_large_embeddings_to_cpu ? 1 : 0,
            tensor_buft_overrides.size());
    }

    try {
        session->impl_->model = llama_model_load_from_file(opts.model_path.c_str(), mparams);
        if (session->impl_->model == nullptr) {
            error_out = "llama_model_load_from_file returned null for " + opts.model_path;
            return nullptr;
        }
        __android_log_print(ANDROID_LOG_INFO, "CortexLoad", "model loaded: load_mtp=%d n_layer_nextn=%d n_embd_nextn=%d mem_hint=%d", opts.enable_mtp ? 1 : 0, llama_model_n_layer_nextn(session->impl_->model), llama_model_n_embd_nextn(session->impl_->model), static_cast<int>(opts.memory_hint_mode));
        if (opts.memory_hint_mode != MEM_HINT_OFF) {
            const MemoryHintResult hint_result =
                apply_ple_memory_hints(opts.model_path, opts.memory_hint_mode);
            __android_log_print(ANDROID_LOG_INFO, "CortexMemoryHints",
                                "mode=%d regions=%d bytes=%llu",
                                static_cast<int>(opts.memory_hint_mode),
                                hint_result.regions_advised,
                                static_cast<unsigned long long>(hint_result.bytes_advised));
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(std::max(opts.context_tokens, 512));
        cparams.n_batch = static_cast<uint32_t>(std::clamp(opts.batch_size, 64, 2048));
        cparams.n_ubatch = static_cast<uint32_t>(std::clamp(opts.ubatch_size, 32, static_cast<int32_t>(cparams.n_batch)));
        cparams.flash_attn_type = opts.flash_attention
                                      ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                      : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cparams.n_threads = opts.decode_threads > 0
                                ? opts.decode_threads
                                : session->impl_->topology.recommended_decode_threads();
        cparams.n_threads_batch = opts.prefill_threads > 0
                                      ? opts.prefill_threads
                                      : session->impl_->topology.recommended_prefill_threads();
        cparams.type_k = (opts.kv_quant == Q4_0)   ? GGML_TYPE_Q4_0
                         : (opts.kv_quant == Q8_0) ? GGML_TYPE_Q8_0
                                                   : GGML_TYPE_F16;
        cparams.type_v = cparams.type_k;
        if (opts.accelerator == HEXAGON && opts.kv_quant == Q4_0) {
            cparams.type_k = GGML_TYPE_Q8_0;
            cparams.type_v = GGML_TYPE_Q8_0;
            __android_log_print(ANDROID_LOG_WARN, "CortexLoad",
                                "Hexagon HTP SET_ROWS does not support Q4_0 KV cache; promoting KV cache to Q8_0");
        }
        if (opts.accelerator == CPU) {
            cparams.offload_kqv = false;
            cparams.op_offload = false;
        }
#if defined(__ANDROID__) && defined(CORTEX_ENABLE_DEBUG_PROPS)
        if (opts.accelerator == HEXAGON) {
            if (const int op_offload = hexagon_bool_prop(kHexPropOpOffload); op_offload == 0) {
                cparams.op_offload = false;
                __android_log_print(ANDROID_LOG_INFO, kHexagonLogTag,
                                    "debug.cortex.hex.op_offload=0: cparams.op_offload=false");
            } else if (op_offload == 1) {
                cparams.op_offload = true;
                __android_log_print(ANDROID_LOG_INFO, kHexagonLogTag,
                                    "debug.cortex.hex.op_offload=1: cparams.op_offload=true");
            }
            if (const int offload_kqv = hexagon_bool_prop(kHexPropOffloadKqv); offload_kqv == 0) {
                cparams.offload_kqv = false;
                __android_log_print(ANDROID_LOG_INFO, kHexagonLogTag,
                                    "debug.cortex.hex.offload_kqv=0: cparams.offload_kqv=false");
            } else if (offload_kqv == 1) {
                cparams.offload_kqv = true;
                __android_log_print(ANDROID_LOG_INFO, kHexagonLogTag,
                                    "debug.cortex.hex.offload_kqv=1: cparams.offload_kqv=true");
            }
        }
#endif
        // opts.accelerator != CPU is not sufficient on its own: CPU-only builds
        // (cortex.vulkan=false) register no GPU device even when a GPU accelerator
        // was requested, so also require a GPU/IGPU device to be registered at
        // runtime. llama_moe_cache throws 'MoE cache requires a GPU backend' when
        // there are no devices (CPU fallback), and 'MoE cache requires a MoE model'
        // when moe_cache_size > 0 on a dense (non-MoE) model.
        const bool has_gpu_device = opts.moe_cache_mib > 0 && opts.accelerator != CPU &&
            (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr ||
             ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU) != nullptr);
        const bool is_moe = opts.moe_cache_mib > 0 && opts.accelerator != CPU && has_gpu_device &&
            model_is_moe(session->impl_->model);
        if (opts.accelerator != CPU && opts.moe_cache_mib > 0 && has_gpu_device && is_moe) {
            // Device-side cache for the experts that stay in host memory; zero (the default)
            // disables it, so dense and non-tuned models are unaffected.
            cparams.moe_cache_size =
                static_cast<size_t>(opts.moe_cache_mib) * static_cast<size_t>(kMibBytes);
#if defined(__ANDROID__) && defined(CORTEX_ENABLE_DEBUG_PROPS)
            const float cpu_share = moe_float_prop("debug.cortex.moe.cpu_share", 0.0f, 1.0f);
            if (cpu_share >= 0.0f) {
                cparams.moe_cache_cpu_share = cpu_share;
                __android_log_print(ANDROID_LOG_INFO, kHexagonLogTag,
                    "debug.cortex.moe.cpu_share=%.2f: cparams.moe_cache_cpu_share=%.2f", cpu_share, cpu_share);
            }
#endif
        } else if (opts.accelerator == CPU && opts.moe_cache_mib > 0) {
            __android_log_print(
                ANDROID_LOG_INFO,
                kMoeOffloadLogTag,
                "ignoring moe_cache_mib=%d on CPU accelerator (MoE cache requires a GPU backend)",
                opts.moe_cache_mib);
        } else if (opts.accelerator != CPU && opts.moe_cache_mib > 0 && has_gpu_device && !is_moe) {
            __android_log_print(
                ANDROID_LOG_INFO,
                kMoeOffloadLogTag,
                "ignoring moe_cache_mib=%d for non-MoE (dense) model (MoE cache requires a MoE model)",
                opts.moe_cache_mib);
        } else if (opts.accelerator != CPU && opts.moe_cache_mib > 0) {
            __android_log_print(
                ANDROID_LOG_INFO,
                kMoeOffloadLogTag,
                "ignoring moe_cache_mib=%d: no GPU/IGPU backend device registered "
                "(CPU-only build, e.g. cortex.vulkan=false; MoE cache requires a GPU backend)",
                opts.moe_cache_mib);
        }

#ifdef CORTEX_HAS_LLAMA_COMMON
        // Draft-model speculative decoding needs recurrent-state snapshots
        // covering a full draft round and room for id_last plus the drafts
        // in one batch; size them before the context is created. Only a
        // requested draft model changes the context geometry. Built-in MTP
        // (nextn layers) needs the same n_outputs_max headroom when a draft
        // budget is requested, even without an external draft model.
        uint32_t max_draft = 0;
        if (!opts.draft_model_path.empty() ||
            (opts.enable_mtp && llama_model_n_layer_nextn(session->impl_->model) > 0 &&
             opts.speculative_max_draft_tokens > 0)) {
            max_draft = static_cast<uint32_t>(std::clamp(
                opts.speculative_max_draft_tokens > 0 ? opts.speculative_max_draft_tokens : 8,
                SpeculativeSession::kMinDraftTokens,
                SpeculativeSession::kMaxDraftTokens));
            cparams.n_rs_seq = max_draft;
            cparams.n_outputs_max = max_draft + 1;
        }
#endif
        restrict_to_non_efficiency_cores(session->impl_->topology);
        session->impl_->ctx = llama_init_from_model(session->impl_->model, cparams);
        if (session->impl_->ctx == nullptr) {
            error_out = "llama_init_from_model failed (likely OOM for requested context)";
            return nullptr;
        }

        if (!opts.lora_adapters.empty()) {
            std::vector<llama_adapter_lora*> loaded_ptrs;
            std::vector<float> loaded_scales;
            loaded_ptrs.reserve(opts.lora_adapters.size());
            loaded_scales.reserve(opts.lora_adapters.size());
            for (const auto& [path, scale] : opts.lora_adapters) {
                llama_adapter_lora* adapter = llama_adapter_lora_init(session->impl_->model, path.c_str());
                if (adapter != nullptr) {
                    const float clamped_scale = std::clamp(scale, 0.0f, 2.0f);
                    session->impl_->lora_adapters.push_back(adapter);
                    loaded_ptrs.push_back(adapter);
                    loaded_scales.push_back(clamped_scale);
                    __android_log_print(ANDROID_LOG_INFO, "CortexLora",
                                        "loaded LoRA adapter path=%s scale=%f", path.c_str(), clamped_scale);
                } else {
                    __android_log_print(ANDROID_LOG_WARN, "CortexLora",
                                        "failed to load LoRA adapter path=%s; continuing without it", path.c_str());
                }
            }
            if (!loaded_ptrs.empty()) {
                const int32_t rc = llama_set_adapters_lora(
                    session->impl_->ctx, loaded_ptrs.data(), loaded_ptrs.size(), loaded_scales.data());
                __android_log_print(ANDROID_LOG_INFO, "CortexLora",
                                    "llama_set_adapters_lora rc=%d adapters=%zu", rc, loaded_ptrs.size());
            }
        }

#ifdef CORTEX_HAS_LLAMA_COMMON
        // Pair the draft model with the target context while it is still
        // empty: common_context_can_seq_rm() clears context memory, so this
        // must happen before any prefill. A disabled or incompatible draft
        // must never fail the model load -- log and fall back to ordinary
        // non-speculative decoding.
        if (!opts.draft_model_path.empty()) {
            std::string spec_info;
            try {
                auto speculative = SpeculativeSession::create(
                    session->impl_->ctx,
                    opts.draft_model_path,
                    static_cast<int32_t>(max_draft),
                    opts.accelerator == CPU ? 0 : opts.gpu_layers,
                    cparams.n_threads,
                    cparams.n_threads_batch,
                    opts.use_mmap,
                    opts.accelerator != CPU,
                    opts.flash_attention,
                    spec_info);
                if (speculative) {
                    session->impl_->speculative = std::move(speculative);
                } else {
                    __android_log_print(ANDROID_LOG_INFO, "CortexSpeculative", "%s", spec_info.c_str());
                }
            } catch (const std::exception& ex) {
                __android_log_print(ANDROID_LOG_INFO, "CortexSpeculative",
                                    "speculative decoding unavailable: %s", ex.what());
            } catch (...) {
                __android_log_print(ANDROID_LOG_INFO, "CortexSpeculative",
                                    "speculative decoding unavailable: unknown exception");
            }
        } else if (opts.enable_mtp && max_draft > 0 && llama_model_n_layer_nextn(session->impl_->model) > 0) {
            std::string spec_info;
            try {
                auto speculative = SpeculativeSession::create_mtp(
                    session->impl_->ctx,
                    static_cast<int32_t>(max_draft),
                    cparams.n_threads,
                    cparams.n_threads_batch,
                    opts.accelerator != CPU,
                    opts.flash_attention,
                    spec_info);
                if (speculative) {
                    session->impl_->speculative = std::move(speculative);
                } else {
                    __android_log_print(ANDROID_LOG_INFO, "CortexSpeculative", "%s", spec_info.c_str());
                }
            } catch (const std::exception& ex) {
                __android_log_print(ANDROID_LOG_INFO, "CortexSpeculative",
                                    "speculative decoding unavailable: %s", ex.what());
            } catch (...) {
                __android_log_print(ANDROID_LOG_INFO, "CortexSpeculative",
                                    "speculative decoding unavailable: unknown exception");
            }
        }
#endif

        session->impl_->vocab = llama_model_get_vocab(session->impl_->model);
#ifdef CORTEX_HAS_LLAMA_COMMON
        session->impl_->chat_templates = common_chat_templates_init(
            session->impl_->model, opts.chat_template_override);
        __android_log_print(
            ANDROID_LOG_INFO,
            "CortexChatTemplate",
            "native chat template source_bytes=%zu explicit=%d override=%d",
            session->impl_->chat_templates ? common_chat_templates_source(session->impl_->chat_templates.get()).size() : 0,
            session->impl_->chat_templates && common_chat_templates_was_explicit(session->impl_->chat_templates.get()) ? 1 : 0,
            opts.chat_template_override.empty() ? 0 : 1);
#endif
#ifdef CORTEX_HAS_LLAMA_MTMD
        if (!opts.projector_path.empty()) {
            std::ifstream projector_probe(opts.projector_path, std::ios::binary);
            if (!projector_probe.good()) {
                error_out = "multimodal projector is missing or unreadable: " + opts.projector_path;
                return nullptr;
            }
            mtmd_context_params mparams = mtmd_context_params_default();
            mparams.use_gpu = opts.accelerator != CPU;
            mparams.print_timings = false;
            mparams.n_threads = opts.decode_threads > 0
                                    ? opts.decode_threads
                                    : session->impl_->topology.recommended_decode_threads();
            mparams.flash_attn_type = opts.flash_attention
                                          ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                          : LLAMA_FLASH_ATTN_TYPE_DISABLED;
            mparams.warmup = true;
            const uint32_t n_ubatch = llama_n_ubatch(session->impl_->ctx);
            if (n_ubatch > 0) {
                mparams.image_max_tokens = static_cast<int>(n_ubatch);
                mparams.image_min_tokens = std::min(mparams.image_min_tokens, mparams.image_max_tokens);
            }
            session->impl_->mtmd_ctx = mtmd_init_from_file(
                opts.projector_path.c_str(), session->impl_->model, mparams);
            if (session->impl_->mtmd_ctx == nullptr) {
                error_out = "mtmd_init_from_file failed for projector: " + opts.projector_path;
                return nullptr;
            }
            const auto caps = mtmd_helper_get_capabilities(
                session->impl_->model, session->impl_->mtmd_ctx);
            session->impl_->vision_supported = caps.vision;
            session->impl_->audio_supported = caps.audio;
            const auto audio_gen_info = mtmd_gen_audio_get_info(session->impl_->mtmd_ctx);
            if (audio_gen_info.type != MTMD_GEN_AUDIO_TYPE_NONE) {
                session->impl_->audio_gen.init(session->impl_->ctx, session->impl_->mtmd_ctx);
                session->impl_->audio_out_supported = session->impl_->audio_gen.valid();
                session->impl_->audio_out_sample_rate = audio_gen_info.sample_rate;
            }
            __android_log_print(
                ANDROID_LOG_INFO,
                "CortexChatTemplate",
                "native mtmd loaded vision=%d audio_in=%d audio_out=%d gen_type=%d out_rate=%d",
                caps.vision ? 1 : 0,
                caps.audio ? 1 : 0,
                session->impl_->audio_out_supported ? 1 : 0,
                static_cast<int>(audio_gen_info.type),
                audio_gen_info.sample_rate);
        }
#endif
        session->impl_->loaded = true;
    } catch (const std::exception& ex) {
        error_out = std::string("llama.cpp load exception: ") + ex.what();
        return nullptr;
    } catch (...) {
        error_out = "llama.cpp unknown load exception";
        return nullptr;
    }
#else
    // Diagnostic stub mode until third_party/llama.cpp is fetched for full NDK builds
    session->impl_->loaded = true;
#endif

    return session;
}

bool LlamaSession::supports_native_audio_out() const noexcept {
#ifdef CORTEX_HAS_LLAMA_MTMD
    return impl_ && impl_->loaded && impl_->audio_out_supported && impl_->audio_gen.valid();
#else
    return false;
#endif
}

bool LlamaSession::generate(
    const GenerateOptions& opts,
    const TokenCallback& on_token,
    GenerationStats& stats_out,
    std::string& error_out,
    const AudioPcmCallback& on_audio_pcm) {
    if (!is_loaded()) {
        error_out = "LlamaSession is not loaded";
        return false;
    }

    cancel_requested_.store(false, std::memory_order_release);
    restrict_to_non_efficiency_cores(impl_->topology);

    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    uint64_t peak_rss = read_process_rss_bytes();

#ifdef CORTEX_HAS_LLAMA_CPP
    llama_set_embeddings(impl_->ctx, false);
    llama_set_causal_attn(impl_->ctx, true);
    llama_sampler* sampler = nullptr;
    try {
    const llama_vocab* vocab = impl_->vocab;
    bool initial_in_thinking = false;
#ifdef CORTEX_HAS_LLAMA_COMMON
    std::string prompt_text = opts.prompt;
    bool templated_prompt = false;
    std::string thinking_start_tag;
    std::vector<std::string> thinking_end_tags;
    ReasoningDelimiters reasoning_delimiters;
    std::string effective_reasoning_start;
    std::string effective_reasoning_end;
    std::unique_ptr<common_chat_session> chat_session;
#ifdef CORTEX_HAS_LLAMA_MTMD
    std::vector<MediaInput> media_inputs;
#endif
    if (impl_->chat_templates && !opts.messages.empty()) {
        common_chat_templates_inputs inputs;
        inputs.messages.reserve(opts.messages.size());
        std::string media_marker;
#ifdef CORTEX_HAS_LLAMA_MTMD
        if (impl_->mtmd_ctx != nullptr) {
            // mtmd_tokenize splits the rendered prompt on the context's own
            // marker, so the template and tokenizer must agree on one string.
            // A random per-request marker prevents user text from spoofing it.
            static thread_local std::mt19937_64 marker_rng{std::random_device{}()};
            std::uniform_int_distribution<uint64_t> marker_dist;
            media_marker = "<__cortex_media_" + std::to_string(marker_dist(marker_rng)) + "__>";
        }
#endif
        for (const auto& message : opts.messages) {
            common_chat_msg msg;
            msg.role = message.role;
            msg.reasoning_content = message.reasoning_content;
            for (const auto& part : message.content_parts) {
#ifdef CORTEX_HAS_LLAMA_MTMD
                if (part.first == "image" || part.first == "audio") {
                    // Both media kinds render as one marker per part, in message order: the
                    // prompt-wide marker list and this list must stay aligned for
                    // mtmd_tokenize_from_parts. The bitmap kind is decided per input at
                    // load time from MediaInput::is_audio.
                    if (!media_marker.empty()) {
                        msg.content_parts.push_back({"media_marker", media_marker, {}});
                        media_inputs.push_back(MediaInput{part.first == "audio", part.second});
                    }
                    // Without a loaded projector there is no native consumer for the bytes;
                    // the message text still travels, matching the previous behaviour.
                    continue;
                }
#else
                // Diagnostic stub build: no mtmd, no media consumer.
                if (part.first == "image") {
                    continue;
                }
#endif
                msg.content_parts.push_back({part.first, part.second, {}});
            }
            // Upstream rejects a message carrying both plain content and typed
            // parts. Preserve structure when parts exist; otherwise use plain text.
            if (msg.content_parts.empty()) {
                msg.content = message.content;
            }
            inputs.messages.push_back(std::move(msg));
        }
        inputs.json_schema = "";
        inputs.grammar = opts.gbnf_grammar;
        inputs.add_generation_prompt = !opts.messages.empty() && opts.messages.back().role != "assistant";
        inputs.use_jinja = true;
        inputs.enable_thinking = opts.enable_thinking;
        if (!opts.reasoning_effort.empty()) {
            // common/chat.cpp runs json::parse over every chat_template_kwargs value, so the
            // effort must travel as a JSON string literal (e.g. "\"high\""), not raw text.
            inputs.chat_template_kwargs["reasoning_effort"] =
                common_json(opts.reasoning_effort).dump();
        }
        // Use direct Jinja rendering rather than the differential autoparser.
        // Cortex only needs the rendered prompt now and streams the model's
        // reasoning/content deltas itself; templates that the autoparser cannot
        // model (notably LFM3's deferred-tool format) must still render.
        inputs.force_pure_content = true;
        common_chat_session_params session_params;
        session_params.media_marker = media_marker;
        try {
            chat_session = std::make_unique<common_chat_session>(
                impl_->chat_templates.get(), vocab, inputs, session_params);
        } catch (const std::exception& ex) {
            __android_log_print(
                ANDROID_LOG_ERROR,
                "CortexChatTemplate",
                "native chat session construction failed: %s",
                ex.what());
            error_out = std::string("chat template rendering failed: ") + ex.what();
            return false;
        }
        prompt_text = chat_session->prompt().str();
        templated_prompt = true;
        thinking_start_tag = chat_session->thinking_start_tag();
        thinking_end_tags = chat_session->thinking_end_tags();
        reasoning_delimiters = template_reasoning_delimiters(impl_->chat_templates);
        effective_reasoning_start = !reasoning_delimiters.start.empty()
            ? reasoning_delimiters.start
            : thinking_start_tag;
        effective_reasoning_end = !reasoning_delimiters.end.empty()
            ? reasoning_delimiters.end
            : (!thinking_end_tags.empty() ? thinking_end_tags.front() : std::string{});
        initial_in_thinking = opts.enable_thinking &&
            prompt_opens_reasoning(prompt_text, effective_reasoning_start, effective_reasoning_end);
        __android_log_print(
            ANDROID_LOG_INFO,
            "CortexChatTemplate",
            "native prompt_bytes=%zu format=%d thinking_start=%s split_start=%s split_end=%s initial_in_thinking=%d",
            prompt_text.size(),
            static_cast<int>(chat_session->format()),
            thinking_start_tag.c_str(),
            effective_reasoning_start.c_str(),
            effective_reasoning_end.c_str(),
            initial_in_thinking ? 1 : 0);
    }
#ifdef CORTEX_HAS_LLAMA_MTMD
    // Routing can select NATIVE_AUDIO_DIRECT from the bundle capability alone, so a missing
    // projector must fail loudly instead of letting the model answer a question it never
    // heard. Audio parts are dropped during rendering when no mtmd context exists.
    if (templated_prompt && impl_->mtmd_ctx == nullptr && !opts.messages.empty()) {
        for (const auto& message : opts.messages) {
            for (const auto& part : message.content_parts) {
                if (part.first == "audio") {
                    error_out = "native audio input requires a multimodal projector (mmproj) for this model";
                    __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "mtmd failure: %s", error_out.c_str());
                    return false;
                }
            }
        }
    }
#endif
#endif
    std::vector<llama_token> prompt_tokens;
#ifdef CORTEX_HAS_LLAMA_COMMON
    if (templated_prompt) {
        // Template-rendered prompts already own their BOS/EOS framing. Match
        // upstream server behavior: tokenize specials, but do not ask the
        // tokenizer to add another BOS.
        prompt_tokens = common_tokenize(vocab, prompt_text, false, true);
    } else {
#endif
        const int32_t n_prompt_est = -llama_tokenize(
            vocab, prompt_text.c_str(), static_cast<int32_t>(prompt_text.size()), nullptr, 0, true, true);
        if (n_prompt_est <= 0) {
            error_out = "Prompt tokenization failed";
            return false;
        }
        prompt_tokens.assign(static_cast<size_t>(n_prompt_est), 0);
        if (llama_tokenize(
                vocab,
                prompt_text.c_str(),
                static_cast<int32_t>(prompt_text.size()),
                prompt_tokens.data(),
                n_prompt_est,
                true,
                true) < 0) {
            error_out = "Prompt tokenization error";
            return false;
        }
#ifdef CORTEX_HAS_LLAMA_COMMON
    }
#endif
    // For native audio-to-audio models (e.g. LFM3-Audio-2B), peel off the trailing assistant
    // turn header before prefill so mtmd_helper::gen_audio can append <|mixed_start|> cleanly
    // at the start of the response.
    std::string audio_gen_prompt_suffix;
    const bool use_native_audio_out =
        opts.request_audio_output && supports_native_audio_out() && static_cast<bool>(on_audio_pcm);
#ifdef CORTEX_HAS_LLAMA_MTMD
    if (use_native_audio_out && !prompt_text.empty()) {
        constexpr std::string_view kAssistantHeader = "<|im_start|>assistant\n";
        if (prompt_text.size() > kAssistantHeader.size() &&
            prompt_text.compare(prompt_text.size() - kAssistantHeader.size(),
                                kAssistantHeader.size(),
                                kAssistantHeader) == 0) {
            audio_gen_prompt_suffix.assign(kAssistantHeader);
            prompt_text.erase(prompt_text.size() - kAssistantHeader.size());
        } else {
            audio_gen_prompt_suffix = "\n";
        }
        // Re-tokenize text fallback prompt in case multimodal prefill is not taken.
#ifdef CORTEX_HAS_LLAMA_COMMON
        if (templated_prompt) {
            prompt_tokens = common_tokenize(vocab, prompt_text, false, true);
        } else
#endif
        {
            const int32_t n_est = -llama_tokenize(
                vocab, prompt_text.c_str(), static_cast<int32_t>(prompt_text.size()), nullptr, 0, true, true);
            if (n_est > 0) {
                prompt_tokens.assign(static_cast<size_t>(n_est), 0);
                llama_tokenize(
                    vocab,
                    prompt_text.c_str(),
                    static_cast<int32_t>(prompt_text.size()),
                    prompt_tokens.data(),
                    n_est,
                    true,
                    true);
            }
        }
    }
#endif
    const int32_t n_prompt_est = static_cast<int32_t>(prompt_tokens.size());
    llama_pos current_n_past = 0;

    llama_memory_clear(llama_get_memory(impl_->ctx), true);

#ifdef CORTEX_HAS_LLAMA_MTMD
    bool multimodal_prefilled = false;
    if (templated_prompt && impl_->mtmd_ctx != nullptr && !media_inputs.empty()) {
        size_t image_count = 0;
        size_t audio_count = 0;
        for (const auto& media : media_inputs) {
            if (media.is_audio) {
                ++audio_count;
            } else {
                ++image_count;
            }
        }
        if (image_count > 0 && !impl_->vision_supported) {
            error_out = "loaded multimodal projector does not support vision input";
            __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "mtmd failure: %s", error_out.c_str());
            return false;
        }
        if (audio_count > 0 && !impl_->audio_supported) {
            error_out = "loaded multimodal projector does not support audio input";
            __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "mtmd failure: %s", error_out.c_str());
            return false;
        }
        const std::string marker = chat_session ? chat_session->media_marker() : std::string{};
        if (marker.empty() || prompt_text.find(marker) == std::string::npos) {
            error_out = "chat template did not render the media marker for media input";
            __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "mtmd failure: %s marker_empty=%d prompt_bytes=%zu", error_out.c_str(), marker.empty() ? 1 : 0, prompt_text.size());
            return false;
        }
        __android_log_print(
            ANDROID_LOG_INFO,
            "CortexChatTemplate",
            "native mtmd prefill start images=%zu audios=%zu prompt_bytes=%zu marker_bytes=%zu",
            image_count,
            audio_count,
            prompt_text.size(),
            marker.size());
        std::vector<mtmd_bitmap*> bitmaps;
        std::vector<mtmd_helper_video*> videos;
        // RAII-by-hand: every early return below must release both lists, or a failed
        // multimodal turn leaks the decoded bitmaps/decoder contexts.
        auto release_media = [&bitmaps, &videos]() {
            for (auto* bitmap : bitmaps) mtmd_bitmap_free(bitmap);
            bitmaps.clear();
            for (auto* video : videos) mtmd_helper_video_free(video);
            videos.clear();
        };
        const int32_t audio_target_rate_hz =
            (audio_count > 0) ? mtmd_get_audio_sample_rate(impl_->mtmd_ctx) : -1;
        for (const auto& media : media_inputs) {
            if (!media.is_audio) {
                auto loaded = mtmd_helper_bitmap_init_from_file(
                    impl_->mtmd_ctx, media.path.c_str(), false, mtmd_helper_init_opt_default());
                if (loaded.bitmap == nullptr) {
                    release_media();
                    error_out = "failed to decode image input: " + media.path;
                    __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "mtmd failure: %s", error_out.c_str());
                    return false;
                }
                bitmaps.push_back(loaded.bitmap);
                if (loaded.video_ctx != nullptr) videos.push_back(loaded.video_ctx);
                continue;
            }
            // Audio part: FileAudioBlobWriter wrote headerless f32le mono PCM at 16 kHz.
            // Resample to the projector's expected rate before handing the clip to mtmd;
            // LFM3 (and Whisper-style towers) use 16 kHz, so this is normally a no-op.
            std::vector<float> pcm;
            std::string load_error;
            if (!read_f32le_mono_pcm(media.path, pcm, load_error)) {
                release_media();
                error_out = "failed to load audio input " + media.path + ": " + load_error;
                __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "mtmd failure: %s", error_out.c_str());
                return false;
            }
            const bool resampled =
                audio_target_rate_hz > 0 && audio_target_rate_hz != kCortexAudioFileSampleRateHz;
            if (resampled) {
                pcm = resample_mono_linear(pcm, kCortexAudioFileSampleRateHz, audio_target_rate_hz);
            }
            mtmd_bitmap* bitmap = mtmd_bitmap_init_from_audio(pcm.size(), pcm.data());
            if (bitmap == nullptr) {
                release_media();
                error_out = "failed to create audio bitmap for " + media.path;
                __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "mtmd failure: %s samples=%zu rate_hz=%d", error_out.c_str(), pcm.size(), audio_target_rate_hz);
                return false;
            }
            bitmaps.push_back(bitmap);
            __android_log_print(
                ANDROID_LOG_INFO,
                "CortexChatTemplate",
                "native mtmd audio clip samples=%zu source_rate_hz=%d target_rate_hz=%d resampled=%d",
                pcm.size(),
                kCortexAudioFileSampleRateHz,
                audio_target_rate_hz,
                resampled ? 1 : 0);
        }
        struct Segment {
            bool is_media = false;
            std::string text;
        };
        std::vector<Segment> segments;
        size_t seg_start = 0;
        while (true) {
            const size_t pos = prompt_text.find(marker, seg_start);
            if (pos == std::string::npos) break;
            if (pos > seg_start) {
                segments.push_back({false, prompt_text.substr(seg_start, pos - seg_start)});
            }
            segments.push_back({true, {}});
            seg_start = pos + marker.size();
        }
        if (seg_start < prompt_text.size()) {
            segments.push_back({false, prompt_text.substr(seg_start)});
        }
        size_t media_count = 0;
        for (const auto& segment : segments) {
            if (segment.is_media) ++media_count;
        }
        if (media_count != bitmaps.size()) {
            release_media();
            error_out = "media marker count does not match media count";
            __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "mtmd failure: %s markers=%zu images=%zu audios=%zu", error_out.c_str(), media_count, image_count, audio_count);
            return false;
        }
        std::vector<mtmd_input_text> texts(segments.size());
        std::vector<mtmd_input_part> parts(segments.size());
        std::vector<const mtmd_input_part*> parts_ptr(segments.size());
        size_t bitmap_index = 0;
        for (size_t i = 0; i < segments.size(); ++i) {
            if (segments[i].is_media) {
                parts[i] = {nullptr, bitmaps[bitmap_index++]};
            } else {
                texts[i] = {segments[i].text.data(), segments[i].text.size(), true, true};
                parts[i] = {&texts[i], nullptr};
            }
            parts_ptr[i] = &parts[i];
        }
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const int32_t tokenize_res = mtmd_tokenize_from_parts(
            impl_->mtmd_ctx, chunks, parts_ptr.data(), parts_ptr.size(), false);
        if (tokenize_res != 0) {
            mtmd_input_chunks_free(chunks);
            release_media();
            error_out = "mtmd_tokenize failed with code " + std::to_string(tokenize_res);
            __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "mtmd failure: %s", error_out.c_str());
            return false;
        }
        llama_pos new_n_past = 0;
        const int32_t eval_res = mtmd_helper_eval_chunks(
            impl_->mtmd_ctx,
            impl_->ctx,
            chunks,
            0,
            0,
            std::max(1, impl_->options.batch_size),
            true,
            &new_n_past);
        const int32_t prompt_token_count = static_cast<int32_t>(mtmd_helper_get_n_tokens(chunks));
        mtmd_input_chunks_free(chunks);
        release_media();
        if (eval_res != 0) {
            error_out = "mtmd multimodal prefill failed with code " + std::to_string(eval_res);
            __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "mtmd failure: %s tokens=%d", error_out.c_str(), prompt_token_count);
            return false;
        }
        multimodal_prefilled = true;
        current_n_past = new_n_past;
        __android_log_print(
            ANDROID_LOG_INFO,
            "CortexChatTemplate",
            "native multimodal prefill tokens=%d positions=%d images=%zu audios=%zu",
            prompt_token_count,
            static_cast<int>(new_n_past),
            image_count,
            audio_count);
        // prompt_tokens is only the text-token count here; stats below use n_prompt_est.
    }
    if (!multimodal_prefilled) {
#endif
    // Guard the context window first: a prompt that fills (or overflows) the
    // context leaves no room for generation and llama_decode would fail with
    // an opaque -1, so fail cleanly with a descriptive message instead.
    const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(impl_->ctx));
    if (n_prompt_est > n_ctx - 16) {
        error_out = "Prompt exceeds context window (" + std::to_string(n_prompt_est) +
                    " tokens > " + std::to_string(n_ctx) + " n_ctx)";
        __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "%s", error_out.c_str());
        return false;
    }
    // Chunk the prefill into llama_n_batch-sized slices: A2UI/multi-turn
    // prompts routinely exceed the default n_batch (512), and passing more
    // tokens than llama_n_batch(ctx) in a single llama_batch_get_one fails
    // immediately with code -1.
    const int32_t max_batch = std::max<int32_t>(1, static_cast<int32_t>(llama_n_batch(impl_->ctx)));
    for (int32_t offset = 0; offset < n_prompt_est; offset += max_batch) {
        if (cancel_requested_.load(std::memory_order_acquire)) {
            error_out = "cancelled";
            return false;
        }
        const int32_t chunk_len = std::min(max_batch, n_prompt_est - offset);
        llama_batch batch = llama_batch_get_one(prompt_tokens.data() + offset, chunk_len);
        const int32_t decode_rc = llama_decode(impl_->ctx, batch);
        if (decode_rc != 0) {
            error_out = "llama_decode failed during prefill at offset " +
                        std::to_string(offset) + "/" + std::to_string(n_prompt_est) +
                        " (chunk=" + std::to_string(chunk_len) + ", rc=" + std::to_string(decode_rc) + ")";
            __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "%s", error_out.c_str());
            return false;
        }
#ifdef CORTEX_HAS_LLAMA_COMMON
        // Let draft implementations observe the prompt context chunk by chunk.
        if (impl_->speculative) {
            impl_->speculative->process_prompt_chunk(
                impl_->ctx, prompt_tokens.data() + offset, chunk_len, offset);
        }
#endif
    }
    current_n_past = static_cast<llama_pos>(n_prompt_est);
#ifdef CORTEX_HAS_LLAMA_MTMD
    }
#endif

    const auto t_after_prefill = Clock::now();
    const double prefill_ms =
        std::chrono::duration<double, std::milli>(t_after_prefill - t_start).count();

#ifdef CORTEX_HAS_LLAMA_MTMD
    if (use_native_audio_out && current_n_past > 0 && !audio_gen_prompt_suffix.empty()) {
        struct EmbeddingsScope {
            llama_context* ctx;
            explicit EmbeddingsScope(llama_context* c) : ctx(c) { llama_set_embeddings(ctx, true); }
            ~EmbeddingsScope() { llama_set_embeddings(ctx, false); }
        } embd_scope(impl_->ctx);

        auto sparams = llama_sampler_chain_default_params();
        sampler = llama_sampler_chain_init(sparams);
        if (opts.temperature <= 0.0F) {
            llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
        } else {
            if (opts.repeat_penalty > 1.0F) {
                llama_sampler_chain_add(
                    sampler,
                    llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, opts.repeat_penalty, 0.0F, 0.0F));
            }
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(opts.top_k));
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(opts.top_p, 1));
            if (opts.min_p > 0.0F) {
                llama_sampler_chain_add(sampler, llama_sampler_init_min_p(opts.min_p, 1));
            }
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(opts.temperature));
            llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
        }

        mtmd_helper::gen_audio::inp ginp;
        ginp.set_prompt(audio_gen_prompt_suffix);
        ginp.data.seq_id = 0;
        ginp.data.n_past = static_cast<int32_t>(current_n_past);
        ginp.data.seed = UINT32_MAX;
        ginp.data.stream = true;
        ginp.data.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
        ginp.data.out_mode = MTMD_HELPER_GEN_AUDIO_OUT_MIXED;
        ginp.data.temp = -1.0f;

        if (impl_->audio_gen.set_input(ginp.get()) != 0) {
            llama_sampler_free(sampler);
            sampler = nullptr;
            error_out = "mtmd_helper_gen_audio set_input failed";
            __android_log_print(ANDROID_LOG_ERROR, "CortexNativeAudio", "%s", error_out.c_str());
            return false;
        }
        const int32_t gen_batch = std::max<int32_t>(1, static_cast<int32_t>(llama_n_batch(impl_->ctx)));
        int32_t prompt_rc = 0;
        while ((prompt_rc = impl_->audio_gen.step_prompt(gen_batch)) > 0) {
            if (cancel_requested_.load(std::memory_order_acquire)) {
                impl_->audio_gen.reset();
                llama_sampler_free(sampler);
                sampler = nullptr;
                error_out = "cancelled";
                return false;
            }
        }
        if (prompt_rc < 0) {
            impl_->audio_gen.reset();
            llama_sampler_free(sampler);
            sampler = nullptr;
            error_out = "mtmd_helper_gen_audio step_prompt failed";
            __android_log_print(ANDROID_LOG_ERROR, "CortexNativeAudio", "%s", error_out.c_str());
            return false;
        }

        const int32_t n_embd = llama_model_n_embd(impl_->model);
        const float* initial_h = llama_get_embeddings_ith(impl_->ctx, -1);
        if (initial_h == nullptr) {
            impl_->audio_gen.reset();
            llama_sampler_free(sampler);
            sampler = nullptr;
            error_out = "llama_get_embeddings_ith returned null for native audio generation";
            __android_log_print(ANDROID_LOG_ERROR, "CortexNativeAudio", "%s", error_out.c_str());
            return false;
        }
        std::vector<float> h_state(initial_h, initial_h + n_embd);

        int32_t generated = 0;
        double ttft_ms = prefill_ms;
        bool callback_cancelled = false;
        const int32_t max_steps = std::max<int32_t>(
            opts.max_new_tokens > 0 ? opts.max_new_tokens : 512,
            impl_->audio_gen.max_frames(512));

        __android_log_print(
            ANDROID_LOG_INFO,
            "CortexNativeAudio",
            "starting native audio-out loop n_past=%d max_steps=%d out_rate=%d",
            static_cast<int>(current_n_past),
            static_cast<int>(max_steps),
            impl_->audio_out_sample_rate);

        auto flush_audio_chunk = [&]() -> bool {
            int32_t out_rate = impl_->audio_out_sample_rate;
            const char* out_data = nullptr;
            size_t out_len = 0;
            if (impl_->audio_gen.get_output(&out_rate, &out_data, &out_len) == 0 &&
                out_data != nullptr && out_len >= sizeof(float)) {
                const size_t n_samples = out_len / sizeof(float);
                if (generated == 0) {
                    ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                }
                if (!on_audio_pcm(reinterpret_cast<const float*>(out_data), n_samples, out_rate)) {
                    callback_cancelled = true;
                    return false;
                }
            }
            return true;
        };

        for (int32_t step = 0; step < max_steps; ++step) {
            if (cancel_requested_.load(std::memory_order_acquire) || callback_cancelled) {
                callback_cancelled = true;
                break;
            }
            llama_token sampled_tok = LLAMA_TOKEN_NULL;
            if (impl_->audio_gen.next_is_text()) {
                sampled_tok = llama_sampler_sample(sampler, impl_->ctx, -1);
                if (!llama_vocab_is_control(vocab, sampled_tok) && on_token) {
                    char piece_buf[256];
                    const int32_t piece_len =
                        llama_token_to_piece(vocab, sampled_tok, piece_buf, sizeof(piece_buf), 0, false);
                    if (piece_len > 0) {
                        if (generated == 0) {
                            ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                        }
                        if (!on_token(std::string_view(piece_buf, static_cast<size_t>(piece_len)), false)) {
                            callback_cancelled = true;
                            break;
                        }
                    }
                }
            }
            const float* h_next = nullptr;
            bool stop = false;
            if (impl_->audio_gen.step_gen(sampled_tok, h_state.data(), &h_next, &stop) != 0) {
                impl_->audio_gen.reset();
                llama_sampler_free(sampler);
                sampler = nullptr;
                error_out = "mtmd_helper_gen_audio step_gen failed";
                __android_log_print(ANDROID_LOG_ERROR, "CortexNativeAudio", "%s", error_out.c_str());
                return false;
            }
            if (h_next != nullptr) {
                h_state.assign(h_next, h_next + n_embd);
            }
            ++generated;
            peak_rss = std::max(peak_rss, read_process_rss_bytes());
            if (!flush_audio_chunk()) {
                break;
            }
            if (stop) {
                break;
            }
        }

        if (!callback_cancelled) {
            impl_->audio_gen.flush();
            flush_audio_chunk();
        }
        impl_->audio_gen.reset();
        llama_sampler_free(sampler);
        sampler = nullptr;

        if (callback_cancelled || cancel_requested_.load(std::memory_order_acquire)) {
            error_out = "cancelled";
            return false;
        }
        const auto t_end = Clock::now();
        const double decode_ms =
            std::chrono::duration<double, std::milli>(t_end - t_after_prefill).count();
        stats_out.prompt_tokens = static_cast<int32_t>(current_n_past);
        stats_out.generated_tokens = generated;
        stats_out.ttft_ms = ttft_ms;
        stats_out.prefill_tps = (prefill_ms > 0.0) ? (current_n_past * 1000.0 / prefill_ms) : 0.0;
        stats_out.decode_tps = (decode_ms > 0.0) ? (generated * 1000.0 / decode_ms) : 0.0;
        stats_out.peak_rss_bytes = peak_rss;
        __android_log_print(
            ANDROID_LOG_INFO,
            "CortexNativeAudio",
            "native audio-out done steps=%d ttft_ms=%.1f decode_ms=%.1f",
            generated,
            ttft_ms,
            decode_ms);
        return true;
    }
#endif

    auto sparams = llama_sampler_chain_default_params();
    sampler = llama_sampler_chain_init(sparams);
    if (!opts.gbnf_grammar.empty()) {
        llama_sampler_chain_add(sampler, llama_sampler_init_grammar(vocab, opts.gbnf_grammar.c_str(), "root"));
    }
    if (opts.temperature <= 0.0F) {
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    } else {
        if (opts.repeat_penalty > 1.0F) {
            llama_sampler_chain_add(
                sampler,
                llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, opts.repeat_penalty, 0.0F, 0.0F));
        }
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(opts.top_k));
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(opts.top_p, 1));
        if (opts.min_p > 0.0F) {
            llama_sampler_chain_add(sampler, llama_sampler_init_min_p(opts.min_p, 1));
        }
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(opts.temperature));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    int32_t generated = 0;
    bool in_thinking = initial_in_thinking;
#ifdef CORTEX_HAS_LLAMA_COMMON
    std::string pending_delim_buf;
#endif
    double ttft_ms = prefill_ms;
    std::string callback_error;
    bool callback_cancelled = false;

    auto emit_piece = [&](std::string_view piece, bool thinking) {
        if (!on_token || callback_cancelled) return;
        if (generated == 0) {
            ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        }
        if (!on_token(piece, thinking)) {
            callback_cancelled = true;
        }
    };

    // Shared token-piece emission for both the plain decode loop and the
    // speculative loop: chat-template parsing plus thinking-delimiter
    // buffering lives here exactly once. Returns false on cancellation
    // (callback cancelled or cancel requested); callers own sampler
    // cleanup and the error_out/return handling.
    auto emit_token = [&](llama_token tok) -> bool {
#ifdef CORTEX_HAS_LLAMA_COMMON
        std::string piece = common_token_to_piece(vocab, tok, true);
        if (chat_session && templated_prompt) {
            common_chat_input chunk;
            chunk.append(piece, tok);
            std::string previous_reasoning = chat_session->msg().reasoning_content;
            std::string previous_content = chat_session->msg().content;
            const common_chat_msg& parsed = chat_session->feed(chunk);
            if (parsed.reasoning_content.size() > previous_reasoning.size()) {
                emit_piece(std::string_view(parsed.reasoning_content).substr(previous_reasoning.size()), true);
            }
            if (parsed.content.size() > previous_content.size()) {
                std::string_view content_delta = std::string_view(parsed.content).substr(previous_content.size());
                // force_pure_content intentionally returns the raw generation,
                // including the template's reasoning delimiters. Buffer a minimal
                // suffix so delimiters split across token boundaries are matched
                // cleanly and routed to the thinking trace without leaking tags.
                if (!effective_reasoning_end.empty()) {
                    pending_delim_buf.append(content_delta);
                    while (!pending_delim_buf.empty() && !callback_cancelled) {
                        if (in_thinking) {
                            const size_t end_pos = pending_delim_buf.find(effective_reasoning_end);
                            if (end_pos != std::string::npos) {
                                if (end_pos > 0) {
                                    emit_piece(std::string_view(pending_delim_buf).substr(0, end_pos), true);
                                }
                                in_thinking = false;
                                pending_delim_buf.erase(0, end_pos + effective_reasoning_end.size());
                            } else {
                                const size_t hold = longest_delimiter_prefix_suffix(
                                    pending_delim_buf, effective_reasoning_end);
                                const size_t emit_len = pending_delim_buf.size() - hold;
                                if (emit_len > 0) {
                                    emit_piece(std::string_view(pending_delim_buf).substr(0, emit_len), true);
                                    pending_delim_buf.erase(0, emit_len);
                                }
                                break;
                            }
                        } else {
                            const size_t start_pos = !effective_reasoning_start.empty()
                                ? pending_delim_buf.find(effective_reasoning_start)
                                : std::string::npos;
                            const size_t end_pos = pending_delim_buf.find(effective_reasoning_end);
                            if (start_pos != std::string::npos &&
                                (end_pos == std::string::npos || start_pos < end_pos)) {
                                if (start_pos > 0) {
                                    emit_piece(std::string_view(pending_delim_buf).substr(0, start_pos), false);
                                }
                                in_thinking = true;
                                pending_delim_buf.erase(0, start_pos + effective_reasoning_start.size());
                            } else if (end_pos != std::string::npos) {
                                if (end_pos > 0) {
                                    emit_piece(std::string_view(pending_delim_buf).substr(0, end_pos), true);
                                }
                                pending_delim_buf.erase(0, end_pos + effective_reasoning_end.size());
                            } else {
                                const size_t hold = std::max(
                                    longest_delimiter_prefix_suffix(pending_delim_buf, effective_reasoning_start),
                                    longest_delimiter_prefix_suffix(pending_delim_buf, effective_reasoning_end));
                                const size_t emit_len = pending_delim_buf.size() - hold;
                                if (emit_len > 0) {
                                    emit_piece(std::string_view(pending_delim_buf).substr(0, emit_len), false);
                                    pending_delim_buf.erase(0, emit_len);
                                }
                                break;
                            }
                        }
                    }
                } else {
                    emit_piece(content_delta, false);
                }
            } else if (parsed.reasoning_content.size() < previous_reasoning.size() ||
                       parsed.content.size() < previous_content.size()) {
                // The upstream parser can re-segment partial output; avoid emitting regressed text.
                emit_piece("", in_thinking);
            }
            if (callback_cancelled) {
                return false;
            }
            return !callback_cancelled;
        } else
#endif
        {
            char piece_buf[256];
            const int32_t piece_len = llama_token_to_piece(vocab, tok, piece_buf, sizeof(piece_buf), 0, true);
            if (piece_len > 0) {
                std::string_view piece(piece_buf, static_cast<size_t>(piece_len));
                if (piece.find("<think>") != std::string_view::npos) in_thinking = true;
                emit_piece(piece, in_thinking);
                if (callback_cancelled) {
                    return false;
                }
                if (piece.find("</think>") != std::string_view::npos) in_thinking = false;
            }
        }
        return !callback_cancelled;
    };

#ifdef CORTEX_HAS_LLAMA_COMMON
    // Speculative decoding only on the plain text path: native audio-out
    // and multimodal prefill take the dedicated paths above this point.
    const bool use_speculative =
        impl_->speculative != nullptr && !use_native_audio_out &&
        opts.max_new_tokens > 0
#ifdef CORTEX_HAS_LLAMA_MTMD
        && !multimodal_prefilled
#endif
        ;
    if (use_speculative) {
        common_params_sampling csp{};
        csp.temp = opts.temperature;
        csp.top_p = opts.top_p;
        csp.top_k = opts.top_k;
        csp.min_p = opts.min_p;
        csp.penalty_repeat = opts.repeat_penalty;
        if (!opts.gbnf_grammar.empty()) {
            csp.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, opts.gbnf_grammar);
        }
        if (opts.temperature <= 0.0F) {
            // This upstream has no COMMON_SAMPLER_TYPE_GREEDY; the default
            // sampler chain with temp 0 samples greedily.
            csp.temp = 0.0F;
        }
        std::unique_ptr<common_sampler, void (*)(common_sampler*)> csmpl(
            common_sampler_init(impl_->model, csp), common_sampler_free);
        if (!csmpl) {
            llama_sampler_free(sampler);
            error_out = "common_sampler_init failed";
            return false;
        }

        // First token comes from the prefilled context, exactly as in the
        // plain loop; verify_and_accept decodes it (and the drafts) itself,
        // so it must not be decoded here.
        llama_token id_last = common_sampler_sample(csmpl.get(), impl_->ctx, -1);
        common_sampler_accept(csmpl.get(), id_last, true);
        if (!llama_vocab_is_eog(vocab, id_last)) {
            if (!emit_token(id_last)) {
                llama_sampler_free(sampler);
                error_out = "cancelled";
                return false;
            }
            ++generated;
            peak_rss = std::max(peak_rss, read_process_rss_bytes());
            impl_->speculative->begin(prompt_tokens);

            bool stopped = false;
            while (!stopped && generated < opts.max_new_tokens) {
                if (cancel_requested_.load(std::memory_order_acquire)) {
                    llama_sampler_free(sampler);
                    error_out = "cancelled";
                    return false;
                }
                auto drafts = impl_->speculative->draft(
                    id_last, current_n_past, prompt_tokens, opts.temperature, LLAMA_DEFAULT_SEED);
                std::vector<llama_token> accepted;
                std::string spec_error;
                if (!impl_->speculative->verify_and_accept(
                        impl_->ctx, csmpl.get(), id_last, current_n_past, drafts, accepted, spec_error)) {
                    llama_sampler_free(sampler);
                    error_out = spec_error;
                    return false;
                }
                for (llama_token tok : accepted) {
                    if (llama_vocab_is_eog(vocab, tok)) {
                        stopped = true;
                        break;
                    }
                    if (!emit_token(tok)) {
                        llama_sampler_free(sampler);
                        error_out = "cancelled";
                        return false;
                    }
                    ++generated;
                    peak_rss = std::max(peak_rss, read_process_rss_bytes());
                    if (generated >= opts.max_new_tokens) {
                        stopped = true;
                        break;
                    }
                }
                if (accepted.empty()) {
                    // verify_and_accept guarantees at least one token; stay
                    // defensive rather than indexing accepted.back().
                    stopped = true;
                    break;
                }
                id_last = accepted.back();
                peak_rss = std::max(peak_rss, read_process_rss_bytes());
                if (cancel_requested_.load(std::memory_order_acquire)) {
                    llama_sampler_free(sampler);
                    error_out = "cancelled";
                    return false;
                }
            }

            const SpeculativeStats& spec_stats = impl_->speculative->stats();
            __android_log_print(
                ANDROID_LOG_INFO,
                "CortexSpeculative",
                "rounds=%d drafts_proposed=%d drafts_accepted=%d acceptance=%.3f generated=%d",
                spec_stats.rounds,
                spec_stats.drafts_proposed,
                spec_stats.drafts_accepted,
                spec_stats.drafts_proposed > 0
                    ? static_cast<double>(spec_stats.drafts_accepted) /
                          static_cast<double>(spec_stats.drafts_proposed)
                    : 0.0,
                generated);
        }
    } else
#endif
    for (int32_t step = 0; step < opts.max_new_tokens; ++step) {
        if (cancel_requested_.load(std::memory_order_acquire)) {
            llama_sampler_free(sampler);
            error_out = "cancelled";
            return false;
        }

        const llama_token next_tok = llama_sampler_sample(sampler, impl_->ctx, -1);
        if (llama_vocab_is_eog(vocab, next_tok)) {
            break;
        }

        if (!emit_token(next_tok)) {
            llama_sampler_free(sampler);
            error_out = "cancelled";
            return false;
        }

        ++generated;
        peak_rss = std::max(peak_rss, read_process_rss_bytes());

        llama_token tok_arr = next_tok;
        llama_batch next_batch = llama_batch_get_one(&tok_arr, 1);
        if (llama_decode(impl_->ctx, next_batch) != 0) {
            llama_sampler_free(sampler);
            error_out = "llama_decode failed during token generation";
            return false;
        }
    }

#ifdef CORTEX_HAS_LLAMA_COMMON
    if (!callback_cancelled && !pending_delim_buf.empty()) {
        emit_piece(pending_delim_buf, in_thinking);
        pending_delim_buf.clear();
    }
    if (chat_session && templated_prompt) {
        const common_chat_msg& parsed = chat_session->finish();
        if (!parsed.reasoning_content.empty()) {
            // Upstream session has already streamed deltas where safely possible;
            // final parse is authoritative for adapters that need balanced tags.
            __android_log_print(
                ANDROID_LOG_INFO,
                "CortexChatTemplate",
                "native final reasoning_bytes=%zu content_bytes=%zu",
                parsed.reasoning_content.size(),
                parsed.content.size());
        }
    }
#endif
    llama_sampler_free(sampler);
    const auto t_end = Clock::now();
    const double decode_ms =
        std::chrono::duration<double, std::milli>(t_end - t_after_prefill).count();

    stats_out.prompt_tokens = n_prompt_est;
    stats_out.generated_tokens = generated;
    stats_out.ttft_ms = ttft_ms;
    stats_out.prefill_tps = (prefill_ms > 0.0) ? (n_prompt_est * 1000.0 / prefill_ms) : 0.0;
    stats_out.decode_tps = (decode_ms > 0.0) ? (generated * 1000.0 / decode_ms) : 0.0;
    stats_out.peak_rss_bytes = peak_rss;
    return true;
    } catch (const std::exception& ex) {
        if (sampler != nullptr) {
            llama_sampler_free(sampler);
        }
        error_out = std::string("llama.cpp runtime exception: ") + ex.what();
        return false;
    } catch (...) {
        if (sampler != nullptr) {
            llama_sampler_free(sampler);
        }
        error_out = "llama.cpp unknown runtime exception";
        return false;
    }
#else
    (void)opts;
    constexpr std::string_view kStubMessage =
        "[llama.cpp submodule not linked yet, run `git submodule add https://github.com/ggml-org/llama.cpp third_party/llama.cpp` to enable native GGUF inference]";
    if (on_token) {
        on_token(kStubMessage, false);
    }
    const auto t_end = Clock::now();
    const double elapsed_ms = std::max(0.1, std::chrono::duration<double, std::milli>(t_end - t_start).count());
    stats_out.prompt_tokens = 1;
    stats_out.generated_tokens = 1;
    stats_out.ttft_ms = elapsed_ms;
    stats_out.prefill_tps = 1000.0 / elapsed_ms;
    stats_out.decode_tps = 1000.0 / elapsed_ms;
    stats_out.peak_rss_bytes = peak_rss;
    return true;
#endif
}

bool LlamaSession::embed(
    const std::vector<std::string>& inputs,
    std::vector<std::vector<float>>& vectors_out,
    std::string& error_out) {
    vectors_out.clear();
    if (!is_loaded()) {
        error_out = "LlamaSession is not loaded";
        return false;
    }
#ifdef CORTEX_HAS_LLAMA_CPP
    try {
        restrict_to_non_efficiency_cores(impl_->topology);
        llama_set_embeddings(impl_->ctx, true);
        const int32_t n_embd = llama_model_n_embd_out(impl_->model);
        if (n_embd <= 0) {
            error_out = "model does not expose an embedding dimension";
            return false;
        }
        const enum llama_pooling_type pooling = llama_pooling_type(impl_->ctx);
        vectors_out.reserve(inputs.size());
        for (const auto& input : inputs) {
            if (input.empty()) {
                error_out = "embedding input must not be empty";
                return false;
            }
            std::vector<llama_token> tokens;
#ifdef CORTEX_HAS_LLAMA_COMMON
            tokens = common_tokenize(impl_->vocab, input, true, true);
#else
            const int32_t estimate = -llama_tokenize(
                impl_->vocab, input.c_str(), static_cast<int32_t>(input.size()), nullptr, 0, true, true);
            if (estimate <= 0) {
                error_out = "embedding tokenization failed";
                return false;
            }
            tokens.assign(static_cast<size_t>(estimate), 0);
            if (llama_tokenize(
                    impl_->vocab,
                    input.c_str(),
                    static_cast<int32_t>(input.size()),
                    tokens.data(),
                    estimate,
                    true,
                    true) < 0) {
                error_out = "embedding tokenization failed";
                return false;
            }
#endif
            if (tokens.empty() || static_cast<uint32_t>(tokens.size()) > llama_n_ctx(impl_->ctx)) {
                error_out = "embedding input does not fit in the context";
                return false;
            }
            llama_memory_clear(llama_get_memory(impl_->ctx), true);
            // Long RAG strings can exceed n_batch; decode in llama_n_batch-sized
            // slices so the sequence embedding of the final token is still
            // available after the last chunk (llama_get_embeddings_ith(ctx, -1)).
            const int32_t max_batch = std::max<int32_t>(1, static_cast<int32_t>(llama_n_batch(impl_->ctx)));
            const int32_t n_tokens = static_cast<int32_t>(tokens.size());
            for (int32_t offset = 0; offset < n_tokens; offset += max_batch) {
                const int32_t chunk_len = std::min(max_batch, n_tokens - offset);
                llama_batch batch = llama_batch_get_one(tokens.data() + offset, chunk_len);
                const int32_t decode_rc = llama_decode(impl_->ctx, batch);
                if (decode_rc != 0) {
                    error_out = "embedding decode failed at offset " + std::to_string(offset) + "/" +
                                std::to_string(n_tokens) + " (chunk=" + std::to_string(chunk_len) +
                                ", rc=" + std::to_string(decode_rc) + ")";
                    __android_log_print(ANDROID_LOG_ERROR, "CortexChatTemplate", "%s", error_out.c_str());
                    return false;
                }
            }
            const float* embd = nullptr;
            if (pooling == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(impl_->ctx, -1);
            } else {
                embd = llama_get_embeddings_seq(impl_->ctx, 0);
            }
            if (embd == nullptr) {
                error_out = "model does not expose sequence embeddings";
                return false;
            }
            std::vector<float> vec(embd, embd + n_embd);
            double norm_sq = 0.0;
            for (float v : vec) {
                if (!std::isfinite(v)) {
                    error_out = "model produced a non-finite embedding";
                    return false;
                }
                norm_sq += static_cast<double>(v) * v;
            }
            const double norm = std::sqrt(norm_sq);
            if (!(norm > 0.0)) {
                error_out = "model produced a zero embedding";
                return false;
            }
            for (float& v : vec) {
                v = static_cast<float>(v / norm);
            }
            vectors_out.push_back(std::move(vec));
        }
        return true;
    } catch (const std::exception& ex) {
        error_out = std::string("embedding exception: ") + ex.what();
        return false;
    } catch (...) {
        error_out = "embedding unknown exception";
        return false;
    }
#else
    (void)inputs;
    (void)vectors_out;
    error_out = "llama.cpp is not linked in this build";
    return false;
#endif
}

void LlamaSession::request_cancel() noexcept {
    cancel_requested_.store(true, std::memory_order_release);
}

void LlamaSession::clear_kv_cache() noexcept {
#ifdef CORTEX_HAS_LLAMA_CPP
    if (impl_ && impl_->ctx != nullptr) {
        llama_memory_clear(llama_get_memory(impl_->ctx), true);
    }
#endif
}

bool LlamaSession::is_loaded() const noexcept {
    return impl_ != nullptr && impl_->loaded;
}

}  // namespace cortex::llama_engine
