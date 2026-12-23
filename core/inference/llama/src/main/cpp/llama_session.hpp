#ifndef CORTEX_LLAMA_ENGINE_LLAMA_SESSION_HPP_
#define CORTEX_LLAMA_ENGINE_LLAMA_SESSION_HPP_

#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>
#include <memory>
#include <string>
#include <string_view>

namespace cortex::llama_engine {

[[nodiscard]] inline size_t runtime_page_size() noexcept {
  static const size_t page_size = []() noexcept -> size_t {
#if defined(_SC_PAGESIZE)
    const long from_sysconf = ::sysconf(_SC_PAGESIZE);
    if (from_sysconf > 0) {
      return static_cast<size_t>(from_sysconf);
    }
#endif
#if defined(_SC_PAGE_SIZE)
    const long from_sysconf_alt = ::sysconf(_SC_PAGE_SIZE);
    if (from_sysconf_alt > 0) {
      return static_cast<size_t>(from_sysconf_alt);
    }
#endif
#if defined(getpagesize)
    const long from_getpagesize = ::getpagesize();
    if (from_getpagesize > 0) {
      return static_cast<size_t>(from_getpagesize);
    }
#endif
    return 1;
  }();
  return page_size;
}

[[nodiscard]] inline size_t align_to_page(size_t bytes) noexcept {
  const size_t page = runtime_page_size();
  if (page <= 1U) {
    return bytes;
  }
  const size_t remainder = bytes % page;
  if (remainder == 0U) {
    return bytes;
  }
  const size_t padding = page - remainder;
  if (bytes > (std::numeric_limits<size_t>::max() - padding)) {
    return std::numeric_limits<size_t>::max();
  }
  return bytes + padding;
}

enum KvQuantMode : int32_t {
  FP16 = 0,
  Q8_0 = 1,
  Q4_0 = 2,
};

enum AcceleratorMode : int32_t {
  CPU = 0,
  OPENCL = 1,
  VULKAN = 2,
  HEXAGON = 3,
};

// ---------------------------------------------------------------------------
// MoE hybrid offload sentinels (mirrors MoeExpertOffload in core/inference/api)
// ---------------------------------------------------------------------------

// "No explicit CPU-MoE override": routed experts follow gpu_layers, exactly like a
// dense model. INT32_MIN sits outside every valid value so it can never be confused
// with "all on CPU" (-1) or "all on GPU" (0).
inline constexpr int32_t kCpuMoeLayersAuto = std::numeric_limits<int32_t>::min();
// Every routed expert stays in CPU/RAM (--cpu-moe).
inline constexpr int32_t kCpuMoeLayersAllOnCpu = -1;
// Every routed expert goes to GPU (no CPU expert override at all).
inline constexpr int32_t kCpuMoeLayersAllOnGpu = 0;

// Tensor-name patterns used to place weights on a specific backend buffer type.
// The FFN-expert pattern matches llama.cpp's own LLM_FFN_EXPS_REGEX and covers both
// the fused (gate_up) and split (gate/up/down) expert layouts across architectures.
inline constexpr const char* kFfnExpertsCpuPattern = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps";
// Per-layer token embedding tensor name (llama-arch.cpp), kept in RAM for big vocabs.
inline constexpr const char* kPerLayerTokenEmbdPattern = "per_layer_token_embd";
// Prefix/suffix used to build a per-layer FFN-expert pattern: "blk\\.<n>" + pattern.
inline constexpr const char* kBlockLayerPatternPrefix = "blk\\.";

// Bytes in one MiB, used when converting an MoE cache preset to moe_cache_size.
inline constexpr uint64_t kMibBytes = 1024ULL * 1024ULL;

struct ChatMessageInput {
  std::string role;
  std::string content;
  std::vector<std::pair<std::string, std::string>> content_parts;
  std::string reasoning_content;
};

// Lazy tensor paging mode (matches llama_lazy_mode in llama.h).
enum LazyMode {
  LAZY_OFF = 0,
  LAZY_AUTO = 1,
  LAZY_ON = 2,
};

enum MemoryHintMode {
  MEM_HINT_OFF = 0,
  MEM_HINT_PLE_RANDOM = 1,
};

struct LoadOptions {
  std::string model_path;
  std::string projector_path;
  std::string chat_template_override;
  int32_t context_tokens = 4096;
  int32_t decode_threads = 4;
  int32_t prefill_threads = 4;
  int32_t gpu_layers = 0;
  KvQuantMode kv_quant = FP16;
  AcceleratorMode accelerator = CPU;
  bool use_mmap = true;
  LazyMode lazy_mode = LAZY_AUTO;
  int32_t batch_size = 512;
  int32_t ubatch_size = 256;
  bool flash_attention = true;
  // MoE routed-expert placement: kCpuMoeLayersAuto (default) follows gpu_layers,
  // kCpuMoeLayersAllOnCpu keeps every expert in RAM, kCpuMoeLayersAllOnGpu puts them
  // all on GPU, and N > 0 keeps the first N layers' experts in RAM. Only consulted on
  // GPU accelerators; dense models match no pattern and are unaffected.
  int32_t cpu_moe_layers = kCpuMoeLayersAuto;
  // Active-expert GPU cache size in MiB (llama_context_params::moe_cache_size).
  // Zero disables the cache, which is also the default.
  int32_t moe_cache_mib = 0;
  // Keeps large per-layer token embeddings in CPU/RAM even when the rest of the model
  // is on GPU. On by default; only consulted on GPU accelerators.
  bool offload_large_embeddings_to_cpu = true;
  std::string draft_model_path;
  int32_t speculative_max_draft_tokens = 0;
  bool enable_mtp = false;
  MemoryHintMode memory_hint_mode = MEM_HINT_OFF;
  std::vector<std::pair<std::string, float>> lora_adapters;
};

struct GenerateOptions {
  std::vector<ChatMessageInput> messages;
  bool enable_thinking = true;
  // Reasoning-effort level for graded thinking templates (e.g. "low", "high", "max").
  // Empty leaves the template's own default in place. Forwarded to the chat template as a
  // JSON-encoded `reasoning_effort` chat_template_kwarg.
  std::string reasoning_effort;
  std::string prompt;
  int32_t max_new_tokens = 256;
  float temperature = 0.7F;
  float top_p = 0.9F;
  int32_t top_k = 40;
  float min_p = 0.05F;
  float repeat_penalty = 1.1F;
  std::string gbnf_grammar;
  bool request_audio_output = false;
};

struct GenerationStats {
  int32_t prompt_tokens = 0;
  int32_t generated_tokens = 0;
  double ttft_ms = 0.0;
  double prefill_tps = 0.0;
  double decode_tps = 0.0;
  uint64_t peak_rss_bytes = 0;
};

using TokenCallback = std::function<bool(std::string_view token, bool is_thinking)>;
using AudioPcmCallback =
    std::function<bool(const float* samples, size_t n_samples, int32_t sample_rate_hz)>;

class LlamaSession {
public:
  LlamaSession() noexcept = default;
  ~LlamaSession();

  LlamaSession(const LlamaSession&) = delete;
  LlamaSession& operator=(const LlamaSession&) = delete;

  LlamaSession(LlamaSession&& other) noexcept;
  LlamaSession& operator=(LlamaSession&& other) noexcept;

  // Configures ADSP/CDSP/GGML OpenCL runtime directories from the app's
  // nativeLibraryDir and cacheDir. Must be called before the first
  // llama_backend_init() (i.e. before any create()); idempotent and
  // mutex-protected, and never overwrites env vars already set.
  static void configure_runtime_dirs(const std::string& native_lib_dir, const std::string& cache_dir);

  [[nodiscard]] static std::unique_ptr<LlamaSession> create(const LoadOptions& opts,
                                                            std::string& error_out);

  bool generate(const GenerateOptions& opts,
                const TokenCallback& on_token,
                GenerationStats& stats_out,
                std::string& error_out,
                const AudioPcmCallback& on_audio_pcm = {});

  [[nodiscard]] bool supports_native_audio_out() const noexcept;

  bool embed(const std::vector<std::string>& inputs,
             std::vector<std::vector<float>>& vectors_out,
             std::string& error_out);

  void request_cancel() noexcept;

  void clear_kv_cache() noexcept;

  [[nodiscard]] bool is_loaded() const noexcept;

private:
  struct Impl;

  std::unique_ptr<Impl> impl_;
  std::atomic<bool> cancel_requested_{false};
};

}  // namespace cortex::llama_engine

#endif  // CORTEX_LLAMA_ENGINE_LLAMA_SESSION_HPP_
