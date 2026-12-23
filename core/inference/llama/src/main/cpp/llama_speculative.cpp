#include "llama_speculative.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#if defined(CORTEX_HAS_LLAMA_COMMON)
#include "common.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#endif

#ifdef __ANDROID__
#include <android/log.h>
#include <sys/system_properties.h>
#endif

namespace cortex::llama_engine {
namespace {

constexpr const char* kLogTag = "CortexSpeculative";
#if defined(__ANDROID__) && !defined(NDEBUG)
constexpr const char* kDisableProperty = "debug.cortex.llama.dflash";
constexpr const char* kDisablePropertyValue = "0";
constexpr const char* kNMaxProperty = "debug.cortex.llama.dflash_n_max";
constexpr const char* kDevProperty = "debug.cortex.llama.dflash_dev";
#endif

void spec_log_info(const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
#ifdef __ANDROID__
  __android_log_vprint(ANDROID_LOG_INFO, kLogTag, fmt, args);
#else
  std::vfprintf(stderr, fmt, args);
  std::fputc('\n', stderr);
#endif
  va_end(args);
}

void spec_log_warn(const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
#ifdef __ANDROID__
  __android_log_vprint(ANDROID_LOG_WARN, kLogTag, fmt, args);
#else
  std::vfprintf(stderr, fmt, args);
  std::fputc('\n', stderr);
#endif
  va_end(args);
}

bool dflash_disabled_by_property() noexcept {
#if defined(__ANDROID__) && !defined(NDEBUG)
  char value[PROP_VALUE_MAX] = {};
  return __system_property_get(kDisableProperty, value) > 0 &&
         std::strcmp(value, kDisablePropertyValue) == 0;
#else
  return false;
#endif
}

#if defined(__ANDROID__) && !defined(NDEBUG)
int32_t resolve_n_max_override(int32_t requested) noexcept {
  char value[PROP_VALUE_MAX] = {};
  if (__system_property_get(kNMaxProperty, value) <= 0) {
    return requested;
  }
  const int32_t parsed = std::atoi(value);
  if (parsed >= SpeculativeSession::kMinDraftTokens &&
      parsed <= SpeculativeSession::kMaxDraftTokens) {
    spec_log_info("dflash_n_max override: requested=%d override=%d", requested, parsed);
    return parsed;
  }
  spec_log_warn("ignoring out-of-range %s=%d (requested=%d)", kNMaxProperty, parsed, requested);
  return requested;
}

void apply_dflash_dev_property() noexcept {
  char value[PROP_VALUE_MAX] = {};
  if (__system_property_get(kDevProperty, value) <= 0 || value[0] == '\0') {
    return;
  }
  if (::setenv("LLAMA_DFLASH_DEV", value, 1) == 0) {
    spec_log_info("dflash_dev override: LLAMA_DFLASH_DEV=%s", value);
  }
}
#else
int32_t resolve_n_max_override(int32_t requested) noexcept { return requested; }
void apply_dflash_dev_property() noexcept {}
#endif

int32_t clamp_draft_tokens(int32_t max_draft_tokens) noexcept {
  return std::clamp(max_draft_tokens, SpeculativeSession::kMinDraftTokens,
                    SpeculativeSession::kMaxDraftTokens);
}

#if defined(CORTEX_HAS_LLAMA_COMMON)
const char* seq_rm_type_name(common_context_seq_rm_type type) noexcept {
  switch (type) {
    case COMMON_CONTEXT_SEQ_RM_TYPE_PART:
      return "PART";
    case COMMON_CONTEXT_SEQ_RM_TYPE_FULL:
      return "FULL";
    case COMMON_CONTEXT_SEQ_RM_TYPE_RS:
      return "RS";
    case COMMON_CONTEXT_SEQ_RM_TYPE_NO:
    default:
      return "NO";
  }
}
#endif

}  // namespace

SpeculativeSession::~SpeculativeSession() { release_resources(); }

SpeculativeSession::SpeculativeSession(SpeculativeSession&& other) noexcept
    : spec_(other.spec_),
      ctx_dft_(other.ctx_dft_),
      model_dft_(other.model_dft_),
      kind_(other.kind_),
      seq_rm_type_tgt_(other.seq_rm_type_tgt_),
      draft_buf_(std::move(other.draft_buf_)),
      stats_(other.stats_),
      max_draft_tokens_(other.max_draft_tokens_) {
  other.spec_ = nullptr;
  other.ctx_dft_ = nullptr;
  other.model_dft_ = nullptr;
  other.kind_ = SpeculativeKind::EXTERNAL_DRAFT;
  other.draft_buf_.clear();
  other.stats_ = SpeculativeStats{};
  other.max_draft_tokens_ = 0;
}

SpeculativeSession& SpeculativeSession::operator=(SpeculativeSession&& other) noexcept {
  if (this != &other) {
    release_resources();
    spec_ = other.spec_;
    ctx_dft_ = other.ctx_dft_;
    model_dft_ = other.model_dft_;
    kind_ = other.kind_;
    seq_rm_type_tgt_ = other.seq_rm_type_tgt_;
    draft_buf_ = std::move(other.draft_buf_);
    stats_ = other.stats_;
    max_draft_tokens_ = other.max_draft_tokens_;
    other.spec_ = nullptr;
    other.ctx_dft_ = nullptr;
    other.model_dft_ = nullptr;
    other.kind_ = SpeculativeKind::EXTERNAL_DRAFT;
    other.draft_buf_.clear();
    other.stats_ = SpeculativeStats{};
    other.max_draft_tokens_ = 0;
  }
  return *this;
}

void SpeculativeSession::release_resources() noexcept {
#if defined(CORTEX_HAS_LLAMA_COMMON)
  // Exact reverse of acquisition in create(): speculative handle first,
  // then the draft context, then the draft model.
  if (spec_ != nullptr) {
    common_speculative_free(spec_);
    spec_ = nullptr;
  }
  if (ctx_dft_ != nullptr) {
    llama_free(ctx_dft_);
    ctx_dft_ = nullptr;
  }
  if (model_dft_ != nullptr) {
    llama_model_free(model_dft_);
    model_dft_ = nullptr;
  }
#else
  spec_ = nullptr;
  ctx_dft_ = nullptr;
  model_dft_ = nullptr;
#endif
}

std::unique_ptr<SpeculativeSession> SpeculativeSession::create(
    llama_context* ctx_tgt, const std::string& draft_path, int32_t max_draft_tokens,
    int32_t gpu_layers, int32_t n_threads, int32_t n_threads_batch, bool use_mmap,
    bool use_gpu, bool flash_attention, std::string& info_out) {
#if !defined(CORTEX_HAS_LLAMA_COMMON)
  (void)ctx_tgt;
  (void)draft_path;
  (void)max_draft_tokens;
  (void)gpu_layers;
  (void)n_threads;
  (void)n_threads_batch;
  (void)use_mmap;
  (void)use_gpu;
  (void)flash_attention;
  info_out = "llama.cpp common speculative decoding is unavailable in this build";
  spec_log_warn("%s", info_out.c_str());
  return nullptr;
#else
  if (dflash_disabled_by_property()) {
    info_out = "disabled by debug.cortex.llama.dflash=0";
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  }

  const int32_t n_max = resolve_n_max_override(clamp_draft_tokens(max_draft_tokens));
  apply_dflash_dev_property();

  if (ctx_tgt == nullptr) {
    info_out = "speculative decoding requires a target context";
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  }

  if (draft_path.empty()) {
    info_out = "draft model path must not be empty";
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  }
  std::ifstream probe(draft_path, std::ios::binary);
  if (!probe.good()) {
    info_out = "draft model file is missing or unreadable: " + draft_path;
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  }

  const std::vector<enum common_speculative_type> types =
      common_speculative_types_from_gguf(draft_path);
  if (types.empty()) {
    info_out = "no speculative draft type detected in GGUF metadata: " + draft_path;
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  }

  llama_model* model_dft = nullptr;
  llama_context* ctx_dft = nullptr;
  try {
    llama_model_params mparams = llama_model_default_params();
    mparams.load_mode = use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    mparams.n_gpu_layers = use_gpu ? gpu_layers : 0;
    if (!use_gpu) {
      static ggml_backend_dev_t kCpuOnlyDevices[] = { nullptr };
      mparams.devices = kCpuOnlyDevices;
    }

    model_dft = llama_model_load_from_file(draft_path.c_str(), mparams);
    if (model_dft == nullptr) {
      info_out = "llama_model_load_from_file returned null for draft model: " + draft_path;
      spec_log_warn("%s", info_out.c_str());
      return nullptr;
    }

    // Mirror the target context's batching geometry so draft and target
    // batches stay interchangeable inside common_speculative.
    llama_context_params dft_cparams = llama_context_default_params();
    dft_cparams.n_ctx = llama_n_ctx(ctx_tgt);
    dft_cparams.n_batch = llama_n_batch(ctx_tgt);
    dft_cparams.n_ubatch = llama_n_ubatch(ctx_tgt);
    dft_cparams.n_threads = n_threads;
    dft_cparams.n_threads_batch = n_threads_batch;
    dft_cparams.ctx_other = ctx_tgt;
    dft_cparams.flash_attn_type =
        flash_attention ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (!use_gpu) {
      dft_cparams.offload_kqv = false;
      dft_cparams.op_offload = false;
    }
    // Recurrent-state snapshots must cover a full draft round; n_max <= 16
    // keeps this within the bound used everywhere else in this file.
    dft_cparams.n_rs_seq = static_cast<uint32_t>(n_max);

    ctx_dft = llama_init_from_model(model_dft, dft_cparams);
    if (ctx_dft == nullptr) {
      info_out = "llama_init_from_model failed for draft model: " + draft_path;
      spec_log_warn("%s", info_out.c_str());
      llama_model_free(model_dft);
      return nullptr;
    }
  } catch (const std::exception& ex) {
    if (ctx_dft != nullptr) {
      llama_free(ctx_dft);
    }
    if (model_dft != nullptr) {
      llama_model_free(model_dft);
    }
    info_out = std::string("draft model load exception: ") + ex.what();
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  } catch (...) {
    if (ctx_dft != nullptr) {
      llama_free(ctx_dft);
    }
    if (model_dft != nullptr) {
      llama_model_free(model_dft);
    }
    info_out = "draft model load threw an unknown exception";
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  }

  if (!common_speculative_are_compatible(llama_get_model(ctx_tgt), model_dft)) {
    info_out = "draft model is incompatible with the target model: " + draft_path;
    spec_log_warn("%s", info_out.c_str());
    llama_free(ctx_dft);
    llama_model_free(model_dft);
    return nullptr;
  }

  common_params_speculative sp{};
  sp.types = types;
  sp.draft.ctx_tgt = ctx_tgt;
  sp.draft.ctx_dft = ctx_dft;
  sp.draft.n_max = n_max;
  sp.draft.backend_sampling = false;

  common_speculative* spec = nullptr;
  try {
    spec = common_speculative_init(sp, 1);
  } catch (const std::exception& ex) {
    info_out = std::string("common_speculative_init exception: ") + ex.what();
    spec_log_warn("%s", info_out.c_str());
    llama_free(ctx_dft);
    llama_model_free(model_dft);
    return nullptr;
  } catch (...) {
    info_out = "common_speculative_init threw an unknown exception";
    spec_log_warn("%s", info_out.c_str());
    llama_free(ctx_dft);
    llama_model_free(model_dft);
    return nullptr;
  }
  if (spec == nullptr) {
    info_out = "common_speculative_init returned null for draft model: " + draft_path;
    spec_log_warn("%s", info_out.c_str());
    llama_free(ctx_dft);
    llama_model_free(model_dft);
    return nullptr;
  }

  std::unique_ptr<SpeculativeSession> session(new SpeculativeSession());
  session->spec_ = spec;
  session->ctx_dft_ = ctx_dft;
  session->model_dft_ = model_dft;
  session->max_draft_tokens_ = n_max;
  // Queried exactly once, here, while ctx_tgt is still empty: the call
  // clears the context memory, so it must never run after prefill.
  session->seq_rm_type_tgt_ = common_context_can_seq_rm(ctx_tgt);

  const std::string type_name = common_speculative_type_name_str(types);
  const char* variant_name = nullptr;
  switch (llama_model_dflash_variant(model_dft)) {
    case LLAMA_DFLASH_VARIANT_DFLASH:
      variant_name = "DFLASH";
      break;
    case LLAMA_DFLASH_VARIANT_DFLASH2:
      variant_name = "DFLASH2";
      break;
    case LLAMA_DFLASH_VARIANT_DSPARK:
      variant_name = "DSPARK";
      break;
    case LLAMA_DFLASH_VARIANT_LILICORR:
      variant_name = "LILICORR";
      break;
    case LLAMA_DFLASH_VARIANT_NONE:
    default:
      variant_name = nullptr;
      break;
  }
  const std::string active_variant = variant_name != nullptr ? variant_name : type_name;
  spec_log_info("speculative decoding active: variant=%s types=%s n_max=%d seq_rm_type=%s "
                "draft=%s",
                active_variant.c_str(), type_name.c_str(), n_max,
                seq_rm_type_name(session->seq_rm_type_tgt_), draft_path.c_str());
  info_out = "speculative decoding enabled: variant=" + active_variant +
             " types=" + type_name +
             " n_max=" + std::to_string(n_max) +
             " seq_rm_type=" + seq_rm_type_name(session->seq_rm_type_tgt_);
  return session;
#endif
}

std::unique_ptr<SpeculativeSession> SpeculativeSession::create_mtp(
    llama_context* ctx_tgt, int32_t max_draft_tokens, int32_t n_threads,
    int32_t n_threads_batch, bool use_gpu, bool flash_attention, std::string& info_out) {
#if !defined(CORTEX_HAS_LLAMA_COMMON)
  (void)ctx_tgt;
  (void)max_draft_tokens;
  (void)n_threads;
  (void)n_threads_batch;
  (void)use_gpu;
  (void)flash_attention;
  info_out = "llama.cpp common speculative decoding is unavailable in this build";
  spec_log_warn("%s", info_out.c_str());
  return nullptr;
#else
  if (ctx_tgt == nullptr) {
    info_out = "speculative decoding requires a target context";
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  }

  const llama_model* model_tgt = llama_get_model(ctx_tgt);
  if (model_tgt == nullptr) {
    info_out = "target context has no model";
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  }

  const int32_t n_layer_nextn = llama_model_n_layer_nextn(model_tgt);
  if (n_layer_nextn <= 0) {
    info_out = "model does not contain built-in MTP layers";
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  }

  const int32_t n_max = std::clamp(max_draft_tokens, kMinDraftTokens, kMaxMtpDraftTokens);

  llama_context* ctx_dft = nullptr;
  try {
    // Mirror the target context's batching geometry so draft and target
    // batches stay interchangeable inside common_speculative. The draft
    // context runs the model's NextN/MTP layers against the shared model,
    // so ctx_other points at the target context (which supplies the
    // hidden states the MTP drafter consumes).
    llama_context_params dft_cparams = llama_context_default_params();
    dft_cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    dft_cparams.ctx_other = ctx_tgt;
    dft_cparams.n_ctx = llama_n_ctx(ctx_tgt);
    dft_cparams.n_batch = llama_n_batch(ctx_tgt);
    dft_cparams.n_ubatch = llama_n_ubatch(ctx_tgt);
    dft_cparams.n_threads = n_threads;
    dft_cparams.n_threads_batch = n_threads_batch;
    dft_cparams.flash_attn_type =
        flash_attention ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    dft_cparams.offload_kqv = use_gpu;
    dft_cparams.op_offload = use_gpu;
    // type_k / type_v are left at the llama_context_default_params()
    // defaults: llama.h exposes no getter for the target's cache types.
    // Match upstream llama.cpp common_speculative_init_result: the MTP
    // draft context sets n_rs_seq = 0.
    dft_cparams.n_rs_seq = 0;

    // llama_init_from_model() takes a non-const model pointer while
    // llama_get_model() returns const; the context only borrows the
    // model, which ctx_tgt continues to own.
    ctx_dft = llama_init_from_model(const_cast<llama_model*>(model_tgt), dft_cparams);
    if (ctx_dft == nullptr) {
      info_out = "llama_init_from_model failed for built-in MTP draft context";
      spec_log_warn("%s", info_out.c_str());
      return nullptr;
    }
  } catch (const std::exception& ex) {
    if (ctx_dft != nullptr) {
      llama_free(ctx_dft);
    }
    info_out = std::string("built-in MTP draft context exception: ") + ex.what();
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  } catch (...) {
    if (ctx_dft != nullptr) {
      llama_free(ctx_dft);
    }
    info_out = "built-in MTP draft context threw an unknown exception";
    spec_log_warn("%s", info_out.c_str());
    return nullptr;
  }

  common_params_speculative sp{};
  sp.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
  sp.draft.ctx_tgt = ctx_tgt;
  sp.draft.ctx_dft = ctx_dft;
  sp.draft.n_max = n_max;
  sp.draft.backend_sampling = false;

  common_speculative* spec = nullptr;
  try {
    spec = common_speculative_init(sp, 1);
  } catch (const std::exception& ex) {
    info_out = std::string("common_speculative_init exception: ") + ex.what();
    spec_log_warn("%s", info_out.c_str());
    llama_free(ctx_dft);
    return nullptr;
  } catch (...) {
    info_out = "common_speculative_init threw an unknown exception";
    spec_log_warn("%s", info_out.c_str());
    llama_free(ctx_dft);
    return nullptr;
  }
  if (spec == nullptr) {
    info_out = "common_speculative_init returned null for built-in MTP draft";
    spec_log_warn("%s", info_out.c_str());
    llama_free(ctx_dft);
    return nullptr;
  }

  std::unique_ptr<SpeculativeSession> session(new SpeculativeSession());
  session->kind_ = SpeculativeKind::BUILTIN_MTP;
  // Critical: the draft context shares model_tgt, which ctx_tgt owns.
  // model_dft_ MUST stay nullptr so release_resources() never frees it.
  session->model_dft_ = nullptr;
  session->ctx_dft_ = ctx_dft;
  session->spec_ = spec;
  session->max_draft_tokens_ = n_max;
  // Queried exactly once, here, while ctx_tgt is still empty: the call
  // clears the context memory, so it must never run after prefill.
  session->seq_rm_type_tgt_ = common_context_can_seq_rm(ctx_tgt);

  spec_log_info("speculative decoding active: variant=MTP types=draft-mtp n_max=%d "
                "seq_rm_type=%s n_layer_nextn=%d",
                n_max, seq_rm_type_name(session->seq_rm_type_tgt_), n_layer_nextn);
  info_out = "speculative decoding enabled: variant=MTP types=draft-mtp n_max=" +
             std::to_string(n_max) +
             " seq_rm_type=" + seq_rm_type_name(session->seq_rm_type_tgt_) +
             " n_layer_nextn=" + std::to_string(n_layer_nextn);
  return session;
#endif
}

bool SpeculativeSession::process_prompt_chunk(llama_context* ctx_tgt, const llama_token* tokens,
                                              int32_t n_tokens, llama_pos start_pos) {
#if defined(CORTEX_HAS_LLAMA_COMMON)
  if (spec_ == nullptr || ctx_tgt == nullptr || tokens == nullptr || n_tokens <= 0 ||
      start_pos < 0) {
    spec_log_warn("process_prompt_chunk rejected: spec=%p ctx=%p n_tokens=%d start_pos=%d",
                  static_cast<void*>(spec_), static_cast<void*>(ctx_tgt), n_tokens,
                  static_cast<int>(start_pos));
    return false;
  }
  common_batch batch(ctx_tgt);
  for (int32_t i = 0; i < n_tokens; ++i) {
    batch.add(tokens[i], start_pos + i, kPrimarySeqId, i == n_tokens - 1);
  }
  return common_speculative_process(spec_, batch);
#else
  (void)ctx_tgt;
  (void)tokens;
  (void)n_tokens;
  (void)start_pos;
  return false;
#endif
}

void SpeculativeSession::begin(const std::vector<llama_token>& prompt_tokens) {
  stats_ = SpeculativeStats{};
  draft_buf_.clear();
#if defined(CORTEX_HAS_LLAMA_COMMON)
  if (spec_ != nullptr) {
    common_speculative_begin(spec_, kPrimarySeqId, prompt_tokens);
  }
#else
  (void)prompt_tokens;
#endif
}

std::vector<llama_token> SpeculativeSession::draft(llama_token id_last, llama_pos n_past,
                                                   const std::vector<llama_token>& prompt_tokens,
                                                   float temp, uint32_t seed) {
#if defined(CORTEX_HAS_LLAMA_COMMON)
  if (spec_ == nullptr) {
    return {};
  }
  draft_buf_.clear();
  auto& params = common_speculative_get_draft_params(spec_, kPrimarySeqId);
  params.drafting = true;
  params.id_last = id_last;
  params.pos0 = n_past;  // next position to fill; id_last sits at n_past - 1
  params.prompt = &prompt_tokens;
  params.result = &draft_buf_;
  params.temp = temp;
  params.seed = seed;
  common_speculative_draft(spec_);
  // Rewind draft KV to pre-draft state so verify_and_accept()'s
  // common_speculative_process() can inject target features starting at n_past
  // (mirrors llama.cpp server-context.cpp after common_speculative_draft()).
  if (ctx_dft_ != nullptr) {
    llama_memory_seq_rm(llama_get_memory(ctx_dft_), kPrimarySeqId, n_past, -1);
  }
  stats_.drafts_proposed += static_cast<int32_t>(draft_buf_.size());
  return draft_buf_;
#else
  (void)id_last;
  (void)n_past;
  (void)prompt_tokens;
  (void)temp;
  (void)seed;
  return {};
#endif
}

bool SpeculativeSession::verify_and_accept(llama_context* ctx_tgt, common_sampler* smpl,
                                           llama_token id_last, llama_pos& n_past,
                                           const std::vector<llama_token>& draft_tokens,
                                           std::vector<llama_token>& accepted_out,
                                           std::string& error_out) {
#if !defined(CORTEX_HAS_LLAMA_COMMON)
  (void)ctx_tgt;
  (void)smpl;
  (void)id_last;
  (void)n_past;
  (void)draft_tokens;
  accepted_out.clear();
  error_out = "llama.cpp common speculative decoding is unavailable in this build";
  return false;
#else
  accepted_out.clear();
  if (spec_ == nullptr || ctx_tgt == nullptr || smpl == nullptr) {
    error_out = "speculative verification requires an active session, target context and sampler";
    spec_log_warn("%s", error_out.c_str());
    return false;
  }

  // A rejected draft leaves stray tokens in the target KV cache. Where the
  // memory can only roll back in whole-sequence fashion (FULL) or only up
  // to n_rs_seq snapshots (RS), snapshot the partial (recurrent/SWA) state
  // before decoding so a rejection can be undone exactly. For RS with a
  // draft no longer than n_rs_seq, llama_memory_seq_rm alone suffices.
  const bool use_checkpoint =
      !draft_tokens.empty() &&
      (seq_rm_type_tgt_ == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
       (seq_rm_type_tgt_ == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
        static_cast<int32_t>(draft_tokens.size()) > static_cast<int32_t>(llama_n_rs_seq(ctx_tgt))));

  std::vector<uint8_t> checkpoint;
  bool checkpoint_saved = false;
  if (use_checkpoint) {
    const size_t required = llama_state_seq_get_data_ext(
        ctx_tgt, nullptr, 0, kPrimarySeqId, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (required > 0) {
      checkpoint.resize(required);
      const size_t written = llama_state_seq_get_data_ext(
          ctx_tgt, checkpoint.data(), checkpoint.size(), kPrimarySeqId,
          LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
      checkpoint_saved = written == required;
      if (!checkpoint_saved) {
        spec_log_warn("partial checkpoint capture failed: required=%zu written=%zu; "
                      "falling back to seq_rm rollback",
                      required, written);
        checkpoint.clear();
      }
    } else {
      spec_log_warn("partial checkpoint capture returned size 0; falling back to seq_rm rollback");
    }
  }

  common_batch batch(ctx_tgt);
  batch.add(id_last, n_past, kPrimarySeqId, true);
  for (size_t i = 0; i < draft_tokens.size(); ++i) {
    batch.add(draft_tokens[i], n_past + 1 + static_cast<llama_pos>(i), kPrimarySeqId, true);
  }
  const int32_t decode_rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
  if (decode_rc != 0) {
    error_out = "llama_process failed during speculative verification: rc=" +
                std::to_string(decode_rc);
    spec_log_warn("%s", error_out.c_str());
    return false;
  }
  if (!common_speculative_process(spec_, batch)) {
    error_out = "common_speculative_process failed during speculative verification";
    spec_log_warn("%s", error_out.c_str());
    return false;
  }

  // Samples the token following the last batch entry and accepts the
  // longest draft prefix the target agrees with, returning at least one
  // token: [next token after id_last, accepted drafts..., bonus token].
  // The sampler already accepted id_last on the previous round, so the
  // caller only tracks accepted_out.back() as the next id_last.
  accepted_out = common_sampler_sample_and_accept_n(smpl, ctx_tgt, draft_tokens);
  if (accepted_out.empty()) {
    error_out = "common_sampler_sample_and_accept_n returned no tokens";
    spec_log_warn("%s", error_out.c_str());
    return false;
  }

  const int64_t n_rollback =
      static_cast<int64_t>(draft_tokens.size()) + 1 - static_cast<int64_t>(accepted_out.size());
  if (n_rollback > 0) {
    if (checkpoint_saved) {
      const size_t restored = llama_state_seq_set_data_ext(
          ctx_tgt, checkpoint.data(), checkpoint.size(), kPrimarySeqId,
          LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
      if (restored != checkpoint.size()) {
        error_out = "partial checkpoint restore failed: expected=" +
                    std::to_string(checkpoint.size()) + " restored=" + std::to_string(restored);
        spec_log_warn("%s", error_out.c_str());
        return false;
      }
      // Restoring leaves the KV cache at n_past. Re-decode the verified
      // input prefix ([id_last, accepted_out[0..size-2]]) at n_past so KV
      // matches what a plain decode of the accepted tokens leaves behind;
      // accepted_out.back() becomes the next round's id_last at n_past + accepted_out.size().
      common_batch replay(ctx_tgt);
      replay.add(id_last, n_past, kPrimarySeqId, accepted_out.size() == 1);
      for (size_t i = 0; i + 1 < accepted_out.size(); ++i) {
        replay.add(accepted_out[i], n_past + 1 + static_cast<llama_pos>(i), kPrimarySeqId,
                   i + 2 == accepted_out.size());
      }
      const int32_t replay_rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, replay.get());
      if (replay_rc != 0) {
        error_out = "replay decode after checkpoint restore failed: rc=" +
                    std::to_string(replay_rc);
        spec_log_warn("%s", error_out.c_str());
        return false;
      }
    } else {
      // No checkpoint needed: seq_rm removes everything from the first
      // unaccepted position onward. This covers the normal RS case, where
      // draft_tokens.size() <= n_rs_seq(ctx_tgt) >= n_max.
      const llama_pos rollback_end = n_past + static_cast<llama_pos>(accepted_out.size());
      if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), kPrimarySeqId, rollback_end, -1)) {
        error_out = "llama_memory_seq_rm rollback failed at position " +
                    std::to_string(static_cast<int>(rollback_end));
        spec_log_warn("%s", error_out.c_str());
        return false;
      }
    }
    if (ctx_dft_ != nullptr) {
      const llama_pos rollback_end = n_past + static_cast<llama_pos>(accepted_out.size());
      llama_memory_seq_rm(llama_get_memory(ctx_dft_), kPrimarySeqId, rollback_end, -1);
    }
  }

  n_past += static_cast<llama_pos>(accepted_out.size());
  common_speculative_accept(spec_, kPrimarySeqId,
                            static_cast<uint16_t>(accepted_out.size() - 1));
  stats_.drafts_accepted += static_cast<int32_t>(accepted_out.size() - 1);
  stats_.rounds++;
  return true;
#endif
}

}  // namespace cortex::llama_engine
