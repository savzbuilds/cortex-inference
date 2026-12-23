#ifndef CORTEX_LLAMA_ENGINE_LLAMA_SPECULATIVE_HPP_
#define CORTEX_LLAMA_ENGINE_LLAMA_SPECULATIVE_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(CORTEX_HAS_LLAMA_COMMON)
#include "common.h"
#include "llama.h"
struct common_sampler;
struct common_speculative;
#else
// Stub builds (no llama.cpp / llama-common linked): forward-declare the
// llama.cpp types the interface mentions and mirror the small pieces of
// vocabulary (token/position aliases and the seq-rm enum) so every method
// declaration below compiles without llama.h. The definitions in
// llama_speculative.cpp are all inert no-ops returning nullptr/false/empty
// in this configuration.
struct llama_context;
struct llama_model;
struct common_sampler;
struct common_speculative;

using llama_token = std::int32_t;
using llama_pos = std::int32_t;

enum common_context_seq_rm_type {
  COMMON_CONTEXT_SEQ_RM_TYPE_NO = 0,  // seq_rm not supported (e.g. no memory module)
  COMMON_CONTEXT_SEQ_RM_TYPE_PART = 1,  // can seq_rm partial sequences
  COMMON_CONTEXT_SEQ_RM_TYPE_FULL = 2,  // can seq_rm full sequences only
  COMMON_CONTEXT_SEQ_RM_TYPE_RS = 3,  // can seq_rm partial sequences, bounded by n_rs_seq
};
#endif

namespace cortex::llama_engine {

// How the draft tokens are produced: an externally loaded draft GGUF, or
// the target model's own built-in NextN/MTP layers (self-speculative).
// For BUILTIN_MTP the draft context shares the target's model, so
// SpeculativeSession::model_dft_ stays nullptr and release_resources()
// must never free the target model.
enum class SpeculativeKind { EXTERNAL_DRAFT = 0, BUILTIN_MTP = 1 };

struct SpeculativeStats {
  int32_t drafts_proposed = 0;
  int32_t drafts_accepted = 0;
  int32_t rounds = 0;
};

// Draft-model speculative decoding on top of llama.cpp's
// common_speculative (DFlash2 and any other draft-based implementation).
//
// Lifetime contract: the caller owns the target llama_context and must keep
// it alive for as long as this session exists, and must create the session
// before any prefill on that context (see create()). All draft state --
// the draft model, its context and the common_speculative handle -- is
// owned here and freed in reverse acquisition order by the destructor.
class SpeculativeSession {
 public:
  static constexpr int32_t kMinDraftTokens = 1;
  static constexpr int32_t kMaxDraftTokens = 16;
  // Upper bound for built-in MTP draft rounds; create_mtp() clamps
  // max_draft_tokens to [kMinDraftTokens, kMaxMtpDraftTokens].
  static constexpr int32_t kMaxMtpDraftTokens = 4;
  static constexpr int32_t kPrimarySeqId = 0;

  SpeculativeSession(const SpeculativeSession&) = delete;
  SpeculativeSession& operator=(const SpeculativeSession&) = delete;

  SpeculativeSession(SpeculativeSession&& other) noexcept;
  SpeculativeSession& operator=(SpeculativeSession&& other) noexcept;

  ~SpeculativeSession();

  // Creates a session backed by the draft GGUF at `draft_path`.
  // Returns nullptr (with a reason in `info_out`) when speculative decoding
  // is unavailable, disabled via debug.cortex.llama.dflash=0, or the draft
  // model cannot be loaded / is incompatible with `ctx_tgt`.
  //
  // Must be called while `ctx_tgt` is still empty: common_context_can_seq_rm()
  // clears the context memory, so it is only ever queried here.
  [[nodiscard]] static std::unique_ptr<SpeculativeSession> create(
      llama_context* ctx_tgt, const std::string& draft_path, int32_t max_draft_tokens,
      int32_t gpu_layers, int32_t n_threads, int32_t n_threads_batch, bool use_mmap,
      bool use_gpu, bool flash_attention, std::string& info_out);

  // Creates a session backed by the target model's built-in MTP/NextN
  // layers (COMMON_SPECULATIVE_TYPE_DRAFT_MTP). The draft context is
  // created with LLAMA_CONTEXT_TYPE_MTP and shares `ctx_tgt`'s model via
  // ctx_other, so no draft model is loaded or owned here (model_dft_
  // remains nullptr). Returns nullptr (with a reason in `info_out`) when
  // speculative decoding is unavailable in this build or the model has no
  // NextN/MTP layers.
  //
  // Like create(), must be called while `ctx_tgt` is still empty: it
  // queries common_context_can_seq_rm() exactly once. draft(),
  // process_prompt_chunk() and verify_and_accept() are kind-agnostic:
  // they only use spec_/ctx_dft_ through common_speculative, so no
  // BUILTIN_MTP-specific handling is needed there.
  [[nodiscard]] static std::unique_ptr<SpeculativeSession> create_mtp(
      llama_context* ctx_tgt, int32_t max_draft_tokens, int32_t n_threads,
      int32_t n_threads_batch, bool use_gpu, bool flash_attention, std::string& info_out);

  // Feeds one prefill chunk of the target context into the speculative
  // state (e.g. so DFlash drafters can observe prompt context).
  [[nodiscard]] bool process_prompt_chunk(llama_context* ctx_tgt, const llama_token* tokens,
                                          int32_t n_tokens, llama_pos start_pos);

  // Starts a new generation: resets the speculative state and this
  // session's statistics for the given prompt.
  void begin(const std::vector<llama_token>& prompt_tokens);

  // Asks the draft implementation for up to max_draft_tokens() draft tokens
  // following `id_last` at position `n_past`. Returns the (possibly empty)
  // draft buffer; the caller passes it to verify_and_accept().
  [[nodiscard]] std::vector<llama_token> draft(llama_token id_last, llama_pos n_past,
                                               const std::vector<llama_token>& prompt_tokens,
                                               float temp, uint32_t seed);

  // Decodes `id_last` plus `draft_tokens` on the target context, samples
  // and accepts the surviving prefix, rolls the KV cache back to the
  // accepted prefix when the target rejected some draft tokens, and
  // advances `n_past` by accepted_out.size().
  //
  // On success `accepted_out` is non-empty: the first entry is the target's
  // next token after `id_last`, followed by every accepted draft token and
  // a bonus token sampled at the last accepted position. The next round
  // therefore uses `id_last = accepted_out.back()` and the advanced
  // `n_past`. On failure `error_out` explains why and `n_past` is left
  // unchanged.
  [[nodiscard]] bool verify_and_accept(llama_context* ctx_tgt, common_sampler* smpl,
                                       llama_token id_last, llama_pos& n_past,
                                       const std::vector<llama_token>& draft_tokens,
                                       std::vector<llama_token>& accepted_out,
                                       std::string& error_out);

  [[nodiscard]] const SpeculativeStats& stats() const noexcept { return stats_; }
  [[nodiscard]] int32_t max_draft_tokens() const noexcept { return max_draft_tokens_; }
  [[nodiscard]] SpeculativeKind kind() const noexcept { return kind_; }

 private:
  SpeculativeSession() = default;

  // Frees spec_, then ctx_dft_, then model_dft_ (exact reverse acquisition
  // order) and nulls all three. Idempotent.
  void release_resources() noexcept;

  common_speculative* spec_ = nullptr;
  llama_context* ctx_dft_ = nullptr;
  llama_model* model_dft_ = nullptr;
  SpeculativeKind kind_ = SpeculativeKind::EXTERNAL_DRAFT;
  // Captured once in create() (while ctx_tgt is empty); never re-queried.
  common_context_seq_rm_type seq_rm_type_tgt_ = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
  std::vector<llama_token> draft_buf_;
  SpeculativeStats stats_{};
  int32_t max_draft_tokens_ = 0;
};

}  // namespace cortex::llama_engine

#endif  // CORTEX_LLAMA_ENGINE_LLAMA_SPECULATIVE_HPP_
