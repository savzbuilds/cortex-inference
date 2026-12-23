# MoE cache O_DIRECT reader — research note

Scope: `moe_cache_reader` (`third_party/llama.cpp/src/llama-moe-cache.cpp:529`) and its only `reader->upload` call sites (`third_party/llama.cpp/src/llama-moe-cache.cpp:2557`, `:3158`).

## 1. Reader mechanics

- Threads/slots/size: 8 worker threads, 32 pinned slots per device, 2 MiB per slot (`third_party/llama.cpp/src/llama-moe-cache.cpp:537-539`); workers are spawned in the constructor (`third_party/llama.cpp/src/llama-moe-cache.cpp:658-660`).
- Pinned buffer: one host-buffer allocation of `n_slots*slot_size` per backend, split as `base + i*slot_size` with a per-slot event (`third_party/llama.cpp/src/llama-moe-cache.cpp:643-655`).
- Alignment: a file is skipped unless direct I/O is available, its size matches the mapping, and its alignment is non-zero, a power of two, and `<= slot_size` (`third_party/llama.cpp/src/llama-moe-cache.cpp:612-614`); the buffer base must be a multiple of `align_max` (`third_party/llama.cpp/src/llama-moe-cache.cpp:648-651`).
- Pieces: `upload()` splits each range into pieces capped at `slot_size - skew`, with aligned `start`/`n_read` (`third_party/llama.cpp/src/llama-moe-cache.cpp:788-795`); `read_piece()` uses `pread` and resumes short reads at the next aligned offset (`third_party/llama.cpp/src/llama-moe-cache.cpp:728-744`).
- Queueing/completion: `upload()` resets `state`/`n_ready`/`n_taken` and dispatches up to `n_slots` reads ahead (`third_party/llama.cpp/src/llama-moe-cache.cpp:798-808`); each worker takes `n_taken++`, calls `read_piece()`, then records `state[i]` as 1 (read) or 2 (failed) (`third_party/llama.cpp/src/llama-moe-cache.cpp:759-765`); the caller waits on `cv_done` for `state[i] != 0` before uploading piece `i` (`third_party/llama.cpp/src/llama-moe-cache.cpp:826-836`).
- Overlap: reads run ahead while the caller issues `ggml_backend_tensor_set_async` uploads in order; a slot is reused only after synchronizing its event, or the backend if it has no event (`third_party/llama.cpp/src/llama-moe-cache.cpp:805-823`, `:837-841`).
- Fallback: if `!ok` or the backend has no stage, ranges upload directly from `src` (`third_party/llama.cpp/src/llama-moe-cache.cpp:772-776`); unmapped ranges and read failures also fall back to `src`/`mmap` (`third_party/llama.cpp/src/llama-moe-cache.cpp:783-786`, `:830-844`).

## 2. Upload timing

- Non-in-graph path: `impl::copy()` (called via `llama_moe_cache::copy`, `third_party/llama.cpp/src/llama-moe-cache.cpp:3140-3142`) first downloads and synchronizes the current layer's selected ids (`third_party/llama.cpp/src/llama-moe-cache.cpp:2490-2492`), plans only that layer's `fills`, queues each unpinned host range into `impl::uploads` (`third_party/llama.cpp/src/llama-moe-cache.cpp:2527-2538`), then calls `reader->upload()` once for the batch and clears the queue (`third_party/llama.cpp/src/llama-moe-cache.cpp:2556-2558`).
- Large batches: `impl::copy_experts()` only issues an async cache-hit copy and returns the hit count; it performs no upload (`third_party/llama.cpp/src/llama-moe-cache.cpp:2435-2437`).
- Large-batch misses: `upload_experts()` only appends one range to `pimpl->uploads` and returns (`third_party/llama.cpp/src/llama-moe-cache.cpp:3148-3154`); `flush_uploads()` is the only in-file caller of `reader->upload()` for that queue, and it clears it afterwards (`third_party/llama.cpp/src/llama-moe-cache.cpp:3156-3159`). Neither function has a call site inside `llama-moe-cache.cpp`.
- Gating: the reader is constructed only when `direct_io` is on and only for devices with `host_bytes > 0` (`third_party/llama.cpp/src/llama-moe-cache.cpp:1609-1623`).

## 3. Existing lookahead

- No. `upload()` takes only the ranges passed to it, clears `pieces`, and resets `n_ready`/`n_taken` on every call (`third_party/llama.cpp/src/llama-moe-cache.cpp:770-781`, `:798-802`).
- The in-file producers use only the current layer: `copy()` plans `fills` from the current layer's downloaded `ids` (`third_party/llama.cpp/src/llama-moe-cache.cpp:2490-2506`), `upload_experts()` appends only the range it is given (`third_party/llama.cpp/src/llama-moe-cache.cpp:3148-3152`), and `build_lookup()` handles only the `layer.il` it is passed (`third_party/llama.cpp/src/llama-moe-cache.cpp:2937-2939`).
- No `prefetch`/`lookahead`/`il + 1` mechanism exists in `llama-moe-cache.cpp` or `llama-moe-cache.h`.

## 4. Smallest hook for layer N+1 prefetch

- Suggestion: batch N+1 ranges into the existing `uploads`/`pimpl->uploads` vectors before the existing `reader->upload()` calls (`third_party/llama.cpp/src/llama-moe-cache.cpp:2557`, `:3158`), rather than adding a second reader; `reader->upload()` already pipelines all ranges in one call (`third_party/llama.cpp/src/llama-moe-cache.cpp:770-808`).
- Constraint: the only batching points in this file are those two queues (`third_party/llama.cpp/src/llama-moe-cache.cpp:1166-1167`, `:3152`), so N+1 ranges must already be known (i.e. selected) when they are queued; `copy()` itself only sees layer N's ids (`third_party/llama.cpp/src/llama-moe-cache.cpp:2490-2492`).
- Constraint: any added range must still satisfy the alignment/piece rules above (`third_party/llama.cpp/src/llama-moe-cache.cpp:612`, `:648`, `:788-795`), must not exceed the `n_slots` ring (`third_party/llama.cpp/src/llama-moe-cache.cpp:538-539`, `:805-823`), and will silently use the mmap fallback if the file/stage is missing or a prior read failed (`third_party/llama.cpp/src/llama-moe-cache.cpp:772-786`, `:830-832`).
- Constraint: `upload()` is single-shot per call (`pieces.clear()` plus state reset, `third_party/llama.cpp/src/llama-moe-cache.cpp:781`, `:798-802`), so a truly asynchronous prefetch overlapping layer N would need new queue state; the batching hook above only overlaps reads/uploads within one `reader->upload()` call.
