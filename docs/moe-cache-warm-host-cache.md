# MoE warm host cache

Tracked patch: `patches/llama.cpp/0001-moe-cache-warm-host-cache.patch`,
applied to `third_party/llama.cpp/src/llama-moe-cache.cpp`
(`moe_warm_cache` and `impl::copy`).

## What it does

An optional host RAM LRU cache of O_DIRECT-read expert slices. On a
direct-I/O miss, an expert slice is read from flash once and stored in RAM;
later uploads of the same expert slice are served from RAM instead of being
read from flash again. When the cache is over budget, it evicts the
least-recently-used non-hot entries; entries listed as hot are never evicted.

## Configuration

- `LLAMA_MOE_CACHE_WARM_MIB` — budget in MiB; default `0` disables the cache.
- `LLAMA_MOE_CACHE_HOT_FILE` — file with one hot entry per line:
  `<layer> <expert>` or `<layer> <expert>  # comment`. Entries listed here
  become pinned in the warm cache once read; they are not preloaded at
  startup. The file is only read when the cache is enabled.

The warm cache is only used when the direct-I/O reader is active: it is
initialised only if a reader was created, and `impl::copy` consults it only
for host experts served through that reader.

## Building a hot list

Record routing, then pick the most-selected experts per layer:

```bash
LLAMA_MOE_CACHE_TRACE=/path/trace.mct <run inference>
python3 scripts/moe-cache-hotlist.py /path/trace.mct --per-layer 16 --out hot.txt
```

Then set `LLAMA_MOE_CACHE_HOT_FILE` to `hot.txt`. On Android debug builds,
set `debug.cortex.moe.hot_file` (and `debug.cortex.moe.warm_mib`) before
app launch instead.

## Logs

- At init: `warm host cache: ... budget, ... hot experts`
- At teardown: `warm host cache: ... hits, ... misses, ... MiB served from RAM`

## Warning

The warm cache is ordinary process RAM and counts toward Android LMKD on
12 GB devices. Start with 64–128 MiB alongside Beast Mode and small
`moe_cache` sizes.

## Applying the patch

`scripts/fetch-llama.sh` resets `third_party/llama.cpp` to the pinned
revision and applies all `patches/llama.cpp/*.patch` files.

On Android debug builds the `debug.cortex.moe.*` system properties are mapped
to these env vars before native init (`debug.cortex.moe.warm_mib`,
`debug.cortex.moe.hot_file`, `debug.cortex.moe.trace`,
`debug.cortex.moe.direct_io`, `debug.cortex.moe.in_graph`), and
`debug.cortex.moe.cpu_share` sets `llama_context_params::moe_cache_cpu_share`.

## HTP0 host-path support (2026-12-23)

Tracked patch: `patches/llama.cpp/0002-htp-moe-cache-host-path.patch`
(applies after `0001`). It enables llama.cpp's host lookup/slot-map MoE cache
path on Hexagon HTP0:

- `src/llama-moe-cache.cpp`: HTP banks use exact `n_slots` allocation (no CUDA
  padding slot) and the cached expert tensor is the non-view bank when
  `cpu_share=0`; direct-I/O reader is forced off on HTP so uploads are
  whole-slice aligned.
- `ggml-hexagon/htp-repack.{h,cpp}`: slice-range repack support and
  `htp_repack_tensor_tiled_range`.
- `ggml-hexagon/ggml-hexagon.cpp`: `set_tensor` / `set_tensor_n` repack
  slice-aligned writes into already-tiled HTP tensors; single-slice repacks
  run serially (avoiding per-slice thread spawn).

The `debug.cortex.hex.no_cpu_repack` prop sets `mparams.use_extra_bufts=false`
so Q4_K/Q4_0 expert tensors stay in plain mmap host memory instead of a
2.77 GiB `CPU_REPACK` buffer. It is automatically enabled for `HEXAGON` when
`moeCacheMib > 0`.

S24 Ultra Qwen4-35B-A3B-Q2_K results (all expert tensors HTP0-native):
- 32/64 MiB cache: 0/1 hits; 512 MiB: 7.7% hit rate after serial repack, decode
  0.34 tok/s; 1024 MiB: 32.35% hit rate, 3.25 GiB uploaded over 16 tokens,
  decode 0.37 tok/s vs 0.16 tok/s with `moeCacheMib=0`.
- fastrpc IOVA caps HTP0 mappings at ~3.5 GiB: `moeCacheMib=1024` works,
  `1280`/`1536` fail `fastrpc_mmap` on first compute. Keep cache <= 1024 MiB.
- `cpu_share=0.5` with 1024 MiB was slower (0.14 tok/s).
- Because direct I/O is forced off on HTP, the warm host cache is currently
  inactive on HTP0; whole-slice O_DIRECT reader support is the next step.
- Weight-streaming check: `llama_moe_cache` already streams/evicts expert slots.
  Layer lookahead is impossible because layer N+1 routing depends on layer N
  output; streaming dense weights per layer would add ~2 GiB/token. Trace
  locality is high (top 16 experts/layer cover ~58%), so cache capacity is the
  bottleneck. `GGML_HEXAGON_DEVICES=2` cannot raise the IOVA ceiling (HTP1
  session open fails with error 0x200).
