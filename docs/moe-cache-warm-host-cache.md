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
