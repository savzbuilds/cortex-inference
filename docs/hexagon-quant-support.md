# Hexagon HTP0 weight-quant support for matrix multiplies

Scope: only `third_party/llama.cpp/ggml/src/ggml-hexagon/` in this checkout.
"HTP0" is the default single-device name (`ggml-hexagon.cpp:4026`); no per-device
type list was found, so the lists below are the backend's, not HTP0-specific.

## Supported weight types

| Family | Types | Evidence |
|---|---|---|
| Legacy Q | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 | `ggml-hexagon.cpp:3688-3696` |
| FP4 | MXFP4, NVFP4 | `ggml-hexagon.cpp:3698-3700` |
| IQ | IQ2_XXS, IQ4_XS, IQ4_NL | `ggml-hexagon.cpp:3702-3706` |
| K-quants | Q4_K, Q5_K, Q6_K, Q3_K, Q2_K | `ggml-hexagon.cpp:3708-3716` |
| Legacy 1/2-bit | Q1_0, Q2_0 | `ggml-hexagon.cpp:3718-3720` |
| FP8 | F8_E4M3 | `ggml-hexagon.cpp:3722` |

These 18 also appear in both MUL_MAT_ID and MUL_MAT type checks
(`htp-kparams.cpp:1282-1392`, `default: return false` for others).
Non-quantized F16/F32/BF16 are also accepted there (`htp-kparams.cpp:1329-1337`).

Tiled vs non-tiled: all 18 quantized types (plus F16/F32/BF16) are in
`htp_is_tiled_weight_type` (`htp-repack.h:10-20`), so there is no separate
non-tiled quantized list in the helpers inspected. Tiling is conditional on
contiguity, non-view, `ne[0] >= 32`, `ne[0] % 32 == 0`, `ne[3] == 1`
(`htp-repack.h:28-37`); the HMX path rejects quantized non-tiled weights
(`htp-kparams.cpp:744-753`).

## Not supported

- IQ1_S, IQ1_M, IQ2_XS exist in GGML (`ggml.h:236-238,248`) but have no
  `HTP_TYPE_*` entry (`htp-ops.h:20-42`), no `htp_is_tiled_weight_type` entry
  (`htp-repack.h:10-20`), and no MUL_MAT case (`htp-kparams.cpp:1282-1392`).
- Also absent from the same lists: IQ2_S, IQ3_XXS, IQ3_S, Q8_1, Q8_K,
  TQ1_0, TQ2_0, PTQ1_0 (`ggml.h:228,234,240-241,253-254,263`).
- F8_E4M3 is an exception to "quantized": `ggml_is_quantized` is false for it
  (`ggml.c:777-783`), but `htp_is_quantized_weight_type` adds it explicitly
  (`htp-repack.h:24-26`).

## Implications for Qwen4-35B-A3B-UD-IQ1_S

- The UD-IQ1_S tensor mix is taken as given in the request; no GGUF was
  inspected in this checkout, so its exact IQ1_S/IQ1_M/IQ2_XS distribution
  is unverified here. Those three types are unsupported above, so their
  MUL_MATs cannot pass `htp_matmul_check_types` (`htp-kparams.cpp:1282-1392`).
- Smallest supported option by bits/weight: Q1_0 — 18 bytes per 128 weights
  (`ggml-common.h:198-203`); next is IQ2_XXS at 2.0625 bpw
  (`ggml-common.h:410-421`), ahead of Q2_0 (`ggml-common.h:205-210`) and
  Q2_K (`ggml-common.h:340-341`).
- Recommendation: use a Q1_0 (or IQ2_XXS fallback) build, subject to the
  shape gates above (`htp-repack.h:28-37`; `htp-kparams.cpp:1357-1377`).
- Uncertainty: this checkout gives no evidence on Q1_0 quality for this
  model, on whether a Q1_0/IQ2_XXS file exists, or on whether every tensor
  passes the shape gates — verify those outside this checkout.

## Qwen4-35B-A3B-Q2_K verified HTP0-native (2026-12-23)

`bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q2_K.gguf` (26,324,848,928 bytes,
912 tensors incl. MTP block 40) uses only supported expert types: `Q2_K`,
`Q4_K`, `Q5_K`, `Q4_0` (plus PLE `Q4_0`, embeddings/output `Q8_0`).

With `cpuMoe=ALL_CPU` + `mparams.use_extra_bufts=false` (no 2.77 GiB
`CPU_REPACK` buffer) and patch `0002-htp-moe-cache-host-path.patch`, the HTP0
MoE cache path engages for 39+ layers: `moeCacheMib=1024` gives 32.35% hit
rate and 0.37 tok/s decode on S24 Ultra (vs 0.16 tok/s `moeCacheMib=0`).
Larger caches (`1280`/`1536` MiB) overflow HTP fastrpc IOVA and abort with
`fastrpc_mmap failed`; keep `moeCacheMib <= 1024` on S24.
