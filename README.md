# cortex-inference

Inference engine extracted from the Cortex Edge Android app: a Kotlin/JVM
policy layer plus a native llama.cpp JNI bridge for Android, with CPU,
Vulkan (Adreno), OpenCL (Adreno) and Hexagon HTP (Qualcomm NPU) backends.

The app, UI, agent, audio and server code are not in this repository. Only
the inference stack is.

## Layout

| Module | Kind | Contents |
|---|---|---|
| `core/common` | JVM | Result types, logging, dispatchers, memory helpers |
| `core/model` | JVM | Chat messages, model specs, hardware profiles, benchmark metrics |
| `core/gguf` | JVM | GGUF header reading and template inspection |
| `core/inference/api` | JVM | Backend contracts, accelerator routing (`AccelerationRouter`), auto-optimizer, thermal and memory policies, presets |
| `core/inference/llama` | Android + NDK | JNI bridge (`llama_session.cpp`, `llama_jni.cpp`), speculative decoding, CPU topology, memory hints |

Dependency chain is bottom-up: `common` -> `model` -> `gguf` ->
`inference:api` -> `inference:llama`. No module depends on an app or UI layer.

## Backends

Backend selection is explicit: `AcceleratorMode` (CPU, Vulkan, OpenCL, HEXAGON)
is resolved to concrete `ggml_backend_dev_t` devices at session start
(`resolve_accelerator_devices` in `llama_session.cpp`). Before
`llama_backend_init()` the bridge configures runtime directories:
`ADSP_LIBRARY_PATH` for Hexagon DSP payloads and
`GGML_OPENCL_KERNEL_CACHE_DIR` for compiled OpenCL kernels.

| Backend | Gradle property | Notes |
|---|---|---|
| CPU (ARMv9) | default | Always available |
| Vulkan | `-Pcortex.vulkan=true` | Adreno Vulkan, cooperative-matrix / MMVQ aware |
| OpenCL | `-Pcortex.opencl=true` | Adreno 750, embedded + Adreno binary kernels |
| Hexagon HTP | `-Pcortex.hexagon=true` | Qualcomm NPU, skels via `-Pcortex.hexagonSkels=v75` |

SDK roots are resolved in this order: explicit Gradle property, then
environment variable, then the default per-user install under
`~/.local/share/cortex-snapdragon-sdk`. Hosts without an SDK simply skip that
accelerator; the build does not fail.

```bash
-Pcortex.openclRoot=...        # or CORTEX_OPENCL_ROOT
-Pcortex.hexagonSdkRoot=...    # or HEXAGON_SDK_ROOT
-Pcortex.hexagonToolsRoot=...  # or HEXAGON_TOOLS_ROOT
-Pcortex.llamaCppDir=...       # or third_party/llama.cpp (default)
```

## Build

Requires an Android SDK with NDK and CMake 3.31.6, JDK 21.

```bash
./scripts/fetch-llama.sh   # clones llama.cpp at the pinned revision into third_party/
./gradlew :core:inference:api:test          # JVM unit tests, no Android needed
./gradlew :core:inference:llama:assembleDebug -Pcortex.vulkan=true -Pcortex.opencl=true -Pcortex.hexagon=true
```

`scripts/fetch-llama.sh` resets `third_party/llama.cpp` to the pinned revision and applies tracked patches from `patches/llama.cpp/` (see `docs/moe-cache-warm-host-cache.md`).

The native build without a llama.cpp checkout compiles the JNI bridge against
a diagnostic stub backend instead, so CI can compile the bridge without
fetching upstream.

## Licenses

This repository is Apache-2.0 (see `LICENSE`). llama.cpp is fetched separately
by `scripts/fetch-llama.sh` and is not vendored here; it is distributed under
its own MIT license. Qualcomm Hexagon and OpenCL SDKs are proprietary and
must be obtained from Qualcomm.
