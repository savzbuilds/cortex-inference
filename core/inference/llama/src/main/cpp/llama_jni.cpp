#include "llama_session.hpp"

#include "cortex_utf8.hpp"

#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace cortex::llama_engine;

constexpr jint kStatusOk = 0;
constexpr jint kStatusCancelled = 1;
constexpr jint kStatusError = -1;

std::mutex g_registry_mutex;
std::unordered_map<int64_t, std::shared_ptr<LlamaSession>> g_sessions;
std::atomic<int64_t> g_next_handle{1};

// ---------------------------------------------------------------------------
// JNI string helpers. Text crosses the boundary as standard UTF-8 (llama.cpp's
// encoding) via UTF-16 code units; see cortex_utf8.hpp for why the JNI
// modified-UTF-8 APIs must not be used here.
// ---------------------------------------------------------------------------

std::string from_jstring(JNIEnv* env, jstring str) {
    if (str == nullptr) return {};
    jboolean is_copy = JNI_FALSE;
    const jchar* chars = env->GetStringChars(str, &is_copy);
    if (chars == nullptr) return {};
    std::string out = cortex::utf8::encode(
        reinterpret_cast<const uint16_t*>(chars),
        static_cast<size_t>(env->GetStringLength(str)));
    env->ReleaseStringChars(str, chars);
    return out;
}

jstring jstring_from_utf8(JNIEnv* env, const std::string& utf8) {
    const std::vector<uint16_t> utf16 = cortex::utf8::decode(utf8);
    return env->NewString(
        reinterpret_cast<const jchar*>(utf16.data()),
        static_cast<jsize>(utf16.size()));
}

std::vector<std::string> from_string_array(JNIEnv* env, jobjectArray array) {
    std::vector<std::string> out;
    if (array == nullptr) return out;
    const jsize size = env->GetArrayLength(array);
    out.reserve(static_cast<size_t>(std::max<jsize>(0, size)));
    for (jsize i = 0; i < size; ++i) {
        auto item = static_cast<jstring>(env->GetObjectArrayElement(array, i));
        out.push_back(from_jstring(env, item));
        if (item != nullptr) env->DeleteLocalRef(item);
    }
    return out;
}

std::vector<std::vector<std::string>> from_nested_string_array(JNIEnv* env, jobjectArray array) {
    std::vector<std::vector<std::string>> out;
    if (array == nullptr) return out;
    const jsize size = env->GetArrayLength(array);
    out.reserve(static_cast<size_t>(std::max<jsize>(0, size)));
    for (jsize i = 0; i < size; ++i) {
        auto item = static_cast<jobjectArray>(env->GetObjectArrayElement(array, i));
        out.push_back(from_string_array(env, item));
        if (item != nullptr) env->DeleteLocalRef(item);
    }
    return out;
}

std::shared_ptr<LlamaSession> lookup_session(jlong handle) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    const auto it = g_sessions.find(static_cast<int64_t>(handle));
    return (it != g_sessions.end()) ? it->second : nullptr;
}

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* /*vm*/, void* /*reserved*/) {
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM* /*vm*/, void* /*reserved*/) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    g_sessions.clear();
}

JNIEXPORT void JNICALL
Java_dev_cortexedge_core_inference_llama_LlamaNativeBridge_nativeConfigureRuntimeDirs(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring native_lib_dir,
    jstring cache_dir) {
    LlamaSession::configure_runtime_dirs(from_jstring(env, native_lib_dir), from_jstring(env, cache_dir));
}

JNIEXPORT jlong JNICALL
Java_dev_cortexedge_core_inference_llama_LlamaNativeBridge_nativeLoadModel(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring model_path,
    jstring projector_path,
    jstring chat_template_override,
    jint context_tokens,
    jint decode_threads,
    jint prefill_threads,
    jint gpu_layers,
    jint kv_quant_mode,
    jint accelerator_mode,
    jboolean use_mmap,
    jint lazy_mode,
    jint batch_size,
    jint ubatch_size,
    jboolean flash_attention,
    jint cpu_moe_layers,
    jint moe_cache_mib,
    jboolean offload_large_embeddings_to_cpu,
    jstring draft_model_path,
    jint speculative_max_draft_tokens,
    jobjectArray lora_paths,
    jfloatArray lora_scales,
    jboolean enable_mtp,
    jint memory_hint_mode) {
    LoadOptions opts{};
    opts.model_path = from_jstring(env, model_path);
    opts.projector_path = from_jstring(env, projector_path);
    opts.chat_template_override = from_jstring(env, chat_template_override);
    opts.context_tokens = context_tokens;
    opts.decode_threads = decode_threads;
    opts.prefill_threads = prefill_threads;
    opts.gpu_layers = gpu_layers;
    opts.kv_quant = static_cast<KvQuantMode>(kv_quant_mode);
    opts.accelerator = static_cast<AcceleratorMode>(accelerator_mode);
    opts.use_mmap = (use_mmap == JNI_TRUE);
    opts.lazy_mode = static_cast<LazyMode>(lazy_mode);
    opts.batch_size = batch_size;
    opts.ubatch_size = ubatch_size;
    opts.flash_attention = (flash_attention == JNI_TRUE);
    // MoeExpertOffload.AUTO_WIRE_VALUE (Int.MIN_VALUE) means "no override"; anything else is
    // -1 (all experts in RAM), 0 (all on GPU) or N > 0 (first N layers' experts in RAM).
    opts.cpu_moe_layers = cpu_moe_layers;
    opts.moe_cache_mib = moe_cache_mib;
    opts.offload_large_embeddings_to_cpu = (offload_large_embeddings_to_cpu == JNI_TRUE);
    opts.draft_model_path = from_jstring(env, draft_model_path);
    opts.speculative_max_draft_tokens = speculative_max_draft_tokens;
    opts.enable_mtp = (enable_mtp == JNI_TRUE);
    opts.memory_hint_mode = static_cast<MemoryHintMode>(memory_hint_mode);
    if (lora_paths != nullptr && lora_scales != nullptr) {
        const jsize n = std::min(env->GetArrayLength(lora_paths), env->GetArrayLength(lora_scales));
        if (n > 0) {
            jfloat* scales = env->GetFloatArrayElements(lora_scales, nullptr);
            if (scales != nullptr) {
                for (jsize i = 0; i < n; ++i) {
                    auto item = static_cast<jstring>(env->GetObjectArrayElement(lora_paths, i));
                    std::string path = from_jstring(env, item);
                    if (item != nullptr) {
                        env->DeleteLocalRef(item);
                    }
                    if (!path.empty()) {
                        opts.lora_adapters.emplace_back(std::move(path), scales[i]);
                    }
                }
                env->ReleaseFloatArrayElements(lora_scales, scales, JNI_ABORT);
            }
        }
    }

    std::string err;
    auto session = LlamaSession::create(opts, err);
    if (!session) {
        __android_log_print(ANDROID_LOG_ERROR, "CortexNativeLoad", "nativeLoadModel failed: %s", err.c_str());
        return 0;
    }

    const int64_t handle = g_next_handle.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    g_sessions.emplace(handle, std::shared_ptr<LlamaSession>(std::move(session)));
    return static_cast<jlong>(handle);
}

JNIEXPORT jint JNICALL
Java_dev_cortexedge_core_inference_llama_LlamaNativeBridge_nativeGenerate(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jstring prompt,
    jobjectArray roles,
    jobjectArray contents,
    jobjectArray reasoning_contents,
    jobjectArray part_types,
    jobjectArray part_texts,
    jboolean enable_thinking,
    jint max_new_tokens,
    jfloat temperature,
    jfloat top_p,
    jint top_k,
    jfloat min_p,
    jfloat repeat_penalty,
    jstring gbnf_grammar,
    jstring reasoning_effort,
    jboolean request_audio_output,
    jobject callback) {
    auto session = lookup_session(handle);
    if (!session || callback == nullptr) {
        return kStatusError;
    }

    jclass cb_class = env->GetObjectClass(callback);
    if (cb_class == nullptr) {
        return kStatusError;
    }

    jmethodID on_token_mid = env->GetMethodID(cb_class, "onToken", "(Ljava/lang/String;Z)Z");
    jmethodID on_telemetry_mid = env->GetMethodID(cb_class, "onTelemetry", "(IIDDDJ)V");
    jmethodID on_audio_pcm_mid =
        (request_audio_output == JNI_TRUE) ? env->GetMethodID(cb_class, "onAudioPcm", "([FI)Z") : nullptr;
    jmethodID on_error_mid = env->GetMethodID(cb_class, "onError", "(Ljava/lang/String;)V");
    if (on_error_mid == nullptr) {
        env->ExceptionClear();
    }
    if (on_token_mid == nullptr || on_telemetry_mid == nullptr ||
        (request_audio_output == JNI_TRUE && on_audio_pcm_mid == nullptr)) {
        env->DeleteLocalRef(cb_class);
        return kStatusError;
    }

    GenerateOptions opts{};
    opts.prompt = from_jstring(env, prompt);
    {
        auto role_values = from_string_array(env, roles);
        auto content_values = from_string_array(env, contents);
        auto reasoning_values = from_string_array(env, reasoning_contents);
        auto nested_types = from_nested_string_array(env, part_types);
        auto nested_texts = from_nested_string_array(env, part_texts);
        const size_t count = role_values.size();
        opts.messages.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            ChatMessageInput message;
            message.role = role_values[i];
            message.content = i < content_values.size() ? content_values[i] : "";
            message.reasoning_content = i < reasoning_values.size() ? reasoning_values[i] : "";
            if (i < nested_types.size() && i < nested_texts.size()) {
                const size_t part_count = std::min(nested_types[i].size(), nested_texts[i].size());
                for (size_t p = 0; p < part_count; ++p) {
                    message.content_parts.emplace_back(nested_types[i][p], nested_texts[i][p]);
                }
            }
            opts.messages.push_back(std::move(message));
        }
    }
    opts.enable_thinking = (enable_thinking == JNI_TRUE);
    opts.max_new_tokens = max_new_tokens;
    opts.temperature = temperature;
    opts.top_p = top_p;
    opts.top_k = top_k;
    opts.min_p = min_p;
    opts.repeat_penalty = repeat_penalty;
    opts.gbnf_grammar = from_jstring(env, gbnf_grammar);
    opts.reasoning_effort = from_jstring(env, reasoning_effort);
    opts.request_audio_output = (request_audio_output == JNI_TRUE);

    GenerationStats stats{};
    std::string err;

    AudioPcmCallback audio_cb;
    if (opts.request_audio_output && on_audio_pcm_mid != nullptr) {
        audio_cb = [env, callback, on_audio_pcm_mid](
                       const float* samples, size_t n_samples, int32_t sample_rate_hz) -> bool {
            if (samples == nullptr || n_samples == 0) return true;
            jfloatArray jpcm = env->NewFloatArray(static_cast<jsize>(n_samples));
            if (jpcm == nullptr) {
                env->ExceptionClear();
                return false;
            }
            env->SetFloatArrayRegion(jpcm, 0, static_cast<jsize>(n_samples), samples);
            const jboolean keep_going = env->CallBooleanMethod(
                callback, on_audio_pcm_mid, jpcm, static_cast<jint>(sample_rate_hz));
            env->DeleteLocalRef(jpcm);
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                return false;
            }
            return keep_going == JNI_TRUE;
        };
    }

    const bool ok = session->generate(
        opts,
        [env, callback, on_token_mid](std::string_view piece, bool is_thinking) -> bool {
            std::string tmp(piece);
            jstring jpiece = jstring_from_utf8(env, tmp);
            if (jpiece == nullptr) {
                env->ExceptionClear();
                return false;
            }
            const jboolean keep_going = env->CallBooleanMethod(
                callback, on_token_mid, jpiece, static_cast<jboolean>(is_thinking ? JNI_TRUE : JNI_FALSE));
            env->DeleteLocalRef(jpiece);
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                return false;
            }
            return keep_going == JNI_TRUE;
        },
        stats,
        err,
        audio_cb);

    if (ok) {
        env->CallVoidMethod(
            callback,
            on_telemetry_mid,
            static_cast<jint>(stats.prompt_tokens),
            static_cast<jint>(stats.generated_tokens),
            static_cast<jdouble>(stats.ttft_ms),
            static_cast<jdouble>(stats.prefill_tps),
            static_cast<jdouble>(stats.decode_tps),
            static_cast<jlong>(stats.peak_rss_bytes));
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
    }

    if (!ok && err != "cancelled" && !err.empty() && on_error_mid != nullptr) {
        jstring jerr = jstring_from_utf8(env, err);
        if (jerr != nullptr) {
            env->CallVoidMethod(callback, on_error_mid, jerr);
            env->DeleteLocalRef(jerr);
        }
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
    }

    env->DeleteLocalRef(cb_class);

    if (ok) return kStatusOk;
    if (err == "cancelled") return kStatusCancelled;
    return kStatusError;
}

JNIEXPORT jboolean JNICALL
Java_dev_cortexedge_core_inference_llama_LlamaNativeBridge_nativeEmbed(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jobjectArray inputs,
    jobject callback) {
    auto session = lookup_session(handle);
    if (!session || callback == nullptr) {
        return JNI_FALSE;
    }
    jclass cb_class = env->GetObjectClass(callback);
    if (cb_class == nullptr) {
        return JNI_FALSE;
    }
    jmethodID on_vector_mid = env->GetMethodID(cb_class, "onVector", "([F)V");
    jmethodID on_error_mid = env->GetMethodID(cb_class, "onError", "(Ljava/lang/String;)V");
    if (on_vector_mid == nullptr || on_error_mid == nullptr) {
        env->DeleteLocalRef(cb_class);
        return JNI_FALSE;
    }
    auto values = from_string_array(env, inputs);
    std::vector<std::vector<float>> vectors;
    std::string err;
    const bool ok = session->embed(values, vectors, err);
    if (!ok) {
        jstring jerr = jstring_from_utf8(env, err);
        if (jerr != nullptr) {
            env->CallVoidMethod(callback, on_error_mid, jerr);
            env->DeleteLocalRef(jerr);
        }
        if (env->ExceptionCheck()) env->ExceptionClear();
        env->DeleteLocalRef(cb_class);
        return JNI_FALSE;
    }
    for (const auto& vec : vectors) {
        jfloatArray jvec = env->NewFloatArray(static_cast<jsize>(vec.size()));
        if (jvec == nullptr) {
            env->ExceptionClear();
            env->DeleteLocalRef(cb_class);
            return JNI_FALSE;
        }
        env->SetFloatArrayRegion(jvec, 0, static_cast<jsize>(vec.size()), vec.data());
        env->CallVoidMethod(callback, on_vector_mid, jvec);
        env->DeleteLocalRef(jvec);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            env->DeleteLocalRef(cb_class);
            return JNI_FALSE;
        }
    }
    env->DeleteLocalRef(cb_class);
    return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_dev_cortexedge_core_inference_llama_LlamaNativeBridge_nativeCancel(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    if (auto session = lookup_session(handle)) {
        session->request_cancel();
    }
}

JNIEXPORT void JNICALL
Java_dev_cortexedge_core_inference_llama_LlamaNativeBridge_nativeClearKvCache(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    if (auto session = lookup_session(handle)) {
        session->clear_kv_cache();
    }
}

JNIEXPORT void JNICALL
Java_dev_cortexedge_core_inference_llama_LlamaNativeBridge_nativeUnload(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    std::shared_ptr<LlamaSession> removed;
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        const auto it = g_sessions.find(static_cast<int64_t>(handle));
        if (it != g_sessions.end()) {
            removed = std::move(it->second);
            g_sessions.erase(it);
        }
    }
    if (removed) {
        removed->request_cancel();
    }
}

JNIEXPORT jlong JNICALL
Java_dev_cortexedge_core_inference_llama_LlamaNativeBridge_nativeRuntimePageSize(
    JNIEnv* /*env*/,
    jobject /*thiz*/) {
    return static_cast<jlong>(runtime_page_size());
}

JNIEXPORT jboolean JNICALL
Java_dev_cortexedge_core_inference_llama_LlamaNativeBridge_nativeSupportsNativeAudioOut(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    auto session = lookup_session(handle);
    return (session && session->supports_native_audio_out()) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_dev_cortexedge_core_inference_llama_LlamaNativeBridge_nativeHasLlamaCppLinked(
    JNIEnv* /*env*/,
    jobject /*thiz*/) {
#ifdef CORTEX_HAS_LLAMA_CPP
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

}  // extern "C"
