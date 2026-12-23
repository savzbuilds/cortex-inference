# Consumer R8 rules for :core:inference:llama JNI bridge
-keepclasseswithmembernames class dev.cortexedge.core.inference.llama.** {
    native <methods>;
}
-keep interface dev.cortexedge.core.inference.llama.NativeTokenCallback { *; }
-keep class * implements dev.cortexedge.core.inference.llama.NativeTokenCallback { *; }
-keep interface dev.cortexedge.core.inference.llama.NativeEmbeddingCallback { *; }
-keep class * implements dev.cortexedge.core.inference.llama.NativeEmbeddingCallback { *; }
