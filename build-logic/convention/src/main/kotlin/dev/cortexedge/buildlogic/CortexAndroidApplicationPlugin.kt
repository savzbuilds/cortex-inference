package dev.cortexedge.buildlogic

import com.android.build.api.dsl.ApplicationExtension
import org.gradle.api.JavaVersion
import org.gradle.api.Plugin
import org.gradle.api.Project
import org.gradle.api.artifacts.VersionCatalogsExtension
import org.gradle.kotlin.dsl.configure
import org.gradle.kotlin.dsl.dependencies
import org.gradle.kotlin.dsl.getByType
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.dsl.KotlinAndroidProjectExtension

class CortexAndroidApplicationPlugin : Plugin<Project> {
    override fun apply(target: Project) = with(target) {
        pluginManager.apply("com.android.application")
        pluginManager.apply("cortex.android.compose")

        val libs = extensions.getByType<VersionCatalogsExtension>().named("libs")

        extensions.configure<ApplicationExtension> {
            compileSdk {
                version = release(AndroidConfig.COMPILE_SDK) {
                    minorApiLevel = AndroidConfig.COMPILE_SDK_MINOR
                }
            }

            defaultConfig {
                minSdk = AndroidConfig.MIN_SDK
                targetSdk = AndroidConfig.TARGET_SDK
                // Pin the NDK on the application module so AGP strips debug symbols
                // from release native libs (libcortex_llama.so etc.) at packaging time.
                // Without this the release APK ships ~150 MB of unstripped DWARF.
                ndkVersion = AndroidConfig.NDK_VERSION
                ndk {
                    abiFilters += AndroidConfig.PRIMARY_ABI
                }
            }

            compileOptions {
                sourceCompatibility = JavaVersion.VERSION_17
                targetCompatibility = JavaVersion.VERSION_17
            }

            packaging {
                jniLibs {
                    useLegacyPackaging = false
                    // Keep a single shared libc++_shared.so across llama.cpp, Oboe, and Sherpa-ONNX
                    pickFirsts += "**/libc++_shared.so"
                }
                resources {
                    excludes += "/META-INF/{AL2.0,LGPL2.1}"
                }
            }
        }

        extensions.configure<KotlinAndroidProjectExtension> {
            compilerOptions {
                jvmTarget.set(JvmTarget.JVM_17)
            }
        }

        dependencies {
            add("implementation", libs.findLibrary("androidx-activity-compose").get())
            add("implementation", libs.findLibrary("androidx-lifecycle-runtime-ktx").get())
            add("implementation", libs.findLibrary("androidx-lifecycle-runtime-compose").get())
            add("implementation", libs.findLibrary("androidx-navigation-compose").get())
            add("implementation", libs.findLibrary("androidx-compose-material3-adaptive-navigation-suite").get())
        }
    }
}
