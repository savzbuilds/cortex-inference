package dev.cortexedge.buildlogic

import com.android.build.api.dsl.LibraryExtension
import org.gradle.api.Plugin
import org.gradle.api.Project
import org.gradle.kotlin.dsl.configure

/**
 * Configures C++20 Android NDK r29 builds tuned for Snapdragon 8 Gen 3 (arm64-v8a)
 * with mandatory Android 15-17 16 KB ELF page alignment and shared libc++ runtime.
 */
class CortexAndroidNdkPlugin : Plugin<Project> {
    override fun apply(target: Project) = with(target) {
        extensions.configure<LibraryExtension> {
            ndkVersion = AndroidConfig.NDK_VERSION

            defaultConfig {
                ndk {
                    abiFilters += AndroidConfig.PRIMARY_ABI
                }

                externalNativeBuild {
                    cmake {
                        cFlags += listOf("-O3", "-DNDEBUG")
                        cppFlags += listOf(
                            "-std=c++20",
                            "-fexceptions",
                            "-frtti",
                            "-O3",
                            "-DNDEBUG",
                        )
                        arguments += listOf(
                            "-DCMAKE_BUILD_TYPE=Release",
                            "-DANDROID_STL=c++_shared",
                            "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
                            "-DANDROID_ARM_NEON=TRUE",
                            "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-z,max-page-size=16384 -Wl,--exclude-libs,ALL",
                        )
                    }
                }
            }

            packaging {
                jniLibs {
                    useLegacyPackaging = false
                }
            }
        }
    }
}
