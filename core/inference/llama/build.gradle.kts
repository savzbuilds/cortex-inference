plugins {
    id("cortex.android.library")
    id("cortex.android.ndk")
}

android {
    namespace = "dev.cortexedge.core.inference.llama"

    defaultConfig {
        consumerProguardFiles("consumer-rules.pro")
        val customLlamaDir = providers.gradleProperty("cortex.llamaCppDir").orNull
        if (!customLlamaDir.isNullOrBlank()) {
            externalNativeBuild {
                cmake {
                    arguments += "-DCORTEX_LLAMA_CPP_DIR=$customLlamaDir"
                }
            }
        }
        // GPU backend toggles. Vulkan is opt-in (-Pcortex.vulkan=true) because host glslc
        // currently emits cooperative-matrix shaders that Adreno drivers fail to link.
        // CPU inference is the verified default; hosts without glslc/SPIRV-Headers also
        // need the CPU build.
        val vulkan = providers.gradleProperty("cortex.vulkan").orNull?.toBoolean() ?: false
        val opencl = providers.gradleProperty("cortex.opencl").orNull?.toBoolean() ?: false
        val hexagon = providers.gradleProperty("cortex.hexagon").orNull?.toBoolean() ?: false
        val hexagonSkels = providers.gradleProperty("cortex.hexagonSkels").orNull?.takeIf { it.isNotBlank() } ?: "v75"
        // Optional SDK roots: explicit Gradle property > environment > the default
        // per-user SDK install under ~/.local/share/cortex-snapdragon-sdk. All
        // optional: hosts/CI without an SDK simply skip the accelerator.
        val defaultSdkBase = File(System.getProperty("user.home"), ".local/share/cortex-snapdragon-sdk")
        val openclRoot = providers.gradleProperty("cortex.openclRoot").orNull?.takeIf { it.isNotBlank() }
            ?: System.getenv("CORTEX_OPENCL_ROOT")?.takeIf { it.isNotBlank() }
            ?: File(defaultSdkBase, "opencl").takeIf { it.isDirectory }?.absolutePath
        val hexagonSdkRoot = providers.gradleProperty("cortex.hexagonSdkRoot").orNull?.takeIf { it.isNotBlank() }
            ?: System.getenv("HEXAGON_SDK_ROOT")?.takeIf { it.isNotBlank() }
            ?: File(defaultSdkBase, "hexagon/6.7.0.0").takeIf { it.isDirectory }?.absolutePath
        val hexagonToolsRoot = providers.gradleProperty("cortex.hexagonToolsRoot").orNull?.takeIf { it.isNotBlank() }
            ?: System.getenv("HEXAGON_TOOLS_ROOT")?.takeIf { it.isNotBlank() }
            ?: hexagonSdkRoot?.let { File(it, "tools/HEXAGON_Tools/21.0.04").takeIf { dir -> dir.isDirectory }?.absolutePath }
        externalNativeBuild {
            cmake {
                arguments += "-DCORTEX_ENABLE_VULKAN=$vulkan"
                arguments += "-DCORTEX_ENABLE_OPENCL=$opencl"
                arguments += "-DCORTEX_ENABLE_HEXAGON=$hexagon"
                arguments += "-DCORTEX_HEXAGON_SKELS=$hexagonSkels"
                if (opencl && !openclRoot.isNullOrBlank()) {
                    arguments += "-DCORTEX_OPENCL_ROOT=$openclRoot"
                }
                if (hexagon && !hexagonSdkRoot.isNullOrBlank()) {
                    arguments += "-DCORTEX_HEXAGON_SDK_ROOT=$hexagonSdkRoot"
                }
                if (hexagon && !hexagonToolsRoot.isNullOrBlank()) {
                    arguments += "-DCORTEX_HEXAGON_TOOLS_ROOT=$hexagonToolsRoot"
                }
            }
        }
    }

    buildTypes {
        // Keep -O3 -DNDEBUG for peak native inference speed in debug APKs while still
        // enabling debug.cortex.* backend tuning/profiling properties in debug builds only.
        getByName("debug") {
            externalNativeBuild {
                cmake {
                    cppFlags += "-DCORTEX_ENABLE_DEBUG_PROPS=1"
                }
            }
        }
    }

    testOptions {
        unitTests.all { test ->
            test.useJUnitPlatform()
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.31.6"
        }
    }
}

dependencies {
    api(projects.core.inference.api)
    implementation(projects.core.gguf)
    implementation(libs.kotlinx.coroutines.android)

    testImplementation(libs.junit5.api)
    testRuntimeOnly(libs.junit5.engine)
    testRuntimeOnly(libs.junit.platform.launcher)
}
