pluginManagement {
    includeBuild("build-logic")
    repositories {
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "cortex-inference"

enableFeaturePreview("TYPESAFE_PROJECT_ACCESSORS")

// Pure JVM core modules (headless CI / unit-test verification)
include(":core:common")
include(":core:model")
include(":core:gguf")
include(":core:inference:api")

// Android native inference bridge (llama.cpp via JNI)
include(":core:inference:llama")
