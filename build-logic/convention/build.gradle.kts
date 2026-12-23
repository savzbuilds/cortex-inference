import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    `kotlin-dsl`
}

group = "dev.cortexedge.buildlogic"

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    compileOnly(libs.android.gradlePlugin)
    compileOnly(libs.kotlin.gradlePlugin)
    compileOnly(libs.compose.gradlePlugin)
}

gradlePlugin {
    plugins {
        register("cortexJvmLibrary") {
            id = "cortex.jvm.library"
            implementationClass = "dev.cortexedge.buildlogic.CortexJvmLibraryPlugin"
        }
        register("cortexAndroidLibrary") {
            id = "cortex.android.library"
            implementationClass = "dev.cortexedge.buildlogic.CortexAndroidLibraryPlugin"
        }
        register("cortexAndroidCompose") {
            id = "cortex.android.compose"
            implementationClass = "dev.cortexedge.buildlogic.CortexAndroidComposePlugin"
        }
        register("cortexAndroidFeature") {
            id = "cortex.android.feature"
            implementationClass = "dev.cortexedge.buildlogic.CortexAndroidFeaturePlugin"
        }
        register("cortexAndroidNdk") {
            id = "cortex.android.ndk"
            implementationClass = "dev.cortexedge.buildlogic.CortexAndroidNdkPlugin"
        }
        register("cortexAndroidApplication") {
            id = "cortex.android.application"
            implementationClass = "dev.cortexedge.buildlogic.CortexAndroidApplicationPlugin"
        }
    }
}
