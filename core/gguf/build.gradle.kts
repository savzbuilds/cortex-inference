plugins {
    id("cortex.jvm.library")
}

dependencies {
    api(projects.core.common)
    api(projects.core.model)
    testImplementation(libs.junit5.api)
    testRuntimeOnly(libs.junit5.engine)
}
