cmake_minimum_required(VERSION 3.22.1)
project(cortex_llama LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Hardware acceleration toggles (overridable from Gradle externalNativeBuild)
option(CORTEX_ENABLE_OPENCL  "Enable llama.cpp OpenCL Adreno backend (requires OpenCL headers)" OFF)
option(CORTEX_ENABLE_VULKAN  "Enable llama.cpp Vulkan backend (uses NDK Vulkan headers + glslc)" ON)
option(CORTEX_ENABLE_HEXAGON "Enable llama.cpp Qualcomm Hexagon NPU" OFF)

# Optional accelerator SDK roots (set from Gradle -Pcortex.* / env vars; empty = auto-disable)
set(CORTEX_OPENCL_ROOT "" CACHE PATH "Path to OpenCL include/lib root for Android")
set(CORTEX_HEXAGON_SDK_ROOT "" CACHE PATH "Path to Qualcomm Hexagon SDK root")
set(CORTEX_HEXAGON_TOOLS_ROOT "" CACHE PATH "Path to Qualcomm Hexagon Tools root")
set(CORTEX_HEXAGON_SKELS "v75" CACHE STRING "Semicolon-separated Hexagon HTP skel versions to build and package")

# Optional llama.cpp checkout (override via -DCORTEX_LLAMA_CPP_DIR=... or third_party/llama.cpp)
set(CORTEX_LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../third_party/llama.cpp"
    CACHE PATH "Path to llama.cpp source tree")
set(LLAMA_CPP_DIR "${CORTEX_LLAMA_CPP_DIR}")

add_library(cortex_llama SHARED
    cpu_topology.cpp
    llama_memory_hints.cpp
    llama_session.cpp
    llama_jni.cpp
    llama_speculative.cpp
)

target_include_directories(cortex_llama PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# ARMv9 / ARMv8.2-A SIMD extensions for Snapdragon 8 Gen 3 (arm64-v8a)
if(ANDROID AND CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a")
    target_compile_options(cortex_llama PRIVATE
        -march=armv8.2-a+dotprod+fp16+i8mm
        -O3
        -fvisibility=hidden
        -fvisibility-inlines-hidden
        -Wall
        -Wextra
    )
else()
    target_compile_options(cortex_llama PRIVATE
        -O3
        -fvisibility=hidden
        -Wall
        -Wextra
    )
endif()

# Android 15-17 mandatory 16 KB ELF LOAD alignment + linker symbol version script
target_link_options(cortex_llama PRIVATE
    -Wl,-z,max-page-size=16384
    -Wl,--exclude-libs,ALL
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/libcortex_llama.map
)

if(EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(STATUS "Cortex Edge: building native bridge against llama.cpp at ${LLAMA_CPP_DIR}")
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    # Build upstream `common` too: it provides model-native Jinja chat-template
    # rendering and chat-format parsing (llama-common's public API), instead of
    # hardcoding any one model's chat format in Cortex Edge.
    set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
    # Standalone libmtmd: multimodal projector support without building tools.
    set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
    if(CORTEX_ENABLE_VULKAN)
        find_package(SPIRV-Headers QUIET PATHS /usr/share/cmake/SPIRV-Headers NO_CMAKE_FIND_ROOT_PATH)
        if(SPIRV-Headers_FOUND AND EXISTS "/usr/include/vulkan/vulkan.hpp")
            set(CORTEX_VK_HPP_DIR "${CMAKE_CURRENT_BINARY_DIR}/cortex-vulkan-headers")
            file(MAKE_DIRECTORY "${CORTEX_VK_HPP_DIR}/vulkan")
            file(GLOB _vk_headers "/usr/include/vulkan/*.h" "/usr/include/vulkan/*.hpp")
            file(COPY ${_vk_headers} DESTINATION "${CORTEX_VK_HPP_DIR}/vulkan")
            if(EXISTS "/usr/include/vk_video")
                file(COPY "/usr/include/vk_video" DESTINATION "${CORTEX_VK_HPP_DIR}")
            endif()
            if(EXISTS "/usr/include/spirv")
                file(COPY "/usr/include/spirv" DESTINATION "${CORTEX_VK_HPP_DIR}")
            endif()
            set(Vulkan_INCLUDE_DIR "${CORTEX_VK_HPP_DIR}" CACHE PATH "" FORCE)
        else()
            message(STATUS "Cortex Edge: SPIRV-Headers or vulkan.hpp not found; building ARMv9 CPU backend")
            set(CORTEX_ENABLE_VULKAN OFF)
        endif()
    endif()

    if(CORTEX_ENABLE_OPENCL)
        if(EXISTS "${CORTEX_OPENCL_ROOT}/include/CL/cl.h" AND EXISTS "${CORTEX_OPENCL_ROOT}/lib/libOpenCL.so")
            set(OpenCL_INCLUDE_DIR "${CORTEX_OPENCL_ROOT}/include" CACHE PATH "" FORCE)
            set(OpenCL_LIBRARY "${CORTEX_OPENCL_ROOT}/lib/libOpenCL.so" CACHE FILEPATH "" FORCE)
            set(GGML_OPENCL_EMBED_KERNELS ON CACHE BOOL "" FORCE)
            set(GGML_OPENCL_USE_ADRENO_KERNELS ON CACHE BOOL "" FORCE)
        else()
            message(STATUS "Cortex Edge: OpenCL headers/lib not found under CORTEX_OPENCL_ROOT; disabling OpenCL")
            set(CORTEX_ENABLE_OPENCL OFF)
        endif()
    endif()
    if(CORTEX_ENABLE_HEXAGON)
        if(IS_DIRECTORY "${CORTEX_HEXAGON_SDK_ROOT}")
            set(HEXAGON_SDK_ROOT "${CORTEX_HEXAGON_SDK_ROOT}" CACHE PATH "" FORCE)
            if(IS_DIRECTORY "${CORTEX_HEXAGON_TOOLS_ROOT}")
                set(HEXAGON_TOOLS_ROOT "${CORTEX_HEXAGON_TOOLS_ROOT}" CACHE PATH "" FORCE)
            endif()
            set(PREBUILT_LIB_DIR "android_aarch64" CACHE STRING "" FORCE)
        else()
            message(STATUS "Cortex Edge: Hexagon SDK not found under CORTEX_HEXAGON_SDK_ROOT; disabling Hexagon")
            set(CORTEX_ENABLE_HEXAGON OFF)
        endif()
    endif()

    set(GGML_OPENCL ${CORTEX_ENABLE_OPENCL} CACHE BOOL "" FORCE)
    set(GGML_VULKAN ${CORTEX_ENABLE_VULKAN} CACHE BOOL "" FORCE)
    set(GGML_HEXAGON ${CORTEX_ENABLE_HEXAGON} CACHE BOOL "" FORCE)
    # Keep Vulkan SPIR-V compute shaders compatible with mobile Adreno 750 drivers
    set(GGML_VULKAN_COOPMAT_GLSLC_SUPPORT OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN_COOPMAT2_GLSLC_SUPPORT OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN_COOPMAT2_DECODE_VECTOR_GLSLC_SUPPORT OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN_COOPMAT_MAINTENANCE1_GLSLC_SUPPORT OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN_BFLOAT16_GLSLC_SUPPORT OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN_FLOAT_E2M1_GLSLC_SUPPORT OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN_FLOAT_E4M3_GLSLC_SUPPORT OFF CACHE BOOL "" FORCE)
    if(ANDROID AND CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a")
        set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16+i8mm" CACHE STRING "" FORCE)
    endif()

    add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)
    if(TARGET llama-common)
        target_link_libraries(cortex_llama PRIVATE llama-common)
        target_include_directories(cortex_llama PRIVATE "${LLAMA_CPP_DIR}/common")
        target_compile_definitions(cortex_llama PRIVATE CORTEX_HAS_LLAMA_COMMON=1)
    endif()
    if(TARGET mtmd)
        target_link_libraries(cortex_llama PRIVATE mtmd)
        target_include_directories(cortex_llama PRIVATE "${LLAMA_CPP_DIR}/tools/mtmd")
        target_compile_definitions(cortex_llama PRIVATE CORTEX_HAS_LLAMA_MTMD=1)
    endif()
    # llama-common links llama -> ggml -> ggml-vulkan/ggml-opencl/ggml-hexagon, so with
    # BUILD_SHARED_LIBS=OFF the backends are statically linked and llama_backend_init()
    # registers them automatically; only the out-of-process DSP/OpenCL payloads need
    # packaging next to libcortex_llama.so for the Android packager to pick them up.
    if(CORTEX_ENABLE_HEXAGON)
        foreach(_htp_ver IN LISTS CORTEX_HEXAGON_SKELS)
            if(TARGET htp-${_htp_ver})
                add_dependencies(cortex_llama htp-${_htp_ver})
                add_custom_command(TARGET cortex_llama POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp/ggml/src/ggml-hexagon/libggml-htp-${_htp_ver}.so"
                        "$<TARGET_FILE_DIR:cortex_llama>/libggml-htp-${_htp_ver}.so"
                    COMMENT "Packaging Hexagon HTP ${_htp_ver} DSP skel alongside libcortex_llama.so")
            endif()
        endforeach()
    endif()
    if(CORTEX_ENABLE_OPENCL AND TARGET ggml-opencl)
        # ggml-opencl fetches/copies libadreno-opencl-kernels.so into
        # ${CMAKE_CURRENT_BINARY_DIR}/llama.cpp/bin during its build; copy it next to
        # libcortex_llama.so only if it materialized (bin-kernel fetch may be skipped).
        set(_cortex_copy_script "${CMAKE_CURRENT_BINARY_DIR}/copy_if_exists.cmake")
        file(WRITE "${_cortex_copy_script}"
            "if(EXISTS \"\${SRC}\")\n  file(COPY_FILE \"\${SRC}\" \"\${DST}\" ONLY_IF_DIFFERENT)\nendif()\n")
        add_custom_command(TARGET cortex_llama POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                "-DSRC=${CMAKE_CURRENT_BINARY_DIR}/llama.cpp/bin/libadreno-opencl-kernels.so"
                "-DDST=$<TARGET_FILE_DIR:cortex_llama>/libadreno-opencl-kernels.so"
                -P "${_cortex_copy_script}"
            COMMENT "Packaging Adreno OpenCL binary kernels alongside libcortex_llama.so")
    endif()
    target_compile_definitions(cortex_llama PRIVATE CORTEX_HAS_LLAMA_CPP=1)
else()
    message(STATUS "Cortex Edge: third_party/llama.cpp not present; compiling JNI bridge with diagnostic stub backend")
endif()

if(ANDROID)
    find_library(log-lib log)
    target_link_libraries(cortex_llama PRIVATE ${log-lib})
endif()
