cmake_minimum_required(VERSION 3.22.1)

project("lamma-app" VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED true)

# ---------------------------------------------------------------------------
# llama.cpp source tree (headers only – we link the prebuilt shared libs)
# ---------------------------------------------------------------------------
set(LLAMA_SRC "/home/mi/AndroidStudioProjects/Gemma/LLAMACPP/llama.cpp")

# Prebuilt shared libraries (libllama.so, libllama-common.so, libggml*.so) live
# next to the JNI libs so they are packaged into the APK automatically.
# pkg-android/llama.cpp is the Snapdragon toolchain build with:
# ggml-cpu, ggml-opencl (Adreno) and ggml-hexagon (HTP NPU).
# The HTP skels (libggml-htp-v*.so) are runtime-dlopened by libggml-hexagon.so
# from the extracted nativeLibraryDir - ship them via src/main/jniLibs.
set(JNI_LIBS_DIR "${LLAMA_SRC}/pkg-android/llama.cpp/lib")

add_library(${CMAKE_PROJECT_NAME} SHARED lamma_cap_jni.cpp)

target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
        ${LLAMA_SRC}
        ${LLAMA_SRC}/include
        ${LLAMA_SRC}/common
        ${LLAMA_SRC}/ggml/include
        ${LLAMA_SRC}/ggml/src
)

# Link against the prebuilt llama.cpp / ggml libraries (Hexagon HTP + OpenCL enabled).
target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE
        "${JNI_LIBS_DIR}/libllama.so"
        "${JNI_LIBS_DIR}/libllama-common.so"

        "${JNI_LIBS_DIR}/libggml.so"
        "${JNI_LIBS_DIR}/libggml-base.so"

        "${JNI_LIBS_DIR}/libggml-cpu.so"
        "${JNI_LIBS_DIR}/libggml-hexagon.so"
        "${JNI_LIBS_DIR}/libggml-opencl.so"

        android
        log
)

# ---------------------------------------------------------------------------
# llama-demo: standalone inference executable (run via adb shell)
#
# Build (from this directory, with the NDK toolchain):
#   cmake -B build-demo \
#         -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
#         -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
#         -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-demo --target llama-demo
#
# Deploy: push llama-demo and the .so files to the same directory on the
# device, then run with LD_LIBRARY_PATH=. (bionic may ignore rpath - set
# LD_LIBRARY_PATH explicitly).
# ---------------------------------------------------------------------------
add_executable(llama-app llama_demo.cpp)

# Same headers as the JNI lib: the llama.cpp source tree the prebuilt
# libs were built from.
target_include_directories(llama-app PRIVATE
        ${LLAMA_SRC}
        ${LLAMA_SRC}/include
        ${LLAMA_SRC}/common
        ${LLAMA_SRC}/ggml/include
        ${LLAMA_SRC}/ggml/src
)

target_link_libraries(llama-app PRIVATE
        "${JNI_LIBS_DIR}/libllama.so"
        "${JNI_LIBS_DIR}/libllama-common.so"
        "${JNI_LIBS_DIR}/libggml.so"
        "${JNI_LIBS_DIR}/libggml-base.so"

        "${JNI_LIBS_DIR}/libggml-cpu.so"
        "${JNI_LIBS_DIR}/libggml-hexagon.so"
        "${JNI_LIBS_DIR}/libggml-opencl.so"
)


# Resolve the prebuilt libs next to the executable at runtime (best-effort -
# bionic's LD_LIBRARY_PATH is the reliable mechanism).
target_link_options(llama-app PRIVATE "-Wl,-rpath,\$ORIGIN")
