# eLuma:  LammaApp of Gemma E4B + 编译指令

基于 `libllama.so` + 关键头文件构建的 Android 聊天 APP(纯 Java + JNI),使用 **Vulkan** GPU 加速。
流式(`stream`)输出,聊天模板(`静态格式`)格式化,处理输入(`process输入`)后输出 chat 内容。

构建配置参考 `audio-sharpa-onnx-app` 工程,**采用低版本 Gradle / AGP**(Groovy DSL)。



|模型|backend|推理速度 Tockens/s|
| --- | --- | --- |
| GEMMA4 |   CPU  | 1.6 ~ 1.9 |
| GEMMA4 | OpenCL | 6.5 ~ 8.1 |
| GEMMA4 | Vulkan | NA  ~  NA |


# Llamacpp official build

```sh
> 
> cmake   -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake   -DANDROID_ABI=arm64-v8a   -DANDROID_PLATFORM=android-28   -DGGML_NATIVE=OFF   -DGGML_OPENMP=ON   -DGGML_LLAMAFILE=OFF   -DLLAMA_OPENSSL=OFF   -B build-android -DGGML_VULKAN=OFF
> cmake --build build-android --config Release -j32
```

## 环境要求

| 项 | 值 |
|---|---|
| Gradle | **8.7**(wrapper)|
| AGP | **8.0.2** |
| JDK | 17(运行 Gradle),源码目标 **Java 1.8** |
| Android SDK | `/home/mi/Android/Sdk`(见 `local.properties`)|
| buildTools | **34.0.0** |
| compileSdk / targetSdk | **34** / 34 |
| minSdk | 28 |
| NDK | **26.1.10909125**(SDK 版,见下)|
| ABI | `arm64-v8a`(预编译库仅此架构)|
| DSL | **Groovy**(`build.gradle` / `settings.gradle`,非 `.kts`)|

> **NDK / C++ ABI 说明**:预编译的 `libllama.so` / `libllama-common.so` 是用 **r26d**
> (26.3.11579264)编译的。这里用 SDK 的 **26.1.10909125** 编译 JNI 层 —— 两者同属
> NDK r26 系(LLVM 17 / libc++ 17),`std::string` / `std::vector` 的 C++ ABI 一致,
> 跨 `common_*` API 链接安全。

## 编译指令

在 app 根目录(本文件所在目录)执行:

```bash
# 调试包(默认签名,可直接装真机)
./gradlew :app:assembleDebug

# 发布包(需要配置签名后使用)
./gradlew :app:assembleRelease

# 清理后重编
./gradlew clean :app:assembleDebug

# 只编原生层(CMake/JNI)
./gradlew :app:externalNativeBuildDebug
```

首次构建会联网下载 Gradle 8.7 发行版、AGP 8.0.2、AndroidX 依赖。原生层用
**CMake + NDK 26.1.10909125** 编译 `app/src/main/cpp/lamma_vulkan_jni.cpp`,
并链接 `jniLibs/arm64-v8a/` 下的预编译库。

## 产物

| 产物 | 路径 |
|---|---|
| APK | `app/build/outputs/apk/debug/app-debug.apk` |
| JNI 库 | `app/build/intermediates/cxx/.../obj/arm64-v8a/liblamma-vulkan.so` |

APK 内含全部原生库(`lib/arm64-v8a/`):
`liblamma-vulkan.so`(JNI) + `libllama.so` + `libllama-common.so` +
`libggml.so` + `libggml-base.so` + `libggml-cpu.so` + `libggml-vulkan.so`(Vulkan 后端)。

## 安装 & 运行

```bash
# 连接 arm64 设备后
adb install -r app/build/outputs/apk/debug/app-debug.apk

# 启动
adb shell am start -n com.lamma.vulkan/.MainActivity
```

运行流程:点 **Pick model** 选一个 `.gguf` 模型 → 自动拷入应用私有目录并在 **Vulkan GPU** 加载
(全部层 offload,`n_gpu_layers = -1`)→ 输入消息 → **Send** → 流式输出回复。

## 项目结构

```
LammaAppVulkan/
├── BUILD.md                     ← 本文件
├── settings.gradle              Gradle 设置(Groovy)
├── build.gradle                 根构建脚本(AGP 8.0.2)
├── gradle.properties
├── local.properties             sdk.dir 指向 Android SDK
├── gradlew / gradle/wrapper/    Gradle 8.7 wrapper
└── app/
    ├── build.gradle             应用构建(纯 Java,无 Kotlin)
    └── src/main/
        ├── AndroidManifest.xml
        ├── cpp/
        │   ├── CMakeLists.txt       链接预编译 libllama.so 等
        │   └── lamma_vulkan_jni.cpp JNI 桥(改编自官方 ai_chat.cpp)
        ├── java/com/lamma/vulkan/
        │   ├── InferenceEngine.java JNI 包装 + 后台流式(回调)
        │   ├── MainActivity.java    聊天界面 + 选模型
        │   ├── MessageAdapter.java  聊天气泡 RecyclerView
        │   └── Message.java         消息数据
        ├── jniLibs/arm64-v8a/       预编译 llama/ggml/Vulkan 库
        └── res/                     布局 / 主题 / 气泡背景
```

## 关键实现说明

- **仅 Java**:`app/src/main/java` 下无任何 `.kt`;Gradle 未启用 Kotlin 插件。
- **JNI 与语言无关**:C++ 导出名 `Java_com_lamma_vulkan_InferenceEngine_*` 只依赖类名+方法名,
  换语言无需改 `lamma_vulkan_jni.cpp`。
- **stream**:后台线程循环 `nativeGenerateNextToken()`,通过 `TokenListener.onToken(chunk)` 回调逐段吐出。
- **process输入**:`nativeProcessUserPrompt()` 格式化 + 分词 + `llama_process(DECODE)` 预填充。
- **静态格式 / chat 输出**:每条消息用 `common_chat_format_single`(聊天模板)格式化,渲染进聊天气泡。
- **Vulkan**:`libggml-vulkan.so` 加载时自动注册后端,`n_gpu_layers = -1` 全层 GPU offload。

## 构建配置注意点

- **kotlin-stdlib 版本冲突**:即使无 Kotlin 源码,AndroidX 也会传递依赖不同版本的
  `kotlin-stdlib` / `kotlin-stdlib-jdk7` / `kotlin-stdlib-jdk8`,导致
  `checkDebugDuplicateClasses` 报重复类。`app/build.gradle` 里用
  `resolutionStrategy.eachDependency` 把所有 `org.jetbrains.kotlin` 依赖统一到 `1.8.22` 解决。
- **CXX5304 警告**:低版本 AGP(8.0.2)读到新版 SDK 的 XML(version 4)会打此警告,
  非致命,不影响构建。

## 头文件 / 库来源

- 头文件(`include/llama.h`、`include/llama-cpp.h`、`common/*.h`、`ggml/include/*.h`)
  来自 `llama.cpp` 源码树(`/home/mi/AndroidStudioProjects/Gemma/LLAMACPP/llama.cpp`)。
- 库来自其 `build-android/bin/`(Vulkan 已编入)。
- `app/src/main/cpp/CMakeLists.txt` 里的 `LLAMA_SRC` 指向该源码树;`jniLibs/` 存放预编译 `.so`。


![alt text](Screenshot_2026-12-15-16-54-51-935_com.lamma.vulkan.jpg)
