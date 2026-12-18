# eLuma:  LammaApp of Gemma E4B + 编译指令

基于 `libllama.so` + 关键头文件构建的 Android 聊天 APP(纯 Java + JNI),支持
**CPU / Vulkan / OpenCL** 三种 backend,设置面板运行时可切换。
流式(`stream`)输出,聊天模板(`静态格式`,thinking 关闭的快速模式)格式化,
处理输入(`process输入`)后输出 chat 内容;每轮回复尾部附带性能统计
(耗时 · token 数 · tok/s · 当前 backend)。

构建配置 **采用低版本 Gradle / AGP**(Groovy DSL)。



|模型|backend|推理速度 Tokens/s|
| --- | --- | --- |
| GEMMA4 |   CPU  | 1.6 ~ 1.9 |
| GEMMA4 | OpenCL | 6.5 ~ 8.1 |
| GEMMA4 | Vulkan | NA  ~  NA |


# Llamacpp official build

三后端统一构建(ggml-cpu/OpenMP + ggml-vulkan + ggml-opencl,Adreno),
产物目录 `build-android-vulkan/bin/`:

```sh
> git clone --depth=1 .......
> cmake   -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake   -DANDROID_ABI=arm64-v8a   -DANDROID_PLATFORM=android-28   -DGGML_NATIVE=OFF   -DGGML_OPENMP=ON   -DGGML_LLAMAFILE=OFF   -DLLAMA_OPENSSL=OFF   -DGGML_VULKAN=ON   -DGGML_OPENCL=ON   -DBUILD_SHARED_LIBS=ON   -B build-android-vulkan
> cmake --build build-android-vulkan --config Release -j32
```

## 本机 HTTP API

APP 内置 Claude Messages 格式的本机 HTTP 服务(`127.0.0.1:8787`,密钥/端口可在 ✔ 设置面板配置,密钥可空),
供同设备其他 APP 调用。端点、示例、错误码与限制见 [API.md](API.md)。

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
并链接 `build-android-vulkan/bin/` 下的预编译库(`jniLibs/arm64-v8a/` 另含
`libggml-opencl.so` / `libomp.so`)。

## 产物

| 产物 | 路径 |
|---|---|
| APK | `app/build/outputs/apk/debug/app-debug.apk` |
| JNI 库 | `app/build/intermediates/cxx/.../obj/arm64-v8a/liblamma-app.so` |

APK 内含全部原生库(`lib/arm64-v8a/`):
`liblamma-app.so`(JNI) + `libllama.so` + `libllama-common.so` +
`libggml.so` + `libggml-base.so` + `libggml-cpu.so`(OpenMP) +
`libggml-vulkan.so`(Vulkan 后端)+ `libggml-opencl.so`(OpenCL 后端)+ `libomp.so`。

## 安装 & 运行

```bash
# 连接 arm64 设备后
adb install -r app/build/outputs/apk/debug/app-debug.apk

# 启动
adb shell am start -n com.lamma.vulkan/.MainActivity
```

运行流程:点 ➕ 选一个 `.gguf` 模型 → 自动拷入应用私有目录并按设置面板所选
backend 加载(默认 **CPU**;GPU backend 全层 offload,`n_gpu_layers = 99`)
→ 输入消息 → ⬆ 发送 → 流式输出回复,气泡尾部附 `⏱ 耗时 · tokens · tok/s · backend`。

顶栏:`≡` 打开状态面板(最新信息 + 带时间戳的历史),`eLuma` 标题,
`✔` 打开设置面板(backend 单选 cpu/vulkan/opencl + max tokens)。
切换 backend 会重新加载模型。

## 项目结构

```
LammaAppVulkan/
├── README.md                    ← 本文件(构建文档)
├── CLAUDE.md                    Claude Code 指引(构建 & 架构说明)
├── settings.gradle              Gradle 设置(Groovy)
├── build.gradle                 根构建脚本(AGP 8.0.2)
├── gradle.properties
├── local.properties             sdk.dir 指向 Android SDK
├── gradlew / gradle/wrapper/    Gradle 8.7 wrapper
└── app/
    ├── build.gradle             应用构建(纯 Java,无 Kotlin)
    └── src/main/
        ├── AndroidManifest.xml  含 uses-native-library(厂商 libOpenCL.so)
        ├── cpp/
        │   ├── CMakeLists.txt       链接预编译 libllama.so 等
        │   └── lamma_vulkan_jni.cpp JNI 桥(改编自官方 ai_chat.cpp)
        ├── java/com/lamma/vulkan/
        │   ├── InferenceEngine.java JNI 包装 + 后台流式(回调)
        │   ├── MainActivity.java    聊天界面 + 顶栏面板 + 选模型
        │   ├── MessageAdapter.java  聊天气泡 RecyclerView
        │   └── Message.java         消息数据
        ├── jniLibs/arm64-v8a/       libggml-opencl.so + libomp.so
        │                            (其余 .so 由 CMake 链接路径打包)
        └── res/                     布局 / 主题 / 气泡背景 / 图标
```

## 关键实现说明

- **仅 Java**:`app/src/main/java` 下无任何 `.kt`;Gradle 未启用 Kotlin 插件。
- **JNI 与语言无关**:C++ 导出名 `Java_com_lamma_vulkan_InferenceEngine_*` 只依赖类名+方法名,
  换语言无需改 `lamma_vulkan_jni.cpp`。产物库名 `liblamma-app.so`。
- **stream**:后台线程循环 `nativeGenerateNextToken()`,通过 `TokenListener.onToken(chunk)` 回调逐段吐出;
  结束时 `onComplete(generatedTokens)` 带回 token 数,UI 换算并追加 tok/s 性能统计。
- **process输入**:`nativeProcessUserPrompt()` 格式化 + 分词 + `llama_process(DECODE)` 预填充。
- **静态格式 / chat 输出**:每条消息经聊天模板格式化 —— 手写复刻 `common_chat_format_single`
  的增量 diff 逻辑,改调 `common_chat_templates_apply` 并置 `enable_thinking = false`
  (快速模式,不出 reasoning 块),渲染进聊天气泡。
- **多 backend**:`nativeLoadModel(path, backend)` 按 `find_gpu_device()` 选设备
  (`"cpu" | "vulkan" | "opencl"`);GPU backend 全层 offload(`n_gpu_layers = 99`),
  匹配失败回落 CPU。切换 backend 先释放旧资源再重载(mmap 加载权重)。
  `g_mutex` 串行化所有 JNI 入口,防止流式推理与模型重载并发破坏 KV cache。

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
- 库来自其 `build-android-vulkan/bin/`(三后端统一构建:CPU/OpenMP + Vulkan + OpenCL)。
- `app/src/main/cpp/CMakeLists.txt` 里的 `LLAMA_SRC` 指向该源码树;`jniLibs/` 只存放
  `libggml-opencl.so` / `libomp.so`,其余预编译 `.so` 由 AGP 从 CMake 链接路径打包。


<img src="eluma-0.png" width="40%" /> <img src="eluma-1.png" width="40%" />