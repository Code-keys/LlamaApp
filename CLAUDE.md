# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目简介

eLuma —— Android 聊天 APP(纯 Java + JNI,无 Kotlin),使用 llama.cpp 推理并支持 GPU 加速(Vulkan / OpenCL / CPU 三种 backend,设置面板运行时可切换)。流式(stream)输出,聊天模板(chat template)格式化(thinking 关闭的快速模式),每轮回复附带性能统计(耗时 / token 数 / tok/s)。llama.cpp 以预编译共享库形式链接,本仓库只编译 JNI 层。

## 编译 & 运行

所有命令在仓库根目录执行(Gradle 8.7 wrapper,AGP 8.0.2,JDK 17):

```bash
./gradlew :app:assembleDebug              # 调试包(默认签名,可直接装真机)
./gradlew :app:assembleRelease            # 发布包(需配置签名)
./gradlew clean :app:assembleDebug        # 清理后重编
./gradlew :app:externalNativeBuildDebug   # 只编原生层(CMake/JNI)

adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n com.lamma.vulkan/.MainActivity
```

本工程无测试套件。如需命令行冒烟测试:按 `app/src/main/cpp/CMakeLists.txt` 编译 `llama-app` 独立可执行文件,连同 `.so` 推到设备同一目录,用 `LD_LIBRARY_PATH=.` 运行。

首次构建会联网下载 Gradle 8.7 / AGP 8.0.2 / AndroidX 依赖。调试日志的 logcat tag 为 `LammaVulkan`。

## 架构(三层,自上而下)

- **本机 HTTP API**:`ApiServerService`(前台服务)托管 `ClaudeApiServer`(纯 Java `ServerSocket`,仅监听 `127.0.0.1`,默认端口 8787),提供 Anthropic Messages API 兼容接口(`/health`、`/v1/models`、`/v1/messages` 含 SSE、`/v1/messages/count_tokens`),直接调用 `InferenceEngine`。配置存 SharedPreferences `api`(`enabled`/`port`/`require_key`/`api_key`),在设置面板 API server 区域修改;key 为空或 `require_key=false` 即不校验。`MainActivity.onCreate` 启动该服务(Android 12+ 后台不能启动前台服务,故依赖 Activity)。引擎只有一个共享会话,API 每次只取最后一条 user 消息(+system),请求串行。接口文档见 `API.md`。
- **引擎状态 & 状态面板**:`InferenceEngine.getState()` 返回 `no model|loading|prepared|running`(`running` 计数覆盖聊天与 API 两条路径),经 `setStateListener` 显示在状态面板首行;`ClaudeApiServer.setLogListener` 把 API 的 prompt/回复推进状态历史,只进 History、不更新 Latest(`postStatus(msg, false)`)。
- **Java UI 层**(`app/src/main/java/com/lamma/vulkan/`):`MainActivity`(聊天界面 + GGUF 模型选择器,模型拷入应用私有目录;顶栏 `≡ | eLuma | ✔` —— `≡` 打开状态面板(最新信息 + 带时间戳的历史),`✔` 打开设置面板(backend 单选 cpu/vulkan/opencl + max tokens,切换 backend 会重新加载模型);发送/选模型为圆形图标按钮,➕ 选模型 / ⬆ 发送)、`InferenceEngine`(JNI 包装 + 后台流式 executor)、`MessageAdapter`/`Message`(聊天气泡)。
- **JNI 桥**(`app/src/main/cpp/lamma_vulkan_jni.cpp`,改编自 llama.cpp 的 `ai_chat.cpp`):导出符号为 `Java_com_lamma_vulkan_InferenceEngine_*`,编译产物为 `liblamma-app.so`。流式 API 分两步:`nativeProcessUserPrompt(input)` 格式化/分词/预填充(prefill),之后 `nativeGenerateNextToken()` 逐段返回 token(null = 结束);`nativeGenerateFull()` 为一次性生成版本。`nativeInit()` 返回已注册 ggml 设备列表(OpenCL 未注册时的诊断信息)。消息格式化手写复刻 `common_chat_format_single` 的增量 diff 逻辑,但改调 `common_chat_templates_apply` 并置 `enable_thinking = false`(快速模式,不出 reasoning 块)。生成结束后 `onComplete(generatedTokens)` 带回 token 数,UI 在回复气泡尾部追加 `⏱ 耗时 · tokens · tok/s · backend` 性能统计。
- **预编译 llama.cpp 库**(`libllama.so`、`libllama-common.so`、`libggml*.so`,三后端统一构建):在别处编译好直接链接 —— 本仓库从不编译 llama.cpp 本体。

JNI 关键状态机(全部为 `lamma_vulkan_jni.cpp` 中的静态全局):

- `g_mutex` 串行化所有 JNI 入口 —— 推理在 Java executor 线程上流式进行,而模型重载可能从 UI 线程并发进入;缺了这把锁会导致 KV cache 位置错乱。
- 长期对话状态(`chat_msgs`、`system_prompt_position`、`current_position`)与短期生成状态(token 缓冲,处理多字节 UTF-8 分段)分开维护;上下文溢出时 `shift_context()` 丢弃一半非 system token(默认 ctx 8192)。decode 批次失败时 `reset_long_term_states()` 清掉可能半写入的 KV cache,避免下次 prefill 报 "inconsistent sequence positions"。
- backend 选择(`"cpu" | "vulkan" | "opencl"`)在模型加载时通过 `find_gpu_device()` 按 ggml 设备名匹配(接受 GPU/IGPU 类型,Adreno 报 IGPU);GPU backend 全层 offload(`N_GPU_LAYERS = 99`),匹配失败回落 CPU。切换 backend 的重载会先释放旧 model/context/sampler 再加载,避免双份权重驻留 RAM;权重用 `LLAMA_LOAD_MODE_MMAP` 加载(文件页可回收,防 LMK 杀进程)。

## 外部依赖:llama.cpp

`app/src/main/cpp/CMakeLists.txt` 硬编码 `LLAMA_SRC = /home/mi/AndroidStudioProjects/Gemma/LLAMACPP/llama.cpp`,预编译库链接自 `${LLAMA_SRC}/build-android-vulkan/bin`(三后端统一构建:ggml-cpu/OpenMP + ggml-vulkan + ggml-opencl),头文件取自该源码树(`include/`、`common/`、`ggml/include/`)。`jniLibs/arm64-v8a/` 只额外存放 `libggml-opencl.so` 和 `libomp.so`,其余 `.so` 由 AGP 从 CMake 链接路径自动打包进 APK。Manifest 用 `<uses-native-library>` 把厂商 `libOpenCL.so` / `libOpenCL_adreno.so` 暴露给应用命名空间(libggml-opencl.so 的 DT_NEEDED)。预编译库用 NDK r26d 编译,JNI 层用 SDK NDK 26.1.10909125 —— 同属 r26 系 / libc++ 17 ABI,C++ 类型跨链接边界安全。仅支持 `arm64-v8a`。

若 llama.cpp 头文件或预编译库变化(如 `llama_memory_*` / `common_*` API 更新),JNI 桥必须同步适配。

## 构建注意点

- **kotlin-stdlib 重复类**:即使没有 Kotlin 源码,AndroidX 也会传递依赖冲突版本的 kotlin-stdlib。`app/build.gradle` 用 `resolutionStrategy` 把所有 `org.jetbrains.kotlin` 依赖强制统一到 1.8.22 —— 改动依赖时保留此配置。
- AGP 8.0.2 读新版 SDK XML 元数据产生的 **CXX5304 警告**是良性的,可忽略。
- 构建配置刻意使用低版本 Gradle/AGP(Groovy DSL),仿照 `audio-sharpa-onnx-app` 工程。未经要求不要"升级" AGP/Gradle 或改成 Kotlin DSL。

## 约定

- API 服务保持零第三方依赖(只用 `org.json` 与 JDK/Android 自带类);新增或修改端点改 `ClaudeApiServer.route`,并同步 `API.md`。
- 源码 Java 1.8 级别,Groovy Gradle DSL —— 全程无 Kotlin。
- JNI 导出符号只依赖类名/方法名(`com.lamma.vulkan.InferenceEngine`);重命名该类需同步修改 JNI 符号名。
- README.md 为中文编写,等同于本工程的构建文档(BUILD.md)—— 构建相关改动请同步更新它。
