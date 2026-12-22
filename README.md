# eLuma:  LammaApp of Gemma E4B + 编译指令

基于 `libllama.so` + 关键头文件构建的 Android 聊天 APP(纯 Java + JNI),支持
**CPU / HTP(Hexagon NPU)/ OpenCL** 三种 backend,设置面板运行时可切换。
流式(`stream`)输出,聊天模板(`静态格式`,thinking 关闭的快速模式)格式化,
处理输入(`process输入`)后输出 chat 内容;每轮回复尾部附带性能统计
(耗时 · token 数 · tok/s · 当前 backend)。

构建配置 **采用低版本 Gradle / AGP**(Groovy DSL)。



|模型|backend|推理速度 Tokens/s|
| --- | --- | --- |
| GEMMA4 |   CPU  | 1.6 ~ 1.9 |
| GEMMA4 | OpenCL | 6.5 ~ 8.1 |
| GEMMA4 | HTP    | 待测 |


# Llamacpp official build

Snapdragon 工具链构建(ggml-cpu + ggml-opencl(Adreno)+ ggml-hexagon(HTP NPU)),
产物目录 `pkg-android/llama.cpp/lib/`。构建步骤参考 llama.cpp 的
`docs/backend/snapdragon/README.md`(需 Hexagon SDK);以下为原 HTP/OpenCL 统一构建命令,仅供参考:

```sh
> git clone --depth=1 .......
> cmake -B build-hex-stub \
  -DGGML_HEXAGON=ON \
  -DGGML_HEXAGON_STUB=ON \
  -DLLAMA_BUILD_TESTS=ON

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
| NDK | **29.0.14206865**(见下)|
| ABI | `arm64-v8a`(预编译库仅此架构)|
| DSL | **Groovy**(`build.gradle` / `settings.gradle`,非 `.kts`)|

> **NDK 说明**:预编译库来自 Snapdragon 工具链构建,依赖带版本的 libc 符号
> (如 `pthread_cond_clockwait@LIBC_R`),因此 JNI 层改用 **NDK r29**
> (29.0.14206865),`ANDROID_PLATFORM=android-34`(此前为 NDK 26.1 / android-28)。

## HTP(Hexagon NPU)后端

新增的推理加速 runtime,取代原 Vulkan 后端(设置面板 backend 选项 `vulkan` → `htp`)。

- **库**:`libggml-hexagon.so`(host 侧)+ `libggml-htp-v79.so` / `v81.so` / `v85.so`
  (DSP skel,按 Hexagon 架构选用,运行时经 FastRPC `dlopen`),skel 放在
  `app/src/main/jniLibs/arm64-v8a/`。
- **`useLegacyPackaging = true`**(`app/build.gradle`):FastRPC 需从磁盘读取 skel,
  原生库必须解压到 `nativeLibraryDir`,不能留在 APK zip 内。
- **Manifest**:`<uses-native-library android:name="libcdsprpc.so">`(FastRPC 驱动),
  以及 `READ_EXTERNAL_STORAGE` / `MANAGE_EXTERNAL_STORAGE`(自动化钩子读 `/sdcard`)。
- **`GGML_HEXAGON_HOSTBUF=0`**:`nativeInit` 中设置,避免大模型占满 CDSP IOVA 空间
  导致旧驱动/固件崩溃。
- **自动化加载模型**(绕过文件选择器):

  ```bash
  adb shell am start -n com.lamma.cap/.MainActivity \
      -e modelPath /sdcard/model.gguf -e backend htp   # cpu | htp | opencl,默认 htp
  ```
- **排查**:状态面板设备列表里没有 `HTP0`,说明 `libggml-hexagon.so` / `libggml-htp-v*.so`
  未打包或依赖缺失,选 htp 会回落 CPU。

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
**CMake + NDK 29.0.14206865** 编译 `app/src/main/cpp/lamma_cap_jni.cpp`,
并链接 `pkg-android/llama.cpp/lib/` 下的预编译库(`jniLibs/arm64-v8a/` 存放
`libggml-htp-v79/v81/v85.so` skel)。

## 产物

| 产物 | 路径 |
|---|---|
| APK | `app/build/outputs/apk/debug/app-debug.apk` |
| JNI 库 | `app/build/intermediates/cxx/.../obj/arm64-v8a/liblamma-app.so` |

APK 内含全部原生库(`lib/arm64-v8a/`):
`liblamma-app.so`(JNI) + `libllama.so` + `libllama-common.so` +
`libggml.so` + `libggml-base.so` + `libggml-cpu.so` +
`libggml-hexagon.so`(HTP 后端)+ `libggml-htp-v79/v81/v85.so`(DSP skel)+
`libggml-opencl.so`(OpenCL 后端)。

## 安装 & 运行

```bash
# 连接 arm64 设备后
adb install -r app/build/outputs/apk/debug/app-debug.apk

# 启动
adb shell am start -n com.lamma.cap/.MainActivity
```

运行流程:点 ➕ 选一个 `.gguf` 模型 → 自动拷入应用私有目录并按设置面板所选
backend 加载(默认 **CPU**;GPU backend 全层 offload,`n_gpu_layers = 99`)
→ 输入消息 → ⬆ 发送 → 流式输出回复,气泡尾部附 `⏱ 耗时 · tokens · tok/s · backend`。

顶栏:`≡` 打开状态面板(最新信息 + 带时间戳的历史),`eLuma` 标题,
`✔` 打开设置面板(backend 单选 cpu/htp/opencl + max tokens)。
切换 backend 会重新加载模型。

## 项目结构

```
LammaAppCap/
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
        ├── AndroidManifest.xml  含 uses-native-library(libOpenCL.so / libcdsprpc.so)
        ├── cpp/
        │   ├── CMakeLists.txt       链接预编译 libllama.so / libggml-hexagon.so 等
        │   └── lamma_cap_jni.cpp JNI 桥(改编自官方 ai_chat.cpp)
        ├── java/com/lamma/cap/
        │   ├── InferenceEngine.java JNI 包装 + 后台流式(回调)
        │   ├── MainActivity.java    聊天界面 + 顶栏面板 + 选模型
        │   ├── MessageAdapter.java  聊天气泡 RecyclerView
        │   └── Message.java         消息数据
        ├── jniLibs/arm64-v8a/       libggml-htp-v79/v81/v85.so(HTP DSP skel)
        │                            (其余 .so 由 CMake 链接路径打包)
        └── res/                     布局 / 主题 / 气泡背景 / 图标
```

## 关键实现说明

- **仅 Java**:`app/src/main/java` 下无任何 `.kt`;Gradle 未启用 Kotlin 插件。
- **JNI 与语言无关**:C++ 导出名 `Java_com_lamma_cap_InferenceEngine_*` 只依赖类名+方法名,
  换语言无需改 `lamma_cap_jni.cpp`。产物库名 `liblamma-app.so`。
- **stream**:后台线程循环 `nativeGenerateNextToken()`,通过 `TokenListener.onToken(chunk)` 回调逐段吐出;
  结束时 `onComplete(generatedTokens)` 带回 token 数,UI 换算并追加 tok/s 性能统计。
- **process输入**:`nativeProcessUserPrompt()` 格式化 + 分词 + `llama_process(DECODE)` 预填充。
- **静态格式 / chat 输出**:每条消息经聊天模板格式化 —— 手写复刻 `common_chat_format_single`
  的增量 diff 逻辑,改调 `common_chat_templates_apply` 并置 `enable_thinking = false`
  (快速模式,不出 reasoning 块),渲染进聊天气泡。
- **多 backend**:`nativeLoadModel(path, backend)` 按 `find_gpu_device()` 选设备
  (`"cpu" | "htp" | "opencl"`);GPU backend 全层 offload(`n_gpu_layers = 99`),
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
- 库来自其 `pkg-android/llama.cpp/lib/`(Snapdragon 工具链构建:CPU + OpenCL + Hexagon HTP)。
- `app/src/main/cpp/CMakeLists.txt` 里的 `LLAMA_SRC` 指向该源码树;`jniLibs/` 只存放
  HTP skel(`libggml-htp-v*.so`),其余预编译 `.so` 由 AGP 从 CMake 链接路径打包。


<img src="eluma-0.png" width="40%" /> <img src="eluma-1.png" width="40%" />