// JNI bridge for LammaAppVulkan.
//
// Adapted from examples/llama.android/lib/src/main/cpp/ai_chat.cpp to drive the
// prebuilt (Hexagon HTP / OpenCL-enabled) libllama.so / libllama-common.so via
// the C++ common API.
//
// Two ways to generate ("static chat format, process input -> chat output"):
//   Streaming:  nativeProcessUserPrompt(input)  -> preprocess / "process输入" (prefill)
//               nativeGenerateNextToken()       -> "stream" one chunk at a time (null = done)
//   One-shot:   nativeGenerateFull(input, n)    -> return the complete reply at once
//   messages are formatted with common_chat_format_single -> static chat format

#include <android/log.h>
#include <jni.h>

#include <cmath>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "common.h"    // common_batch, common_tokenize, common_params_sampling
#include "chat.h"      // common_chat_msg, common_chat_format_single, common_chat_templates
#include "sampling.h"  // common_sampler_*
#include "llama.h"

#define LOG_TAG "LammaVulkan"
#define LOGi(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGd(...) __android_log_print(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)
#define LOGw(...) __android_log_print(ANDROID_LOG_WARN,  LOG_TAG, __VA_ARGS__)
#define LOGe(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

// ---------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------
constexpr int   N_THREADS_MIN        = 2;
constexpr int   N_THREADS_MAX        = 6;
constexpr int   N_THREADS_HEADROOM   = 2;
constexpr int   DEFAULT_CONTEXT_SIZE = 8192;
constexpr int   OVERFLOW_HEADROOM    = 4;
constexpr int   BATCH_SIZE           = 512;
constexpr float DEFAULT_SAMPLER_TEMP = 0.7f;
// GPU inference (Hexagon HTP or OpenCL): offload all layers.
constexpr int   N_GPU_LAYERS         = 999;

// Backend selected at model-load time: "cpu" | "htp" | "opencl".
static std::string g_backend = "cpu";

// Serializes all JNI entry points. Inference streams from the Java `executor`
// thread while model (re)load runs on a different thread; without this lock a
// backend switch frees/recreates g_context mid-generation, desyncing
// current_position from the KV cache ("inconsistent sequence positions").
static std::mutex g_mutex;

// Find the GPU device belonging to a specific backend ("htp" / "opencl").
// ggml device names: "HTP0", "GPUOpenCL", "CPU", ...
static ggml_backend_dev_t find_gpu_device(const std::string & backend) {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const std::string name = ggml_backend_dev_name(dev);
        LOGd("find_gpu_device [%zu]  %s", i, name.c_str());

        // Accept both discrete GPU and integrated GPU (Adreno reports as IGPU,
        // e.g. Vulkan0 type=IGPU) - the name match below is authoritative.
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        if (backend == "htp"    && name.find("HTP") != std::string::npos)    return dev;
        if (backend == "opencl" && name.find("OpenCL") != std::string::npos) return dev;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// llama.cpp resources
// ---------------------------------------------------------------------------
static llama_model                    * g_model;
static llama_context                  * g_context;
static common_batch                     g_batch;
static common_chat_templates_ptr        g_chat_templates;
static common_sampler                 * g_sampler;

// Long-term chat state
constexpr const char * ROLE_SYSTEM    = "system";
constexpr const char * ROLE_USER      = "user";
constexpr const char * ROLE_ASSISTANT = "assistant";

static std::vector<common_chat_msg> chat_msgs;
static llama_pos system_prompt_position;
static llama_pos current_position;

// Short-term generation state
static llama_pos       stop_generation_position;
static std::string     cached_token_chars;
static std::ostringstream assistant_ss;

static void reset_long_term_states(bool clear_kv = true) {
    chat_msgs.clear();
    system_prompt_position = 0;
    current_position = 0;
    if (clear_kv && g_context) {
        llama_memory_clear(llama_get_memory(g_context), false);
    }
}

static void reset_short_term_states() {
    stop_generation_position = 0;
    cached_token_chars.clear();
    assistant_ss.str("");
}

static void shift_context() {
    const int n_discard = (int) ((current_position - system_prompt_position) / 2);
    LOGw("%s: Discarding %d tokens", __func__, n_discard);
    llama_memory_seq_rm(llama_get_memory(g_context), 0, system_prompt_position,
                        system_prompt_position + n_discard);
    llama_memory_seq_add(llama_get_memory(g_context), 0, system_prompt_position + n_discard,
                         current_position, -n_discard);
    current_position -= n_discard;
}

static std::string chat_add_and_format(const std::string & role, const std::string & content) {
    common_chat_msg new_msg;
    new_msg.role    = role;
    new_msg.content = content;

    // Replicates common_chat_format_single (diff-based incremental chat) but
    // with enable_thinking = false: "fast mode", no reasoning block. The
    // common_chat_format_single wrapper hardcodes thinking on.
    common_chat_templates_inputs inputs;
    inputs.use_jinja         = true;
    // Match what common_chat_templates_init stores in tmpls (vocab-driven).
    inputs.add_bos           = llama_vocab_get_add_bos(llama_model_get_vocab(g_model));
    inputs.add_eos           = llama_vocab_get_add_eos(llama_model_get_vocab(g_model));
    inputs.enable_thinking   = false;
    inputs.reasoning_format  = COMMON_REASONING_FORMAT_NONE;

    std::string fmt_past_msg;
    if (!chat_msgs.empty()) {
        inputs.messages              = chat_msgs;
        inputs.add_generation_prompt = false;
        fmt_past_msg = common_chat_templates_apply(g_chat_templates.get(), inputs).prompt.str();
    }
    std::ostringstream ss;
    if (role == ROLE_USER && !fmt_past_msg.empty() && fmt_past_msg.back() == '\n') {
        ss << "\n";
    }
    inputs.messages.push_back(new_msg);
    inputs.add_generation_prompt = (role == ROLE_USER);
    auto fmt_new_msg = common_chat_templates_apply(g_chat_templates.get(), inputs).prompt.str();
    ss << fmt_new_msg.substr(fmt_past_msg.size(), fmt_new_msg.size() - fmt_past_msg.size());

    chat_msgs.push_back(new_msg);
    LOGi("%s: formatted %s message (thinking off)", __func__, role.c_str());
    return ss.str();
}

static int decode_tokens_in_batches(const std::vector<llama_token> & tokens,
                                    llama_pos start_pos,
                                    bool compute_last_logit = false) {
    for (int i = 0; i < (int) tokens.size(); i += BATCH_SIZE) {
        const int cur = std::min((int) tokens.size() - i, BATCH_SIZE);

        if (start_pos + i + cur >= DEFAULT_CONTEXT_SIZE - OVERFLOW_HEADROOM) {
            shift_context();
        }

        g_batch.clear();
        for (int j = 0; j < cur; j++) {
            const bool want_logit = compute_last_logit && (i + j == (int) tokens.size() - 1);
            g_batch.add(tokens[i + j], start_pos + i + j, 0, want_logit);
        }

        if (llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch.get()) != 0) {
            LOGe("%s: llama_process(DECODE) failed", __func__);
            // The KV cache may already contain earlier batches while
            // current_position was never advanced. Clear it so the next
            // prompt starts from a consistent state (loses chat history but
            // avoids "inconsistent sequence positions" failures).
            reset_long_term_states();
            return 1;
        }
    }
    return 0;
}

static bool is_valid_utf8(const char * s) {
    if (!s) return true;
    const auto * b = (const unsigned char *) s;
    while (*b != 0x00) {
        int n;
        if ((*b & 0x80) == 0x00)      n = 1;
        else if ((*b & 0xE0) == 0xC0) n = 2;
        else if ((*b & 0xF0) == 0xE0) n = 3;
        else if ((*b & 0xF8) == 0xF0) n = 4;
        else return false;
        b += 1;
        for (int i = 1; i < n; i++) {
            if ((*b & 0xC0) != 0x80) return false;
            b += 1;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Generation helpers shared by the streaming and one-shot entry points
// ---------------------------------------------------------------------------

// Preprocess ("process输入") a user message: format with the chat template,
// tokenize, decode the prompt batches and arm the stop position.
// Returns 0 on success. Exceptions from template application are caught here
// so they never cross the JNI boundary (an uncaught C++ exception aborts the
// whole process).
static int process_user_prompt(const std::string & msg, int n_predict) {
    reset_short_term_states();

    try {

    std::string formatted(msg);
    const bool has_template = common_chat_templates_was_explicit(g_chat_templates.get());
    if (has_template) {
        formatted = chat_add_and_format(ROLE_USER, msg);
    }

    auto tokens = common_tokenize(g_context, formatted, has_template, has_template);
    const int max_tokens = DEFAULT_CONTEXT_SIZE - OVERFLOW_HEADROOM;
    if ((int) tokens.size() > max_tokens) {
        tokens.resize(max_tokens);
        LOGw("Prompt truncated to %d tokens", max_tokens);
    }

    if (decode_tokens_in_batches(tokens, current_position, /* compute_last_logit */ true)) {
        return 2;
    }
    current_position += (int) tokens.size();
    stop_generation_position = current_position + n_predict;
    LOGi("Processed user prompt (%d tokens). stop@%d", (int) tokens.size(), stop_generation_position);
    return 0;

    } catch (const std::exception & e) {
        LOGe("%s: %s", __func__, e.what());
        return 3;
    } catch (...) {
        LOGe("%s: unknown error", __func__);
        return 3;
    }
}

// Generate one token. Returns false once generation is finished (EOG token,
// stop position reached or decode failure). `chunk` receives the decoded
// UTF-8 piece to emit and may be empty while multi-byte characters are still
// being assembled in cached_token_chars.
// Never lets a C++ exception escape to JNI (would abort the process): template
// application etc. can throw std::runtime_error, which is logged and treated
// as end-of-generation.
static bool generate_next_token_chunk(std::string & chunk) {
    chunk.clear();
    if (!g_context) {
        return false;
    }
    try {

    if (current_position >= DEFAULT_CONTEXT_SIZE - OVERFLOW_HEADROOM) {
        shift_context();
    }
    if (current_position >= stop_generation_position) {
        return false;
    }

    const llama_token tok = common_sampler_sample(g_sampler, g_context, -1);
    common_sampler_accept(g_sampler, tok, true);

    g_batch.clear();
    g_batch.add(tok, current_position, 0, true);
    if (llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch.get()) != 0) {
        LOGe("%s: decode failed for generated token", __func__);
        return false;
    }
    current_position++;

    if (llama_vocab_is_eog(llama_model_get_vocab(g_model), tok)) {
        chat_add_and_format(ROLE_ASSISTANT, assistant_ss.str());
        return false;
    }

    cached_token_chars += common_token_to_piece(g_context, tok);
    if (is_valid_utf8(cached_token_chars.c_str())) {
        chunk = cached_token_chars;
        assistant_ss << cached_token_chars;
        cached_token_chars.clear();
    }
    return true;

    } catch (const std::exception & e) {
        LOGe("%s: %s", __func__, e.what());
        return false;
    } catch (...) {
        LOGe("%s: unknown error", __func__);
        return false;
    }
}

// ---------------------------------------------------------------------------
// JNI exports  (class com.lamma.cap.InferenceEngine)
// ---------------------------------------------------------------------------

static void jni_log_callback(enum ggml_log_level level, const char * text, void *) {
    int prio;
    switch (level) {
        case GGML_LOG_LEVEL_DEBUG: prio = ANDROID_LOG_DEBUG; break;
        case GGML_LOG_LEVEL_INFO:  prio = ANDROID_LOG_INFO;  break;
        case GGML_LOG_LEVEL_WARN:  prio = ANDROID_LOG_WARN;  break;
        case GGML_LOG_LEVEL_ERROR: prio = ANDROID_LOG_ERROR; break;
        default:                   prio = ANDROID_LOG_INFO;  break; // GGML_LOG_LEVEL_CONT etc.
    }
    __android_log_print(prio, LOG_TAG, "[Inner]: %s", text);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_lamma_cap_InferenceEngine_nativeInit(JNIEnv *env, jobject) {
    llama_log_set(jni_log_callback, nullptr);

    // Hexagon HTP: keep CPU-assigned weights in regular CPU memory instead of
    // FastRPC shared host buffers. Large models (e.g. 5 GB) mapped into the
    // CDSP IOVA space can exhaust it on older drivers/firmware and crash the
    // device (see docs/backend/snapdragon/README.md, GGML_HEXAGON_HOSTBUF).
    // Must be set before the backend registry initializes.
    setenv("GGML_HEXAGON_HOSTBUF", "0", 1);

    // Register statically-linked backends (Hexagon HTP and OpenCL register
    // themselves when their .so loads; ggml_backend_load_all is a safety net).
    ggml_backend_load_all();
    llama_backend_init();

    std::string INFOS = "";

    // Diagnostic: list every registered backend device. If "GPUOpenCL" or
    // "HTP0" is missing here, the corresponding .so was not packaged into the
    // APK (or a dependency failed to resolve) and that selection will
    // silently fall back to CPU in nativeLoadModel.
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        LOGi("Registered device [%zu]: %s (type=%d)", i,
             ggml_backend_dev_name(dev), (int) ggml_backend_dev_type(dev));
        INFOS += ggml_backend_dev_name(dev);    INFOS += "\t";
    }
    if (find_gpu_device("htp") == nullptr) {
        LOGw("Hexagon HTP backend not registered - is libggml-hexagon.so + libggml-htp-v*.so in the APK?");
        INFOS += "HTP backend not registered - check libggml-hexagon.so + libggml-htp-v*.so; ";
    }
    if (find_gpu_device("opencl") == nullptr) {
        LOGw("OpenCL backend not registered - is libggml-opencl.so in the APK?");
        INFOS += "OpenCL backend not registered - is libggml-opencl.so in the APK?";
    }
    LOGi("Backend initialized (%zu devices)", n_dev);
    return env->NewStringUTF( INFOS.c_str() );
}

extern "C" JNIEXPORT jint JNICALL
Java_com_lamma_cap_InferenceEngine_nativeLoadModel(JNIEnv *env, jobject,
                                                      jstring jpath, jstring jbackend) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const char * path = env->GetStringUTFChars(jpath, nullptr);
    const char * backend_c = env->GetStringUTFChars(jbackend, nullptr);
    std::string backend = backend_c ? backend_c : "cpu";
    env->ReleaseStringUTFChars(jbackend, backend_c);

    llama_model_params mparams = llama_model_default_params();
    // mmap the weights: file-backed pages are reclaimable under memory
    // pressure instead of committing ~5 GB of anonymous RAM (the LMK killer
    // that crashed the Vulkan run).
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;

    // Pin inference to the device selected in the UI.
    static ggml_backend_dev_t dev_list[2] = { nullptr, nullptr };
    dev_list[0] = nullptr;
    if (backend == "cpu") {
        mparams.n_gpu_layers = 0;
        dev_list[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    } else {
        dev_list[0] = find_gpu_device(backend);
        if (dev_list[0] != nullptr) {
            mparams.n_gpu_layers = N_GPU_LAYERS;
        } else {
            LOGe("backend '%s' not available, falling back to CPU", backend.c_str());
            mparams.n_gpu_layers = 0;
            dev_list[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            backend = "cpu";
        }
    }
    if (dev_list[0] != nullptr) {
        mparams.devices = dev_list;
    }
    g_backend = backend;
    LOGi("Loading model from %s (backend=%s, n_gpu_layers=%d)", path, backend.c_str(), mparams.n_gpu_layers);

    // Reload (e.g. backend switch): free the previous resources first,
    // otherwise two copies of the model would sit in RAM simultaneously.
    if (g_sampler)   { common_sampler_free(g_sampler); g_sampler = nullptr; }
    if (g_context)   { llama_free(g_context); g_context = nullptr; }
    if (g_model)     { llama_model_free(g_model); g_model = nullptr; }
    g_chat_templates.reset();
    reset_long_term_states(false);
    reset_short_term_states();

    g_model = llama_model_load_from_file(path, mparams);
    env->ReleaseStringUTFChars(jpath, path);
    if (!g_model) {
        LOGe("llama_model_load_from_file failed");
        return 1;
    }

    // Context
    const int n_threads = std::max(N_THREADS_MIN,
            std::min(N_THREADS_MAX, (int) sysconf(_SC_NPROCESSORS_ONLN) - N_THREADS_HEADROOM));
    llama_context_params cparams = llama_context_default_params();
    int n_ctx = DEFAULT_CONTEXT_SIZE;
    const int trained = llama_model_n_ctx_train(g_model);
    if (trained > 0 && n_ctx > trained) n_ctx = trained;
    cparams.n_ctx          = n_ctx;
    cparams.n_batch        = BATCH_SIZE;
    cparams.n_ubatch       = BATCH_SIZE;
    cparams.n_threads      = n_threads;
    cparams.n_threads_batch = n_threads;

    g_context = llama_init_from_model(g_model, cparams);
    if (!g_context) {
        LOGe("llama_init_from_model failed");
        return 2;
    }

    try {
        g_batch          = common_batch(g_context);
        g_chat_templates = common_chat_templates_init(g_model, "");
        common_params_sampling sparams;
        sparams.temp = DEFAULT_SAMPLER_TEMP;
        g_sampler   = common_sampler_init(g_model, sparams);
    } catch (const std::exception & e) {
        LOGe("init failed: %s", e.what());
        return 3;
    } catch (...) {
        LOGe("init failed: unknown error");
        return 3;
    }

    reset_long_term_states();
    reset_short_term_states();

    LOGi("Model ready. ctx=%d threads=%d", n_ctx, n_threads);
    return 0;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_lamma_cap_InferenceEngine_nativeProcessUserPrompt(JNIEnv *env, jobject,
                                                              jstring jmsg, jint n_predict) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_context) return 1;

    const char * msg = env->GetStringUTFChars(jmsg, nullptr);
    std::string user_msg(msg);
    env->ReleaseStringUTFChars(jmsg, msg);

    return process_user_prompt(user_msg, n_predict);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_lamma_cap_InferenceEngine_nativeGenerateNextToken(JNIEnv *env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::string chunk;
    if (!generate_next_token_chunk(chunk)) {
        return nullptr;
    }
    return env->NewStringUTF(chunk.c_str());
}

// One-shot generation ("直接使用所有的输出"): process the prompt then run the
// whole decode loop here and return the complete assistant reply at once.
extern "C" JNIEXPORT jstring JNICALL
Java_com_lamma_cap_InferenceEngine_nativeGenerateFull(JNIEnv *env, jobject,
                                                         jstring jmsg, jint n_predict) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_context) return nullptr;

    const char * msg = env->GetStringUTFChars(jmsg, nullptr);
    std::string user_msg(msg);
    env->ReleaseStringUTFChars(jmsg, msg);

    if (process_user_prompt(user_msg, n_predict) != 0) {
        return nullptr;
    }

    std::string reply;
    std::string chunk;
    while (generate_next_token_chunk(chunk)) {
        reply += chunk;
    }
    LOGi("%s: finished, %d chars", __func__, (int) reply.size());
    return env->NewStringUTF(reply.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_lamma_cap_InferenceEngine_nativeSystemInfo(JNIEnv *env, jobject) {
    std::ostringstream os;
    os << "llama " << llama_version() << " | backend=" << g_backend
       << " (n_gpu_layers=" << (g_backend == "cpu" ? 0 : N_GPU_LAYERS) << ")";
    return env->NewStringUTF(os.str().c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_lamma_cap_InferenceEngine_nativeCleanup(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_sampler)   { common_sampler_free(g_sampler); g_sampler = nullptr; }
    if (g_context)   { llama_free(g_context); g_context = nullptr; }
    if (g_model)     { llama_model_free(g_model); g_model = nullptr; }
    g_chat_templates.reset();
    reset_long_term_states(false);
    reset_short_term_states();
    LOGi("Cleaned up");
}
