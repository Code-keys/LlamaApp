package com.lamma.vulkan;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Java wrapper around the JNI bridge (lamma_vulkan_jni.cpp) that drives the
 * prebuilt, Vulkan-enabled libllama.so / libllama-common.so.
 *
 * Two ways to generate (plain Java, no Kotlin):
 *   loadModel(path)                        -> load the GGUF (CPU inference, no GPU offload)
 *   sendUserPrompt(msg, nPredict, listener) -> "process输入" then "stream" chat chunks
 *                                             back through {@link TokenListener}.
 *   generateReply(msg, nPredict, listener)  -> "process输入" then return the complete
 *                                             reply at once through {@link ReplyListener}.
 */
public final class InferenceEngine {

    static {
        // Load the prebuilt llama.cpp / ggml shared libraries first, then the JNI
        // wrapper, so the dynamic linker can resolve all DT_NEEDED entries.
        System.loadLibrary("ggml-base");
        System.loadLibrary("ggml");
        System.loadLibrary("ggml-cpu");
        // libggml-vulkan.so is still pulled in automatically via libllama.so's
        // DT_NEEDED, but inference is pinned to the CPU device (see
        // lamma_vulkan_jni.cpp nativeLoadModel), so Vulkan is never used.
//        System.loadLibrary("ggml-vulkan");
        System.loadLibrary("llama-common");
        System.loadLibrary("llama");

        System.loadLibrary("lamma-vulkan");
    }

    /** Receives streamed assistant text. Callbacks arrive on a background thread. */
    public interface TokenListener {
        void onToken(String chunk);

        void onComplete();

        void onError(Throwable t);
    }

    /** Receives the complete assistant reply in one call. Callback arrives on a background thread. */
    public interface ReplyListener {
        void onComplete(String reply);

        void onError(Throwable t);
    }

    private static InferenceEngine instance;

    public static synchronized InferenceEngine getInstance() {
        if (instance == null) {
            instance = new InferenceEngine();
        }
        return instance;
    }

    private InferenceEngine() {
    }

    // Native methods implemented in lamma_vulkan_jni.cpp (names must match JNI exports).
    private native void nativeInit();

    private native int nativeLoadModel(String path);

    private native int nativeProcessUserPrompt(String msg, int nPredict);

    private native String nativeGenerateFull(String msg, int nPredict);

    private native String nativeGenerateNextToken();

    private native String nativeSystemInfo();

    private native void nativeCleanup();

    private final ExecutorService executor = Executors.newSingleThreadExecutor();

    /** Initialize the llama.cpp backend (call once). */
    public void initialize() {
        nativeInit();
    }

    /** A short human-readable description of the active backend. */
    public String systemInfo() {
        try {
            return nativeSystemInfo();
        } catch (Throwable t) {
            return "n/a";
        }
    }

    /** Load a GGUF model. Returns true on success. */
    public boolean loadModel(String path) {
        return nativeLoadModel(path) == 0;
    }

    /**
     * Send a user message and stream the assistant reply. Runs on a background
     * thread; each decoded UTF-8 chunk is delivered via {@link TokenListener#onToken}.
     */
    public void sendUserPrompt(String message, int nPredict, TokenListener listener) {
        executor.execute(() -> {
            try {
                if (nativeProcessUserPrompt(message, nPredict) != 0) {
                    listener.onComplete();
                    return;
                }
                while (true) {
                    String chunk = nativeGenerateNextToken();
                    if (chunk == null) {
                        break;
                    }
                    if (!chunk.isEmpty()) {
                        listener.onToken(chunk);
                    }
                }
                listener.onComplete();
            } catch (Throwable t) {
                listener.onError(t);
            }
        });
    }

    /**
     * Send a user message and get the complete assistant reply in one call
     * (non-streaming, "直接使用所有的输出"). Runs on a background thread; the full
     * text is delivered via {@link ReplyListener#onComplete}.
     */
    public void generateReply(String message, int nPredict, ReplyListener listener) {
        executor.execute(() -> {
            try {
                String reply = nativeGenerateFull(message, nPredict);
                if (reply == null) {
                    listener.onError(new IllegalStateException("generation failed"));
                    return;
                }
                listener.onComplete(reply);
            } catch (Throwable t) {
                listener.onError(t);
            }
        });
    }

    /** Free model / context resources. */
    public void cleanup() {
        executor.shutdownNow();
        nativeCleanup();
    }
}
