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
//        System.loadLibrary("ggml-base");
//        System.loadLibrary("ggml");
//        System.loadLibrary("ggml-cpu");
//        // GPU backends: register their devices with ggml. The active one is
//        // chosen at model-load time (see lamma_vulkan_jni.cpp nativeLoadModel).
//        System.loadLibrary("ggml-vulkan");
//        System.loadLibrary("ggml-opencl");
//        System.loadLibrary("llama-common");
//        System.loadLibrary("llama");

        System.loadLibrary("lamma-app");
    }

    /** Receives streamed assistant text. Callbacks arrive on a background thread. */
    public interface TokenListener {
        void onToken(String chunk);

        /** @param generatedTokens number of tokens produced in this run */
        void onComplete(int generatedTokens);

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
    private native String nativeInit();

    private native int nativeLoadModel(String path, String backend);

    private native int nativeProcessUserPrompt(String msg, int nPredict);

    private native String nativeGenerateFull(String msg, int nPredict);

    private native String nativeGenerateNextToken();

    private native String nativeSystemInfo();

    private native void nativeCleanup();

    private final ExecutorService executor = Executors.newSingleThreadExecutor();

    /** Initialize the llama.cpp backend (call once). */
    public String initialize() {
        return nativeInit();
    }

    /** A short human-readable description of the active backend. */
    public String systemInfo() {
        try {
            return nativeSystemInfo();
        } catch (Throwable t) {
            return "n/a";
        }
    }

    /** Load a GGUF model on the given backend ("cpu" | "vulkan" | "opencl"). Returns true on success. */
    public boolean loadModel(String path, String backend) {
        return nativeLoadModel(path, backend) == 0;
    }

    /**
     * Send a user message and stream the assistant reply. Runs on a background
     * thread; each decoded UTF-8 chunk is delivered via {@link TokenListener#onToken}.
     */
    public void sendUserPrompt(String message, int nPredict, TokenListener listener) {
        executor.execute(() -> {
            try {
                if (nativeProcessUserPrompt(message, nPredict) != 0) {
                    listener.onComplete(0);
                    return;
                }
                int tokens = 0;
                while (true) {
                    String chunk = nativeGenerateNextToken();
                    if (chunk == null) {
                        break;
                    }
                    tokens++; // each non-null return is exactly one sampled token
                    if (!chunk.isEmpty()) {
                        listener.onToken(chunk);
                    }
                }
                listener.onComplete(tokens);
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
