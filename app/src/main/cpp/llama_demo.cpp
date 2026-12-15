// llama_demo — llama.cpp inference demo for Android (arm64).
//
// Built as a standalone executable against the prebuilt Vulkan-enabled
// libllama.so / libggml*.so in ../jniLibs/arm64-v8a (see CMakeLists.txt).
// Push the executable + the .so files to the device and run:
//
//   adb shell "cd /data/local/tmp/llama-demo && LD_LIBRARY_PATH=. \
//       ./llama-demo -m model.gguf -p 'Hello my name is'"
//
// Based on the official llama.cpp example (examples/simple/simple.cpp):
//   - prompt processing + token generation with llama_batch_ext / llama_process
//   - sampling chain (top-k / top-p / temp / dist) streaming to stdout
//   - optional interactive chat mode (-i) using the official common chat
//     template machinery (common_chat_format_single, same as the JNI demo)

#include "common.h"
#include "chat.h"
#include "llama.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

// fill the batch with tokens at consecutive positions starting from pos_0,
// output logits only for the last one
static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
}

// decode a token slice in chunks of n_batch; logits are produced for the last token
static int decode_tokens(const struct llama_context * ctx, llama_batch_ext * batch,
                         const llama_token * tokens, int32_t n_tokens, llama_pos pos_0, int32_t n_batch) {
    for (int32_t i = 0; i < n_tokens; i += n_batch) {
        const int32_t cur = n_tokens - i < n_batch ? n_tokens - i : n_batch;
        batch_set_tokens(batch, tokens + i, cur, pos_0 + i);
        if (llama_process((struct llama_context *) ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            return 1;
        }
    }
    return 0;
}

static void print_usage(int, char ** argv) {
    printf("\nllama.cpp inference demo (Vulkan)\n");
    printf("\nexample usage:\n");
    printf("\n    %s -m model.gguf [-p prompt] [-n n_predict] [-ngl n_gpu_layers]\n", argv[0]);
    printf("                  [-t n_threads] [-c n_ctx] [--temp T] [--top-p P] [-i]\n");
    printf("\n");
    printf("  -m        path to the GGUF model (required)\n");
    printf("  -p        prompt to generate from (default: \"Hello my name is\")\n");
    printf("  -n        max tokens to predict (default: 128)\n");
    printf("  -ngl      GPU layers to offload, negative = all (default: -1)\n");
    printf("  -t        number of CPU threads (default: min(4, ncpu-2))\n");
    printf("  -c        context size (default: 4096)\n");
    printf("  -s        RNG seed (default: LLAMA_DEFAULT_SEED)\n");
    printf("  --temp    sampling temperature, 0 = greedy (default: 0.8)\n");
    printf("  --top-p   top-p sampling (default: 0.95)\n");
    printf("  -i        interactive chat mode (uses the model chat template)\n");
    printf("\n");
}

struct chat_turn {
    std::string role;
    std::string content;
};

// Format one chat message with the model's chat template (the official common
// machinery, which handles jinja templates such as gemma4's). `history` must
// contain the messages BEFORE this one; the message is appended to it.
// Returns the formatted text to add to the prompt (empty on error).
static std::string format_chat_msg(const common_chat_templates_ptr & tmpls,
                                   std::vector<common_chat_msg> & history,
                                   const std::string & role, const std::string & content,
                                   bool add_ass) {
    common_chat_msg msg;
    msg.role    = role;
    msg.content = content;

    std::string formatted;
    try {
        formatted = common_chat_format_single(tmpls.get(), history, msg, add_ass,
                                              /* use_jinja */ true);
    } catch (const std::exception & e) {
        fprintf(stderr, "%s: error: chat template failed: %s\n", __func__, e.what());
        return "";
    }
    history.push_back(msg);
    return formatted;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string model_path;
    std::string prompt = "Hello my name is";
    int n_predict = 128;
    int ngl = -1; // negative = all layers on the GPU
    int n_threads = std::max(2, std::min(4, (int) sysconf(_SC_NPROCESSORS_ONLN) - 2));
    int n_ctx = 4096;
    int n_batch = 512;
    int32_t seed = LLAMA_DEFAULT_SEED;
    float temp = 0.8f;
    float top_p = 0.95f;
    bool interactive = false;

    {
        int i = 1;
        for (; i < argc; i++) {
            const char * arg = argv[i];
            auto next_int = [&](int & dst) -> bool {
                if (i + 1 >= argc) return false;
                try { dst = std::stoi(argv[++i]); } catch (...) { return false; }
                return true;
            };
            auto next_float = [&](float & dst) -> bool {
                if (i + 1 >= argc) return false;
                try { dst = std::stof(argv[++i]); } catch (...) { return false; }
                return true;
            };
            if (strcmp(arg, "-m") == 0) {
                if (i + 1 >= argc) { print_usage(argc, argv); return 1; }
                model_path = argv[++i];
            } else if (strcmp(arg, "-p") == 0) {
                if (i + 1 >= argc) { print_usage(argc, argv); return 1; }
                prompt = argv[++i];
            } else if (strcmp(arg, "-n") == 0) {
                if (!next_int(n_predict)) { print_usage(argc, argv); return 1; }
            } else if (strcmp(arg, "-ngl") == 0) {
                if (!next_int(ngl)) { print_usage(argc, argv); return 1; }
            } else if (strcmp(arg, "-t") == 0) {
                if (!next_int(n_threads)) { print_usage(argc, argv); return 1; }
            } else if (strcmp(arg, "-c") == 0) {
                if (!next_int(n_ctx)) { print_usage(argc, argv); return 1; }
            } else if (strcmp(arg, "-b") == 0) {
                if (!next_int(n_batch)) { print_usage(argc, argv); return 1; }
            } else if (strcmp(arg, "-s") == 0) {
                int tmp;
                if (!next_int(tmp)) { print_usage(argc, argv); return 1; }
                seed = (int32_t) tmp;
            } else if (strcmp(arg, "--temp") == 0) {
                if (!next_float(temp)) { print_usage(argc, argv); return 1; }
            } else if (strcmp(arg, "--top-p") == 0) {
                if (!next_float(top_p)) { print_usage(argc, argv); return 1; }
            } else if (strcmp(arg, "-i") == 0) {
                interactive = true;
            } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
                print_usage(argc, argv);
                return 0;
            } else {
                // the prompt starts here (positional args)
                prompt = argv[i++];
                for (; i < argc; i++) {
                    prompt += " ";
                    prompt += argv[i];
                }
                break;
            }
        }
        if (model_path.empty()) {
            print_usage(argc, argv);
            return 1;
        }
    }

    // backend + model

    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = ngl;

    printf("loading model: %s (n_gpu_layers=%d)\n", model_path.c_str(), ngl);
    fflush(stdout);

    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (model == NULL) {
        fprintf(stderr, "%s: error: unable to load model\n", __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    const int32_t n_ctx_train = llama_model_n_ctx_train(model);
    if (n_ctx_train > 0 && n_ctx > n_ctx_train) {
        fprintf(stderr, "%s: warning: clamping n_ctx to model training context %d\n", __func__, n_ctx_train);
        n_ctx = n_ctx_train;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = n_ctx;
    ctx_params.n_batch = n_batch;
    ctx_params.n_ubatch = n_batch;
    ctx_params.n_threads = n_threads;
    ctx_params.n_threads_batch = n_threads;
    ctx_params.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (ctx == NULL) {
        fprintf(stderr, "%s: error: failed to create the llama_context\n", __func__);
        llama_model_free(model);
        return 1;
    }

    printf("model ready: ctx=%d threads=%d temp=%.2f top_p=%.2f\n", n_ctx, n_threads, temp, top_p);

    // sampler: greedy when temp == 0, otherwise top-p + temp + dist

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    if (temp == 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        if (top_p > 0.0f && top_p < 1.0f) {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
        }
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    // ------------------------------------------------------------------
    // generation
    // ------------------------------------------------------------------
    // streams the generated tokens to stdout; if out != nullptr the assistant
    // reply is also accumulated there (for multi-turn chat history)
    auto generate = [&](const std::vector<llama_token> & prompt_tokens, llama_pos pos_0,
                        std::string * out) -> llama_pos {
        // prompt processing (logits for the last prompt token)
        if (decode_tokens(ctx, batch, prompt_tokens.data(), (int32_t) prompt_tokens.size(), pos_0, n_batch)) {
            fprintf(stderr, "%s: error: failed to decode prompt\n", __func__);
            return -1;
        }
        llama_pos n_pos = pos_0 + (llama_pos) prompt_tokens.size();

        const auto t_start = ggml_time_us();
        int n_decode = 0;

        for (int i = 0; i < n_predict; ) {
            const llama_token new_token_id = llama_sampler_sample(smpl, ctx, -1);
            llama_sampler_accept(smpl, new_token_id);

            if (llama_vocab_is_eog(vocab, new_token_id)) {
                break;
            }

            char buf[256];
            const int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
            if (n < 0) {
                fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
                break;
            }
            fwrite(buf, 1, n, stdout);
            fflush(stdout);
            if (out != nullptr) {
                out->append(buf, n);
            }

            // decode the sampled token to prepare the next step
            batch_set_tokens(batch, &new_token_id, 1, n_pos);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                fprintf(stderr, "%s: error: failed to decode generated token\n", __func__);
                break;
            }
            n_pos++;
            n_decode++;
            i++;
        }

        const auto t_end = ggml_time_us();
        const double dt = (t_end - t_start) / 1e6;
        fprintf(stderr, "\n%s: generated %d tokens in %.2f s, speed: %.2f t/s\n",
                __func__, n_decode, dt, dt > 0 ? n_decode / dt : 0.0);

        return n_pos;
    };

    int rc = 0;

    if (!interactive) {
        // single-shot completion
        const int32_t n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), NULL, 0, true, true);
        std::vector<llama_token> prompt_tokens(n_prompt);
        if (llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(),
                           prompt_tokens.data(), (int32_t) prompt_tokens.size(), true, true) < 0) {
            fprintf(stderr, "%s: error: failed to tokenize the prompt\n", __func__);
            rc = 1;
        } else {
            // echo the prompt like the official example
            fputs(prompt.c_str(), stdout);
            fflush(stdout);
            if (generate(prompt_tokens, 0, nullptr) < 0) {
                rc = 1;
            }
            printf("\n");
        }
    } else {
        // interactive chat: keep the conversation, re-format with the chat template
        // and re-process it from scratch every turn (simple and correct)
        common_chat_templates_ptr tmpls = common_chat_templates_init(model, "");
        if (!common_chat_templates_was_explicit(tmpls.get())) {
            fprintf(stderr, "%s: warning: model has no chat template, using raw text\n", __func__);
        }

        std::vector<chat_turn> msgs;
        std::string prompt_str; // accumulated formatted conversation
        llama_pos n_past = 0;   // tokens already processed into the KV cache
        printf("interactive chat mode (empty line to exit)\n");

        char line[4096];
        while (true) {
            printf("\n> ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) {
                break;
            }
            // strip the trailing newline
            size_t len = strlen(line);
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
                line[--len] = 0;
            }
            if (len == 0) {
                break;
            }

            // incremental formatted prompt: everything before this turn is
            // already in `prompt_str` (and in the KV cache); only the new
            // message needs formatting
            std::vector<common_chat_msg> history;
            for (const auto & m : msgs) {
                common_chat_msg hmsg;
                hmsg.role    = m.role;
                hmsg.content = m.content;
                history.push_back(hmsg);
            }

            std::string new_part;
            if (common_chat_templates_was_explicit(tmpls.get())) {
                new_part = format_chat_msg(tmpls, history, "user", line, /* add_ass */ true);
                if (new_part.empty()) {
                    rc = 1;
                    break;
                }
            } else {
                history.push_back({ "user", line });
                new_part = std::string(line) + "\n";
            }
            msgs.push_back({ "user", line });
            prompt_str += new_part;

            // tokenize only the new slice - the old tokens stay in the cache
            std::vector<llama_token> new_tokens;
            {
                const int32_t n = -llama_tokenize(vocab, new_part.c_str(), (int32_t) new_part.size(),
                                                 NULL, 0, n_past == 0, true);
                new_tokens.resize(n);
                if (llama_tokenize(vocab, new_part.c_str(), (int32_t) new_part.size(),
                                   new_tokens.data(), n, n_past == 0, true) < 0) {
                    fprintf(stderr, "%s: error: failed to tokenize the prompt\n", __func__);
                    rc = 1;
                    break;
                }
                if (n_past + (llama_pos) new_tokens.size() + n_predict > n_ctx) {
                    fprintf(stderr, "%s: error: conversation too long for n_ctx=%d\n", __func__, n_ctx);
                    rc = 1;
                    break;
                }
            }

            llama_sampler_reset(smpl);

            printf("assistant: ");
            fflush(stdout);
            std::string reply;
            const llama_pos n_pos = generate(new_tokens, n_past, &reply);
            printf("\n");
            if (n_pos < 0) {
                rc = 1;
                break;
            }
            n_past = n_pos;
            // keep the assistant reply in the history and decode the
            // assistant-side template tail so the KV cache stays in sync
            // with prompt_str
            msgs.push_back({ "assistant", reply });
            std::string tail;
            if (common_chat_templates_was_explicit(tmpls.get())) {
                tail = format_chat_msg(tmpls, history, "assistant", reply, /* add_ass */ false);
            } else {
                tail = reply + "\n";
            }
            prompt_str += tail;
            {
                const int32_t n = -llama_tokenize(vocab, tail.c_str(), (int32_t) tail.size(),
                                                 NULL, 0, false, true);
                std::vector<llama_token> tail_tokens(n);
                if (n > 0 && llama_tokenize(vocab, tail.c_str(), (int32_t) tail.size(),
                                            tail_tokens.data(), n, false, true) < 0) {
                    fprintf(stderr, "%s: error: failed to tokenize the template tail\n", __func__);
                    rc = 1;
                    break;
                }
                if (decode_tokens(ctx, batch, tail_tokens.data(), (int32_t) tail_tokens.size(),
                                  n_past, n_batch)) {
                    fprintf(stderr, "%s: error: failed to decode the template tail\n", __func__);
                    rc = 1;
                    break;
                }
                n_past += (llama_pos) tail_tokens.size();
            }
        }
    }

    fprintf(stderr, "\n");
    llama_perf_sampler_print(smpl);
    llama_perf_context_print(ctx);
    fprintf(stderr, "\n");

    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);

    return rc;
}
