/**
 * STUB llama.h
 *
 * This is a minimal implementation of the llama.cpp public API used by
 * context.cpp. It exists only so the project can be built and type-checked
 * when a real llama.cpp source tree is not present.
 *
 * For real inference, replace this stub with an actual llama.cpp checkout
 * (e.g. as a git submodule in android/src/main/cpp/llama.cpp) and update
 * android/CMakeLists.txt accordingly. See LLAMA_CPP_INTEGRATION.md.
 */

#ifndef LLAMA_H
#define LLAMA_H

#include <cstdint>
#include <cstddef>
#include <cstring>

#ifdef __cplusplus
extern "C" {
#endif

// Types
struct llama_model;
struct llama_context;
struct llama_vocab;

typedef int32_t llama_token;

struct llama_model_params {
    int32_t n_gpu_layers;
    uint32_t main_gpu;
    const int32_t* tensor_split;
    const char* vocab_only;
    const char* use_mlock;
    const char* use_mmap;
    // ... (only fields used by context.cpp matter for the stub)
};

struct llama_context_params {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_threads;
    uint32_t n_threads_batch;
    // ...
};

struct llama_batch {
    int32_t n_tokens;
    llama_token* token;
    int32_t* pos;
    int32_t* n_seq_id;
    llama_token** seq_id;
    int8_t* logits;
    // ...
};

// Backend
void llama_backend_init();
void llama_backend_free();

// Model
struct llama_model_params llama_model_default_params();
struct llama_model* llama_load_model_from_file(const char* path_file, struct llama_model_params params);
void llama_free_model(struct llama_model* model);

// Context
struct llama_context_params llama_context_default_params();
struct llama_context* llama_new_context_with_model(struct llama_model* model, struct llama_context_params params);
void llama_free(struct llama_context* ctx);

// Vocab
const struct llama_vocab* llama_model_get_vocab(const struct llama_model* model);
int32_t llama_n_ctx(const struct llama_context* ctx);
int32_t llama_tokenize(const struct llama_vocab* vocab, const char* text, int32_t text_len, llama_token* tokens, int32_t n_tokens_max, bool add_special, bool parse_special);
int32_t llama_vocab_n_tokens(const struct llama_vocab* vocab);
llama_token llama_vocab_eos(const struct llama_vocab* vocab);
bool llama_vocab_is_eog(const struct llama_vocab* vocab, llama_token token);

// Logits / sampling
float* llama_get_logits(struct llama_context* ctx);
int32_t llama_token_to_piece(const struct llama_vocab* vocab, llama_token token, char* buf, int32_t length, int32_t lstrip, bool special);

// Batch
struct llama_batch llama_batch_init(int32_t n_tokens, int32_t embd, int32_t n_seq_max);
void llama_batch_free(struct llama_batch batch);
int32_t llama_decode(struct llama_context* ctx, struct llama_batch batch);
void llama_kv_cache_clear(struct llama_context* ctx);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_H
