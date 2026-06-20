/**
 * STUB llama.cpp implementation
 *
 * This is a placeholder implementation of the llama.cpp API. It allows the
 * native library to compile and the TypeScript/Kotlin bindings to be verified.
 *
 * In a real deployment this file (and stub/llama.h) must be replaced by the
 * actual llama.cpp source tree. See LLAMA_CPP_INTEGRATION.md.
 */

#include "llama.h"
#include <android/log.h>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

#define TAG "LLAMA_STUB"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)

namespace {
    // Tiny dummy vocab used by the stub.
    const char* STUB_REPLY = "\nHello! This is a stub response from react-native-llm. "
                             "Integrate real llama.cpp sources to perform actual inference.";
}

extern "C" {

void llama_backend_init() {
    LOGI("llama_backend_init (stub)");
}

void llama_backend_free() {
    LOGI("llama_backend_free (stub)");
}

struct llama_model_params llama_model_default_params() {
    struct llama_model_params params{};
    params.n_gpu_layers = 0;
    return params;
}

struct llama_model* llama_load_model_from_file(const char* path_file, struct llama_model_params params) {
    (void)params;
    LOGI("llama_load_model_from_file (stub): %s", path_file ? path_file : "(null)");
    // The stub always "loads" successfully as long as a path is provided.
    if (path_file == nullptr || strlen(path_file) == 0) {
        return nullptr;
    }
    return reinterpret_cast<struct llama_model*>(0x1);
}

void llama_free_model(struct llama_model* model) {
    (void)model;
    LOGI("llama_free_model (stub)");
}

struct llama_context_params llama_context_default_params() {
    struct llama_context_params params{};
    params.n_ctx = 2048;
    params.n_batch = 512;
    params.n_threads = 4;
    params.n_threads_batch = 4;
    return params;
}

struct llama_context* llama_new_context_with_model(struct llama_model* model, struct llama_context_params params) {
    (void)model;
    (void)params;
    LOGI("llama_new_context_with_model (stub)");
    return reinterpret_cast<struct llama_context*>(0x2);
}

void llama_free(struct llama_context* ctx) {
    (void)ctx;
    LOGI("llama_free (stub)");
}

const struct llama_vocab* llama_model_get_vocab(const struct llama_model* model) {
    (void)model;
    return reinterpret_cast<const struct llama_vocab*>(0x3);
}

int32_t llama_n_ctx(const struct llama_context* ctx) {
    (void)ctx;
    return 2048;
}

int32_t llama_tokenize(const struct llama_vocab* vocab, const char* text, int32_t text_len,
                       llama_token* tokens, int32_t n_tokens_max, bool add_special, bool parse_special) {
    (void)vocab;
    (void)add_special;
    (void)parse_special;
    if (text == nullptr || text_len == 0) return 0;
    if (tokens == nullptr) return text_len; // return required token count

    int32_t count = text_len < n_tokens_max ? text_len : n_tokens_max;
    for (int32_t i = 0; i < count; ++i) {
        tokens[i] = static_cast<llama_token>(static_cast<unsigned char>(text[i]));
    }
    return count;
}

int32_t llama_vocab_n_tokens(const struct llama_vocab* vocab) {
    (void)vocab;
    return 256;
}

llama_token llama_vocab_eos(const struct llama_vocab* vocab) {
    (void)vocab;
    return 0;
}

bool llama_vocab_is_eog(const struct llama_vocab* vocab, llama_token token) {
    (void)vocab;
    return token == 0;
}

float* llama_get_logits(struct llama_context* ctx) {
    (void)ctx;
    static float logits[256];
    // Always predict token 1 (space) in the stub.
    for (int i = 0; i < 256; ++i) logits[i] = -100.0f;
    logits[1] = 1.0f;
    return logits;
}

int32_t llama_token_to_piece(const struct llama_vocab* vocab, llama_token token, char* buf,
                             int32_t length, int32_t lstrip, bool special) {
    (void)vocab;
    (void)lstrip;
    (void)special;
    if (buf == nullptr || length <= 0) return 0;

    static size_t replyIndex = 0;
    if (token == 0 || replyIndex >= strlen(STUB_REPLY)) {
        return 0;
    }

    // Stream the stub reply one character at a time.
    char piece[2] = { STUB_REPLY[replyIndex], '\0' };
    replyIndex++;

    int32_t len = static_cast<int32_t>(strlen(piece));
    if (len > length) len = length;
    memcpy(buf, piece, len);
    return len;
}

struct llama_batch llama_batch_init(int32_t n_tokens, int32_t embd, int32_t n_seq_max) {
    (void)embd;
    (void)n_seq_max;
    struct llama_batch batch{};
    batch.n_tokens = 0;
    batch.token = new llama_token[n_tokens];
    batch.pos = new int32_t[n_tokens];
    batch.n_seq_id = new int32_t[n_tokens];
    batch.seq_id = new llama_token*[n_tokens];
    for (int32_t i = 0; i < n_tokens; ++i) {
        batch.seq_id[i] = new llama_token[1];
    }
    batch.logits = new int8_t[n_tokens];
    return batch;
}

void llama_batch_free(struct llama_batch batch) {
    delete[] batch.token;
    delete[] batch.pos;
    delete[] batch.n_seq_id;
    if (batch.seq_id) {
        // We only allocated one slot per row in the stub.
        delete[] batch.seq_id[0];
        delete[] batch.seq_id;
    }
    delete[] batch.logits;
}

int32_t llama_decode(struct llama_context* ctx, struct llama_batch batch) {
    (void)ctx;
    (void)batch;
    return 0;
}

void llama_kv_cache_clear(struct llama_context* ctx) {
    (void)ctx;
}

} // extern "C"
