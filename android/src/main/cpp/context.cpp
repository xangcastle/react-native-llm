#include "context.h"
#include "llama.h"
#include <android/log.h>
#include <cstring>
#include <cmath>

#define TAG "LLAMA_CONTEXT"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace llm {

LlamaContext::LlamaContext() {
    llama_backend_init();
    LOGI("Llama backend initialized");
}

LlamaContext::~LlamaContext() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ctx_) { llama_free(ctx_); ctx_ = nullptr; }
    if (model_) { llama_free_model(model_); model_ = nullptr; }
    vocab_ = nullptr;
    llama_backend_free();
    LOGI("Llama context destroyed");
}

void LlamaContext::resetContext() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ctx_) {
        llama_kv_cache_clear(ctx_);
    }
    nPos_ = 0;
    LOGI("Context reset (KV cache cleared)");
}

bool LlamaContext::loadModel(const char* modelPath) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (model_ || ctx_) {
        lastError_ = "Model already loaded";
        return false;
    }
    LOGI("Loading model from: %s", modelPath);
    llama_model_params modelParams = llama_model_default_params();
    modelParams.n_gpu_layers = 0;
    model_ = llama_load_model_from_file(modelPath, modelParams);
    if (!model_) {
        lastError_ = "Failed to load model from file";
        LOGE("%s", lastError_.c_str());
        return false;
    }
    llama_context_params ctxParams = llama_context_default_params();
    ctxParams.n_ctx = 2048;
    ctxParams.n_threads = 4;
    ctxParams.n_threads_batch = 4;
    ctx_ = llama_new_context_with_model(model_, ctxParams);
    if (!ctx_) {
        llama_free_model(model_);
        model_ = nullptr;
        lastError_ = "Failed to create context";
        LOGE("%s", lastError_.c_str());
        return false;
    }
    vocab_ = llama_model_get_vocab(model_);
    nPos_ = 0;
    LOGI("Model loaded successfully");
    return true;
}

std::vector<int> LlamaContext::tokenize(const std::string& text, bool addBos) {
    const int nTokens = -llama_tokenize(vocab_, text.c_str(), text.length(),
                                        nullptr, 0, addBos, false);
    if (nTokens <= 0) {
        return {};
    }

    std::vector<int> tokens(nTokens);
    llama_tokenize(vocab_, text.c_str(), text.length(),
                   tokens.data(), tokens.size(), addBos, false);
    return tokens;
}

std::string LlamaContext::generate(const std::string& prompt, int maxTokens,
                                   std::function<void(const std::string&)> callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isLoaded()) {
        lastError_ = "Model not loaded";
        return "";
    }
    isGenerating_ = true;
    shouldStop_ = false;

    auto promptTokens = tokenize(prompt, nPos_ == 0);
    if (promptTokens.empty()) {
        lastError_ = "Failed to tokenize prompt";
        isGenerating_ = false;
        return "";
    }
    LOGI("Prompt tokens: %zu, starting at position %d", promptTokens.size(), nPos_);

    // Check if prompt fits in context window
    int nCtx = llama_n_ctx(ctx_);
    if (nPos_ + (int)promptTokens.size() > nCtx) {
        LOGI("Context full, clearing KV cache to make room");
        llama_kv_cache_clear(ctx_);
        nPos_ = 0;
        // Re-tokenize with BOS since we're starting fresh
        promptTokens = tokenize(prompt, true);
    }

    llama_batch batch = llama_batch_init(promptTokens.size(), 0, 1);
    for (size_t i = 0; i < promptTokens.size(); ++i) {
        batch.token[i] = promptTokens[i];
        batch.pos[i] = nPos_ + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 0;
    }
    // Only compute logits for the last token of the prompt
    batch.logits[promptTokens.size() - 1] = 1;
    batch.n_tokens = promptTokens.size();

    if (llama_decode(ctx_, batch) != 0) {
        llama_batch_free(batch);
        lastError_ = "Failed to decode prompt";
        isGenerating_ = false;
        return "";
    }

    nPos_ += promptTokens.size();
    std::string result;
    const llama_token eosToken = llama_vocab_eos(vocab_);

    for (int i = 0; i < maxTokens && !shouldStop_.load(); i++) {
        // Check if we've reached context limit
        if (nPos_ >= nCtx) {
            LOGI("Reached context limit (%d tokens), stopping", nCtx);
            break;
        }

        llama_token newTokenId = -1;
        float* logits = llama_get_logits(ctx_);
        int nVocab = llama_vocab_n_tokens(vocab_);
        float maxLogit = -INFINITY;

        // Greedy sampling: pick token with highest logit
        for (int j = 0; j < nVocab; j++) {
            if (logits[j] > maxLogit) {
                maxLogit = logits[j];
                newTokenId = j;
            }
        }

        if (newTokenId == eosToken || llama_vocab_is_eog(vocab_, newTokenId)) {
            LOGI("EOS token detected, stopping generation");
            break;
        }

        char buf[256];
        int n = llama_token_to_piece(vocab_, newTokenId, buf, sizeof(buf), 0, false);
        if (n > 0) {
            std::string piece(buf, n);
            result += piece;
            if (callback) callback(piece);
        }

        // Feed the generated token back for next iteration
        batch.token[0] = newTokenId;
        batch.pos[0] = nPos_;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        batch.n_tokens = 1;

        if (llama_decode(ctx_, batch) != 0) {
            LOGE("Failed to decode token %d", i);
            break;
        }
        nPos_++;
    }

    llama_batch_free(batch);
    isGenerating_ = false;
    LOGI("Generated %zu characters, context position now at %d", result.length(), nPos_);
    return result;
}

void LlamaContext::stopGeneration() {
    shouldStop_ = true;
    LOGI("Stop requested");
}

} // namespace llm
