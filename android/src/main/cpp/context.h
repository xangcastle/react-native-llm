#pragma once

#include <jni.h>
#include <memory>
#include <mutex>
#include <atomic>
#include <thread>
#include <vector>
#include <string>
#include <functional>

struct llama_model;
struct llama_context;
struct llama_vocab;

namespace llm {

class LlamaContext {
public:
    LlamaContext();
    ~LlamaContext();
    LlamaContext(const LlamaContext&) = delete;
    LlamaContext& operator=(const LlamaContext&) = delete;

    bool loadModel(const char* modelPath);
    std::string generate(const std::string& prompt, int maxTokens,
                         std::function<void(const std::string&)> callback);
    void stopGeneration();
    bool isLoaded() const { return model_ != nullptr && ctx_ != nullptr; }
    bool isGenerating() const { return isGenerating_.load(); }
    const std::string& getLastError() const { return lastError_; }

    void resetContext();

private:
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    mutable std::mutex mutex_;
    std::atomic<bool> isGenerating_{false};
    std::atomic<bool> shouldStop_{false};
    std::string lastError_;
    int nPos_ = 0;

    std::vector<int> tokenize(const std::string& text, bool addBos = true);
};

} // namespace llm
