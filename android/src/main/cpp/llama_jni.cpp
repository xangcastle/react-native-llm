#include <jni.h>
#include <android/log.h>
#include <memory>
#include <thread>
#include <functional>
#include "context.h"

#define TAG "LLAMA_JNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

using llm::LlamaContext;

std::string jstringToString(JNIEnv* env, jstring jstr) {
    if (!jstr) return "";
    const char* chars = env->GetStringUTFChars(jstr, nullptr);
    std::string result(chars);
    env->ReleaseStringUTFChars(jstr, chars);
    return result;
}

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_margelo_nitro_llm_LlamaEngine_nativeCreateContext(JNIEnv*, jobject) {
    LOGI("Creating native context");
    return reinterpret_cast<jlong>(new LlamaContext());
}

JNIEXPORT void JNICALL
Java_com_margelo_nitro_llm_LlamaEngine_nativeDestroyContext(JNIEnv*, jobject, jlong handle) {
    if (handle != 0) {
        LOGI("Destroying native context");
        delete reinterpret_cast<LlamaContext*>(handle);
    }
}

JNIEXPORT jboolean JNICALL
Java_com_margelo_nitro_llm_LlamaEngine_nativeLoadModel(JNIEnv* env, jobject, jlong handle, jstring modelPath) {
    if (handle == 0) {
        LOGE("Invalid handle");
        return JNI_FALSE;
    }
    auto* context = reinterpret_cast<LlamaContext*>(handle);
    std::string path = jstringToString(env, modelPath);
    bool success = context->loadModel(path.c_str());
    if (!success) LOGE("Failed to load model: %s", context->getLastError().c_str());
    return success ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_margelo_nitro_llm_LlamaEngine_nativeGenerate(JNIEnv* env, jobject thiz, jlong handle,
                                               jstring prompt, jint maxTokens, jobject callback) {
    if (handle == 0) {
        LOGE("Invalid handle");
        return env->NewStringUTF("");
    }
    auto* context = reinterpret_cast<LlamaContext*>(handle);
    std::string promptStr = jstringToString(env, prompt);
    jclass callbackClass = nullptr;
    jmethodID onTokenMethod = nullptr;
    if (callback) {
        callbackClass = env->GetObjectClass(callback);
        onTokenMethod = env->GetMethodID(callbackClass, "onToken", "(Ljava/lang/String;)V");
    }
    auto tokenCallback = [&](const std::string& token) {
        if (callback && onTokenMethod) {
            jstring jtoken = env->NewStringUTF(token.c_str());
            env->CallVoidMethod(callback, onTokenMethod, jtoken);
            env->DeleteLocalRef(jtoken);
        }
    };
    LOGI("Starting generation with maxTokens=%d", maxTokens);
    std::string result = context->generate(promptStr, maxTokens, tokenCallback);
    LOGI("Generation complete, result length=%zu", result.length());
    return env->NewStringUTF(result.c_str());
}

JNIEXPORT void JNICALL
Java_com_margelo_nitro_llm_LlamaEngine_nativeStopGeneration(JNIEnv*, jobject, jlong handle) {
    if (handle != 0) {
        auto* context = reinterpret_cast<LlamaContext*>(handle);
        context->stopGeneration();
    }
}

JNIEXPORT jboolean JNICALL
Java_com_margelo_nitro_llm_LlamaEngine_nativeIsLoaded(JNIEnv*, jobject, jlong handle) {
    if (handle == 0) return JNI_FALSE;
    auto* context = reinterpret_cast<LlamaContext*>(handle);
    return context->isLoaded() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_margelo_nitro_llm_LlamaEngine_nativeIsGenerating(JNIEnv*, jobject, jlong handle) {
    if (handle == 0) return JNI_FALSE;
    auto* context = reinterpret_cast<LlamaContext*>(handle);
    return context->isGenerating() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_margelo_nitro_llm_LlamaEngine_nativeGetLastError(JNIEnv* env, jobject, jlong handle) {
    if (handle == 0) return env->NewStringUTF("Invalid handle");
    auto* context = reinterpret_cast<LlamaContext*>(handle);
    return env->NewStringUTF(context->getLastError().c_str());
}

JNIEXPORT void JNICALL
Java_com_margelo_nitro_llm_LlamaEngine_nativeResetContext(JNIEnv*, jobject, jlong handle) {
    if (handle != 0) {
        auto* context = reinterpret_cast<LlamaContext*>(handle);
        context->resetContext();
    }
}

} // extern "C"
