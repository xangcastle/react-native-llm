package com.margelo.nitro.llm

import android.os.Handler
import android.os.Looper
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * JNI bridge to the native llama.cpp inference engine.
 *
 * This class mirrors the original LlamaEngine implementation and relies on
 * libllm.so providing the native methods declared below.
 */
class LlamaEngine : AutoCloseable {

    interface GenerationCallback {
        fun onToken(token: String)
        fun onComplete(fullText: String)
        fun onError(error: String)
    }

    private var nativeHandle: Long = 0
    private val executor: ExecutorService = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    init {
        nativeHandle = nativeCreateContext()
    }

    fun loadModel(modelPath: String): Boolean {
        if (nativeHandle == 0L) throw IllegalStateException("Engine is closed")
        return nativeLoadModel(nativeHandle, modelPath)
    }

    @JvmOverloads
    fun generateAsync(prompt: String, maxTokens: Int = DEFAULT_MAX_TOKENS, callback: GenerationCallback) {
        if (nativeHandle == 0L) {
            callback.onError("Engine is closed")
            return
        }
        if (!isLoaded) {
            callback.onError("Model not loaded")
            return
        }
        if (isGenerating) {
            callback.onError("Generation in progress")
            return
        }

        executor.execute {
            try {
                val result = nativeGenerate(nativeHandle, prompt, maxTokens, NativeCallback(callback))
                mainHandler.post { callback.onComplete(result) }
            } catch (e: Exception) {
                mainHandler.post { callback.onError(e.message ?: "Unknown error") }
            }
        }
    }

    fun stopGeneration() {
        if (nativeHandle != 0L) nativeStopGeneration(nativeHandle)
    }

    fun resetContext() {
        if (nativeHandle != 0L) nativeResetContext(nativeHandle)
    }

    val isLoaded: Boolean
        get() = nativeHandle != 0L && nativeIsLoaded(nativeHandle)

    val isGenerating: Boolean
        get() = nativeHandle != 0L && nativeIsGenerating(nativeHandle)

    val lastError: String
        get() = if (nativeHandle == 0L) "Engine closed" else nativeGetLastError(nativeHandle)

    override fun close() {
        if (nativeHandle != 0L) {
            nativeDestroyContext(nativeHandle)
            nativeHandle = 0
        }
        executor.shutdown()
    }

    protected fun finalize() {
        try {
            close()
        } finally {
            // no-op; super.finalize() is deprecated
        }
    }

    private inner class NativeCallback(private val callback: GenerationCallback) {
        @Suppress("unused")
        fun onToken(token: String) {
            mainHandler.post { callback.onToken(token) }
        }
    }

    private external fun nativeCreateContext(): Long
    private external fun nativeDestroyContext(handle: Long)
    private external fun nativeLoadModel(handle: Long, modelPath: String): Boolean
    private external fun nativeGenerate(handle: Long, prompt: String, maxTokens: Int, callback: NativeCallback): String
    private external fun nativeStopGeneration(handle: Long)
    private external fun nativeIsLoaded(handle: Long): Boolean
    private external fun nativeIsGenerating(handle: Long): Boolean
    private external fun nativeGetLastError(handle: Long): String
    private external fun nativeResetContext(handle: Long)

    companion object {
        private const val DEFAULT_MAX_TOKENS = 2048

        init {
            System.loadLibrary("llm")
        }
    }
}
