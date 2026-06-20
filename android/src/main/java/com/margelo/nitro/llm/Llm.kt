package com.margelo.nitro.llm

import android.util.Log
import com.facebook.proguard.annotations.DoNotStrip
import com.margelo.nitro.NitroModules
import com.margelo.nitro.core.Promise
import java.io.File

@DoNotStrip
class Llm : HybridLlmSpec() {

    private val tag = "Llm"
    private val context = NitroModules.applicationContext
        ?: throw IllegalStateException("No ReactApplicationContext available")
    private val engine = LlamaEngine()
    private val modelManager = ModelManager(context)

    override val memorySize: Long
        get() = 0L

    override fun loadModel(modelPath: String): Promise<Boolean> {
        return Promise.parallel {
            engine.loadModel(modelPath)
        }
    }

    override fun generate(
        prompt: String,
        maxTokens: Double,
        onToken: (token: String) -> Unit
    ): Promise<String> {
        return Promise<String>().apply {
            engine.generateAsync(
                prompt,
                maxTokens.toInt(),
                object : LlamaEngine.GenerationCallback {
                    override fun onToken(token: String) {
                        onToken(token)
                    }

                    override fun onComplete(fullText: String) {
                        resolve(fullText)
                    }

                    override fun onError(error: String) {
                        reject(RuntimeException(error))
                    }
                }
            )
        }
    }

    override fun cancelGeneration(): Promise<Boolean> {
        return Promise.parallel {
            engine.stopGeneration()
            true
        }
    }

    override fun unloadModel(): Promise<Boolean> {
        return Promise.parallel {
            engine.close()
            true
        }
    }

    override fun downloadModel(
        modelUrl: String,
        fileName: String,
        onProgress: (downloadedBytes: Double, totalBytes: Double) -> Unit
    ): Promise<String> {
        return Promise<String>().apply {
            modelManager.downloadModel(
                modelUrl,
                fileName,
                "",
                object : ModelManager.DownloadCallback {
                    override fun onProgress(downloadedBytes: Long, totalBytes: Long) {
                        onProgress(downloadedBytes.toDouble(), totalBytes.toDouble())
                    }

                    override fun onComplete(modelFile: File) {
                        Log.i(tag, "Downloaded model to ${modelFile.absolutePath}")
                        resolve(modelFile.absolutePath)
                    }

                    override fun onError(error: String) {
                        reject(RuntimeException(error))
                    }
                }
            )
        }
    }

    override fun setHuggingFaceToken(token: String): Promise<Boolean> {
        return Promise.parallel {
            modelManager.setHuggingFaceToken(token)
            true
        }
    }
}
