package com.margelo.nitro.llm

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.security.NoSuchAlgorithmException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Handles downloading and caching of GGUF models.
 *
 * Features:
 * - Resumable downloads
 * - SHA256 verification (when a checksum is provided)
 * - Progress callbacks
 * - Configurable HuggingFace token (no hardcoded credentials)
 */
class ModelManager(context: Context) {

    interface DownloadCallback {
        fun onProgress(downloadedBytes: Long, totalBytes: Long)
        fun onComplete(modelFile: File)
        fun onError(error: String)
    }

    data class ModelInfo(
        val name: String,
        val url: String,
        val sha256: String = "",
        val sizeBytes: Long = 0,
        val description: String = ""
    )

    private val context: Context = context.applicationContext
    private val executor: ExecutorService = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private var currentDownload: DownloadTask? = null
    private var huggingFaceToken: String? = null

    /**
     * Set HuggingFace API token for downloading gated models.
     * Get your token from: https://huggingface.co/settings/tokens
     */
    fun setHuggingFaceToken(token: String) {
        this.huggingFaceToken = token
    }

    /**
     * Get the directory where models are stored.
     */
    val modelsDir: File
        get() {
            val dir = File(context.filesDir, "models")
            if (!dir.exists()) {
                dir.mkdirs()
            }
            return dir
        }

    /**
     * Get the file path for a model name.
     */
    fun getModelFile(modelName: String): File {
        return File(modelsDir, modelName)
    }

    /**
     * Check if a model is already downloaded.
     */
    @JvmOverloads
    fun isModelAvailable(modelName: String = ""): Boolean {
        val modelFile = getModelFile(modelName)
        return modelFile.exists() && modelFile.length() > 0
    }

    /**
     * Check if a model is already downloaded and verified.
     */
    fun isModelAvailable(model: ModelInfo): Boolean {
        val modelFile = getModelFile(model.name)
        if (!modelFile.exists()) return false

        if (model.sha256.isNotEmpty()) {
            val actualSha = calculateSHA256(modelFile)
            return model.sha256.equals(actualSha, ignoreCase = true)
        }

        return modelFile.length() > 0
    }

    /**
     * Download a model by its metadata.
     */
    fun downloadModel(model: ModelInfo, callback: DownloadCallback) {
        downloadModel(model.url, model.name, model.sha256, callback)
    }

    /**
     * Download a model from a URL to the given local file name.
     */
    fun downloadModel(
        modelUrl: String,
        fileName: String,
        sha256: String = "",
        callback: DownloadCallback
    ) {
        if (currentDownload != null) {
            callback.onError("Another download is in progress")
            return
        }

        val task = DownloadTask(modelUrl, fileName, sha256, callback)
        currentDownload = task
        executor.execute(task)
    }

    /**
     * Cancel the current download.
     */
    fun cancelDownload() {
        currentDownload?.cancel()
        currentDownload = null
    }

    /**
     * Calculate SHA256 of a file.
     */
    fun calculateSHA256(file: File): String? {
        return try {
            val digest = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { input ->
                val buffer = ByteArray(BUFFER_SIZE)
                var count: Int
                while (input.read(buffer).also { count = it } != -1) {
                    digest.update(buffer, 0, count)
                }
            }
            digest.digest().joinToString("") { "%02x".format(it) }
        } catch (e: NoSuchAlgorithmException) {
            Log.e(TAG, "Failed to calculate SHA256", e)
            null
        } catch (e: IOException) {
            Log.e(TAG, "Failed to calculate SHA256", e)
            null
        }
    }

    /**
     * Delete a model from cache.
     */
    fun deleteModel(modelName: String): Boolean {
        return getModelFile(modelName).delete()
    }

    /**
     * Get total size of all cached models.
     */
    val cacheSize: Long
        get() {
            return modelsDir.listFiles()?.sumOf { it.length() } ?: 0
        }

    /**
     * Clear all cached models.
     */
    fun clearCache() {
        modelsDir.listFiles()?.forEach { it.delete() }
    }

    private inner class DownloadTask(
        private val modelUrl: String,
        private val fileName: String,
        private val sha256: String,
        private val callback: DownloadCallback
    ) : Runnable {

        @Volatile
        private var cancelled = false

        fun cancel() {
            cancelled = true
        }

        override fun run() {
            val modelFile = getModelFile(fileName)
            val tempFile = File(modelFile.parentFile, "$fileName.tmp")

            try {
                val existingSize = if (tempFile.exists()) tempFile.length() else 0

                val url = URL(modelUrl)
                val connection = url.openConnection() as HttpURLConnection
                connection.connectTimeout = CONNECT_TIMEOUT
                connection.readTimeout = READ_TIMEOUT
                connection.setRequestProperty("User-Agent", "react-native-llm/1.0")

                // Add HuggingFace token if set (required for gated models)
                val token = huggingFaceToken
                if (!token.isNullOrEmpty()) {
                    connection.setRequestProperty("Authorization", "Bearer $token")
                }

                // Resume support
                if (existingSize > 0) {
                    connection.setRequestProperty("Range", "bytes=$existingSize-")
                    Log.i(TAG, "Resuming download from $existingSize")
                }

                val responseCode = connection.responseCode
                if (responseCode != HttpURLConnection.HTTP_OK &&
                    responseCode != HttpURLConnection.HTTP_PARTIAL
                ) {
                    throw IOException("HTTP $responseCode")
                }

                val totalBytes = existingSize + connection.contentLengthLong

                connection.inputStream.use { inputStream ->
                    BufferedInputStream(inputStream).use { input ->
                        FileOutputStream(tempFile, existingSize > 0).use { output ->
                            val buffer = ByteArray(BUFFER_SIZE)
                            var downloadedBytes = existingSize
                            var count: Int

                            while (input.read(buffer).also { count = it } != -1) {
                                if (cancelled) {
                                    mainHandler.post { callback.onError("Download cancelled") }
                                    return
                                }

                                output.write(buffer, 0, count)
                                downloadedBytes += count

                                mainHandler.post {
                                    callback.onProgress(downloadedBytes, totalBytes)
                                }
                            }
                        }
                    }
                }

                // Rename temp file to final name
                if (!tempFile.renameTo(modelFile)) {
                    throw IOException("Failed to rename temp file")
                }

                // Verify SHA256 if provided
                if (sha256.isNotEmpty()) {
                    mainHandler.post { callback.onProgress(-1, -1) }
                    val actualSha = calculateSHA256(modelFile)
                    if (actualSha == null || !sha256.equals(actualSha, ignoreCase = true)) {
                        modelFile.delete()
                        mainHandler.post { callback.onError("SHA256 verification failed") }
                        return
                    }
                }

                mainHandler.post { callback.onComplete(modelFile) }

            } catch (e: Exception) {
                Log.e(TAG, "Download failed", e)
                mainHandler.post { callback.onError("Download failed: ${e.message}") }
            } finally {
                currentDownload = null
            }
        }
    }

    companion object {
        private const val TAG = "ModelManager"
        private const val BUFFER_SIZE = 8192
        private const val CONNECT_TIMEOUT = 30000
        private const val READ_TIMEOUT = 30000

        /**
         * Predefined open-access models for convenience.
         */
        val TINYLLAMA_1B_Q4 = ModelInfo(
            "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            "",
            650_000_000L,
            "TinyLlama 1.1B Chat (Q4_K_M) - Open access"
        )

        val PHI2_Q4 = ModelInfo(
            "phi-2.Q4_K_M.gguf",
            "https://huggingface.co/TheBloke/phi-2-GGUF/resolve/main/phi-2.Q4_K_M.gguf",
            "",
            1_800_000_000L,
            "Microsoft Phi-2 (Q4_K_M) - Open access"
        )

        val GEMMA_2B_Q4 = ModelInfo(
            "gemma-2-2b-it-Q4_K_M.gguf",
            "https://huggingface.co/lmstudio-community/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it-Q4_K_M.gguf",
            "",
            1_500_000_000L,
            "Google Gemma 2B Instruct (Q4_K_M, ~1.5GB) - Open access"
        )

        val AVAILABLE_MODELS = arrayOf(GEMMA_2B_Q4, TINYLLAMA_1B_Q4, PHI2_Q4)

        /**
         * Format bytes to human readable string.
         */
        fun formatBytes(bytes: Long): String {
            return when {
                bytes < 1024 -> "$bytes B"
                bytes < 1024 * 1024 -> "%.1f KB".format(bytes / 1024.0)
                bytes < 1024 * 1024 * 1024 -> "%.1f MB".format(bytes / (1024.0 * 1024))
                else -> "%.2f GB".format(bytes / (1024.0 * 1024 * 1024))
            }
        }
    }
}
