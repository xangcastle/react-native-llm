import Foundation
import NitroModules

/**
 * iOS stub implementation of the Llm HybridObject.
 *
 * The primary target for this module is Android, where llama.cpp is integrated
 * via JNI. The iOS class exists so the library compiles and links on both
 * platforms; inference operations throw a descriptive error until a real
 * llama.cpp/Swift integration is added.
 */
class Llm: HybridLlmSpec {
    var hybridContext = margelo.nitro.HybridContext()

    var memorySize: Int {
        return 0
    }

    func loadModel(modelPath: String) throws -> Promise<Bool> {
        return Promise.rejected(LlmError.notImplemented("loadModel"))
    }

    func generate(prompt: String, maxTokens: Double, onToken: @escaping (_ token: String) -> Void) throws -> Promise<String> {
        return Promise.rejected(LlmError.notImplemented("generate"))
    }

    func cancelGeneration() throws -> Promise<Bool> {
        return Promise.resolved(false)
    }

    func unloadModel() throws -> Promise<Bool> {
        return Promise.resolved(true)
    }

    func downloadModel(modelUrl: String, fileName: String, onProgress: @escaping (_ downloadedBytes: Double, _ totalBytes: Double) -> Void) throws -> Promise<String> {
        return Promise.rejected(LlmError.notImplemented("downloadModel"))
    }

    func setHuggingFaceToken(token: String) throws -> Promise<Bool> {
        return Promise.resolved(true)
    }

    private enum LlmError: Error {
        case notImplemented(String)
    }
}
