import { NitroModules } from 'react-native-nitro-modules';
import type { Llm } from './Llm.nitro';

export type { Llm };
export { useLLM } from './useLLM';

export interface GenerateOptions {
  maxTokens?: number;
}

export interface DownloadProgress {
  downloadedBytes: number;
  totalBytes: number;
}

const LlmHybridObject = NitroModules.createHybridObject<Llm>('Llm');

/**
 * Load a GGUF model from the local filesystem.
 */
export async function loadModel(modelPath: string): Promise<boolean> {
  return LlmHybridObject.loadModel(modelPath);
}

/**
 * Generate text from a prompt.
 * `onToken` is called for each streamed token.
 */
export async function generate(
  prompt: string,
  options: GenerateOptions = {},
  onToken?: (token: string) => void
): Promise<string> {
  const maxTokens = options.maxTokens ?? 2048;
  return LlmHybridObject.generate(prompt, maxTokens, (token: string) => {
    onToken?.(token);
  });
}

/**
 * Cancel an ongoing generation.
 */
export async function cancelGeneration(): Promise<boolean> {
  return LlmHybridObject.cancelGeneration();
}

/**
 * Unload the currently loaded model and free native resources.
 */
export async function unloadModel(): Promise<boolean> {
  return LlmHybridObject.unloadModel();
}

/**
 * Download a GGUF model from a remote URL.
 * `onProgress` is called with download progress.
 * Returns the absolute local path of the downloaded model.
 */
export async function downloadModel(
  modelUrl: string,
  fileName: string,
  onProgress?: (progress: DownloadProgress) => void
): Promise<string> {
  return LlmHybridObject.downloadModel(
    modelUrl,
    fileName,
    (downloadedBytes: number, totalBytes: number) => {
      onProgress?.({ downloadedBytes, totalBytes });
    }
  );
}

/**
 * Set a HuggingFace API token for downloading gated models.
 */
export async function setHuggingFaceToken(token: string): Promise<boolean> {
  return LlmHybridObject.setHuggingFaceToken(token);
}
