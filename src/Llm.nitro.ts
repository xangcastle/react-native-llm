import type { HybridObject } from 'react-native-nitro-modules';

export interface Llm extends HybridObject<{
  ios: 'swift';
  android: 'kotlin';
}> {
  /**
   * Load a GGUF model from the given absolute path.
   * Returns `true` if the model was loaded successfully.
   */
  loadModel(modelPath: string): Promise<boolean>;

  /**
   * Generate text from a prompt.
   * `onToken` is called for every streamed token.
   * Resolves with the full generated text when finished.
   */
  generate(
    prompt: string,
    maxTokens: number,
    onToken: (token: string) => void
  ): Promise<string>;

  /**
   * Cancel an ongoing generation.
   */
  cancelGeneration(): Promise<boolean>;

  /**
   * Unload the currently loaded model and free native resources.
   */
  unloadModel(): Promise<boolean>;

  /**
   * Download a GGUF model from a remote URL.
   * `onProgress` receives the downloaded bytes and total bytes.
   * Resolves with the absolute local path of the downloaded file.
   */
  downloadModel(
    modelUrl: string,
    fileName: string,
    onProgress: (downloadedBytes: number, totalBytes: number) => void
  ): Promise<string>;

  /**
   * Set a HuggingFace API token. Required for gated models.
   */
  setHuggingFaceToken(token: string): Promise<boolean>;
}
