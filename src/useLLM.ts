import { useCallback, useEffect, useState } from 'react';
import * as LLM from './index';

export type LlmStatus =
  | 'idle'
  | 'loading'
  | 'ready'
  | 'generating'
  | 'downloading'
  | 'error';

export interface UseLLMReturn {
  status: LlmStatus;
  response: string;
  error: string | null;
  loadModel: (modelPath: string) => Promise<void>;
  generate: (prompt: string, maxTokens?: number) => Promise<string>;
  cancelGeneration: () => Promise<void>;
  unloadModel: () => Promise<void>;
  downloadModel: (
    modelUrl: string,
    fileName: string,
    onProgress?: (downloadedBytes: number, totalBytes: number) => void
  ) => Promise<string>;
  setHuggingFaceToken: (token: string) => Promise<void>;
}

/**
 * React hook for managing an LLM instance.
 * Handles status, streaming response accumulation, and error reporting.
 */
export function useLLM(): UseLLMReturn {
  const [status, setStatus] = useState<LlmStatus>('idle');
  const [response, setResponse] = useState('');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      LLM.unloadModel().catch(() => {
        // Ignore cleanup errors
      });
    };
  }, []);

  const loadModel = useCallback(async (modelPath: string) => {
    setStatus('loading');
    setError(null);
    try {
      await LLM.loadModel(modelPath);
      setStatus('ready');
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      setError(message);
      setStatus('error');
    }
  }, []);

  const generate = useCallback(
    async (prompt: string, maxTokens?: number): Promise<string> => {
      setStatus('generating');
      setResponse('');
      setError(null);
      try {
        const fullResponse = await LLM.generate(
          prompt,
          { maxTokens },
          (token) => {
            setResponse((prev) => prev + token);
          }
        );
        setStatus('ready');
        return fullResponse;
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e);
        setError(message);
        setStatus('error');
        throw e;
      }
    },
    []
  );

  const cancel = useCallback(async () => {
    try {
      await LLM.cancelGeneration();
      setStatus('ready');
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      setError(message);
      setStatus('error');
    }
  }, []);

  const unload = useCallback(async () => {
    try {
      await LLM.unloadModel();
      setStatus('idle');
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      setError(message);
      setStatus('error');
    }
  }, []);

  const download = useCallback(
    async (
      modelUrl: string,
      fileName: string,
      onProgress?: (downloadedBytes: number, totalBytes: number) => void
    ): Promise<string> => {
      setStatus('downloading');
      setError(null);
      try {
        const path = await LLM.downloadModel(modelUrl, fileName, (progress) => {
          onProgress?.(progress.downloadedBytes, progress.totalBytes);
        });
        setStatus('idle');
        return path;
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e);
        setError(message);
        setStatus('error');
        throw e;
      }
    },
    []
  );

  const setToken = useCallback(async (token: string) => {
    setError(null);
    try {
      await LLM.setHuggingFaceToken(token);
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      setError(message);
      setStatus('error');
    }
  }, []);

  return {
    status,
    response,
    error,
    loadModel,
    generate,
    cancelGeneration: cancel,
    unloadModel: unload,
    downloadModel: download,
    setHuggingFaceToken: setToken,
  };
}
