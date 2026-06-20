import { useState } from 'react';
import {
  View,
  Text,
  TextInput,
  Button,
  ScrollView,
  ActivityIndicator,
  StyleSheet,
  KeyboardAvoidingView,
  Platform,
} from 'react-native';
import { useLLM } from 'react-native-llm';

// Example: download a small open-access model, then load it from the cache.
// Replace with your own model URL / local path in production.
const MODEL_URL =
  'https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf';
const MODEL_FILE_NAME = 'tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf';

export default function App() {
  const {
    status,
    response,
    error,
    loadModel,
    generate,
    cancelGeneration,
    downloadModel,
  } = useLLM();
  const [prompt, setPrompt] = useState('');
  const [history, setHistory] = useState<
    { role: 'user' | 'assistant'; text: string }[]
  >([]);
  const [downloadProgress, setDownloadProgress] = useState('');

  const isBusy =
    status === 'loading' || status === 'downloading' || status === 'generating';

  const handleSend = async () => {
    const message = prompt.trim();
    if (!message || isBusy) return;

    setPrompt('');
    setHistory((prev) => [...prev, { role: 'user', text: message }]);

    try {
      if (status === 'idle') {
        setDownloadProgress('Downloading model…');
        const modelPath = await downloadModel(
          MODEL_URL,
          MODEL_FILE_NAME,
          (downloaded: number, total: number) => {
            const pct =
              total > 0 ? ((downloaded / total) * 100).toFixed(1) : '0';
            setDownloadProgress(`Downloading model… ${pct}%`);
          }
        );
        setDownloadProgress('Loading model…');
        await loadModel(modelPath);
      }

      setHistory((prev) => [...prev, { role: 'assistant', text: '' }]);
      const fullResponse = await generate(message, 256);

      setHistory((prev) => {
        const next = [...prev];
        next[next.length - 1] = { role: 'assistant', text: fullResponse };
        return next;
      });
    } catch {
      // Errors are already surfaced via `error` from the hook.
    }
  };

  return (
    <KeyboardAvoidingView
      style={styles.container}
      behavior={Platform.OS === 'ios' ? 'padding' : undefined}
    >
      <Text style={styles.title}>react-native-llm</Text>

      {(status === 'downloading' || status === 'loading') && (
        <View style={styles.row}>
          <ActivityIndicator size="small" />
          <Text style={styles.status}>{downloadProgress}</Text>
        </View>
      )}

      {error && <Text style={styles.error}>Error: {error}</Text>}

      <ScrollView style={styles.chat}>
        {history.map((entry, index) => (
          <View
            key={index}
            style={[
              styles.bubble,
              entry.role === 'user'
                ? styles.userBubble
                : styles.assistantBubble,
            ]}
          >
            <Text style={styles.bubbleText}>
              {entry.role === 'user' ? 'You: ' : 'Assistant: '}
              {entry.text}
            </Text>
          </View>
        ))}
        {status === 'generating' && (
          <View style={[styles.bubble, styles.assistantBubble]}>
            <Text style={styles.bubbleText}>Assistant: {response}_</Text>
          </View>
        )}
      </ScrollView>

      <View style={styles.inputRow}>
        <TextInput
          style={styles.input}
          value={prompt}
          onChangeText={setPrompt}
          placeholder="Type a message…"
          editable={!isBusy}
          multiline
        />
        {status === 'generating' ? (
          <Button title="Cancel" onPress={cancelGeneration} color="#ff4444" />
        ) : (
          <Button
            title="Send"
            onPress={handleSend}
            disabled={!prompt.trim() || isBusy}
          />
        )}
      </View>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    paddingTop: 48,
    backgroundColor: '#f5f5f5',
  },
  title: {
    fontSize: 20,
    fontWeight: 'bold',
    textAlign: 'center',
    marginVertical: 12,
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 8,
  },
  status: {
    marginLeft: 8,
    fontSize: 14,
    color: '#555',
  },
  error: {
    color: '#d32f2f',
    textAlign: 'center',
    marginHorizontal: 16,
    marginBottom: 8,
  },
  chat: {
    flex: 1,
    paddingHorizontal: 16,
  },
  bubble: {
    borderRadius: 12,
    padding: 10,
    marginVertical: 6,
    maxWidth: '85%',
  },
  userBubble: {
    alignSelf: 'flex-end',
    backgroundColor: '#dcf8c6',
  },
  assistantBubble: {
    alignSelf: 'flex-start',
    backgroundColor: '#fff',
    borderWidth: 1,
    borderColor: '#ddd',
  },
  bubbleText: {
    fontSize: 15,
  },
  inputRow: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 12,
    backgroundColor: '#fff',
    borderTopWidth: 1,
    borderTopColor: '#ddd',
  },
  input: {
    flex: 1,
    borderWidth: 1,
    borderColor: '#ccc',
    borderRadius: 8,
    paddingHorizontal: 12,
    paddingVertical: 8,
    marginRight: 8,
    maxHeight: 100,
  },
});
