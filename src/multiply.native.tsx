import { NitroModules } from 'react-native-nitro-modules';
import type { Llm } from './Llm.nitro';

const LlmHybridObject =
  NitroModules.createHybridObject<Llm>('Llm');

export function multiply(a: number, b: number): number {
  return LlmHybridObject.multiply(a, b);
}
