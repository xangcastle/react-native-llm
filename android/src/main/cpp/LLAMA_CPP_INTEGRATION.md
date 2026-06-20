# Integrating real llama.cpp sources

This project can be built in two modes:

1. **Stub mode (default)** — `android/src/main/cpp/stub/llama.h` and `llama.cpp` provide
   a minimal implementation of the llama.cpp public API. The library compiles and the
   bindings work, but inference returns a fixed placeholder string.

2. **Real inference mode** — Place a checkout of `llama.cpp` in
   `android/src/main/cpp/llama.cpp` and the CMake build will switch to compiling the
   actual sources.

## Quick integration steps

1. Add llama.cpp as a git submodule (recommended):

   ```bash
   cd android/src/main/cpp
   git submodule add https://github.com/ggml-org/llama.cpp.git
   cd llama.cpp
   git checkout b4527   # or any recent stable tag
   cd -
   git submodule update --init --recursive
   ```

2. Re-run CMake / sync Gradle. The build will detect `llama.cpp/src/llama.cpp` and
   use the real sources instead of the stub.

3. The stub files in `android/src/main/cpp/stub/` are then unused; you may delete them
   once you have verified the real build.

## What the CMakeLists does

- If `android/src/main/cpp/llama.cpp/src/llama.cpp` exists, it globs in the llama.cpp
  source files and sets the required include paths and compile definitions
  (`GGML_USE_CPU`, `GGML_USE_LLAMAFILE`).
- Otherwise it compiles `stub/llama.cpp`.

## Notes for production

- The real llama.cpp build may require additional CPU backend sources for your target
  ABI (e.g. ARM NEON, x86). The current `file(GLOB ...)` in CMakeLists.txt is a
  starting point; inspect the upstream `CMakeLists.txt` in llama.cpp for the exact
  sources needed for your configuration.
- For GPU acceleration (OpenCL, Vulkan, Metal on iOS) additional definitions and
  sources are required.
- The Java/Kotlin code in `LlamaEngine.kt` already forwards a `modelPath` directly to
  llama.cpp, so no JVM heap copying is performed for large models.
