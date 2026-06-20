project(llm)
cmake_minimum_required(VERSION 3.9.0)

set(PACKAGE_NAME llm)
set(CMAKE_VERBOSE_MAKEFILE ON)
set(CMAKE_CXX_STANDARD 20)

# Path where a real llama.cpp source tree can be placed.
# For example:
#   git submodule add https://github.com/ggml-org/llama.git android/src/main/cpp/llama.cpp
set(LLAMA_CPP_DIR "${CMAKE_SOURCE_DIR}/src/main/cpp/llama.cpp")

# Source files common to both stub and real builds.
set(SOURCES
    src/main/cpp/cpp-adapter.cpp
    src/main/cpp/context.cpp
    src/main/cpp/llama_jni.cpp
)

if (EXISTS "${LLAMA_CPP_DIR}/src/llama.cpp")
    message(STATUS "Real llama.cpp found at ${LLAMA_CPP_DIR}. Building full inference.")

    # Add llama.cpp sources. This list is a starting point for CPU-only builds.
    # You will likely need to extend it with ggml CPU backends for your targets.
    file(GLOB LLAMA_SOURCES
        "${LLAMA_CPP_DIR}/src/*.cpp"
        "${LLAMA_CPP_DIR}/src/*.c"
        "${LLAMA_CPP_DIR}/ggml/src/*.cpp"
        "${LLAMA_CPP_DIR}/ggml/src/*.c"
        "${LLAMA_CPP_DIR}/ggml/src/ggml-cpu/*.cpp"
        "${LLAMA_CPP_DIR}/ggml/src/ggml-cpu/*.c"
        "${LLAMA_CPP_DIR}/ggml/src/ggml-cpu/**/*.cpp"
        "${LLAMA_CPP_DIR}/ggml/src/ggml-cpu/**/*.c"
    )

    list(APPEND SOURCES ${LLAMA_SOURCES})

    add_library(${PACKAGE_NAME} SHARED ${SOURCES})

    target_include_directories(${PACKAGE_NAME} PRIVATE
        "src/main/cpp"
        "../cpp"
        "${LLAMA_CPP_DIR}/include"
        "${LLAMA_CPP_DIR}/src"
        "${LLAMA_CPP_DIR}/common"
        "${LLAMA_CPP_DIR}/ggml/include"
        "${LLAMA_CPP_DIR}/ggml/src"
        "${LLAMA_CPP_DIR}/ggml/src/ggml-cpu"
    )

    target_compile_definitions(${PACKAGE_NAME} PRIVATE
        GGML_USE_CPU
        GGML_USE_LLAMAFILE
    )
else()
    message(STATUS "No real llama.cpp found. Building with STUB inference.")
    list(APPEND SOURCES src/main/cpp/stub/llama.cpp)

    add_library(${PACKAGE_NAME} SHARED ${SOURCES})

    target_include_directories(${PACKAGE_NAME} PRIVATE
        "src/main/cpp"
        "src/main/cpp/stub"
        "../cpp"
    )

    target_compile_definitions(${PACKAGE_NAME} PRIVATE LLAMA_CPP_STUB)
endif()

# Add Nitrogen specs :)
include(${CMAKE_SOURCE_DIR}/../nitrogen/generated/android/llm+autolinking.cmake)

find_library(LOG_LIB log)

# Link all libraries together
target_link_libraries(
        ${PACKAGE_NAME}
        ${LOG_LIB}
        android # <-- Android core
)
