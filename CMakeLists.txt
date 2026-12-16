cmake_minimum_required(VERSION 3.14)
project(parallel_bpe_tokenizer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
FetchContent_MakeAvailable(json)

find_package(Threads REQUIRED)
find_library(PCRE2_LIB pcre2-8 REQUIRED)

add_executable(parallel_bpe_tokenizer
    src/main.cpp
    src/tokenizer_assets.cpp
    src/byte_encoder.cpp
    src/bpe.cpp
    src/thread_pool.cpp
)

target_include_directories(parallel_bpe_tokenizer PRIVATE include)
target_link_libraries(parallel_bpe_tokenizer PRIVATE nlohmann_json::nlohmann_json ${PCRE2_LIB} Threads::Threads)
