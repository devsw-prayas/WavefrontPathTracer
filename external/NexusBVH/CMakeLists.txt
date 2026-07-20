cmake_minimum_required(VERSION 3.20)
project(NexusBVH LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

file(GLOB_RECURSE NEXUS_HEADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Public/*.h")
file(GLOB_RECURSE NEXUS_SRC     CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Private/*.cpp"
                                                   "${CMAKE_CURRENT_SOURCE_DIR}/Private/*.cu")

add_library(NexusBVH STATIC ${NEXUS_HEADERS} ${NEXUS_SRC})

target_include_directories(NexusBVH PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/Public
)

set_target_properties(NexusBVH PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

target_compile_options(NexusBVH PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        -Xcompiler "/Zc:preprocessor"
    >
)