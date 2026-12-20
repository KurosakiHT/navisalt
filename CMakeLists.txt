cmake_minimum_required(VERSION 3.20)
project(navisalt LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

set(NAVISALT_MARCH "znver3" CACHE STRING "CPU architecture passed to -march")
set(NAVISALT_GPU_ARCH "gfx1031" CACHE STRING "AMD GPU offload architecture for ROCm/HIP")
set(NAVISALT_WARN_FLAGS -Wall -Wextra -Wpedantic)
set(NAVISALT_CPU_FLAGS -O3 "-march=${NAVISALT_MARCH}" ${NAVISALT_WARN_FLAGS})

find_program(NAVISALT_HIPCC hipcc PATHS /opt/rocm/bin)

# Core static library
add_library(navisalt_core STATIC
    src/core/plugin_registry.cpp
    src/core/hardware_probe.cpp
    src/core/gguf_reader.cpp
    src/core/calibrator.cpp
    src/core/preset_config.cpp
)
target_include_directories(navisalt_core PUBLIC include)
target_compile_options(navisalt_core PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(navisalt_core PUBLIC ${CMAKE_DL_LIBS} pthread)

# Shared backend plugins
set(NAVISALT_PLUGIN_DIR "${CMAKE_BINARY_DIR}/plugins")

add_library(navisalt_backend_avx2 SHARED
    plugins/backend_avx2/backend_avx2.cpp
)
target_include_directories(navisalt_backend_avx2 PRIVATE include plugins/backend_avx2)
target_compile_options(navisalt_backend_avx2 PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(navisalt_backend_avx2 PRIVATE OpenMP::OpenMP_CXX)
set_target_properties(navisalt_backend_avx2 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${NAVISALT_PLUGIN_DIR}"
    PREFIX "lib"
)

add_library(navisalt_backend_rdna2_vk SHARED
    plugins/backend_rdna2_vk/backend_rdna2_vk.cpp
)
target_include_directories(navisalt_backend_rdna2_vk PRIVATE include)
target_compile_options(navisalt_backend_rdna2_vk PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(navisalt_backend_rdna2_vk PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(navisalt_backend_rdna2_vk PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${NAVISALT_PLUGIN_DIR}"
    PREFIX "lib"
)

if(NAVISALT_HIPCC)
    message(STATUS "Found ROCm hipcc: ${NAVISALT_HIPCC} (GPU arch: ${NAVISALT_GPU_ARCH})")
    set(NAVISALT_HIP_PLUGIN_SRC "${CMAKE_SOURCE_DIR}/plugins/backend_rdna2_hip/backend_rdna2_hip.hip")
    set(NAVISALT_HIP_PLUGIN_OUT "${NAVISALT_PLUGIN_DIR}/libnavisalt_backend_rdna2_hip.so")
    add_custom_command(
        OUTPUT "${NAVISALT_HIP_PLUGIN_OUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${NAVISALT_PLUGIN_DIR}"
        COMMAND "${NAVISALT_HIPCC}"
            "--offload-arch=${NAVISALT_GPU_ARCH}"
            -O3 -fPIC -shared -std=c++20
            -Wall -Wextra
            "-I${CMAKE_SOURCE_DIR}/include"
            -Wl,-rpath,/opt/rocm/lib
            "${NAVISALT_HIP_PLUGIN_SRC}"
            -o "${NAVISALT_HIP_PLUGIN_OUT}"
        DEPENDS "${NAVISALT_HIP_PLUGIN_SRC}" "${CMAKE_SOURCE_DIR}/include/navisalt/plugin_abi.h"
        COMMENT "Building ROCm/HIP backend plugin libnavisalt_backend_rdna2_hip.so (${NAVISALT_GPU_ARCH})"
        VERBATIM
    )
    add_custom_target(navisalt_backend_rdna2_hip ALL DEPENDS "${NAVISALT_HIP_PLUGIN_OUT}")
else()
    message(STATUS "ROCm hipcc not found; skipping libnavisalt_backend_rdna2_hip.so")
endif()

# CLI executable
find_library(NAVISALT_NCURSES_LIB NAMES ncursesw ncurses)
find_path(NAVISALT_NCURSES_INC NAMES ncurses.h)

add_executable(navisalt
    tools/navisalt_cli.cpp
    tools/navisalt_tui.cpp
)
target_compile_options(navisalt PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(navisalt PRIVATE navisalt_core OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)
if(NAVISALT_NCURSES_LIB AND NAVISALT_NCURSES_INC)
    message(STATUS "Found ncurses: ${NAVISALT_NCURSES_LIB}")
    target_include_directories(navisalt PRIVATE "${NAVISALT_NCURSES_INC}")
    target_link_libraries(navisalt PRIVATE "${NAVISALT_NCURSES_LIB}")
    target_compile_definitions(navisalt PRIVATE NAVISALT_HAS_NCURSES=1)
else()
    message(STATUS "ncurses not found; 'navisalt tui' will be disabled")
endif()

# Tests
enable_testing()
add_subdirectory(plugins/model_qwen4)

add_executable(test_plugin_abi tests/test_plugin_abi.cpp)
target_compile_options(test_plugin_abi PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_plugin_abi PRIVATE navisalt_core OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)
target_compile_definitions(test_plugin_abi PRIVATE NAVISALT_PLUGIN_DIR="${NAVISALT_PLUGIN_DIR}")
add_test(NAME test_plugin_abi COMMAND test_plugin_abi)

add_executable(test_gguf_reader tests/test_gguf_reader.cpp)
target_compile_options(test_gguf_reader PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_gguf_reader PRIVATE navisalt_core)
add_test(NAME test_gguf_reader COMMAND test_gguf_reader)

add_executable(test_hardware_profile tests/test_hardware_profile.cpp)
target_compile_options(test_hardware_profile PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_hardware_profile PRIVATE navisalt_core)
add_test(NAME test_hardware_profile COMMAND test_hardware_profile)

add_executable(test_preset_config tests/test_preset_config.cpp)
target_compile_options(test_preset_config PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_preset_config PRIVATE navisalt_core)
add_test(NAME test_preset_config COMMAND test_preset_config)

add_executable(test_rdna2_vk_backend tests/test_rdna2_vk_backend.cpp)
target_compile_options(test_rdna2_vk_backend PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_rdna2_vk_backend PRIVATE navisalt_core OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)
target_compile_definitions(test_rdna2_vk_backend PRIVATE NAVISALT_PLUGIN_DIR="${NAVISALT_PLUGIN_DIR}")
add_test(NAME test_rdna2_vk_backend COMMAND test_rdna2_vk_backend)

if(NAVISALT_HIPCC)
    add_executable(test_rdna2_hip_backend tests/test_rdna2_hip_backend.cpp)
    target_compile_options(test_rdna2_hip_backend PRIVATE ${NAVISALT_CPU_FLAGS})
    target_link_libraries(test_rdna2_hip_backend PRIVATE navisalt_core OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)
    target_compile_definitions(test_rdna2_hip_backend PRIVATE NAVISALT_PLUGIN_DIR="${NAVISALT_PLUGIN_DIR}")
    add_dependencies(test_rdna2_hip_backend navisalt_backend_rdna2_hip navisalt_backend_avx2)
    add_test(NAME test_rdna2_hip_backend COMMAND test_rdna2_hip_backend)
endif()
add_subdirectory(plugins/quant_gguf)
add_subdirectory(plugins/model_qwen4_hip)
add_subdirectory(plugins/runtime_moe)
add_subdirectory(plugins/speculation)
add_subdirectory(plugins/hip_fused)
add_subdirectory(plugins/serving)
add_subdirectory(plugins/http_server)
add_subdirectory(plugins/qwen4_engine)
add_subdirectory(plugins/qwen4_weights)
add_subdirectory(plugins/quant_a2_avx2)

target_link_libraries(navisalt PRIVATE navisalt_serving navisalt_http_server)

add_executable(test_cli_serve tests/test_cli_serve.cpp)
target_compile_options(test_cli_serve PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_cli_serve PRIVATE navisalt_core pthread)
target_compile_definitions(test_cli_serve PRIVATE NAVISALT_BIN="$<TARGET_FILE:navisalt>")
add_test(NAME test_cli_serve COMMAND test_cli_serve)
add_subdirectory(plugins/hip_a2)
add_subdirectory(plugins/hip_mtp)
add_subdirectory(plugins/qwen4_real)

if(NAVISALT_HIPCC)
    target_link_libraries(navisalt PRIVATE navisalt_qwen4_real)
    target_compile_definitions(navisalt PRIVATE NAVISALT_HAS_QWEN4_REAL=1)
    target_include_directories(navisalt PRIVATE plugins/qwen4_real)
endif()
