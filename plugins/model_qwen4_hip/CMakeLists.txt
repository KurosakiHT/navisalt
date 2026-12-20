if(NOT NAVISALT_HIPCC)
    return()
endif()

set(model_src "${CMAKE_CURRENT_SOURCE_DIR}/model_qwen4_hip.hip")
set(model_so "${NAVISALT_PLUGIN_DIR}/libnavisalt_model_qwen4_hip.so")
add_custom_command(
    OUTPUT "${model_so}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${NAVISALT_PLUGIN_DIR}"
    COMMAND "${NAVISALT_HIPCC}" "--offload-arch=${NAVISALT_GPU_ARCH}"
        -O3 -fPIC -shared -std=c++20 -Wall -Wextra "-I${CMAKE_SOURCE_DIR}/include"
        -Wl,-rpath,/opt/rocm/lib "${model_src}" -o "${model_so}"
    DEPENDS "${model_src}" "${CMAKE_SOURCE_DIR}/include/navisalt/plugin_abi.h"
    VERBATIM
)
add_custom_target(navisalt_model_qwen4_hip ALL DEPENDS "${model_so}")

add_executable(test_qwen4_hip_kernels "${CMAKE_SOURCE_DIR}/tests/test_qwen4_hip_kernels.cpp")
set_target_properties(test_qwen4_hip_kernels PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_options(test_qwen4_hip_kernels PRIVATE ${NAVISALT_CPU_FLAGS})
target_compile_definitions(test_qwen4_hip_kernels PRIVATE NAVISALT_PLUGIN_DIR="${NAVISALT_PLUGIN_DIR}")
target_link_libraries(test_qwen4_hip_kernels PRIVATE navisalt_core OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)
add_dependencies(test_qwen4_hip_kernels navisalt_model_qwen4_hip)
add_test(NAME test_qwen4_hip_kernels COMMAND test_qwen4_hip_kernels)
