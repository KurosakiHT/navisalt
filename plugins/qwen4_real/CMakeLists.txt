if(NAVISALT_HIPCC)
    add_library(navisalt_qwen4_real STATIC qwen4_real_runtime.cpp)
    target_include_directories(navisalt_qwen4_real PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(navisalt_qwen4_real SYSTEM PRIVATE /opt/rocm/include)
    target_include_directories(navisalt_qwen4_real PRIVATE "${CMAKE_SOURCE_DIR}/plugins/hip_mtp")
    target_compile_definitions(navisalt_qwen4_real PRIVATE __HIP_PLATFORM_AMD__)
    target_compile_options(navisalt_qwen4_real PRIVATE ${NAVISALT_CPU_FLAGS})
    add_dependencies(navisalt_qwen4_real navisalt_hip_a2 navisalt_hip_mtp navisalt_hip_fused)
    target_link_libraries(navisalt_qwen4_real PRIVATE
        navisalt_qwen4_weights navisalt_quant_a2_avx2 navisalt_quant_gguf
        "${CMAKE_BINARY_DIR}/libnavisalt_hip_a2.so"
        "${CMAKE_BINARY_DIR}/libnavisalt_hip_mtp.so"
        "${NAVISALT_PLUGIN_DIR}/libnavisalt_hip_fused.so"
        /opt/rocm/lib/libamdhip64.so OpenMP::OpenMP_CXX)
    add_executable(navisalt_run navisalt_run.cpp)
    add_executable(test_qwen4_real_infer "${CMAKE_SOURCE_DIR}/tests/test_qwen4_real_infer.cpp")
    foreach(target navisalt_run test_qwen4_real_infer)
        target_compile_options(${target} PRIVATE ${NAVISALT_CPU_FLAGS})
        target_link_libraries(${target} PRIVATE navisalt_qwen4_real)
        set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    endforeach()
    add_test(NAME test_qwen4_real_infer COMMAND test_qwen4_real_infer)
    set_tests_properties(test_qwen4_real_infer PROPERTIES SKIP_RETURN_CODE 77)
endif()
