if(NAVISALT_HIPCC)
    set(plugin "${CMAKE_BINARY_DIR}/libnavisalt_hip_a2.so")
    add_custom_command(OUTPUT "${plugin}"
        COMMAND "${NAVISALT_HIPCC}" "--offload-arch=${NAVISALT_GPU_ARCH}"
            -O3 -fPIC -shared -std=c++20 -Wall -Wextra
            "-I${CMAKE_SOURCE_DIR}/include" "-I${CMAKE_CURRENT_SOURCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/hip_a2_kernels.hip"
            -Wl,-rpath,/opt/rocm/lib -o "${plugin}"
        DEPENDS hip_a2_kernels.hip hip_a2_api.h VERBATIM)
    add_custom_target(navisalt_hip_a2 ALL DEPENDS "${plugin}")
    add_executable(test_hip_a2_parity "${CMAKE_SOURCE_DIR}/tests/test_hip_a2_parity.cpp")
    set_target_properties(test_hip_a2_parity PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    target_include_directories(test_hip_a2_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(test_hip_a2_parity SYSTEM PRIVATE /opt/rocm/include)
    target_compile_definitions(test_hip_a2_parity PRIVATE __HIP_PLATFORM_AMD__)
    target_compile_options(test_hip_a2_parity PRIVATE ${NAVISALT_CPU_FLAGS})
    target_compile_definitions(test_hip_a2_parity PRIVATE NAVISALT_HIP_A2_PATH="${plugin}")
    target_link_libraries(test_hip_a2_parity PRIVATE navisalt_core navisalt_model_qwen4 OpenMP::OpenMP_CXX /opt/rocm/lib/libamdhip64.so ${CMAKE_DL_LIBS} pthread)
    add_dependencies(test_hip_a2_parity navisalt_hip_a2)
    add_test(NAME test_hip_a2_parity COMMAND test_hip_a2_parity)
    set_tests_properties(test_hip_a2_parity PROPERTIES SKIP_RETURN_CODE 77)
endif()
