if(NAVISALT_HIPCC)
    set(plugin "${NAVISALT_PLUGIN_DIR}/libnavisalt_hip_fused.so")
    add_custom_command(OUTPUT "${plugin}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${NAVISALT_PLUGIN_DIR}"
        COMMAND "${NAVISALT_HIPCC}" "--offload-arch=${NAVISALT_GPU_ARCH}"
            -O3 -fPIC -shared -std=c++20 -Wall -Wextra
            "-I${CMAKE_SOURCE_DIR}/include" "-I${CMAKE_CURRENT_SOURCE_DIR}" -I/opt/rocm/include
            "${CMAKE_CURRENT_SOURCE_DIR}/hip_fused_kernels.hip"
            -L/opt/rocm/lib -lhipblas -Wl,-rpath,/opt/rocm/lib -o "${plugin}"
        DEPENDS hip_fused_kernels.hip hip_fused_api.h VERBATIM)
    add_custom_target(navisalt_hip_fused ALL DEPENDS "${plugin}")

    add_executable(test_hip_fused_prefill "${CMAKE_SOURCE_DIR}/tests/test_hip_fused_prefill.cpp")
    set_target_properties(test_hip_fused_prefill PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    target_include_directories(test_hip_fused_prefill PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(test_hip_fused_prefill PRIVATE ${NAVISALT_CPU_FLAGS})
    target_compile_definitions(test_hip_fused_prefill PRIVATE FUSED_PLUGIN="${plugin}")
    target_link_libraries(test_hip_fused_prefill PRIVATE navisalt_core OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)
    add_dependencies(test_hip_fused_prefill navisalt_hip_fused)
    add_test(NAME test_hip_fused_prefill COMMAND test_hip_fused_prefill)
endif()
