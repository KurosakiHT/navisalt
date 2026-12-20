if(NAVISALT_HIPCC)
    set(plugin "${CMAKE_BINARY_DIR}/libnavisalt_hip_mtp.so")
    add_custom_command(OUTPUT "${plugin}"
        COMMAND "${NAVISALT_HIPCC}" "--offload-arch=${NAVISALT_GPU_ARCH}"
            -O3 -fPIC -shared -std=c++20 -Wall -Wextra
            "-I${CMAKE_SOURCE_DIR}/include" "-I${CMAKE_CURRENT_SOURCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/hip_mtp_kernels.hip"
            -Wl,-rpath,/opt/rocm/lib -o "${plugin}"
        DEPENDS hip_mtp_kernels.hip hip_mtp_api.h VERBATIM)
    add_custom_target(navisalt_hip_mtp ALL DEPENDS "${plugin}")
    add_executable(test_hip_mtp_q4 "${CMAKE_SOURCE_DIR}/tests/test_hip_mtp_q4.cpp")
    set_target_properties(test_hip_mtp_q4 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    target_include_directories(test_hip_mtp_q4 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(test_hip_mtp_q4 SYSTEM PRIVATE /opt/rocm/include)
    target_compile_options(test_hip_mtp_q4 PRIVATE ${NAVISALT_CPU_FLAGS})
    target_compile_definitions(test_hip_mtp_q4 PRIVATE NAVISALT_HIP_MTP_PATH="${plugin}" __HIP_PLATFORM_AMD__)
    target_link_libraries(test_hip_mtp_q4 PRIVATE /opt/rocm/lib/libamdhip64.so ${CMAKE_DL_LIBS})
    add_dependencies(test_hip_mtp_q4 navisalt_hip_mtp)
    add_test(NAME test_hip_mtp_q4 COMMAND test_hip_mtp_q4)
endif()
