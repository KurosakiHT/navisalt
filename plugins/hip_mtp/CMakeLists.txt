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
endif()
