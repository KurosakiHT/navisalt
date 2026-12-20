add_library(navisalt_quant_a2_avx2 STATIC
    a2_avx2_kernels.cpp
)
target_include_directories(navisalt_quant_a2_avx2 PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/include"
)
target_compile_options(navisalt_quant_a2_avx2 PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(navisalt_quant_a2_avx2 PUBLIC navisalt_core OpenMP::OpenMP_CXX)

add_executable(test_quant_a2_avx2 "${CMAKE_SOURCE_DIR}/tests/test_quant_a2_avx2.cpp")
target_include_directories(test_quant_a2_avx2 PRIVATE "${CMAKE_SOURCE_DIR}/include")
target_compile_options(test_quant_a2_avx2 PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_quant_a2_avx2 PRIVATE
    navisalt_quant_a2_avx2
    navisalt_model_qwen4
    navisalt_core
    OpenMP::OpenMP_CXX
    pthread
)
set_target_properties(test_quant_a2_avx2 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME test_quant_a2_avx2 COMMAND test_quant_a2_avx2)
set_tests_properties(test_quant_a2_avx2 PROPERTIES SKIP_RETURN_CODE 77)
