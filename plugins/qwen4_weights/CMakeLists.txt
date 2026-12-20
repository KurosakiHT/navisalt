add_library(navisalt_qwen4_weights STATIC
    qwen4_weights.cpp
)
target_include_directories(navisalt_qwen4_weights PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(navisalt_qwen4_weights PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(navisalt_qwen4_weights PUBLIC navisalt_core navisalt_model_qwen4)

add_executable(test_qwen4_weights_loader
    "${CMAKE_SOURCE_DIR}/tests/test_qwen4_weights_loader.cpp"
)
target_compile_options(test_qwen4_weights_loader PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_qwen4_weights_loader PRIVATE
    navisalt_qwen4_weights navisalt_core navisalt_model_qwen4 pthread)
set_target_properties(test_qwen4_weights_loader PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_test(NAME test_qwen4_weights_loader COMMAND test_qwen4_weights_loader)
set_tests_properties(test_qwen4_weights_loader PROPERTIES SKIP_RETURN_CODE 77)
