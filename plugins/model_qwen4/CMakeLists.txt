add_library(navisalt_model_qwen4 INTERFACE)
target_include_directories(navisalt_model_qwen4 INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(navisalt_model_qwen4 INTERFACE navisalt_core)

add_executable(test_qwen4_cache_engram
    "${CMAKE_SOURCE_DIR}/tests/test_qwen4_cache_engram.cpp"
)
target_compile_options(test_qwen4_cache_engram PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_qwen4_cache_engram PRIVATE navisalt_model_qwen4 navisalt_core pthread)
set_target_properties(test_qwen4_cache_engram PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_test(NAME test_qwen4_cache_engram COMMAND test_qwen4_cache_engram)

add_executable(test_bpe_tokenizer
    "${CMAKE_SOURCE_DIR}/tests/test_bpe_tokenizer.cpp"
)
target_compile_options(test_bpe_tokenizer PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_bpe_tokenizer PRIVATE navisalt_model_qwen4 navisalt_core pthread)
set_target_properties(test_bpe_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_test(NAME test_bpe_tokenizer COMMAND test_bpe_tokenizer)
