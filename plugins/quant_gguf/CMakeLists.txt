add_library(navisalt_quant_gguf SHARED
    quant_gguf.cpp
)
target_include_directories(navisalt_quant_gguf PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_options(navisalt_quant_gguf PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(navisalt_quant_gguf PRIVATE OpenMP::OpenMP_CXX)
set_target_properties(navisalt_quant_gguf PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${NAVISALT_PLUGIN_DIR}"
    PREFIX "lib"
)

add_executable(test_quant_gguf ${CMAKE_SOURCE_DIR}/tests/test_quant_gguf.cpp)
target_compile_options(test_quant_gguf PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_quant_gguf PRIVATE navisalt_core OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)
target_compile_definitions(test_quant_gguf PRIVATE NAVISALT_PLUGIN_DIR="${NAVISALT_PLUGIN_DIR}")
set_target_properties(test_quant_gguf PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_dependencies(test_quant_gguf navisalt_quant_gguf)
add_test(NAME test_quant_gguf COMMAND test_quant_gguf)
