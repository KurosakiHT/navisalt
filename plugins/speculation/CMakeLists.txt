add_library(navisalt_speculation INTERFACE)
target_include_directories(navisalt_speculation INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_speculation "${CMAKE_SOURCE_DIR}/tests/test_speculation.cpp")
target_compile_options(test_speculation PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_speculation PRIVATE navisalt_speculation navisalt_core)
set_target_properties(test_speculation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME test_speculation COMMAND test_speculation)

add_executable(test_sampling_verification "${CMAKE_SOURCE_DIR}/tests/test_sampling_verification.cpp")
target_compile_options(test_sampling_verification PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_sampling_verification PRIVATE navisalt_speculation)
set_target_properties(test_sampling_verification PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME test_sampling_verification COMMAND test_sampling_verification)
