add_library(navisalt_serving INTERFACE)
target_include_directories(navisalt_serving INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(navisalt_serving INTERFACE navisalt_core pthread)

add_executable(test_kv_pool_scheduler "${CMAKE_SOURCE_DIR}/tests/test_kv_pool_scheduler.cpp")
target_compile_options(test_kv_pool_scheduler PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_kv_pool_scheduler PRIVATE navisalt_serving navisalt_core pthread)
set_target_properties(test_kv_pool_scheduler PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME test_kv_pool_scheduler COMMAND test_kv_pool_scheduler)
