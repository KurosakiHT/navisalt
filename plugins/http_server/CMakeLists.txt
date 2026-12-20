add_library(navisalt_http_server STATIC
    http_server.cpp
)
target_include_directories(navisalt_http_server PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(navisalt_http_server PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(navisalt_http_server PUBLIC navisalt_core pthread)

add_executable(test_http_server "${CMAKE_SOURCE_DIR}/tests/test_http_server.cpp")
set_target_properties(test_http_server PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_options(test_http_server PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_http_server PRIVATE navisalt_http_server navisalt_core pthread)
add_test(NAME test_http_server COMMAND test_http_server)
