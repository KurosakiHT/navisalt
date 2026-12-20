add_library(navisalt_runtime_moe STATIC
    moe_scheduler.cpp
)
target_include_directories(navisalt_runtime_moe PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(navisalt_runtime_moe PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(navisalt_runtime_moe PUBLIC navisalt_core OpenMP::OpenMP_CXX pthread)

add_executable(test_moe_scheduler "${CMAKE_SOURCE_DIR}/tests/test_moe_scheduler.cpp")
set_target_properties(test_moe_scheduler PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_options(test_moe_scheduler PRIVATE ${NAVISALT_CPU_FLAGS})
target_link_libraries(test_moe_scheduler PRIVATE
    navisalt_runtime_moe
    navisalt_core
    OpenMP::OpenMP_CXX
    ${CMAKE_DL_LIBS}
    pthread
)
target_compile_definitions(test_moe_scheduler PRIVATE NAVISALT_PLUGIN_DIR="${NAVISALT_PLUGIN_DIR}")
if(TARGET navisalt_backend_avx2)
    add_dependencies(test_moe_scheduler navisalt_backend_avx2)
endif()
if(TARGET navisalt_backend_rdna2_hip)
    add_dependencies(test_moe_scheduler navisalt_backend_rdna2_hip)
endif()
add_test(NAME test_moe_scheduler COMMAND test_moe_scheduler)
