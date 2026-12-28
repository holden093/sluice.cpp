# Portable CPU topology discovery and pinning tests (src/pool.c).
enable_testing()
add_executable(test_pool_topo tests/test_pool_topo.c)
target_compile_options(test_pool_topo PRIVATE -UNDEBUG)
target_link_libraries(test_pool_topo PRIVATE sluicecore)
add_test(NAME pool_topo COMMAND test_pool_topo ${CMAKE_BINARY_DIR}/pool_topo_work)
set_tests_properties(pool_topo PROPERTIES TIMEOUT 60)
