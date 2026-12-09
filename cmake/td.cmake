# TD: the cleanup helper of the dump-writing tests (no model).
add_test(NAME clean_dumps COMMAND ${CMAKE_SOURCE_DIR}/tests/test_clean_dumps.sh ${CMAKE_BINARY_DIR})
set_tests_properties(clean_dumps PROPERTIES TIMEOUT 60)
