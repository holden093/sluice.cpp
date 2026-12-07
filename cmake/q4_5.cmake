# Q4.5 build entries: the n-gram table reader and hash (src/model_ple.c) are part of the core library; the n-gram tests.
target_sources(sluicecore PRIVATE ${CMAKE_SOURCE_DIR}/src/model_ple.c)

# The n-gram unit test (no model): the hash against independently computed rows, the table reader on a synthetic part 2, the operator on random weights with its conv history.
add_executable(test_q4_ple tests/test_q4_ple.c)
target_compile_options(test_q4_ple PRIVATE -UNDEBUG)
target_link_libraries(test_q4_ple PRIVATE sluicecore)
add_test(NAME q4_ple COMMAND test_q4_ple ${CMAKE_BINARY_DIR}/q4_ple_work)

# The tests that need the real model and the recorded oracle (-DSLUICE_TEST_MODEL_QWEN4 and -DSLUICE_TEST_QWEN4_ORACLE): greedy generation without the test switch; each skips (77) without them.
if(SLUICE_TEST_MODEL_QWEN4)
    add_test(NAME q4_gen COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_gen.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE} p37:22) # 22: the step at which the reference's untiled run leaves its tiled run
    add_test(NAME q4_long COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_long.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE})
    set_tests_properties(q4_gen q4_long PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model)
endif()
