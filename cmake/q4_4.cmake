# Q4.4 build entries: the qwen4exp CPU forward (src/model_qwen4.c) is part of the core library.
target_sources(sluicecore PRIVATE ${CMAKE_SOURCE_DIR}/src/model_qwen4.c)

# The one-layer-from-the-oracle test (rule 5, docs/dev/testing.md): needs the real model and the recorded oracle; the wrapper skips (77) without them.
add_executable(test_q4_layers tests/test_q4_layers.c)
target_link_libraries(test_q4_layers PRIVATE sluicecore)

# The operator unit test (no model): the hyper-connection mixers, the combine and the split of the merged projections against the reference's formulas.
add_executable(test_q4_ops tests/test_q4_ops.c)
target_compile_options(test_q4_ops PRIVATE -UNDEBUG)
target_link_libraries(test_q4_ops PRIVATE sluicecore)
add_test(NAME q4_ops COMMAND test_q4_ops)

# The tests that need the real model and the recorded oracle (-DSLUICE_TEST_MODEL_QWEN4 and -DSLUICE_TEST_QWEN4_ORACLE, as reference_qwen4); each skips (77) without them.
if(SLUICE_TEST_MODEL_QWEN4)
    add_test(NAME q4_layers COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_layers.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE})
    add_test(NAME q4_forward_short COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE} short)
    add_test(NAME q4_forward_long COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE} long)
    set_tests_properties(q4_layers q4_forward_short q4_forward_long PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model)
endif()
