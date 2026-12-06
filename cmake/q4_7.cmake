# Q4.7 build entries: the qwen4exp MTP head is part of the core library (model_qwen4.c, model.c); its tests.
add_executable(test_q4_rollback tests/test_q4_rollback.c)
target_link_libraries(test_q4_rollback PRIVATE sluicecore)

# The tests that need the real model and the recorded oracle (-DSLUICE_TEST_MODEL_QWEN4 and -DSLUICE_TEST_QWEN4_ORACLE); each skips (77) without them.
if(SLUICE_TEST_MODEL_QWEN4)
    add_test(NAME q4_mtp_short COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_mtp.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE} short)
    add_test(NAME q4_mtp_long COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_mtp.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE} long)
    add_test(NAME q4_draft COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_draft.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE})
    add_test(NAME q4_rollback COMMAND test_q4_rollback ${SLUICE_TEST_MODEL_QWEN4} ${SLUICE_TEST_QWEN4_ORACLE})
    set_tests_properties(q4_mtp_short q4_mtp_long q4_draft q4_rollback PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
endif()

# The draft-op unit test on the synthetic file (no model file, no oracle).
add_executable(test_q4_draft_ops tests/test_q4_draft_ops.c)
target_compile_options(test_q4_draft_ops PRIVATE -UNDEBUG)
target_link_libraries(test_q4_draft_ops PRIVATE sluicecore)
add_test(NAME q4_draft_ops COMMAND test_q4_draft_ops ${CMAKE_BINARY_DIR}/q4_draft_ops_work)
