# Q4.9f-b: the depth of the draft loop (src/draft_ctl.c, host code of both backends). The unit test needs no model; the loop on Qwen4 tiny (tests/test_q4_draft_tiny.sh) needs
# -DSLUICE_TEST_TINY_QWEN4=<dir> (the set of tools/tiny/make_tiny.sh) and skips (77) without it; SLUICE_TEST_EMULATOR='sde64 -lnl --' runs it on a machine without AVX-VNNI-INT8.
add_executable(test_draft_ctl tests/test_draft_ctl.c)
target_compile_options(test_draft_ctl PRIVATE -UNDEBUG)
target_link_libraries(test_draft_ctl PRIVATE sluicecore)
add_test(NAME draft_ctl COMMAND test_draft_ctl)
if(SLUICE_TEST_TINY_QWEN4)
    add_test(NAME q4_draft_tiny COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_draft_tiny.sh ${SLUICE_TEST_TINY_QWEN4} ${CMAKE_BINARY_DIR})
    add_test(NAME q4_rollback_tiny COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_rollback_tiny.sh ${SLUICE_TEST_TINY_QWEN4} ${CMAKE_BINARY_DIR})
    # Q4.9f round 2: the profile's default depth 1 on the CPU, and (with -DSLUICE_TEST_MODEL_QWEN4_Q8=<ggml-org part 1>) a file without a head
    add_test(NAME q4_draft_default COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_draft_default.sh ${SLUICE_TEST_TINY_QWEN4} ${CMAKE_BINARY_DIR} cpu ${SLUICE_TEST_MODEL_QWEN4_Q8})
    set_tests_properties(q4_draft_default PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
    set_tests_properties(q4_draft_tiny q4_rollback_tiny PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
endif()
