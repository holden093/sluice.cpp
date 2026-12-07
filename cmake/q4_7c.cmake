# Q4.7c build entries: the GSQ-RCO IQ3_S file against its own reference oracle, with the scripts and limits of the Unsloth file's tests. Needs
# -DSLUICE_TEST_MODEL_GSQ=<part 1>; the oracle is not in git (-DSLUICE_TEST_QWEN4_GSQ_ORACLE=<dir>), a missing one makes the tests skip (77).
set(SLUICE_TEST_QWEN4_GSQ_ORACLE "${CMAKE_SOURCE_DIR}/docs/roadmap/epic-evidence/Q4/oracle-gsq" CACHE PATH "directory with the reference dumps of the GSQ file")
if(SLUICE_TEST_MODEL_GSQ)
    set(gsq ${SLUICE_TEST_MODEL_GSQ} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_GSQ_ORACLE})
    add_test(NAME reference_qwen4_gsq COMMAND ${CMAKE_SOURCE_DIR}/tests/verify_reference_qwen4.sh ${gsq} short)
    add_test(NAME reference_qwen4_gsq_long COMMAND ${CMAKE_SOURCE_DIR}/tests/verify_reference_qwen4.sh ${gsq} long)
    add_test(NAME q4_gsq_layers COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_layers.sh ${gsq})
    add_test(NAME q4_gsq_forward_short COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${gsq} short)
    add_test(NAME q4_gsq_forward_long COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${gsq} long)
    add_test(NAME q4_gsq_forward_8k COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${gsq} 8k)
    add_test(NAME q4_gsq_forward_20k COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${gsq} 20k)
    add_test(NAME q4_gsq_mtp_long COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_mtp.sh ${gsq} long)
    set_tests_properties(reference_qwen4_gsq reference_qwen4_gsq_long q4_gsq_layers q4_gsq_forward_short q4_gsq_forward_long q4_gsq_forward_8k q4_gsq_forward_20k q4_gsq_mtp_long
        PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
endif()

# Q4.7d: the GSQ file's greedy token choices over 64 tokens, as q4_gen, after the 37- and the 1,314-token prompt. :N is the untiled run's own step
# at recording time (17 and 3): sluice must follow the reference at least that far.
if(SLUICE_TEST_MODEL_GSQ)
    add_test(NAME q4_gsq_gen COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_gen.sh ${gsq} p37:17 p1314:3)
    set_tests_properties(q4_gsq_gen PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
endif()
