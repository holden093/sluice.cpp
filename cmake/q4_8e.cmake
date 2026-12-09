# Q4.8e build entries: antirez's one-file Qwen4 (Q4_K experts, BF16 everything else) against its own reference oracle, with the scripts and limits of the Unsloth file's tests.
# Needs -DSLUICE_TEST_MODEL_ANTIREZ=<the file>; the oracle is not in git (-DSLUICE_TEST_ANTIREZ_ORACLE=<dir>), a missing one makes the tests skip (77).
set(SLUICE_TEST_ANTIREZ_ORACLE "${CMAKE_SOURCE_DIR}/docs/roadmap/epic-evidence/Q4/oracle-antirez" CACHE PATH "directory with the reference dumps of antirez's file")
if(SLUICE_TEST_MODEL_ANTIREZ)
    set(az ${SLUICE_TEST_MODEL_ANTIREZ} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_ANTIREZ_ORACLE})
    add_test(NAME reference_qwen4_antirez COMMAND ${CMAKE_SOURCE_DIR}/tests/verify_reference_qwen4.sh ${az} short)
    add_test(NAME reference_qwen4_antirez_long COMMAND ${CMAKE_SOURCE_DIR}/tests/verify_reference_qwen4.sh ${az} long)
    add_test(NAME q4_antirez_layers COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_layers.sh ${az} 5e-7) # 5e-7: the unmutated named tensors of this file stay under 8e-8 (docs/dev/testing.md)
    add_test(NAME q4_antirez_forward_short COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${az} short)
    add_test(NAME q4_antirez_forward_long COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${az} long)
    add_test(NAME q4_antirez_forward_8k COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${az} 8k 3.7) # 3.7: the measured ratio 3.65 of the KL median (docs/dev/testing.md, rule 5)
    add_test(NAME q4_antirez_forward_20k COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${az} 20k)
    add_test(NAME q4_antirez_mtp_short COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_mtp.sh ${az} short)
    add_test(NAME q4_antirez_mtp_long COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_mtp.sh ${az} long p1314,0,369,579,0.25) # one exempted record (docs/dev/testing.md, "One exempted MTP record")
    add_test(NAME q4_antirez_gen COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_gen.sh ${az} p37:5) # 5: the step at which the run without llamafile leaves the oracle
    set_tests_properties(reference_qwen4_antirez reference_qwen4_antirez_long q4_antirez_layers q4_antirez_forward_short q4_antirez_forward_long q4_antirez_forward_8k
        q4_antirez_forward_20k q4_antirez_mtp_short q4_antirez_mtp_long q4_antirez_gen PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
endif()

# the guard of that exemption, on synthetic dumps (no model)
add_test(NAME mtp_exempt COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/test_mtp_exempt.py ${CMAKE_BINARY_DIR} ${CMAKE_BINARY_DIR}/mtp_exempt_work)
set_tests_properties(mtp_exempt PROPERTIES TIMEOUT 600)
