# Q4.9e build entries: the GPU variants of the Qwen4 reference tests (SYCL build only): the same scripts, oracles, limits and noise sets as the CPU tests, run without --cpu (Q4_GPU=1).
# -DSLUICE_TEST_MODEL_QWEN4 adds q4_gpu_forward_short, q4_gpu_forward_long and q4_gpu_gen; -DSLUICE_TEST_MODEL_ANTIREZ the q4_gpu_antirez_* ones. Each skips (77) without the file or the oracle.
# Q4.10e adds q4_gpu_prefetch and q4_gpu_antirez_prefetch (the expert read-ahead of the prompt path: on/off, bit-identity, the threshold).
# The 8K and 20K prompts run on the GPU since LP-B3 (cmake/lp_b3.cmake; the refusal that q4_gpu_refusals checks is the one of SLUICE_GPU_SPARSE=0).
if(SLUICE_SYCL)
    if(SLUICE_TEST_MODEL_QWEN4)
        set(uq ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE})
        add_test(NAME q4_gpu_forward_short COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${uq} short)
        add_test(NAME q4_gpu_forward_long COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${uq} long)
        add_test(NAME q4_gpu_gen COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_gen.sh ${uq} p37:22) # 22: as q4_gen
        add_test(NAME q4_gpu_refusals COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_gpu_refusals.sh ${uq})
        set_tests_properties(q4_gpu_refusals PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
        add_test(NAME q4_gpu_prefetch COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_gpu_prefetch.sh ${uq})
        set_tests_properties(q4_gpu_prefetch PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
        set_tests_properties(q4_gpu_forward_short q4_gpu_forward_long q4_gpu_gen PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000 ENVIRONMENT "Q4_GPU=1")
    endif()
    if(SLUICE_TEST_MODEL_ANTIREZ)
        set(az ${SLUICE_TEST_MODEL_ANTIREZ} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_ANTIREZ_ORACLE})
        add_test(NAME q4_gpu_antirez_forward_short COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${az} short)
        add_test(NAME q4_gpu_antirez_forward_long COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${az} long)
        add_test(NAME q4_gpu_antirez_gen COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_gen.sh ${az} p37:5) # 5: as q4_antirez_gen
        add_test(NAME q4_gpu_antirez_refusals COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_gpu_refusals.sh ${az})
        set_tests_properties(q4_gpu_antirez_refusals PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
        add_test(NAME q4_gpu_antirez_prefetch COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_gpu_prefetch.sh ${az})
        set_tests_properties(q4_gpu_antirez_prefetch PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
        # KO-BF16-TUNE F1: the own BF16 kernels' device scratch, reserved by gpu_create and allocated once at the first own product (the default since KO-BF16-SWITCH W1; SLUICE_BF16_OWN=0 reserves nothing; tests/test_q4_own_scratch.sh).
        add_test(NAME q4_gpu_antirez_own_scratch COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_own_scratch.sh ${az})
        set_tests_properties(q4_gpu_antirez_own_scratch PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
        # N1: the n-gram rows of the next prompt batch read ahead: the 1,314-token prompt at -b 512 with the read-ahead on and off (SLUICE_PLE_AHEAD=0), the --stats counts and the same text (tests/test_q4_gpu_ngram_ahead.sh).
        add_test(NAME q4_gpu_antirez_ngram_ahead COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_gpu_ngram_ahead.sh ${az})
        set_tests_properties(q4_gpu_antirez_ngram_ahead PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
        set_tests_properties(q4_gpu_antirez_forward_short q4_gpu_antirez_forward_long q4_gpu_antirez_gen PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000 ENVIRONMENT "Q4_GPU=1")
    endif()
endif()
