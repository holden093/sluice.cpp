# Q4.9f: drafting for qwen4exp on the GPU (the draft head on the GPU, the verify decode's rollback points). SYCL build; the tests skip (77) without a Level Zero GPU. The head's stages against the CPU head
# are sycl_q4mtp (-DSLUICE_Q4MTP_REAL_GPU=ON, cmake/q4_9fc.cmake), the snapshot kernels sycl_q4snap (cmake/q4_9fa.cmake).
if(SLUICE_SYCL)
    if(SLUICE_TEST_TINY_QWEN4)
        add_test(NAME q4_gpu_draft_tiny COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_draft_tiny.sh ${SLUICE_TEST_TINY_QWEN4} ${CMAKE_BINARY_DIR})
        set_tests_properties(q4_gpu_draft_tiny PROPERTIES ENVIRONMENT "Q4_DRAFT_GPU=1" SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
        add_test(NAME q4_gpu_draft_default COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_draft_default.sh ${SLUICE_TEST_TINY_QWEN4} ${CMAKE_BINARY_DIR} gpu)
        set_tests_properties(q4_gpu_draft_default PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
        add_test(NAME q4_gpu_rollback_tiny COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_rollback_tiny.sh ${SLUICE_TEST_TINY_QWEN4} ${CMAKE_BINARY_DIR})
        set_tests_properties(q4_gpu_rollback_tiny PROPERTIES ENVIRONMENT "Q4_GPU=1" SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
    endif()
    # the GPU head against the CPU head on antirez's real head, every stage on identical inputs (a CPU and a GPU load of the file in one process). The tiny model cannot show what depends on the number of
    # layers: the head's layer index is n_layer
    if(SLUICE_TEST_MODEL_ANTIREZ AND TARGET test_sycl_q4mtp AND SLUICE_Q4MTP_REAL_GPU)
        add_test(NAME sycl_q4mtp_antirez COMMAND test_sycl_q4mtp ${SLUICE_TEST_MODEL_ANTIREZ} ${SLUICE_TEST_ANTIREZ_ORACLE}/p37.ids 12 1)
        set_tests_properties(sycl_q4mtp_antirez PROPERTIES ENVIRONMENT "SLUICE_TEST_Q4MTP_MAXN=16;SLUICE_TEST_Q4MTP_E2E=5e-2" SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
    endif()
    # the real files: 1,800 tokens, then batches of 63 (the most that keeps rollback points), within the GPU's 2,051
    if(SLUICE_TEST_MODEL_QWEN4)
        add_test(NAME q4_gpu_rollback COMMAND test_q4_rollback ${SLUICE_TEST_MODEL_QWEN4} ${SLUICE_TEST_QWEN4_ORACLE} p8k.ids 1800 63)
        set_tests_properties(q4_gpu_rollback PROPERTIES ENVIRONMENT "Q4_GPU=1" SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
    endif()
    if(SLUICE_TEST_MODEL_ANTIREZ)
        add_test(NAME q4_gpu_antirez_rollback COMMAND test_q4_rollback ${SLUICE_TEST_MODEL_ANTIREZ} ${SLUICE_TEST_ANTIREZ_ORACLE} p8k.ids 1800 63)
        set_tests_properties(q4_gpu_antirez_rollback PROPERTIES ENVIRONMENT "Q4_GPU=1" SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
    endif()
endif()
