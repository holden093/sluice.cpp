# Q4.8 build entries: the SYCL matrix kernels of the Unsloth Qwen4 file's types (Q4_K, Q5_K, BF16) against the CPU, beside sycl_kernels. SYCL build only; needs
# -DSLUICE_TEST_MODEL_QWEN4 (skips without the file or a GPU).
if(SLUICE_SYCL AND SLUICE_TEST_MODEL_QWEN4)
    add_executable(test_sycl_qk tests/test_sycl_qk.cpp)
    target_compile_options(test_sycl_qk PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
    target_link_libraries(test_sycl_qk PRIVATE sluicecore)
    add_test(NAME sycl_kernels_q4 COMMAND test_sycl_qk ${SLUICE_TEST_MODEL_QWEN4})
    set_tests_properties(sycl_kernels_q4 PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 1800)
endif()
