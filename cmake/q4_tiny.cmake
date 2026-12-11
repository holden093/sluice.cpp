# Q4T: the tiny Qwen4 (tools/tiny/): sluice on a miniature of the real architecture against the PyTorch oracle and llama.cpp. -DSLUICE_TEST_TINY_QWEN4=<dir> (the output of tools/tiny/make_tiny.sh);
# the test skips (77) without it. SLUICE_TEST_EMULATOR='sde64 -lnl --' runs it under Intel SDE on a machine without AVX-VNNI-INT8 (docs/dev/build.md).
if(SLUICE_TEST_TINY_QWEN4)
    add_test(NAME q4_tiny COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_tiny.sh ${SLUICE_TEST_TINY_QWEN4} ${CMAKE_BINARY_DIR} all)
    set_tests_properties(q4_tiny PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
endif()
