# Q4.7b build entries: the CPU kernels of the low-bit IQ types (Inkling's files use them).
# test_iq_low compares them with llama.cpp's own dequantization, linked from the built reference; without that library the test is not added (it is the oracle).
set(SLUICE_REF_GGML_BASE ${CMAKE_SOURCE_DIR}/reference/llama.cpp-qwen4/build/ggml/src/libggml-base.a)
if(EXISTS ${SLUICE_REF_GGML_BASE})
    add_executable(test_iq_low tests/test_iq_low.c)
    target_link_libraries(test_iq_low PRIVATE sluicecore ${SLUICE_REF_GGML_BASE} stdc++ gomp m pthread ${CMAKE_DL_LIBS})
    add_test(NAME iq_low COMMAND test_iq_low)
    # real blocks: -DSLUICE_TEST_MODEL_INKLING=<Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf>, the Inkling file that has all five types
    if(SLUICE_TEST_MODEL_INKLING)
        add_test(NAME iq_low_inkling COMMAND test_iq_low ${SLUICE_TEST_MODEL_INKLING})
        set_tests_properties(iq_low_inkling PROPERTIES RESOURCE_LOCK model TIMEOUT 900)
    endif()
endif()

# tools/memwatch.py ends promptly after SIGTERM (no model).
add_test(NAME memwatch COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/test_memwatch.py ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}/memwatch_work)
set_tests_properties(memwatch PROPERTIES TIMEOUT 60)
