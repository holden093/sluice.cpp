# Q4.7b build entries: the low-bit IQ kernels and the GSQ-RCO IQ3_S file.
# test_iq_low compares them with llama.cpp's own dequantization, linked from the built reference; without that library the test is not added (it is the oracle).
set(SLUICE_REF_GGML_BASE ${CMAKE_SOURCE_DIR}/reference/llama.cpp-qwen4/build/ggml/src/libggml-base.a)
if(EXISTS ${SLUICE_REF_GGML_BASE})
    add_executable(test_iq_low tests/test_iq_low.c)
    target_link_libraries(test_iq_low PRIVATE sluicecore ${SLUICE_REF_GGML_BASE} stdc++ gomp m pthread ${CMAKE_DL_LIBS})
    add_test(NAME iq_low COMMAND test_iq_low)
    if(SLUICE_TEST_MODEL_GSQ)
        add_test(NAME iq_low_gsq COMMAND test_iq_low ${SLUICE_TEST_MODEL_GSQ})
        set_tests_properties(iq_low_gsq PROPERTIES RESOURCE_LOCK model TIMEOUT 900)
    endif()
endif()

# tools/memwatch.py ends promptly after SIGTERM (no model).
add_test(NAME memwatch COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/test_memwatch.py ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}/memwatch_work)
set_tests_properties(memwatch PROPERTIES TIMEOUT 60)
