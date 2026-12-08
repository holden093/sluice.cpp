# Q4.8c: the n-gram table as a file of its own (--ngram-table, config key ngram_table). Needs -DSLUICE_TEST_MODEL_QWEN4 and -DSLUICE_TEST_NGRAM_TABLE=<a second table
# for it, e.g. Unsloth's BF16 engram file>; with -DSLUICE_TEST_MODEL also checks a model without a table.
if(SLUICE_TEST_MODEL_QWEN4 AND SLUICE_TEST_NGRAM_TABLE)
    add_test(NAME ngram_table COMMAND ${CMAKE_SOURCE_DIR}/tests/test_ngram_table.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE}
        ${SLUICE_TEST_NGRAM_TABLE} ${SLUICE_TEST_MODEL})
    set_tests_properties(ngram_table PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 1800)
endif()
