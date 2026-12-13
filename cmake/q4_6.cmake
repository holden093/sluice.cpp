# Q4.6 build entries: the qwen4exp indexer (src/model_idx.c ${CMAKE_SOURCE_DIR}/src/model_topk.c) is part of the core library; its tests.
target_sources(sluicecore PRIVATE ${CMAKE_SOURCE_DIR}/src/model_idx.c ${CMAKE_SOURCE_DIR}/src/model_topk.c)

# The indexer unit test (no model): pooled keys, selection, split batches, rollback, the cell copy of the prompt cache, the gathered attention; and the top-k (score descending, block id ascending) against std::stable_sort.
add_executable(test_q4_idx tests/test_q4_idx.c)
target_compile_options(test_q4_idx PRIVATE -UNDEBUG)
target_link_libraries(test_q4_idx PRIVATE sluicecore)
add_test(NAME q4_idx COMMAND test_q4_idx)
add_test(NAME q4_topk COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_topk.sh ${CMAKE_BINARY_DIR})

# Reference tests on long prompts (the recorded oracle: p8k, p20k): the whole model against the reference with the sparse attention in play; each skips (77) without the model and the oracle.
if(SLUICE_TEST_MODEL_QWEN4)
    add_test(NAME q4_forward_8k COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE} 8k)
    add_test(NAME q4_forward_20k COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE} 20k)
    add_test(NAME q4_pcache COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_pcache.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE})
    set_tests_properties(q4_pcache PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
    set_tests_properties(q4_forward_8k q4_forward_20k PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 5400)
endif()
