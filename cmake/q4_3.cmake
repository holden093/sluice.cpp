# Q4.3 (Qwen4 tokenizer, profile and chat): the sources and tests of this step, in one file so that the top-level CMakeLists.txt needs one line:
#     include(cmake/q4_3.cmake)
# anywhere in it (the work is deferred to the end of the top-level directory, when sluicecore exists). Until that line is there, a build directory
# picks the file up with -DCMAKE_PROJECT_INCLUDE=<source dir>/cmake/q4_3.cmake. Then the file's content moves into CMakeLists.txt.
function(sluice_q4_3)
    target_sources(sluicecore PRIVATE src/pretok_qwen4.c)

    add_executable(test_tok_q4 tests/test_tok_q4.c)
    target_compile_options(test_tok_q4 PRIVATE -UNDEBUG)
    target_link_libraries(test_tok_q4 PRIVATE sluicecore)
    # No model: the splitter of qwen4 (invalid UTF-8) and the vocabulary-free checks.
    add_test(NAME tok_q4_unit COMMAND test_tok_q4)

    add_executable(test_chat_render tests/test_chat_render.c)
    target_compile_options(test_chat_render PRIVATE -UNDEBUG)
    target_link_libraries(test_chat_render PRIVATE sluicecore)
    add_test(NAME chat_render_unit COMMAND test_chat_render ${CMAKE_SOURCE_DIR}/profiles)

    # The Qwen4 tokenizer on the real vocabulary (no weights): recorded reference ids, the vocabulary self-test, control tokens, chat rendering.
    if(SLUICE_TEST_MODEL_QWEN4)
        add_test(NAME tokenize_ids_qwen4
                 COMMAND test_tok_q4 ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_SOURCE_DIR}/tests/data ${CMAKE_SOURCE_DIR}/tests/data/qwen4)
        add_test(NAME chat_render_qwen4
                 COMMAND test_chat_render ${CMAKE_SOURCE_DIR}/profiles ${SLUICE_TEST_MODEL_QWEN4})
    endif()
    if(SLUICE_TEST_MODEL)
        add_test(NAME chat_render_qwen35 COMMAND test_chat_render ${CMAKE_SOURCE_DIR}/profiles ${SLUICE_TEST_MODEL})
    endif()
endfunction()
cmake_language(DEFER CALL sluice_q4_3)
