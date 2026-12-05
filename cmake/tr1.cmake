# TR1 (lane C): the terminal text rules (term_clean, the status bar in cells, the tool and approval cuts, bidi controls); no model. The test includes src/tui.c.
# included from CMakeLists.txt after sluicecore is defined
add_executable(test_term_ui tests/test_term_ui.c)
target_compile_options(test_term_ui PRIVATE -UNDEBUG)
target_link_libraries(test_term_ui PRIVATE sluicecore)
add_test(NAME term_ui COMMAND test_term_ui)
