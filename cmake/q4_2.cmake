# Q4.2 build entries (lane A): the qwen4exp descriptor is part of the core library; the loader, type and descriptor tests.
target_sources(sluicecore PRIVATE ${CMAKE_SOURCE_DIR}/src/arch_qwen4exp.c)

add_executable(test_q4_loader tests/test_q4_loader.c)
target_compile_options(test_q4_loader PRIVATE -UNDEBUG)
target_compile_definitions(test_q4_loader PRIVATE SLUICE_TEST_BUILD_DIR="${CMAKE_BINARY_DIR}" SLUICE_TEST_GUARD_ROWS="${CMAKE_SOURCE_DIR}/tests/guard_rows.txt")
target_link_libraries(test_q4_loader PRIVATE sluicecore)
add_test(NAME q4_loader COMMAND test_q4_loader ${CMAKE_BINARY_DIR}/q4_loader_work)

# The type test links ggml of reference/llama.cpp-qwen4 (REF_FLAVOR=qwen4 tools/build_reference.sh build); without that build the test is not registered. With SLUICE_TEST_MODEL_QWEN4 it also reads real rows.
set(Q4_REF ${CMAKE_SOURCE_DIR}/reference/llama.cpp-qwen4)
if(EXISTS ${Q4_REF}/build/ggml/src/libggml-base.a AND EXISTS ${Q4_REF}/build/ggml/src/libggml-cpu.a)
    add_executable(test_q4_types tests/test_q4_types.c)
    target_include_directories(test_q4_types PRIVATE ${Q4_REF}/ggml/include)
    target_compile_options(test_q4_types PRIVATE -UNDEBUG)
    target_link_libraries(test_q4_types PRIVATE sluicecore ${Q4_REF}/build/ggml/src/libggml.a ${Q4_REF}/build/ggml/src/libggml-cpu.a ${Q4_REF}/build/ggml/src/libggml-base.a -fopenmp -ldl -lstdc++)
    add_test(NAME q4_types COMMAND test_q4_types ${SLUICE_TEST_MODEL_QWEN4})
endif()
