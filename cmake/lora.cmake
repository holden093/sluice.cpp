# Runtime LoRA adapter tests (LO + LP).
add_executable(test_lora tests/test_lora.c)
target_compile_options(test_lora PRIVATE -UNDEBUG)
target_link_libraries(test_lora PRIVATE sluicecore)
add_test(NAME lora COMMAND test_lora ${CMAKE_BINARY_DIR}/lora_test)

if(SLUICE_SYCL)
    # Reuse sycl_cpu_dev.cpp so test_sycl_lora runs on Level Zero GPU when present and OpenCL CPU in JIT builds.
    add_executable(test_sycl_lora tests/test_sycl_lora.cpp tests/sycl_cpu_dev.cpp)
    target_compile_options(test_sycl_lora PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
    if(NOT SLUICE_SYCL_TARGET)
        target_compile_definitions(test_sycl_lora PRIVATE Q4SNAP_JIT=1)
    endif()
    target_link_libraries(test_sycl_lora PRIVATE sluicecore)
    add_test(NAME sycl_lora COMMAND test_sycl_lora)
    set_tests_properties(sycl_lora PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model)
endif()
