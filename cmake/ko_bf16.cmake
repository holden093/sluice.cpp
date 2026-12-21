# KO-BF16: sluice's own BF16 GEMM (src/sycl/kernels_bf16.cpp). sycl_bf16 (tests/test_sycl_bf16.cpp) checks every configuration: on the Level Zero GPU with the matrix operations; in a JIT build
# (-DSLUICE_SYCL_TARGET=) on the OpenCL CPU device with plain loops in their place (SK_BF16_EMULATE builds kernels_bf16.cpp again for the test, so the library's object is not linked).
# tests/sycl_cpu_dev.cpp stands in for src/sycl/sycl_mem.cpp there and chooses the device. bf16_own_bench (tools/sycl/) is the laptop's tuning bench, built by name only.
if(SLUICE_SYCL)
    set(_bf16_opts -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
    if(NOT SLUICE_SYCL_TARGET)
        add_executable(test_sycl_bf16 tests/test_sycl_bf16.cpp src/sycl/kernels_bf16.cpp tests/sycl_cpu_dev.cpp)
        target_compile_definitions(test_sycl_bf16 PRIVATE SK_BF16_EMULATE=1 Q4SNAP_JIT=1)
        set_source_files_properties(tests/sycl_cpu_dev.cpp PROPERTIES COMPILE_DEFINITIONS Q4SNAP_JIT=1)
        target_link_options(test_sycl_bf16 PRIVATE -fsycl-device-code-split=per_kernel) # the joint_matrix kernels of kernels.cpp cannot be built for the CPU device
    else()
        add_executable(test_sycl_bf16 tests/test_sycl_bf16.cpp)
    endif()
    target_compile_options(test_sycl_bf16 PRIVATE ${_bf16_opts})
    target_include_directories(test_sycl_bf16 PRIVATE src)
    target_link_libraries(test_sycl_bf16 PRIVATE sluicecore)
    add_test(NAME sycl_bf16 COMMAND test_sycl_bf16)
    set_tests_properties(sycl_bf16 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3000)
    # KO-BF16-TUNE F1: a product above the engine's scratch reservation must stop the process with the message that names both sizes (packed inputs; split-K partials).
    add_test(NAME sycl_bf16_over COMMAND test_sycl_bf16 over)
    set_tests_properties(sycl_bf16_over PROPERTIES PASS_REGULAR_EXPRESSION "need 131072 bytes of packed inputs, above the 65536 bytes reserved at the start" SKIP_REGULAR_EXPRESSION "no Level Zero GPU .*: skipped" TIMEOUT 600)
    add_test(NAME sycl_bf16_over_part COMMAND test_sycl_bf16 over_part)
    set_tests_properties(sycl_bf16_over_part PROPERTIES PASS_REGULAR_EXPRESSION "70 inputs x 260 rows in 4 slices need 291200 bytes of split-K partials, above the 266240 bytes reserved at the start" SKIP_REGULAR_EXPRESSION "no Level Zero GPU .*: skipped" TIMEOUT 600)
    add_executable(bf16_own_bench EXCLUDE_FROM_ALL tools/sycl/bf16_own_bench.cpp)
    target_compile_options(bf16_own_bench PRIVATE ${_bf16_opts})
    target_compile_definitions(bf16_own_bench PRIVATE "BF16_BENCH_SYCL_TARGET=\"${SLUICE_SYCL_TARGET}\"")
    target_include_directories(bf16_own_bench PRIVATE src)
    target_link_libraries(bf16_own_bench PRIVATE sluicecore)
endif()
