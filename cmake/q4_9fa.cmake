# Q4.9f-a: the rollback points of qwen4exp's GPU kernels (sk_conv_snap, sk_gdn_snap, sk_ple_conv_snap) against the CPU path on the tiny Qwen4, functionally (tests/sycl_cpu_dev.cpp stands in for
# src/sycl/sycl_mem.cpp in this one executable and chooses the device). SYCL build with -DSLUICE_TEST_TINY_QWEN4=<dir>. Device: the Level Zero GPU when there is one (JIT or AOT build); else the OpenCL
# CPU device, but only in a JIT build (-DSLUICE_SYCL_TARGET=, which defines Q4SNAP_JIT below) or with SLUICE_TEST_Q4SNAP_DEVICE=opencl_cpu. Otherwise, or when the binary has no code for the device
# (the AOT image targets only the laptop's GPU), the test prints why and skips (77): never a pass.
if(SLUICE_SYCL AND SLUICE_TEST_TINY_QWEN4)
    add_executable(test_sycl_q4snap tests/test_sycl_q4snap.cpp tests/sycl_cpu_dev.cpp)
    target_compile_options(test_sycl_q4snap PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
    if(NOT SLUICE_SYCL_TARGET)
        target_compile_definitions(test_sycl_q4snap PRIVATE Q4SNAP_JIT=1)
    endif()
    target_link_libraries(test_sycl_q4snap PRIVATE sluicecore)
    add_test(NAME sycl_q4snap COMMAND ${CMAKE_SOURCE_DIR}/tests/test_sycl_q4snap.sh ${SLUICE_TEST_TINY_QWEN4} ${CMAKE_BINARY_DIR})
    set_tests_properties(sycl_q4snap PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3000)
endif()
