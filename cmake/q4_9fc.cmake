# Q4.9f-c-draft: qwen4exp's MTP head on the GPU backend (src/sycl/gpu_q4_mtp.inc) against the CPU head on the tiny Qwen4. Two builds of the same test, with -DSLUICE_TEST_TINY_QWEN4=<dir>:
#  - carl (no Level Zero GPU): configured with -DSLUICE_SYCL_TARGET= (JIT: an AOT image for the laptop's GPU has no code the CPU device can run). The OpenCL CPU device runs the kernels: tests/sycl_cpu_dev_gpu.cpp stands in for
#    src/sycl/sycl_mem.cpp (sy_available() is 1, imports are no-ops) and tests/sycl_attn_emu.cpp for src/sycl/kernels_attn.cpp (the device has no matrix engine), batches are 1 to 3 tokens. The CPU side needs AVX-VNNI-INT8:
#    SLUICE_TEST_EMULATOR='sde64 -lnl --' runs the whole process under Intel SDE.
#  - the laptop: -DSLUICE_Q4MTP_REAL_GPU=ON, the real sycl_mem.cpp, the real kernels and the AOT image (the default target): the same test on the GPU, batches up to SLUICE_TEST_Q4MTP_MAXN tokens (default 3, up to the ubatch of 16).
# The test skips (77) without the set.
option(SLUICE_Q4MTP_REAL_GPU "test_sycl_q4mtp on the Level Zero GPU with the real kernels (the laptop), not on the OpenCL CPU device" OFF)
if(SLUICE_SYCL AND SLUICE_TEST_TINY_QWEN4 AND (SLUICE_Q4MTP_REAL_GPU OR NOT SLUICE_SYCL_TARGET))
    if(SLUICE_Q4MTP_REAL_GPU)
        add_executable(test_sycl_q4mtp tests/test_sycl_q4mtp.cpp)
        target_compile_options(test_sycl_q4mtp PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
    else()
        add_executable(test_sycl_q4mtp tests/test_sycl_q4mtp.cpp tests/sycl_cpu_dev_gpu.cpp tests/sycl_attn_emu.cpp)
        target_compile_options(test_sycl_q4mtp PRIVATE -UNDEBUG -fsycl -fp-model=precise)
        target_compile_definitions(test_sycl_q4mtp PRIVATE Q4SNAP_JIT=1)
        target_link_options(test_sycl_q4mtp PRIVATE -fsycl-device-code-split=per_kernel) # the joint_matrix kernels of kernels.cpp cannot be built for the CPU device: one module a kernel, so only the ones that run are built
    endif()
    target_link_libraries(test_sycl_q4mtp PRIVATE sluicecore)
    add_test(NAME sycl_q4mtp COMMAND ${CMAKE_SOURCE_DIR}/tests/test_sycl_q4mtp.sh ${SLUICE_TEST_TINY_QWEN4} ${CMAKE_BINARY_DIR})
    set_tests_properties(sycl_q4mtp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3000 RESOURCE_LOCK model)
endif()

# The reduced draft vocabulary's host state on its own (no SYCL, no model; AddressSanitizer + UBSan): two vocabularies in one process, a session boundary, bounds.
add_test(NAME mtp_vocab COMMAND ${CMAKE_SOURCE_DIR}/tests/test_mtp_vocab.sh ${CMAKE_BINARY_DIR})
