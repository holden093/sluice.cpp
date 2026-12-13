# The clean stop at the GPU attention reach (docs/dev/testing.md, "gpu_reach"). On a machine without a Level Zero GPU the GPU backend of sluice and sluice-server runs on the OpenCL CPU device:
# tests/gpu_cpu_dev.cpp replaces src/sycl/sycl_mem.cpp and tests/gpu_cpu_attn.cpp replaces src/sycl/kernels_attn.cpp (no matrix engine on that device) in two test-only programs. JIT build only (-DSLUICE_SYCL_TARGET=, an AOT image has no code for that device) and the tiny Qwen4 set.
if(SLUICE_SYCL AND NOT SLUICE_SYCL_TARGET AND SLUICE_TEST_TINY_QWEN4)
    set_source_files_properties(tests/gpu_cpu_dev.cpp tests/gpu_cpu_attn.cpp PROPERTIES COMPILE_OPTIONS "-fsycl")
    add_executable(sluice_cpudev src/main.c tests/gpu_cpu_dev.cpp tests/gpu_cpu_attn.cpp)
    target_include_directories(sluice_cpudev PRIVATE src)
    target_link_libraries(sluice_cpudev PRIVATE sluicecore)
    add_executable(sluice_server_cpudev bridge/server_main.c src/server/server.c src/server/json.c src/server/request.c src/server/api.c src/server/messages.c src/server/prefix.c tests/gpu_cpu_dev.cpp tests/gpu_cpu_attn.cpp)
    target_include_directories(sluice_server_cpudev PRIVATE src src/server bridge)
    target_link_libraries(sluice_server_cpudev PRIVATE sluice_engine_real)
    foreach(t sluice_cpudev sluice_server_cpudev)
        target_link_options(${t} PRIVATE -fsycl-device-code-split=per_kernel) # the joint_matrix kernels of kernels.cpp cannot be built for the CPU device: one module a kernel, only the ones that run are built
    endforeach()
    add_test(NAME gpu_reach COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/test_reach_gpu.py $<TARGET_FILE:sluice_cpudev> $<TARGET_FILE:sluice_server_cpudev> ${SLUICE_TEST_TINY_QWEN4}/gguf/tiny-q4k.gguf ${CMAKE_BINARY_DIR}/gpu_reach_work)
    set_tests_properties(gpu_reach PROPERTIES TIMEOUT 3600 SKIP_RETURN_CODE 77)
endif()
