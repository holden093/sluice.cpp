# The GPU path tests below require a tiny qwen4exp .sluice v1 fixture with XE2_* routed experts (legacy tiny-q4k.gguf was retired, and tiny-bf16.gguf is CPU-only for 3-part gated MoE).
# Until ${SLUICE_TEST_TINY_QWEN4}/tiny-xe2.sluice exists, each test skips cleanly (exit 77) with a message naming the missing fixture.
set(_tiny_q4_sluice "${SLUICE_TEST_TINY_QWEN4}/tiny-xe2.sluice")
# The clean stop at the GPU attention reach (docs/dev/testing.md, "gpu_reach"). On a machine without a Level Zero GPU the GPU backend of sluice and sluice-server runs on the OpenCL CPU device:
# tests/gpu_cpu_dev.cpp replaces src/sycl/sycl_mem.cpp and tests/gpu_cpu_attn.cpp replaces src/sycl/kernels_attn.cpp (no matrix engine on that device) in two test-only programs. JIT build only (-DSLUICE_SYCL_TARGET=, an AOT image has no code for that device) and the tiny Qwen4 set.
if(SLUICE_SYCL AND NOT SLUICE_SYCL_TARGET AND SLUICE_TEST_TINY_QWEN4)
    set_source_files_properties(tests/gpu_cpu_dev.cpp tests/gpu_cpu_attn.cpp PROPERTIES COMPILE_OPTIONS "-fsycl")
    add_executable(sluice_cpudev src/main.c tests/gpu_cpu_dev.cpp tests/gpu_cpu_attn.cpp)
    target_include_directories(sluice_cpudev PRIVATE src)
    target_link_libraries(sluice_cpudev PRIVATE sluicecore)
    include(${CMAKE_SOURCE_DIR}/cmake/server_web_assets.cmake)
    add_executable(sluice_server_cpudev bridge/server_main.c src/server/server.c src/server/json.c src/server/request.c src/server/api.c src/server/messages.c src/server/prefix.c tests/gpu_cpu_dev.cpp tests/gpu_cpu_attn.cpp ${SLUICE_WEB_ASSETS_C})
    target_include_directories(sluice_server_cpudev PRIVATE src src/server bridge)
    target_link_libraries(sluice_server_cpudev PRIVATE sluice_engine_real)
    foreach(t sluice_cpudev sluice_server_cpudev)
        target_link_options(${t} PRIVATE -fsycl-device-code-split=per_kernel) # the joint_matrix kernels of kernels.cpp cannot be built for the CPU device: one module a kernel, only the ones that run are built
    endforeach()
    add_test(NAME gpu_reach COMMAND sh -c "m=\"$1\"; shift; if [ ! -f \"$m\" ]; then echo \"gpu_reach: missing tiny .sluice XE2 fixture ($m): skipped\"; exit 77; fi; exec \"$@\"" _ ${_tiny_q4_sluice} python3 -I ${CMAKE_SOURCE_DIR}/tests/test_reach_gpu.py $<TARGET_FILE:sluice_cpudev> $<TARGET_FILE:sluice_server_cpudev> ${_tiny_q4_sluice} ${CMAKE_BINARY_DIR}/gpu_reach_work)
    set_tests_properties(gpu_reach PROPERTIES TIMEOUT 3600 SKIP_RETURN_CODE 77)
    add_executable(test_engine_points_cpudev tests/engine_real/test_engine_points.c tests/gpu_cpu_dev.cpp tests/gpu_cpu_attn.cpp)
    target_compile_options(test_engine_points_cpudev PRIVATE -UNDEBUG)
    target_include_directories(test_engine_points_cpudev PRIVATE tests src bridge src/server)
    target_link_libraries(test_engine_points_cpudev PRIVATE sluice_engine_real)
    target_link_options(test_engine_points_cpudev PRIVATE -fsycl-device-code-split=per_kernel)
endif()
# The serving engine on the GPU path (docs/dev/testing.md, "m2_points_gpu, m2_server_gpu"), with the tiny Qwen4: a JIT build runs it on the OpenCL CPU device with the programs above (one-row
# batches), the default build on the Level Zero GPU with the real programs. Both skip (77) where there is no device or no tiny .sluice XE2 fixture; without a Level Zero GPU the default build still checks the fallback's state key.
if(SLUICE_SYCL AND SLUICE_TEST_TINY_QWEN4)
    set(GPU_ENV "SLUICE_GPU_SPARSE=1")
    if(NOT SLUICE_SYCL_TARGET)
        set(_points test_engine_points_cpudev)
        set(_server sluice_server_cpudev)
        set(_cli sluice_cpudev)
        set(_device "ONEAPI_DEVICE_SELECTOR=opencl:cpu;SYCL_CACHE_PERSISTENT=1;SYCL_CACHE_DIR=${CMAKE_BINARY_DIR}/gpu_server_sycl_cache")
        set(_points_batch "SLUICE_TEST_POINTS_UBATCH=1")
        set(_points_gpu require) # the stand-in device is there or the program says why and skips
        set(_server_batch "SLUICE_TEST_SERVER_UBATCH=1")
    else()
        set(_points test_engine_points)
        set(_server sluice-server)
        set(_cli sluice)
        set(_device "")
        set(_points_batch "")
        set(_points_gpu 1)
        set(_server_batch "")
    endif()
    add_test(NAME m2_points_gpu COMMAND sh -c "m=\"$1\"; shift; if [ ! -f \"$m\" ]; then echo \"m2_points_gpu: missing tiny .sluice XE2 fixture ($m): skipped\"; exit 77; fi; exec \"$@\"" _ ${_tiny_q4_sluice} $<TARGET_FILE:${_points}> ${CMAKE_BINARY_DIR}/m2_points_gpu_work)
    set_tests_properties(m2_points_gpu PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3600
        ENVIRONMENT "${GPU_ENV};${_device};${_points_batch};SLUICE_TEST_POINTS_GPU=${_points_gpu};SLUICE_TEST_TINY_QWEN4_GGUF=${_tiny_q4_sluice}")
    # drafting, restore points with the draft head's state and the rollback after a rejected draft: a synthetic qwen4exp model with MTP on the GPU path.
    if(NOT SLUICE_SYCL_TARGET)
        set(_q4_mtp_batch "SLUICE_TEST_POINTS_UBATCH=3")
    else()
        set(_q4_mtp_batch "")
    endif()
    add_test(NAME m2_points_gpu_q4_mtp COMMAND ${_points} ${CMAKE_BINARY_DIR}/m2_points_gpu_q4_mtp_work)
    set_tests_properties(m2_points_gpu_q4_mtp PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3600
        ENVIRONMENT "${GPU_ENV};${_device};${_q4_mtp_batch};SLUICE_TEST_POINTS_GPU=${_points_gpu};SLUICE_TEST_POINTS_Q4_MTP=1")
    # two tests, so that each stays inside its timeout on the CPU device
    set(_cases_m2_server_gpu gpu_device gpu_parity gpu_draft)
    set(_cases_m2_server_gpu_turns gpu_turns gpu_cancel)
    foreach(t m2_server_gpu m2_server_gpu_turns)
        add_test(NAME ${t} COMMAND sh -c "m=\"$1\"; shift; if [ ! -f \"$m\" ]; then echo \"${t}: missing tiny .sluice XE2 fixture ($m): skipped\"; exit 77; fi; exec \"$@\"" _ ${_tiny_q4_sluice} python3 -I ${CMAKE_SOURCE_DIR}/tests/engine_real/test_server_bin.py $<TARGET_FILE:${_server}> $<TARGET_FILE:${_cli}> $<TARGET_FILE:make_synth> $<TARGET_FILE:chat_turns> ${CMAKE_BINARY_DIR}/${t}_work ${_cases_${t}})
        set_tests_properties(${t} PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3600
            ENVIRONMENT "${_device};${_server_batch};SLUICE_TEST_SERVER_GPU=1;SLUICE_TEST_TINY_QWEN4_GGUF=${_tiny_q4_sluice}")
    endforeach()
endif()
