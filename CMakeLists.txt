cmake_minimum_required(VERSION 3.20)
project(engine C)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)

# Built for this machine only: AVX-VNNI-INT8 and F16C are required.
add_compile_options(-march=native -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion)
set(CMAKE_C_FLAGS_RELEASE "-O3 -fno-math-errno")

# The GPU backend (--gpu) needs the Vulkan loader and headers. Its shaders are compiled by
# src/shaders/build.sh and committed as .spv, which are embedded here.
find_library(VULKAN_LOADER NAMES libvulkan.so.1 vulkan REQUIRED)
find_path(VULKAN_INCLUDE vulkan/vulkan.h REQUIRED)
file(GLOB SPV_FILES ${CMAKE_SOURCE_DIR}/src/shaders/*.spv)
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/gpu_spv.c
    COMMAND ${CMAKE_COMMAND} -DDIR=${CMAKE_SOURCE_DIR}/src/shaders -DOUT=${CMAKE_BINARY_DIR}/gpu_spv.c -P ${CMAKE_SOURCE_DIR}/cmake/embed_spv.cmake
    DEPENDS ${SPV_FILES} ${CMAKE_SOURCE_DIR}/cmake/embed_spv.cmake)

add_library(enginecore STATIC
    src/util.c src/gguf.c src/tables.c src/quant.c src/tokenizer.c
    src/pool.c src/expert_cache.c src/model.c src/sampler.c src/prompt_cache.c src/governor.c
    src/gpu.c ${CMAKE_BINARY_DIR}/gpu_spv.c)
target_include_directories(enginecore PUBLIC src ${VULKAN_INCLUDE})
target_link_libraries(enginecore PUBLIC m pthread ${VULKAN_LOADER})
set_source_files_properties(${CMAKE_BINARY_DIR}/gpu_spv.c PROPERTIES COMPILE_OPTIONS "-w")

add_executable(engine src/main.c)
target_link_libraries(engine PRIVATE enginecore)

enable_testing()

# assert() must stay active in tests, whatever the build type.
add_executable(test_expert_cache tests/test_expert_cache.c)
target_compile_options(test_expert_cache PRIVATE -UNDEBUG)
target_link_libraries(test_expert_cache PRIVATE enginecore)
add_test(NAME expert_cache COMMAND test_expert_cache)

add_executable(test_sampler tests/test_sampler.c)
target_compile_options(test_sampler PRIVATE -UNDEBUG)
target_link_libraries(test_sampler PRIVATE enginecore)
add_test(NAME sampler COMMAND test_sampler)

add_executable(test_governor tests/test_governor.c)
target_compile_options(test_governor PRIVATE -UNDEBUG)
target_link_libraries(test_governor PRIVATE enginecore)
add_test(NAME governor COMMAND test_governor)

add_executable(test_kernels tests/test_kernels.c)
target_compile_options(test_kernels PRIVATE -UNDEBUG)
target_link_libraries(test_kernels PRIVATE enginecore)
add_test(NAME kernels COMMAND test_kernels)

# Phase 10 Step 3a: read-rate probe (pool, pthreads, io_uring) over the real expert spans.
add_executable(io_probe tools/io_probe.c)
target_link_libraries(io_probe PRIVATE enginecore)

# Phase 9 trial. Standalone: the engine does not link Vulkan. The test skips with no iGPU.
if(VULKAN_LOADER AND VULKAN_INCLUDE)
    add_executable(igpu_attn tools/igpu_attn.c)
    target_include_directories(igpu_attn PRIVATE ${VULKAN_INCLUDE})
    target_link_libraries(igpu_attn PRIVATE enginecore ${VULKAN_LOADER})
    add_test(NAME igpu_attn COMMAND igpu_attn --synthetic --spv ${CMAKE_SOURCE_DIR}/tools/igpu)
    set_tests_properties(igpu_attn PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(igpu_gpu tools/igpu_gpu.c)
    target_include_directories(igpu_gpu PRIVATE ${VULKAN_INCLUDE})
    target_link_libraries(igpu_gpu PRIVATE enginecore ${VULKAN_LOADER})
    if(ENGINE_TEST_MODEL)
        add_test(NAME igpu_gpu COMMAND igpu_gpu --model ${ENGINE_TEST_MODEL} --verify-kernels --verify-gdn --spv ${CMAKE_SOURCE_DIR}/tools/igpu)
        set_tests_properties(igpu_gpu PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

# Pass -DENGINE_TEST_MODEL=path.gguf after running tools/build_reference.sh.
if(ENGINE_TEST_MODEL)
    add_test(NAME io_probe COMMAND io_probe ${ENGINE_TEST_MODEL} --check)
    add_test(NAME reference
             COMMAND ${CMAKE_SOURCE_DIR}/tests/verify_reference.sh ${ENGINE_TEST_MODEL} ${CMAKE_BINARY_DIR} --cpu)
    # The same check on the GPU, the default. Skipped without an integrated GPU.
    add_test(NAME reference_gpu
             COMMAND ${CMAKE_SOURCE_DIR}/tests/verify_reference.sh ${ENGINE_TEST_MODEL} ${CMAKE_BINARY_DIR} --gpu)
    set_tests_properties(reference_gpu PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(test_rollback tests/test_rollback.c)
    target_compile_options(test_rollback PRIVATE -UNDEBUG)
    target_link_libraries(test_rollback PRIVATE enginecore)
    add_test(NAME rollback COMMAND test_rollback ${ENGINE_TEST_MODEL})
    add_executable(test_prompt_cache tests/test_prompt_cache.c)
    target_compile_options(test_prompt_cache PRIVATE -UNDEBUG)
    target_link_libraries(test_prompt_cache PRIVATE enginecore)
    add_test(NAME prompt_cache COMMAND test_prompt_cache ${ENGINE_TEST_MODEL})
    add_executable(test_gpu tests/test_gpu.c)
    target_link_libraries(test_gpu PRIVATE enginecore)
    add_test(NAME gpu_kernels COMMAND test_gpu ${ENGINE_TEST_MODEL})
    set_tests_properties(gpu_kernels PROPERTIES SKIP_RETURN_CODE 77)
    # the same checks with the cooperative-matrix kernels (mx.comp) off, so mt.comp stays tested
    add_test(NAME gpu_kernels_mt COMMAND test_gpu ${ENGINE_TEST_MODEL})
    set_tests_properties(gpu_kernels_mt PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT ENGINE_GPU_NO_COOPMAT=1)
    add_test(NAME cli
             COMMAND ${CMAKE_SOURCE_DIR}/tests/test_cli.sh ${ENGINE_TEST_MODEL} ${CMAKE_BINARY_DIR})
endif()
