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

# Backends. ENGINE_VULKAN (default) is the integrated-GPU backend (--gpu, src/gpu.c). ENGINE_SYCL builds the
# SYCL memory layer (src/sycl/) with icpx: configure with -DCMAKE_CXX_COMPILER=icpx (see tools/sycl/engine_build.sh).
# The SYCL cache is pieces, and gpu.c imports the cache as one region, so the two do not combine.
option(ENGINE_VULKAN "Build the Vulkan GPU backend" ON)
option(ENGINE_SYCL "Build the SYCL memory layer (needs icpx and Level Zero)" OFF)
# Device code is compiled ahead of time for this GPU (Lunar Lake, Xe2): without it the first run of a new binary JIT-compiles every kernel (7 s
# in the Y4 round-1 review). "" gives the old spir64 JIT build. The binary then runs only on that GPU (a different one fails to find a kernel).
set(ENGINE_SYCL_TARGET "intel_gpu_lnl_m" CACHE STRING "icpx -fsycl-targets value for the SYCL kernels, empty for JIT")
if(ENGINE_SYCL_TARGET)
    set(SYCL_AOT -fsycl-targets=${ENGINE_SYCL_TARGET})
endif()
if(ENGINE_SYCL AND ENGINE_VULKAN)
    message(FATAL_ERROR "ENGINE_SYCL=ON needs -DENGINE_VULKAN=OFF: gpu.c imports the expert cache as one region and the SYCL cache is pieces")
endif()

set(ENGINE_SOURCES
    src/util.c src/gguf.c src/tables.c src/quant.c src/tokenizer.c
    src/pool.c src/expert_cache.c src/model.c src/sampler.c src/prompt_cache.c src/governor.c)
set(ENGINE_LIBS m pthread)

# The Vulkan backend needs the loader and headers. Its shaders are compiled by
# src/shaders/build.sh and committed as .spv, which are embedded here.
if(ENGINE_VULKAN)
    find_library(VULKAN_LOADER NAMES libvulkan.so.1 vulkan REQUIRED)
    find_path(VULKAN_INCLUDE vulkan/vulkan.h REQUIRED)
    file(GLOB SPV_FILES ${CMAKE_SOURCE_DIR}/src/shaders/*.spv)
    add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/gpu_spv.c
        COMMAND ${CMAKE_COMMAND} -DDIR=${CMAKE_SOURCE_DIR}/src/shaders -DOUT=${CMAKE_BINARY_DIR}/gpu_spv.c -P ${CMAKE_SOURCE_DIR}/cmake/embed_spv.cmake
        DEPENDS ${SPV_FILES} ${CMAKE_SOURCE_DIR}/cmake/embed_spv.cmake)
    list(APPEND ENGINE_SOURCES src/gpu.c ${CMAKE_BINARY_DIR}/gpu_spv.c)
    list(APPEND ENGINE_LIBS ${VULKAN_LOADER})
elseif(NOT ENGINE_SYCL)
    list(APPEND ENGINE_SOURCES src/sycl/gpu_stub.c)
endif()

if(ENGINE_SYCL)
    enable_language(CXX)
    set(CMAKE_CXX_STANDARD 17)
    list(APPEND ENGINE_SOURCES src/sycl/sycl_mem.cpp src/sycl/kernels.cpp src/sycl/kernels_misc.cpp src/sycl/kernels_attn.cpp src/sycl/gpu_sycl.cpp)
    list(APPEND ENGINE_LIBS ze_loader)
endif()

add_library(enginecore STATIC ${ENGINE_SOURCES})
target_include_directories(enginecore PUBLIC src)
target_link_libraries(enginecore PUBLIC ${ENGINE_LIBS})
if(ENGINE_VULKAN)
    target_include_directories(enginecore PUBLIC ${VULKAN_INCLUDE})
    set_source_files_properties(${CMAKE_BINARY_DIR}/gpu_spv.c PROPERTIES COMPILE_OPTIONS "-w")
endif()
if(ENGINE_SYCL)
    # The C sources stay C11 and are built by the C compiler you configure (tools/sycl/engine_build.sh uses gcc).
    # An icx-built engine has different float results (icx defaults to fast-math), so do not use icx for C.
    # Only sycl_mem.cpp (and tests/test_sycl_mem.cpp) are C++ with -fsycl. The link is done by icpx, which needs
    # -fsycl for libsycl. -no-intel-lib=libimf is required there: otherwise icpx links Intel's libimf statically
    # and the binary defines its own expf/exp/logf/powf, replacing glibc's (vec_sigmoid and the softmax use libm
    # expf on purpose, AGENTS.md), and the CPU results change. Every target linked by icpx gets both options.
    target_compile_definitions(enginecore PUBLIC ENGINE_SYCL=1)
    # Device division and sqrt are not IEEE-correct by default (up to 2 ulp off the CPU's). Quantization scales must
    # equal the CPU's bit for bit. The device image is finished at the link, so -foffload-fp32-prec-div and
    # -foffload-fp32-prec-sqrt take effect there (without them at the link division stays inexact: mutation F_link of
    # the Y1 review fails); they are also passed at the compile of the unit with SYCL kernels, for consistency (mutation
    # F_comp passes without them there). -fp-model=precise is required at the compile: it stops the compiler rewriting
    # x / 127 as a multiplication (mutation F_prec fails). tests/test_sycl_kernels.cpp checks the result with a self-test.
    set_source_files_properties(src/sycl/sycl_mem.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT}")
    # gpu_sycl.cpp (Y4, the SYCL GPU backend) has host float code (1 / sqrtf(S)) that must equal gcc's: no fast-math.
    set_source_files_properties(src/sycl/gpu_sycl.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise")
    set_source_files_properties(src/sycl/kernels.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/kernels_misc.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/kernels_attn.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    target_link_options(enginecore PUBLIC -fsycl ${SYCL_AOT} -no-intel-lib=libimf -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
endif()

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
if(ENGINE_VULKAN)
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
    # (Vulkan, or SYCL in a build with ENGINE_SYCL=ON.)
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
    if(ENGINE_VULKAN)
        add_executable(test_gpu tests/test_gpu.c)
        target_link_libraries(test_gpu PRIVATE enginecore)
        add_test(NAME gpu_kernels COMMAND test_gpu ${ENGINE_TEST_MODEL})
        set_tests_properties(gpu_kernels PROPERTIES SKIP_RETURN_CODE 77)
        # the same checks with the cooperative-matrix kernels (mx.comp) off, so mt.comp stays tested
        add_test(NAME gpu_kernels_mt COMMAND test_gpu ${ENGINE_TEST_MODEL})
        set_tests_properties(gpu_kernels_mt PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT ENGINE_GPU_NO_COOPMAT=1)
    endif()
    add_test(NAME cli
             COMMAND ${CMAKE_SOURCE_DIR}/tests/test_cli.sh ${ENGINE_TEST_MODEL} ${CMAKE_BINARY_DIR})
endif()

# Y0: the SYCL memory layer (fixed regions, expert cache pieces). The test skips (77) with no Level Zero GPU.
if(ENGINE_SYCL)
    add_executable(test_sycl_mem tests/test_sycl_mem.cpp)
    target_compile_options(test_sycl_mem PRIVATE -UNDEBUG -fsycl ${SYCL_AOT})
    target_link_libraries(test_sycl_mem PRIVATE enginecore)
    if(ENGINE_TEST_MODEL)
        add_test(NAME sycl_mem COMMAND test_sycl_mem ${ENGINE_TEST_MODEL})
    else()
        add_test(NAME sycl_mem COMMAND test_sycl_mem)
    endif()
    set_tests_properties(sycl_mem PROPERTIES SKIP_RETURN_CODE 77)
    # Y1: SYCL kernels against the CPU on real weights. -fp-model=precise keeps the host reference division exact.
    if(ENGINE_TEST_MODEL)
        add_executable(test_sycl_kernels tests/test_sycl_kernels.cpp)
        target_compile_options(test_sycl_kernels PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
        target_link_libraries(test_sycl_kernels PRIVATE enginecore)
        add_test(NAME sycl_kernels COMMAND test_sycl_kernels ${ENGINE_TEST_MODEL})
        set_tests_properties(sycl_kernels PROPERTIES SKIP_RETURN_CODE 77)
        # Y4: the SYCL forward pass against the CPU path, rollback fallback and the deferred piece frees inside a GPU decode.
        add_executable(test_sycl_gpu tests/test_sycl_gpu.cpp)
        target_compile_options(test_sycl_gpu PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
        target_link_libraries(test_sycl_gpu PRIVATE enginecore)
        add_test(NAME sycl_gpu COMMAND test_sycl_gpu ${ENGINE_TEST_MODEL})
        set_tests_properties(sycl_gpu PROPERTIES SKIP_RETURN_CODE 77)
        # the real-layer expert case reads tests/data/experts-l18-1314.i32 (layer 18 of an engine --dump-experts file, tools/sycl/cut_layer.py); a missing file fails the test
        set_tests_properties(sycl_kernels PROPERTIES ENVIRONMENT "SYCL_LAYER_DUMP=${CMAKE_SOURCE_DIR}/tests/data/experts-l18-1314.i32")
    endif()
endif()
