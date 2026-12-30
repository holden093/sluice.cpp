cmake_minimum_required(VERSION 3.20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # tests/check_layering.py preprocesses every translation unit of src/ and bridge/ with the build's own flags (compile_commands.json)

# The version of the programs, in this one place (docs/dev/build.md, "The version"). A new version needs its heading in CHANGELOG.md.
set(SLUICE_VERSION 0.0.1)

# Only the engine-independent server core and its tests (no oneAPI, no engine sources): cmake/server_core.cmake.
option(SLUICE_AGENT "Also build sluice-agent, the coding agent that talks to sluice-server (cmake/agent.cmake), and its tests and fuzz replays" ON)
option(SLUICE_PACKAGE "The programs do not look for their data files in the source tree and do not hold its path (tools/package.sh; docs/dev/build.md, The package)" OFF)
option(SLUICE_SERVER_CORE_ONLY "Build only the server core (src/server/) and its tests, without the engine" OFF)
if(SLUICE_SERVER_CORE_ONLY)
    project(sluice VERSION ${SLUICE_VERSION} LANGUAGES C)
    include(cmake/server_core.cmake)
    include(cmake/fuzz_parsers.cmake)
    include(cmake/download.cmake)
    if(SLUICE_AGENT)
        include(cmake/agent.cmake)
        include(cmake/cpu_check.cmake)
        include(cmake/fuzz_agent.cmake)
    endif()
    return()
endif()

# sluice is a SYCL / Level Zero program: a plain configure builds the SYCL backend (the default GPU path) and needs the
# oneAPI DPC++ compiler (icpx), the Level Zero loader and UMF. -DSLUICE_SYCL=OFF builds a CPU-only sluice (no oneAPI).
option(SLUICE_SYCL "Build the SYCL GPU backend (needs the oneAPI icpx, Level Zero and UMF); OFF builds a CPU-only sluice" ON)
set(SLUICE_ONEAPI_ROOT "" CACHE PATH "oneAPI root to search for icpx and UMF (default: $ONEAPI_ROOT, then /opt/intel/oneapi, then PATH)")
# Device code is compiled ahead of time for this GPU (Lunar Lake, Xe2): without it the first run of a new binary JIT-compiles every kernel (7 s
# in the Y4 round-1 review). "" gives the old spir64 JIT build. The binary then runs only on that GPU (a different one fails to find a kernel).
set(SLUICE_SYCL_TARGET "intel_gpu_lnl_m" CACHE STRING "icpx -fsycl-targets value for the SYCL kernels, empty for JIT")

# The compilers are chosen before project(): C by gcc, C++ (src/sycl/*.cpp) by icpx. An icx-built C part has different float
# results (icx defaults to fast-math), so icx is never used for C.
if(SLUICE_SYCL)
    set(_oneapi_roots "")
    if(SLUICE_ONEAPI_ROOT)
        list(APPEND _oneapi_roots ${SLUICE_ONEAPI_ROOT})
        set(_no_path NO_DEFAULT_PATH)
        set(_path_note "")
    else()
        if(DEFINED ENV{ONEAPI_ROOT})
            list(APPEND _oneapi_roots $ENV{ONEAPI_ROOT})
        endif()
        list(APPEND _oneapi_roots /opt/intel/oneapi)
        set(_no_path "")
        set(_path_note " and PATH")
    endif()
    if(NOT CMAKE_CXX_COMPILER)
        set(_icpx_hints "")
        foreach(_r ${_oneapi_roots})
            file(GLOB _versions ${_r}/compiler/*/bin)
            list(SORT _versions ORDER DESCENDING)
            list(APPEND _icpx_hints ${_r}/compiler/latest/bin ${_versions})
        endforeach()
        find_program(SLUICE_ICPX icpx HINTS ${_icpx_hints} ${_no_path})
        if(NOT SLUICE_ICPX)
            message(FATAL_ERROR "sluice needs the oneAPI DPC++ compiler `icpx` for its SYCL backend, and none was found "
                "(searched ${_oneapi_roots}${_path_note}).\n"
                "  - Install the Intel oneAPI DPC++/C++ compiler, or point -DSLUICE_ONEAPI_ROOT=<dir> at it "
                "(or source setvars.sh so that icpx is on PATH).\n"
                "  - For a CPU-only build without oneAPI configure with -DSLUICE_SYCL=OFF.")
        endif()
        set(CMAKE_CXX_COMPILER ${SLUICE_ICPX})
    elseif(NOT EXISTS "${CMAKE_CXX_COMPILER}")
        find_program(_cxx_given ${CMAKE_CXX_COMPILER} ${_no_path})
        if(NOT _cxx_given)
            message(FATAL_ERROR "CMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} was not found; the SYCL backend needs the oneAPI icpx. "
                "Fix the path, or configure with -DSLUICE_SYCL=OFF for a CPU-only sluice without oneAPI.")
        endif()
    endif()
    if(NOT CMAKE_C_COMPILER)
        find_program(SLUICE_GCC gcc)
        if(SLUICE_GCC)
            set(CMAKE_C_COMPILER ${SLUICE_GCC})
        endif()
    endif()
    project(sluice VERSION ${SLUICE_VERSION} LANGUAGES C CXX)
else()
    project(sluice VERSION ${SLUICE_VERSION} LANGUAGES C)
endif()

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)

# Built for the CPU of this machine, unless SLUICE_MARCH says otherwise: AVX2, FMA, F16C, and either AVX-VNNI-INT8 or AVX-VNNI are required.
# The CPU target of every source but src/cpu_check.c, which stops the programs on a CPU without them (cmake/cpu_check.cmake). "native" (the default) is the machine that builds. On a machine that lacks AVX-VNNI-INT8 and AVX-VNNI (or to test Lunar Lake on a machine without AVX-VNNI-INT8),
# build for the target that the tests will run on, for instance -DSLUICE_MARCH=lunarlake, and run the tests under an emulator (docs/dev/build.md). The package is built for lunarlake too (tools/package.sh).
set(SLUICE_MARCH "native" CACHE STRING "the value of -march= for every source but src/cpu_check.c (native: the machine that builds; raptorlake: AVX-VNNI fallback; lunarlake: AVX-VNNI-INT8)")
add_compile_options(-march=${SLUICE_MARCH} -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion)
set(CMAKE_C_FLAGS_RELEASE "-O3 -fno-math-errno")

# Leak and memory-error checks (docs/dev/testing.md): -DSLUICE_SANITIZE=address (or undefined, address,undefined) with
# -DSLUICE_SYCL=OFF instruments the C sources. Nothing is mlocked in such a build (ASan makes munlock a no-op, which would make
# MADV_DONTNEED fail on a locked range). Never for a measurement build.
set(SLUICE_SANITIZE "" CACHE STRING "-fsanitize= value for a CPU-only checking build (address, undefined, ...); empty for none")
if(SLUICE_SANITIZE)
    if(SLUICE_SYCL)
        message(FATAL_ERROR "SLUICE_SANITIZE needs a CPU-only build: configure with -DSLUICE_SYCL=OFF (icpx's sanitizer instruments the device code and reports on imported memory)")
    endif()
    add_compile_options(-fsanitize=${SLUICE_SANITIZE} -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=${SLUICE_SANITIZE})
    add_compile_definitions(SLUICE_NO_MLOCK=1)
    message(STATUS "sluice: sanitizer build (-fsanitize=${SLUICE_SANITIZE}), memory is not locked")
endif()

if(SLUICE_SYCL)
    set(CMAKE_CXX_STANDARD 17)
    if(SLUICE_SYCL_TARGET)
        set(SYCL_AOT -fsycl-targets=${SLUICE_SYCL_TARGET})
    endif()
    # The oneAPI runtime: libsycl and libur_loader live in the compiler's lib directory (next to bin/icpx), libumf in the umf
    # component (paths are kept unresolved: the lib directory holds symlinks that are relative to it). The binary records both directories as RPATH (link options below) and links libumf itself, so it runs
    # without LD_LIBRARY_PATH.
    get_filename_component(_icpx_real "${CMAKE_CXX_COMPILER}" ABSOLUTE)
    get_filename_component(_icpx_bin ${_icpx_real} DIRECTORY)
    get_filename_component(_compiler_root ${_icpx_bin} DIRECTORY)
    get_filename_component(_components ${_compiler_root} DIRECTORY)
    get_filename_component(_components ${_components} DIRECTORY)
    set(_umf_hints "")
    foreach(_r ${_oneapi_roots} ${_components})
        file(GLOB _umf_versions ${_r}/umf/*/lib)
        list(SORT _umf_versions ORDER DESCENDING)
        list(APPEND _umf_hints ${_r}/umf/latest/lib ${_umf_versions})
    endforeach()
    find_library(SLUICE_SYCL_LIB NAMES sycl HINTS ${_compiler_root}/lib NO_DEFAULT_PATH)
    find_library(SLUICE_UR_LIB NAMES ur_loader HINTS ${_compiler_root}/lib NO_DEFAULT_PATH)
    find_library(SLUICE_UMF_LIB NAMES umf HINTS ${_umf_hints})
    find_library(SLUICE_HWLOC_LIB NAMES libhwloc.so.15 hwloc HINTS ${_compiler_root}/lib ${_components}/tcm/latest/lib)
    find_library(SLUICE_ZE_LIB NAMES ze_loader)
    find_path(SLUICE_ZE_INCLUDE level_zero/ze_api.h)
    set(_missing "")
    if(NOT SLUICE_SYCL_LIB OR NOT SLUICE_UR_LIB)
        string(APPEND _missing "  - libsycl / libur_loader next to icpx (${_compiler_root}/lib)\n")
    endif()
    if(NOT SLUICE_UMF_LIB OR NOT SLUICE_HWLOC_LIB)
        string(APPEND _missing "  - libumf and libhwloc (oneAPI umf and tcm components, searched ${_umf_hints})\n")
    endif()
    if(NOT SLUICE_ZE_LIB OR NOT SLUICE_ZE_INCLUDE)
        string(APPEND _missing "  - the Level Zero loader library and headers (libze_loader, level_zero/ze_api.h; package level-zero-devel)\n")
    endif()
    if(_missing)
        message(FATAL_ERROR "sluice cannot build its SYCL backend; missing:\n${_missing}"
            "Install them (Intel oneAPI DPC++ compiler and runtime, Level Zero), or configure with -DSLUICE_SYCL=OFF for a CPU-only sluice.")
    endif()
    get_filename_component(SLUICE_SYCL_LIBDIR ${SLUICE_SYCL_LIB} DIRECTORY)
    get_filename_component(SLUICE_UMF_LIBDIR ${SLUICE_UMF_LIB} DIRECTORY)
    get_filename_component(SLUICE_HWLOC_LIBDIR ${SLUICE_HWLOC_LIB} DIRECTORY)
    # libhwloc may sit elsewhere (tbb/<version>/lib in the oneAPI container), so its directory is an RPATH entry too.
    set(CMAKE_BUILD_RPATH ${SLUICE_SYCL_LIBDIR} ${SLUICE_UMF_LIBDIR} ${SLUICE_HWLOC_LIBDIR})
    list(REMOVE_DUPLICATES CMAKE_BUILD_RPATH)
    message(STATUS "sluice SYCL backend: icpx ${CMAKE_CXX_COMPILER}, runtime ${SLUICE_SYCL_LIBDIR}, umf ${SLUICE_UMF_LIBDIR}, target '${SLUICE_SYCL_TARGET}'")
endif()

set(SLUICE_SOURCES
    src/util.c src/gguf.c src/sluice_fmt.c src/lora.c src/arch.c src/arch_qwen35moe.c src/arch_nemochonk.c src/tables.c src/quant.c src/quant_iq1s.c src/quant_xe2.c src/tokenizer.c src/pretok.c src/pretok_qwen35.c src/pretok_tekken.c
    src/pool.c src/expert_cache.c src/state.c src/model.c src/model_nemochonk.c src/sampler.c src/profile.c src/prompt_cache.c src/governor.c src/mem_gov.c src/repl.c src/term.c src/chat.c src/tui.c src/tools.c src/draft_ctl.c src/steer.c src/cpu_check.c)
set(SLUICE_LIBS m pthread)

add_library(sluice_yyjson STATIC third_party/yyjson/yyjson.c)
target_compile_options(sluice_yyjson PRIVATE -w)
target_include_directories(sluice_yyjson SYSTEM PUBLIC third_party/yyjson)

if(SLUICE_SYCL)
    list(APPEND SLUICE_SOURCES src/sycl/sycl_mem.cpp src/sycl/kernels.cpp src/sycl/kernels_xe2.cpp src/sycl/kernels_misc.cpp src/sycl/kernels_attn.cpp src/sycl/kernels_moe_gen.cpp src/sycl/kernels_pack.cpp src/sycl/kernels_bf16.cpp src/sycl/kernels_lp.cpp src/sycl/kernels_lora.cpp src/sycl/lp_sparse.cpp src/sycl/kernels_steer.cpp src/sycl/kernels_nemochonk.cpp src/sycl/kernels_dsa.cpp src/sycl/sycl_guard.cpp src/sycl/gpu_sycl.cpp)
    # libumf and libhwloc (which libumf needs) are linked in, kept although no symbol of them is used: the SYCL loader dlopens its
    # Level Zero adapter, whose own RUNPATH does not reach the umf directory, and libumf's RUNPATH does not reach libhwloc, so
    # they are found only because the program has already loaded them through its RPATH. Without this, device discovery fails
    # ("no SYCL device") unless LD_LIBRARY_PATH names the directories.
    list(APPEND SLUICE_LIBS ${SLUICE_ZE_LIB} -Wl,--push-state,--no-as-needed ${SLUICE_HWLOC_LIB} ${SLUICE_UMF_LIB} -Wl,--pop-state)
else()
    # CPU-only: the GPU backend is a stub that makes sluice decode on the CPU.
    list(APPEND SLUICE_SOURCES src/sycl/gpu_stub.c)
endif()

add_library(sluicecore STATIC ${SLUICE_SOURCES})
target_include_directories(sluicecore PUBLIC src)
# Where src/profile.c looks for profiles (docs/runbook/settings.md): $SLUICE_PROFILE_DIR; else <binary dir>/../share/sluice/profiles when it
# exists (the layout of cmake --install, wherever the prefix is); else the source tree's profiles/ recorded here, but not in a build for the
# package (SLUICE_PACKAGE).
if(NOT SLUICE_PACKAGE)
    target_compile_definitions(sluicecore PRIVATE SLUICE_PROFILE_SRC_DIR="${CMAKE_SOURCE_DIR}/profiles")
endif()
install(DIRECTORY profiles/ DESTINATION share/sluice/profiles)
target_link_libraries(sluicecore PUBLIC ${SLUICE_LIBS} sluice_yyjson)
if(SLUICE_SYCL)
    target_include_directories(sluicecore PUBLIC ${SLUICE_ZE_INCLUDE})
    # The C sources stay C11 and are built by gcc. Only the src/sycl/*.cpp units (and tests/test_sycl_*.cpp) are C++ with -fsycl.
    # The link is done by icpx. -no-intel-lib=libimf is required there: otherwise icpx links
    # Intel's libimf statically and the binary defines its own expf/exp/logf/powf, replacing glibc's (vec_sigmoid and the
    # softmax use libm expf on purpose, AGENTS.md), and the CPU results change. Every program that links sluicecore gets
    # -no-intel-lib=libimf, --disable-new-dtags and libsycl; only the programs that run kernels also get the device link
    # (-fsycl, the AOT target and the precision options below), through sluice_device (cmake/device_link.cmake).
    target_compile_definitions(sluicecore PUBLIC SLUICE_SYCL=1)
    # Device division and sqrt are not IEEE-correct by default (up to 2 ulp off the CPU's). Quantization scales must
    # equal the CPU's bit for bit. -foffload-fp32-prec-div and -foffload-fp32-prec-sqrt matter at the LINK, with AOT and with
    # JIT (Y6 round 2, fresh builds: flags at compile and link: pass; link only: pass; compile only: the fp self-test at the
    # start of test_sycl_kernels FAILS; neither: FAILS; dropping them from the link of an existing build and rebuilding fails
    # too). That was measured with the device code linked at the link (RDC). Since BLT B2 an ahead-of-time build compiles the src/sycl units with
    # -fno-sycl-rdc (cmake/device_link.cmake): their device link and ocloc run at the unit's compile, so for their kernels the
    # two flags must be on the compile of the kernels*.cpp units below (they reach ocloc as -ze-fp32-correctly-rounded-divide-sqrt;
    # link_classes checks it); the link still passes them for the program's own device code (tests and tools with kernels).
    # -fp-model=precise is required at the compile: it stops the compiler rewriting x / 127 as a multiplication (Y1 mutation
    # F_prec fails; not re-measured in Y6). tests/test_sycl_kernels.cpp checks the result with the fp self-test.
    # Either -foffload-fp32-prec-div or -foffload-fp32-prec-sqrt alone enables the same IGC option (precise division and sqrt
    # together); both are listed for clarity.
    set_source_files_properties(src/sycl/sycl_mem.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT}")
    set_source_files_properties(src/sycl/sycl_guard.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT}")
    # gpu_sycl.cpp (the SYCL GPU backend) has host float code (1 / sqrtf(S)) that must equal gcc's: no fast-math.
    set_source_files_properties(src/sycl/gpu_sycl.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise")
    set_source_files_properties(src/sycl/kernels.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt;-Xspirv-translator;-spirv-ext=+SPV_KHR_integer_dot_product")
    set_source_files_properties(src/sycl/kernels_xe2.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt;-Xspirv-translator;-spirv-ext=+SPV_KHR_integer_dot_product")
    set_source_files_properties(src/sycl/kernels_misc.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/kernels_bf16.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/kernels_lp.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/kernels_lora.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/lp_sparse.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise")
    set_source_files_properties(src/sycl/kernels_attn.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/kernels_moe_gen.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/kernels_pack.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/kernels_steer.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/kernels_nemochonk.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    set_source_files_properties(src/sycl/kernels_dsa.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    # --disable-new-dtags makes the RPATH (the oneAPI lib directories, CMAKE_BUILD_RPATH) a DT_RPATH, which also covers the
    # libraries the program's own libraries need (libsycl's dependencies; a DT_RUNPATH would not).
    # The device link options (-fsycl ${SYCL_AOT} -foffload-fp32-prec-div -foffload-fp32-prec-sqrt) are those of sluice_device.
    target_link_options(sluicecore PUBLIC -no-intel-lib=libimf -Wl,--disable-new-dtags)
    target_link_libraries(sluicecore PUBLIC ${SLUICE_SYCL_LIB})
endif()

add_executable(sluice src/main.c)
# E5 fix: a format string with a stray % (the usage text printed "75143f RAM") is an error, not a warning.
set_source_files_properties(src/main.c PROPERTIES COMPILE_OPTIONS "-Werror=format")
# What --version prints, for every target built from these files (sluice-agent's main file: cmake/agent.cmake).
set_source_files_properties(src/main.c bridge/server_main.c PROPERTIES COMPILE_DEFINITIONS SLUICE_VERSION="${PROJECT_VERSION}")
target_link_libraries(sluice PRIVATE sluicecore)
# The binary keeps the oneAPI library directories it was linked with (CMAKE_BUILD_RPATH) as its RPATH once installed.
set_target_properties(sluice PROPERTIES INSTALL_RPATH "${CMAKE_BUILD_RPATH}")
install(TARGETS sluice RUNTIME DESTINATION bin)
# The licence of sluice and the notices of the code in third_party/. Every installed file is listed in tools/package_files.txt.
install(FILES LICENSE CHANGELOG.md DESTINATION share/doc/sluice)
install(FILES third_party/yyjson/LICENSE DESTINATION share/doc/sluice/licenses RENAME yyjson-LICENSE)
install(FILES third_party/llhttp/LICENSE DESTINATION share/doc/sluice/licenses RENAME llhttp-LICENSE)
install(FILES third_party/llhttp/LICENSE-MIT DESTINATION share/doc/sluice/licenses RENAME llhttp-LICENSE-MIT)

enable_testing()

# Y6 checks, no model needed: no old names left in tracked files, and (SYCL builds) a plain configure selects SYCL and a
# missing oneAPI stops cmake with a message. check_cmake configures the repository three times in build/check_cmake.
add_test(NAME names COMMAND ${CMAKE_SOURCE_DIR}/tests/check_names.sh ${CMAKE_SOURCE_DIR})
# tools/setup.sh, the setup script for Ubuntu: its lists of commands, questions and refusals. Nothing is installed; no model, GPU, network or root.
add_test(NAME setup COMMAND ${CMAKE_SOURCE_DIR}/tests/test_setup.sh ${CMAKE_BINARY_DIR})
set_tests_properties(setup PROPERTIES TIMEOUT 300)
# D1: every relative link and #anchor of the tracked Markdown files resolves; every long option of --help and every config key is in the runbook. No model.
add_test(NAME doc_links COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/check_doc_links.py ${CMAKE_SOURCE_DIR})
# the layers of src/: the engine knows no server or agent, the server no agent, the agent only the engine headers it declares (tests/check_layering.py)
add_test(NAME layering COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/check_layering.py ${CMAKE_SOURCE_DIR}/src ${CMAKE_BINARY_DIR})
add_test(NAME doc_flags COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/check_doc_flags.py $<TARGET_FILE:sluice> ${CMAKE_SOURCE_DIR})
# --version of sluice and sluice-server, and the heading of CHANGELOG.md (sluice-agent has its own test, agent_version). No model.
add_test(NAME version COMMAND ${CMAKE_SOURCE_DIR}/tests/test_version.sh ${CMAKE_BINARY_DIR} ${PROJECT_VERSION} $<TARGET_FILE:sluice> $<TARGET_FILE:sluice-server>)
set_tests_properties(version PROPERTIES TIMEOUT 300)
# The tarball of the precompiled programs: tools/package.sh --cpu-only builds one from nothing, and its programs run where it is unpacked. The
# stand-in server is a target of the agent's tests. PROCESSORS: the compile uses four.
if(SLUICE_AGENT AND NOT SLUICE_PACKAGE)
    add_test(NAME package COMMAND ${CMAKE_SOURCE_DIR}/tests/test_package.sh ${CMAKE_BINARY_DIR} ${PROJECT_VERSION} $<TARGET_FILE:make_synth> $<TARGET_FILE:test_api_main>)
    set_tests_properties(package PROPERTIES TIMEOUT 900 PROCESSORS 4)
endif()
if(SLUICE_SYCL)
    add_test(NAME cmake_config COMMAND ${CMAKE_SOURCE_DIR}/tests/check_cmake.sh ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}/check_cmake)
endif()

# tools/regress.py verdict rule and tools/memwatch.py, synthetic numbers (needs python3).
add_test(NAME regress COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/test_regress.py)

# assert() must stay active in tests, whatever the build type.
add_executable(test_expert_cache tests/test_expert_cache.c)
target_compile_options(test_expert_cache PRIVATE -UNDEBUG)
target_link_libraries(test_expert_cache PRIVATE sluicecore)
add_test(NAME expert_cache COMMAND test_expert_cache)

add_executable(test_quant_xe2 tests/test_quant_xe2.c)
target_compile_options(test_quant_xe2 PRIVATE -UNDEBUG -Wall -Wextra -Wshadow)
target_link_libraries(test_quant_xe2 PRIVATE sluicecore)
add_test(NAME quant_xe2 COMMAND test_quant_xe2)
add_executable(test_memlock tests/test_memlock.c) # lowers the memlock limit itself: a shrink of the cache must not end the program
target_compile_options(test_memlock PRIVATE -UNDEBUG)
target_link_libraries(test_memlock PRIVATE sluicecore)
add_test(NAME memlock COMMAND test_memlock)
set_tests_properties(memlock PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
# E5.10 round 3: the decode's miss reads are the readers' (any online CPU), nothing busy-waits when idle. No model.
add_executable(test_miss_path tests/test_miss_path.c)
target_compile_options(test_miss_path PRIVATE -UNDEBUG)
target_link_libraries(test_miss_path PRIVATE sluicecore)
add_test(NAME miss_path COMMAND test_miss_path)

add_executable(test_expert_visits tests/test_expert_visits.c)
target_compile_options(test_expert_visits PRIVATE -UNDEBUG)
target_link_libraries(test_expert_visits PRIVATE sluicecore)
add_test(NAME expert_visits COMMAND test_expert_visits)

add_executable(test_sampler tests/test_sampler.c)
target_compile_options(test_sampler PRIVATE -UNDEBUG)
target_link_libraries(test_sampler PRIVATE sluicecore)
add_test(NAME sampler COMMAND test_sampler)

add_executable(test_sampler_penalty tests/test_sampler_penalty.c)
target_compile_options(test_sampler_penalty PRIVATE -UNDEBUG)
target_link_libraries(test_sampler_penalty PRIVATE sluicecore)
add_test(NAME sampler_penalty COMMAND test_sampler_penalty)

add_executable(test_profile tests/test_profile.c)
target_compile_options(test_profile PRIVATE -UNDEBUG)
target_link_libraries(test_profile PRIVATE sluicecore)
add_test(NAME profile COMMAND test_profile ${CMAKE_BINARY_DIR}/profile_test)

add_executable(test_arch tests/test_arch.c)
target_compile_options(test_arch PRIVATE -UNDEBUG)
target_link_libraries(test_arch PRIVATE sluicecore)
add_test(NAME arch COMMAND test_arch)

add_executable(test_nc_load tests/test_nc_load.c)
target_compile_options(test_nc_load PRIVATE -UNDEBUG)
target_link_libraries(test_nc_load PRIVATE sluicecore)
add_test(NAME nc_load COMMAND test_nc_load)

add_executable(test_nc_forward tests/test_nc_forward.c)
target_compile_options(test_nc_forward PRIVATE -UNDEBUG)
target_link_libraries(test_nc_forward PRIVATE sluicecore)
add_test(NAME nc_forward COMMAND test_nc_forward)

add_executable(test_nc_mtp tests/test_nc_mtp.c)
target_compile_options(test_nc_mtp PRIVATE -UNDEBUG)
target_link_libraries(test_nc_mtp PRIVATE sluicecore)
add_test(NAME nc_mtp COMMAND test_nc_mtp)

add_executable(test_pretok tests/test_pretok.c)
target_compile_options(test_pretok PRIVATE -UNDEBUG)
target_link_libraries(test_pretok PRIVATE sluicecore)
add_test(NAME pretok COMMAND test_pretok)

add_executable(test_tok_tekken tests/test_tok_tekken.c)
target_compile_options(test_tok_tekken PRIVATE -UNDEBUG)
target_link_libraries(test_tok_tekken PRIVATE sluicecore)
add_test(NAME tok_tekken_unit COMMAND test_tok_tekken)

add_executable(test_draft_ops tests/test_draft_ops.c)
target_compile_options(test_draft_ops PRIVATE -UNDEBUG)
target_link_libraries(test_draft_ops PRIVATE sluicecore)
add_test(NAME draft_ops COMMAND test_draft_ops ${CMAKE_BINARY_DIR}/draft_ops_test)

add_executable(test_idle_release tests/test_idle_release.c)
target_compile_options(test_idle_release PRIVATE -UNDEBUG)
target_link_libraries(test_idle_release PRIVATE sluicecore)
add_test(NAME idle_release COMMAND test_idle_release ${CMAKE_BINARY_DIR}/idle_release_test)

add_executable(test_counts tests/test_counts.c)
target_compile_options(test_counts PRIVATE -UNDEBUG)
target_link_libraries(test_counts PRIVATE sluicecore)
add_test(NAME counts COMMAND test_counts ${CMAKE_BINARY_DIR}/counts_test)

add_executable(test_schedule tests/test_schedule.c)
target_compile_options(test_schedule PRIVATE -UNDEBUG)
target_link_libraries(test_schedule PRIVATE sluicecore)
add_test(NAME schedule COMMAND test_schedule ${CMAKE_BINARY_DIR}/schedule_test)

add_executable(test_state tests/test_state.c)
target_compile_options(test_state PRIVATE -UNDEBUG)
target_link_libraries(test_state PRIVATE sluicecore)
add_test(NAME state COMMAND test_state ${CMAKE_BINARY_DIR}/state_test)

# A prompt-cache file written by the 698f758 build (tests/data/cache_698f758.pc, tests/data/cache_698f758.logits) still loads and is reused.
add_executable(test_cache_compat tests/test_cache_compat.c)
target_compile_options(test_cache_compat PRIVATE -UNDEBUG)
target_link_libraries(test_cache_compat PRIVATE sluicecore)
add_test(NAME cache_compat COMMAND test_cache_compat ${CMAKE_BINARY_DIR}/cache_compat_test ${CMAKE_SOURCE_DIR}/tests/data/cache_698f758.pc ${CMAKE_SOURCE_DIR}/tests/data/cache_698f758.logits)

add_executable(test_governor tests/test_governor.c)
target_compile_options(test_governor PRIVATE -UNDEBUG)
target_link_libraries(test_governor PRIVATE sluicecore)
add_test(NAME governor COMMAND test_governor)

# E5.3: the governor on scripted readings (the hook SLUICE_TEST_GOV_SCRIPT), its rules with the idle release. No model.
add_executable(test_governor_script tests/test_governor_script.c)
target_compile_options(test_governor_script PRIVATE -UNDEBUG)
target_link_libraries(test_governor_script PRIVATE sluicecore)
# E5.6: the offline cache study (tools/sim_hot.py) on a synthetic trace; needs python3, no model.
add_test(NAME sim_hot COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/test_sim_hot.py)
# E5.7: the pty tests' wait-until-stable helper (tests/pty_drive.py wait_stable) on a fake value; no model.
add_test(NAME pty_helper COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/pty_drive.py helper_selftest x x ${CMAKE_BINARY_DIR})
# E5.6: the hot-list preload on a synthetic model (order, free slots only, chunks, cancel, a step inside a decode dies). No model.
add_executable(test_preload tests/test_preload.c)
target_compile_options(test_preload PRIVATE -UNDEBUG)
target_link_libraries(test_preload PRIVATE sluicecore)
add_test(NAME preload COMMAND test_preload ${CMAKE_BINARY_DIR}/preload_test)
# T0: the cgroup limits when the process's cgroup path leaves the cgroup namespace (a container). No model.
add_executable(test_cgroup_escape tests/test_cgroup_escape.c)
target_compile_options(test_cgroup_escape PRIVATE -UNDEBUG)
target_link_libraries(test_cgroup_escape PRIVATE sluicecore)
add_test(NAME cgroup_escape COMMAND test_cgroup_escape ${CMAKE_BINARY_DIR}/cgroup_escape_test)
add_test(NAME cgroup_escape_nohost COMMAND test_cgroup_escape ${CMAKE_BINARY_DIR}/cgroup_escape_test_nohost nohost)
add_test(NAME cgroup_escape_dotname COMMAND test_cgroup_escape ${CMAKE_BINARY_DIR}/cgroup_escape_test_dotname dotname)
add_test(NAME cgroup_escape_laterdots COMMAND test_cgroup_escape ${CMAKE_BINARY_DIR}/cgroup_escape_test_laterdots laterdots)
add_test(NAME governor_script COMMAND test_governor_script ${CMAKE_BINARY_DIR}/governor_script_test)

add_executable(test_kernels tests/test_kernels.c)
target_compile_options(test_kernels PRIVATE -UNDEBUG)
target_link_libraries(test_kernels PRIVATE sluicecore)
add_test(NAME kernels COMMAND test_kernels)

# Phase 10 Step 3a: read-rate probe (pool, pthreads, io_uring) over the real expert spans.
add_executable(io_probe tools/io_probe.c)
target_link_libraries(io_probe PRIVATE sluicecore)

# Q4.1 round 2: unit test of tools/ref_compare.cpp (the Qwen4 noise gauge and verdict tool) on synthetic dumps; no model.
add_test(NAME ref_compare COMMAND ${CMAKE_SOURCE_DIR}/tests/test_ref_compare.sh ${CMAKE_BINARY_DIR})

# Q4.1: the Qwen4 reference oracle. Pass -DSLUICE_TEST_MODEL_QWEN4=<Qwen4-35B-A3B-...-00001-of-00002.gguf> (the second part is found beside it) and, when the
# recorded dumps are not in docs/roadmap/epic-evidence/Q4/oracle, -DSLUICE_TEST_QWEN4_ORACLE=<dir>. The tests build ref_dump_q4/ref_mtp_q4 on demand
# (tests/verify_reference_qwen4.sh, tools/build_reference.sh with REF_FLAVOR=qwen4) and skip (77) when reference/llama.cpp-qwen4 or the oracle is missing.
set(SLUICE_TEST_QWEN4_ORACLE "${CMAKE_SOURCE_DIR}/docs/roadmap/epic-evidence/Q4/oracle" CACHE PATH "directory with the recorded Qwen4 reference dumps")
if(SLUICE_TEST_MODEL_QWEN4)
    add_test(NAME reference_qwen4
             COMMAND ${CMAKE_SOURCE_DIR}/tests/verify_reference_qwen4.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE} short)
    set_tests_properties(reference_qwen4 PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model)
    add_test(NAME reference_qwen4_long
             COMMAND ${CMAKE_SOURCE_DIR}/tests/verify_reference_qwen4.sh ${SLUICE_TEST_MODEL_QWEN4} ${CMAKE_BINARY_DIR} ${SLUICE_TEST_QWEN4_ORACLE} long)
    set_tests_properties(reference_qwen4_long PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model)
endif()

# Pass -DSLUICE_TEST_MODEL=path.gguf. The reference and reference_gpu tests build ref_dump/ref_mtp into the build directory on demand
# (tests/verify_reference.sh runs tools/build_reference.sh); they fail, not skip, with the command to run if reference/llama.cpp is missing.
if(SLUICE_TEST_MODEL)
    add_test(NAME io_probe COMMAND io_probe ${SLUICE_TEST_MODEL} --check)
    add_test(NAME reference
             COMMAND ${CMAKE_SOURCE_DIR}/tests/verify_reference.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR} --cpu)
    # The same check on the GPU (SYCL), the default. Skipped without a SYCL GPU and in a CPU-only build.
    add_test(NAME reference_gpu
             COMMAND ${CMAKE_SOURCE_DIR}/tests/verify_reference.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR} --gpu)
    set_tests_properties(reference_gpu PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(test_draft_limit tests/test_draft_limit.c)
    target_compile_options(test_draft_limit PRIVATE -UNDEBUG)
    target_link_libraries(test_draft_limit PRIVATE sluicecore)
    add_test(NAME draft_limit COMMAND test_draft_limit ${SLUICE_TEST_MODEL})
    # The tokenizer alone (the vocabulary, no weights): the texts of tests/data give the recorded ids id for id.
    add_test(NAME tokenize_ids COMMAND test_pretok ${SLUICE_TEST_MODEL} ${CMAKE_SOURCE_DIR}/tests/data)
    add_executable(test_rollback tests/test_rollback.c)
    target_compile_options(test_rollback PRIVATE -UNDEBUG)
    target_link_libraries(test_rollback PRIVATE sluicecore)
    add_test(NAME rollback COMMAND test_rollback ${SLUICE_TEST_MODEL})
    add_executable(test_prompt_cache tests/test_prompt_cache.c)
    target_compile_options(test_prompt_cache PRIVATE -UNDEBUG)
    target_link_libraries(test_prompt_cache PRIVATE sluicecore)
    add_test(NAME prompt_cache COMMAND test_prompt_cache ${SLUICE_TEST_MODEL})
    add_test(NAME presets COMMAND ${CMAKE_SOURCE_DIR}/tests/test_presets.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    add_test(NAME config COMMAND ${CMAKE_SOURCE_DIR}/tests/test_config.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    add_test(NAME install_profiles COMMAND ${CMAKE_SOURCE_DIR}/tests/test_install.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    add_test(NAME draft62 COMMAND ${CMAKE_SOURCE_DIR}/tests/test_draft62.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    add_test(NAME cli
             COMMAND ${CMAKE_SOURCE_DIR}/tests/test_cli.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    # The interactive mode (-i), piped and under a pseudo-terminal (needs python3). HEAD_SLUICE/HEAD_PROFILE_DIR in the environment add the byte comparison with an older binary.
    add_test(NAME interactive
             COMMAND ${CMAKE_SOURCE_DIR}/tests/test_interactive.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    # Tool calling with the model (piped -i): the prompt with tools off, approval without a terminal, the call limit, one end-to-end task.
    add_test(NAME tools_model
             COMMAND ${CMAKE_SOURCE_DIR}/tests/test_tools_model.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    # A -DSLUICE_SANITIZE build: -i sessions (cycles, Ctrl-C hooks, drafting, tools) under LeakSanitizer.
    if(SLUICE_SANITIZE)
        add_test(NAME leaks COMMAND ${CMAKE_SOURCE_DIR}/tests/test_leaks.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
        set_tests_properties(leaks PROPERTIES RESOURCE_LOCK model)
    endif()
    # The full-screen interface (--tui) under a pseudo-terminal (needs python3).
    add_test(NAME tui
             COMMAND ${CMAKE_SOURCE_DIR}/tests/test_tui.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    # E5.3: the governor in a real run on scripted readings (SLUICE_TEST_GOV_SCRIPT): shrinks under scripted pressure, not under calm, same text.
    add_test(NAME governor_model
             COMMAND ${CMAKE_SOURCE_DIR}/tests/test_governor_model.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    # E5.1: the memory report by kind adds up to VmLck and VmRSS.
    # E5.10: the default thread count (4 on the GPU path, 8 with --cpu)
    add_test(NAME threads_default
             COMMAND ${CMAKE_SOURCE_DIR}/tests/test_threads_default.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR} ${SLUICE_SYCL})
    # E5.9: the test hooks of the speculative-prefetch study (guess files, no effect on the answer)
    add_test(NAME route_pred
             COMMAND ${CMAKE_SOURCE_DIR}/tests/test_route_pred.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    add_test(NAME mem_report
             COMMAND ${CMAKE_SOURCE_DIR}/tests/test_mem_report.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    # E5.0: SYCL errors (injected OUT_OF_RESOURCES, DEVICE_LOST, asynchronous) end the run with one clear error, by return, the terminal restored.
    if(SLUICE_SYCL)
        # E5.2: idle release of the expert cache: VmLck (the kernel's count of the locked pieces) drops, regrows at the first key, the answer is identical; --tui
        # under a pty and the -i test path. SYCL only: a CPU-only build's plain cache keeps its range locked (VmLck counts it whole) and gives back only RSS.
        add_test(NAME idle_pty
                 COMMAND ${CMAKE_SOURCE_DIR}/tests/test_idle_pty.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
        # E5.4: background growth (start small): VmLck, held growth, no import inside a forward, identical answers; the governor's budget caps it.
        add_test(NAME grow_pty
                 COMMAND ${CMAKE_SOURCE_DIR}/tests/test_grow_pty.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
        # E5.5 round 2: the governor honours the cgroup limit (a 12 GiB systemd scope, five turns, no OOM kill).
        add_test(NAME governor_cgroup
                 COMMAND ${CMAKE_SOURCE_DIR}/tests/test_governor_cgroup.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
        set_tests_properties(governor_cgroup PROPERTIES SKIP_RETURN_CODE 77)
        add_test(NAME sycl_fail
                 COMMAND ${CMAKE_SOURCE_DIR}/tests/test_sycl_fail.sh ${SLUICE_TEST_MODEL} ${CMAKE_BINARY_DIR})
    endif()
endif()

# The full-screen interface (--tui): the refusals need no model (python3 for the TERM=dumb pseudo-terminal case).
# The tool-calling module (parser, tool list, the four tools and their scope rules): no model needed.
add_executable(test_tools tests/test_tools.c)
target_compile_options(test_tools PRIVATE -UNDEBUG)
target_link_libraries(test_tools PRIVATE sluicecore)
add_test(NAME tools COMMAND test_tools ${CMAKE_SOURCE_DIR}/profiles/qwen35moe.profile ${CMAKE_BINARY_DIR}/test_tools_work)

add_test(NAME tui_refuse COMMAND ${CMAKE_SOURCE_DIR}/tests/test_tui.sh --fast ${CMAKE_BINARY_DIR})

# Y0: the SYCL memory layer (fixed regions, expert cache pieces). The test skips (77) with no Level Zero GPU.
if(SLUICE_SYCL)
    add_executable(test_sycl_mem tests/test_sycl_mem.cpp)
    target_compile_options(test_sycl_mem PRIVATE -UNDEBUG -fsycl ${SYCL_AOT})
    target_link_libraries(test_sycl_mem PRIVATE sluicecore)
    if(SLUICE_TEST_MODEL)
        add_test(NAME sycl_mem COMMAND test_sycl_mem ${SLUICE_TEST_MODEL})
    else()
        add_test(NAME sycl_mem COMMAND test_sycl_mem)
    endif()
    set_tests_properties(sycl_mem PROPERTIES SKIP_RETURN_CODE 77)
    # The launch guard: a null, unallocated or short kernel argument stops the process before the launch.
    add_executable(test_sycl_guard tests/test_sycl_guard.cpp)
    target_compile_options(test_sycl_guard PRIVATE -UNDEBUG -fsycl ${SYCL_AOT})
    target_link_libraries(test_sycl_guard PRIVATE sluicecore)
    add_test(NAME sycl_guard COMMAND test_sycl_guard)
    set_tests_properties(sycl_guard PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model)
    # Fails (not skips) when the GPU is not found, unless SLUICE_TEST_ALLOW_NO_GPU=1; see tests/check_gpu.sh.
    # The kernel-set dispatch and the buffer sizes from the model's counts: no device, no model file.
    add_executable(test_kernel_sets tests/test_kernel_sets.cpp)
    target_compile_options(test_kernel_sets PRIVATE -UNDEBUG)
    target_link_libraries(test_kernel_sets PRIVATE sluicecore)
    add_test(NAME kernel_sets COMMAND test_kernel_sets)
    add_test(NAME gpu_present COMMAND ${CMAKE_SOURCE_DIR}/tests/check_gpu.sh $<TARGET_FILE:test_sycl_mem> $<TARGET_FILE:sluice>)
    set_tests_properties(gpu_present PROPERTIES SKIP_RETURN_CODE 77)
    # Q4.10b-a: a measurement tool, not a test: the BF16 / F32 / Q8_0 matrix kernels timed on the shapes of Qwen4 (tools/sycl/bf16_bench.cpp, docs/roadmap/epic-evidence/Q4/10b-a/).
    add_executable(bf16_bench tools/sycl/bf16_bench.cpp)
    target_compile_options(bf16_bench PRIVATE -fsycl ${SYCL_AOT})
    target_link_libraries(bf16_bench PRIVATE sluicecore)
    # Q4.10k-b: the routed-expert prompt kernels on real expert tensors (tools/sycl/moe_gen_bench.cpp).
    add_executable(moe_gen_bench tools/sycl/moe_gen_bench.cpp)
    target_compile_options(moe_gen_bench PRIVATE -fsycl ${SYCL_AOT})
    target_link_libraries(moe_gen_bench PRIVATE sluicecore)
    # Q4.12k-b2-b: the dense prompt products on real matrices (tools/sycl/dense_bench.cpp).
    add_executable(dense_bench tools/sycl/dense_bench.cpp)
    target_compile_options(dense_bench PRIVATE -fsycl ${SYCL_AOT})
    target_link_libraries(dense_bench PRIVATE sluicecore)
    # QSA fix M1: one launch of the flash list attention timed on made and real cell lists (tools/sycl/lp_flash_bench.cpp); the flags of src/sycl/kernels_lp.cpp.
    add_executable(lp_flash_bench tools/sycl/lp_flash_bench.cpp)
    target_compile_options(lp_flash_bench PRIVATE -fsycl ${SYCL_AOT} -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
    target_link_libraries(lp_flash_bench PRIVATE sluicecore)
    add_executable(q4_profile tools/sycl/q4_profile.cpp)
    target_compile_options(q4_profile PRIVATE -fsycl ${SYCL_AOT})
    target_link_libraries(q4_profile PRIVATE sluicecore)
    # Q4.10k-d-draft: the packed inputs (sycl_pack.h) against the unfused chain they replace, bit for bit; needs a SYCL device, no model (carl: cpuh/build.sh on the OpenCL CPU device).
    add_executable(test_sycl_pack tests/test_sycl_pack.cpp)
    target_compile_options(test_sycl_pack PRIVATE -UNDEBUG -fsycl ${SYCL_AOT})
    target_link_libraries(test_sycl_pack PRIVATE sluicecore)
    add_test(NAME sycl_pack COMMAND test_sycl_pack)
    set_tests_properties(sycl_pack PROPERTIES RESOURCE_LOCK model SKIP_RETURN_CODE 77)
    # a packed input used after the next stage's pack is an error: the run must end with the lifetime message (removing the generation check in bf16_pk_check fails this test)
    add_test(NAME sycl_pack_stale COMMAND test_sycl_pack stale)
    set_tests_properties(sycl_pack_stale PROPERTIES PASS_REGULAR_EXPRESSION "is used in stage" SKIP_REGULAR_EXPRESSION "no Level Zero GPU .*: skipped" RESOURCE_LOCK model)
    add_executable(test_sycl_sluice_e2e tests/test_sycl_sluice_e2e.cpp)
    target_compile_options(test_sycl_sluice_e2e PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
    target_link_libraries(test_sycl_sluice_e2e PRIVATE sluicecore)
    add_test(NAME sycl_sluice_e2e COMMAND test_sycl_sluice_e2e)
    set_tests_properties(sycl_sluice_e2e PROPERTIES RESOURCE_LOCK model SKIP_RETURN_CODE 77 TIMEOUT 60)
    # Y1: SYCL kernels against the CPU on real weights. -fp-model=precise keeps the host reference division exact.
    if(SLUICE_TEST_MODEL)
        # Q4.10k-b: the format-generic routed-expert kernel on real expert tensors (tests/test_sycl_moegen.cpp).
        add_executable(test_sycl_moegen tests/test_sycl_moegen.cpp)
        target_compile_options(test_sycl_moegen PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
        target_link_libraries(test_sycl_moegen PRIVATE sluicecore)
        if(SLUICE_TEST_MODEL_ANTIREZ)
            add_test(NAME sycl_moegen_antirez COMMAND test_sycl_moegen ${SLUICE_TEST_MODEL_ANTIREZ})
            set_tests_properties(sycl_moegen_antirez PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 600)
        endif()
        if(SLUICE_TEST_MODEL_GSQ_QWEN4)
            add_test(NAME sycl_moegen_gsq COMMAND test_sycl_moegen ${SLUICE_TEST_MODEL_GSQ_QWEN4})
            set_tests_properties(sycl_moegen_gsq PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 600)
        endif()
        add_executable(test_sycl_kernels tests/test_sycl_kernels.cpp)
        target_compile_options(test_sycl_kernels PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
        target_link_libraries(test_sycl_kernels PRIVATE sluicecore)
        add_test(NAME sycl_kernels COMMAND test_sycl_kernels ${SLUICE_TEST_MODEL})
        set_tests_properties(sycl_kernels PROPERTIES SKIP_RETURN_CODE 77)
        add_test(NAME sycl_xe2 COMMAND test_sycl_kernels --xe2-only)
        set_tests_properties(sycl_xe2 PROPERTIES SKIP_RETURN_CODE 77)
        # Y4: the SYCL forward pass against the CPU path, rollback fallback and the deferred piece frees inside a GPU decode.
        add_executable(test_sycl_gpu tests/test_sycl_gpu.cpp)
        target_compile_options(test_sycl_gpu PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
        target_link_libraries(test_sycl_gpu PRIVATE sluicecore)
        add_test(NAME sycl_gpu COMMAND test_sycl_gpu ${SLUICE_TEST_MODEL})
        set_tests_properties(sycl_gpu PROPERTIES SKIP_RETURN_CODE 77)
        # the real-layer expert case reads tests/data/experts-l18-1314.i32 (layer 18 of a sluice --dump-experts file, tools/sycl/cut_layer.py); a missing file fails the test
        set_tests_properties(sycl_kernels PROPERTIES ENVIRONMENT "SYCL_LAYER_DUMP=${CMAKE_SOURCE_DIR}/tests/data/experts-l18-1314.i32")
    endif()
endif()

# Tests that load the model or hold GiBs of memory (peak RSS 4-17 GiB each, measured in Y6 round 5, docs/runbook/tests.md) share
# one lock, so `ctest -j` never runs two of them at the same time (four together were OOM-killed on the 32 GiB machine). The light
# tests (names, cmake_config, gpu_present, expert_cache, sampler, governor, kernels, io_probe) still run in parallel.
foreach(t reference reference_gpu rollback prompt_cache config cli interactive tools_model tui sycl_fail mem_report route_pred threads_default idle_pty grow_pty governor_model governor_cgroup draft62 draft_limit sycl_mem sycl_kernels sycl_gpu)
    if(TEST ${t})
        set_tests_properties(${t} PROPERTIES RESOURCE_LOCK model)
    endif()
endforeach()

# Q4.3: the qwen4 pre-tokenizer source and the tokenizer, profile and chat tests (cmake/q4_3.cmake).
include(cmake/q4_3.cmake)
# KO-BF16: the check and the tuning bench of sluice's own BF16 kernels (cmake/ko_bf16.cmake).
include(cmake/ko_bf16.cmake)
include(cmake/tr1.cmake)

# Q4.2: the qwen4exp descriptor, the new types and the loader tests (cmake/q4_2.cmake).
include(cmake/q4_2.cmake)

# Q4.4: the qwen4exp CPU forward and its tests (cmake/q4_4.cmake).
include(cmake/q4_4.cmake)

# Q4.5: the qwen4exp n-gram layer, its table reader and tests (cmake/q4_5.cmake).
include(cmake/q4_5.cmake)

# Q4.6: the qwen4exp indexer and sparse attention, and their tests (cmake/q4_6.cmake).
include(cmake/q4_6.cmake)

# Q4.7: the qwen4exp MTP head (drafting) and its tests (cmake/q4_7.cmake).
include(cmake/q4_7.cmake)

# Q4.7b: the low-bit IQ types (cmake/q4_7b.cmake).
include(cmake/q4_7b.cmake)

# Q4.12k-a: block decoders of the expert types and the IQ1_S scalar dequantizer (cmake/q4_12k.cmake).
include(cmake/q4_12k.cmake)

# Q4.8: the GPU matrix kernels of the Qwen4 types (cmake/q4_8.cmake).
include(cmake/q4_8.cmake)

# Q4.8c: a separate n-gram table file (cmake/q4_8c.cmake).
include(cmake/q4_8c.cmake)

# Q4.8d: the two Q8_0 files of Qwen4 (cmake/q4_8d.cmake).
include(cmake/q4_8d.cmake)

# Q4.8e: antirez's file against its reference oracle (cmake/q4_8e.cmake).
include(cmake/q4_8e.cmake)

# TD: test dump hygiene (cmake/td.cmake).
include(cmake/td.cmake)

# Q4.9a: the hyper-connection kernels (cmake/q4_9a.cmake).
include(cmake/q4_9a.cmake)

# Q4.9b: the GPU backend accepts Qwen4's weight types (cmake/q4_9b.cmake).
include(cmake/q4_9b.cmake)

# Q4.9c: one qwen4exp layer on the GPU behind a test hook (cmake/q4_9c.cmake).
include(cmake/q4_9c.cmake)
# Q4.10n: the n-gram layer on the GPU (cmake/q4_10n.cmake).
include(cmake/q4_10n.cmake)

# Q4.9d: the whole qwen4exp forward on the GPU behind the test hook (cmake/q4_9d.cmake).
include(cmake/q4_9d.cmake)

# Q4.9e: the GPU variants of the Qwen4 reference tests (cmake/q4_9e.cmake).
include(cmake/q4_9e.cmake)

if(SLUICE_AGENT)
    include(cmake/agent.cmake)
    include(cmake/fuzz_agent.cmake)
endif()

# The fuzz targets of the engine parsers (the GGUF reader, the profile parser, the tokenizer): their replays are tests, and the tests of the
# BPE merge and of the refusals of a bad GGUF are in the same file (cmake/fuzz_parsers.cmake; docs/dev/fuzzing.md).
include(cmake/fuzz_parsers.cmake)

# M2p: the real engine behind src/server/engine.h (cmake/m2_engine.cmake).
include(cmake/m2_engine.cmake)
include(cmake/gpu_reach.cmake)
# Q4T: the tiny Qwen4 with an independent PyTorch oracle (cmake/q4_tiny.cmake, tools/tiny/).
include(cmake/q4_tiny.cmake)
# Q4.12k-b1: DASLab GSQ-RCO files against recorded llama.cpp dumps (cmake/q4_daslab.cmake).
include(cmake/q4_daslab.cmake)

# Q4.9f-a: the GPU rollback-point kernels of qwen4exp against the CPU path, functionally, on the device the test chooses (cmake/q4_9fa.cmake).
include(cmake/q4_9fa.cmake)

# Q4.9f-b: the depth of the draft loop (cmake/q4_9fb.cmake).
include(cmake/q4_9fb.cmake)

# Q4.9f-c-draft: the MTP head on the GPU backend, functionally, on the OpenCL CPU device (cmake/q4_9fc.cmake).
include(cmake/q4_9fc.cmake)

# Q4.9f: the GPU drafting tests (tiny model and real files).
include(cmake/q4_9f.cmake)

# LP-B12: the sparse path on the device, checked on the OpenCL CPU device (cmake/lp_b12.cmake).
include(cmake/lp_b12.cmake)

# Task 19 (BH): bits-unchanged hash test for flash list attention (cmake/lp_hash.cmake).
include(cmake/lp_hash.cmake)

# NemoChonk SYCL kernels functional test (OpenCL CPU device in JIT build, skips 77 on AOT without GPU).
if(SLUICE_SYCL)
    add_executable(test_sycl_nc_kernels tests/test_sycl_nc_kernels.cpp tests/lp_cpu_dev.cpp)
    target_include_directories(test_sycl_nc_kernels PRIVATE src/sycl)
    target_link_libraries(test_sycl_nc_kernels PRIVATE sluicecore)
    set(NC_OPTS -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
    set_source_files_properties(tests/test_sycl_nc_kernels.cpp PROPERTIES COMPILE_OPTIONS "${NC_OPTS}")
    if(NOT SLUICE_SYCL_TARGET)
        target_compile_definitions(test_sycl_nc_kernels PRIVATE LP_JIT=1)
        target_link_options(test_sycl_nc_kernels PRIVATE -fsycl-device-code-split=per_kernel)
    endif()
    add_test(NAME sycl_nc_kernels COMMAND test_sycl_nc_kernels)
    set_tests_properties(sycl_nc_kernels PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(test_sycl_nc_fwd tests/test_sycl_nc_fwd.cpp tests/sycl_cpu_dev_gpu.cpp)
    target_link_libraries(test_sycl_nc_fwd PRIVATE sluicecore)
    target_compile_options(test_sycl_nc_fwd PRIVATE -UNDEBUG -fsycl ${SYCL_AOT} -fp-model=precise)
    if(NOT SLUICE_SYCL_TARGET)
        target_compile_definitions(test_sycl_nc_fwd PRIVATE Q4SNAP_JIT=1)
        target_link_options(test_sycl_nc_fwd PRIVATE -fsycl-device-code-split=per_kernel)
    endif()
    add_test(NAME sycl_nc_fwd COMMAND test_sycl_nc_fwd)
    set_tests_properties(sycl_nc_fwd PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()

# LP-B3: the long prompts on the GPU, by default (cmake/lp_b3.cmake).
include(cmake/lp_b3.cmake)

# Portable CPU discovery and pinning tests (cmake/portable_cpu.cmake).
include(cmake/portable_cpu.cmake)

# Runtime LoRA adapters (cmake/lora.cmake).
include(cmake/lora.cmake)

# The CPU check at the start of the programs and its tests (cmake/cpu_check.cmake).
include(cmake/cpu_check.cmake)

# Standalone model downloader (cmake/download.cmake).
include(cmake/download.cmake)

# Activation steering tests (cmake/steer.cmake).
include(cmake/steer.cmake)

# BLT B1: the device link only for the programs that run kernels, and the test link_classes (cmake/device_link.cmake). Last: it
# reads every target defined above.
include(cmake/device_link.cmake)
