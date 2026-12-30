# BLT B1: which programs get the device link (docs/dev/build.md, "The device link"). The device link is the SYCL link of icpx
# (-fsycl, the ahead-of-time target and the precision options). It compiles the program's own device code. In an ahead-of-time build
# it also puts the finished device images of ALL src/sycl units of libsluicecore.a into the program, also of units whose host code the
# program does not pull (since BLT B2 the images are finished at each unit's compile, below; before, each link compiled the device
# code of the units the program pulls with ocloc, about 50 s a program; a JIT link still takes only those units). Only the programs
# that run SYCL kernels need it; the others link as plain host programs (with libsycl, which sluicecore names) and carry no device image.
#
# Every executable that links sluicecore, directly or through sluice_engine_real, is named in exactly one of the two lists: a new
# program is one more name in one of them, and configure stops for a program in neither or in both, for a host program that
# compiles SYCL code of its own (-fsycl on the target or on one of its sources, also inside a generator expression), and for a host
# program built from src/main.c or bridge/server_main.c (sluice, sluice-server and their test twins). A host program that launches a
# kernel crashes at the launch (no image registered); the test link_classes (tests/check_link_classes.sh) checks the built programs
# against these lists: device programs carry their image, host programs none.
# Included at the end of CMakeLists.txt; its check is deferred to the end of the directory (below), after every target is defined.
set(SLUICE_DEVICE_PROGRAMS
    # the shipped programs
    sluice sluice-server
    # their test twins of cmake/cpu_check.cmake (CPU-only builds)
    sluice_oldcpu sluice_server_oldcpu
    # programs with SYCL sources of their own
    sluice_lp sluice_cpudev sluice_server_cpudev test_engine_points_cpudev
    test_sycl_mem test_sycl_guard test_sycl_pack test_sycl_moegen test_sycl_kernels test_sycl_gpu test_sycl_bf16 test_sycl_lp test_sycl_lora test_sycl_ple
    test_sycl_qk test_sycl_hc test_sycl_dense test_sycl_q4layer test_sycl_q4fwd test_sycl_q4snap test_sycl_q4mtp test_sycl_steer test_sycl_nc_kernels test_sycl_nc_fwd test_lowiq_cpu_dev test_sycl_sluice_e2e
    bf16_bench bf16_own_bench moe_gen_bench dense_bench lp_flash_bench q4_profile
    # C programs that ask for the GPU (.gpu = 1, Q4_GPU, SLUICE_TEST_POINTS_GPU), and test_q4_loader, whose cases start the GPU runtime
    test_engine_points test_counts test_schedule test_q4_rollback test_draft_limit test_q4_loader)
set(SLUICE_HOST_PROGRAMS
    test_expert_cache test_memlock test_miss_path test_expert_visits test_sampler test_sampler_penalty test_profile test_arch test_pretok
    test_draft_ops test_idle_release test_state test_cache_compat test_governor test_governor_script test_preload test_cgroup_escape
    test_kernels test_tools test_kernel_sets test_rollback test_prompt_cache test_term_ui test_draft_ctl test_pool_topo test_steer
    test_q4_types test_q4_layers test_q4_ops test_q4_ple test_q4_idx test_q4_draft_ops test_iq_low test_tok_q4 test_tok_tekken test_chat_render test_quant_n01 test_quant_xe2 test_nc_load test_nc_forward test_nc_mtp test_lora
    io_probe make_synth chat_turns measure_tokenize_mem test_engine_contract_real test_chat_parity test_api_real_main)

if(SLUICE_SYCL)
    # Device division and sqrt must be correctly rounded at this link (the comment at sluicecore's link options in CMakeLists.txt).
    add_library(sluice_device INTERFACE)
    target_link_options(sluice_device INTERFACE -fsycl ${SYCL_AOT} -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
    # BLT B2 (docs/roadmap/build-link-plan.md; docs/dev/build.md, "The device compile"): the device code of each SYCL unit of
    # sluicecore is compiled, linked and given to ocloc once, at the unit's compile (-fno-sycl-rdc), and the object carries the
    # finished images; a device link copies them instead of compiling the whole device code again (a full build 481 s -> 89 s,
    # one session). -fno-sycl-rdc alone also switches the device -cc1 to -fno-gpu-rdc, which changes the integer and address code of the
    # device bitcode (never a floating-point instruction) and from there the compiled code of 28 of 459 kernels (3 spill more);
    # -Xclang -fgpu-rdc after it gives the -cc1 the base's language option back: the device bitcode is then byte-identical to the
    # base's and all 459 kernels compile to the same instructions (BLT/B2/round-1 evidence: kernels.md, variants.md). The tree has
    # no cross-TU SYCL_EXTERNAL definitions (only the __spirv_SDotKHR intrinsic declaration in src/sycl/kernels.cpp), which -fno-sycl-rdc allows. Ahead-of-time builds only: in a JIT build the compile finishes no image, the
    # link does the same work with and without the option, and nothing is gained, so the JIT build keeps its compile lines.
    # tests/check_link_classes.sh (link_classes) checks both words on every unit, and that a JIT build has none.
    if(SLUICE_SYCL_TARGET)
        get_target_property(_core_srcs sluicecore SOURCES)
        foreach(_s ${_core_srcs})
            if(_s MATCHES "^src/sycl/[^/]+\\.cpp$")
                set_property(SOURCE "${_s}" APPEND PROPERTY COMPILE_OPTIONS -fno-sycl-rdc -Xclang -fgpu-rdc)
                set_property(SOURCE "${_s}" APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_BINARY_DIR}/device_compiler.txt")
            endif()
        endforeach()
        # BLT B3: a unit is compiled again when the version of icpx, ocloc or libigc changes. The rule runs at every build (it depends on
        # device_compiler_check, which never exists) and writes the file only when a version changed, so that otherwise nothing is
        # compiled (cmake/device_compiler.cmake; the test device_compiler). A rule of sluicecore and not a target of its own: a target
        # would hold back the start of sluicecore's long compiles (measured: a build from nothing 7 s slower).
        add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/device_compiler_check" COMMAND "${CMAKE_COMMAND}" -E true COMMENT "")
        set_source_files_properties("${CMAKE_BINARY_DIR}/device_compiler_check" PROPERTIES SYMBOLIC ON)
        add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/device_compiler.txt" DEPENDS "${CMAKE_BINARY_DIR}/device_compiler_check"
            COMMAND "${CMAKE_COMMAND}" "-DICPX=${CMAKE_CXX_COMPILER}" "-DTARGET=${SLUICE_SYCL_TARGET}"
                "-DOUT=${CMAKE_BINARY_DIR}/device_compiler.txt" -P "${CMAKE_SOURCE_DIR}/cmake/device_compiler.cmake"
            COMMENT "Checking the version of the device compiler" VERBATIM)
        target_sources(sluicecore PRIVATE "${CMAKE_BINARY_DIR}/device_compiler.txt")
    endif()
    if(SLUICE_SYCL_TARGET)
        set(_link_mode aot)
    else()
        set(_link_mode jit)
    endif()
else()
    set(_link_mode none)
endif()

# The check runs deferred, at the end of the top-level directory, so that it also sees the targets that cmake/q4_3.cmake
# defines by its own deferred call (registered earlier, so it runs first).
function(sluice_device_link_classes)
    get_property(_all_targets DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTY BUILDSYSTEM_TARGETS)
    set(_link_classes "")
    set(_unclassified "")
    foreach(_t ${_all_targets})
        get_target_property(_type ${_t} TYPE)
        if(NOT _type STREQUAL "EXECUTABLE")
            continue()
        endif()
        get_target_property(_libs ${_t} LINK_LIBRARIES)
        if(NOT _libs OR (NOT "sluicecore" IN_LIST _libs AND NOT "sluice_engine_real" IN_LIST _libs))
            continue()
        endif()
        set(_dev OFF)
        set(_host OFF)
        if(_t IN_LIST SLUICE_DEVICE_PROGRAMS)
            set(_dev ON)
        endif()
        if(_t IN_LIST SLUICE_HOST_PROGRAMS)
            set(_host ON)
        endif()
        if(_dev AND _host)
            message(FATAL_ERROR "cmake/device_link.cmake: ${_t} is in both SLUICE_DEVICE_PROGRAMS and SLUICE_HOST_PROGRAMS")
        elseif(NOT _dev AND NOT _host)
            list(APPEND _unclassified ${_t})
            continue()
        endif()
        if(_host AND SLUICE_SYCL)
            # a host program must not compile SYCL code of its own: its kernels would have no image (a wrong list entry). The
            # match takes -fsycl as a list element or inside a generator expression ($<...:-fsycl>), not -fsycl-<option>.
            get_target_property(_copts ${_t} COMPILE_OPTIONS)
            set(_own_sycl OFF)
            if(_copts AND "${_copts}" MATCHES "(^|[;:>])-fsycl($|[;>])")
                set(_own_sycl ON)
            endif()
            get_target_property(_srcs ${_t} SOURCES)
            foreach(_s ${_srcs})
                get_source_file_property(_sopts ${_s} COMPILE_OPTIONS)
                if(_sopts AND "${_sopts}" MATCHES "(^|[;:>])-fsycl($|[;>])")
                    set(_own_sycl ON)
                endif()
                # the shipped programs (and their test twins) are built from src/main.c or bridge/server_main.c: never host programs
                if(_s MATCHES "(^|/)(src/main|bridge/server_main)\\.c$")
                    message(FATAL_ERROR "cmake/device_link.cmake: ${_t} is built from ${_s} (a shipped sluice or sluice-server) but is in "
                        "SLUICE_HOST_PROGRAMS: it would have no device image and crash at its first kernel; it belongs in SLUICE_DEVICE_PROGRAMS")
                endif()
            endforeach()
            if(_own_sycl)
                message(FATAL_ERROR "cmake/device_link.cmake: ${_t} is in SLUICE_HOST_PROGRAMS but compiles SYCL code of its own (-fsycl): "
                    "move it to SLUICE_DEVICE_PROGRAMS, or its kernels have no device image")
            endif()
        endif()
        if(_dev)
            set(_class device)
            if(SLUICE_SYCL)
                target_link_libraries(${_t} PRIVATE sluice_device)
            endif()
        else()
            set(_class host)
        endif()
        get_target_property(_excl ${_t} EXCLUDE_FROM_ALL)
        if(_excl)
            set(_inall 0)
        else()
            set(_inall 1)
        endif()
        string(APPEND _link_classes "${_class} ${_t} ${_inall} $<TARGET_FILE:${_t}>\n")
    endforeach()
    if(_unclassified)
        message(FATAL_ERROR "cmake/device_link.cmake: these programs link sluicecore but are in neither list: ${_unclassified}. Add each to "
            "SLUICE_DEVICE_PROGRAMS if it runs SYCL kernels (it then gets the device link), else to SLUICE_HOST_PROGRAMS.")
    endif()
    file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/link_classes.txt" CONTENT "${_link_classes}")
    add_test(NAME link_classes COMMAND "${CMAKE_SOURCE_DIR}/tests/check_link_classes.sh" "${CMAKE_BINARY_DIR}/link_classes.txt" "${_link_mode}"
        "${CMAKE_BINARY_DIR}/compile_commands.json")
    # BLT B3: the guards of a compiler update (skipped, 77, without ahead-of-time device code).
    foreach(_t kernel_compare device_compiler)
        add_test(NAME ${_t} COMMAND "${CMAKE_SOURCE_DIR}/tests/test_device_compile.sh" ${_t} "${CMAKE_BINARY_DIR}" "${_link_mode}")
        set_tests_properties(${_t} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endforeach()
    add_test(NAME kernel_compare_unit COMMAND python3 -I "${CMAKE_SOURCE_DIR}/tests/test_kernel_compare.py")
    set_tests_properties(kernel_compare_unit PROPERTIES TIMEOUT 60)
endfunction()
cmake_language(DEFER CALL sluice_device_link_classes)
