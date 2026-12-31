# The CPU check at the start of the programs (src/cpu_check.c; docs/dev/build.md, "The CPU check at the start"): its compile option, its
# tests and their test twins. Included by the full build before cmake/device_link.cmake, and by the core-only build with the agent.

# The check must run on the CPU that it refuses, so this one file is compiled for any x86-64 CPU. A source option comes after the
# directory's -march=${SLUICE_MARCH}, and gcc takes the last -march; the file has an #error for the case that it does not.
set_source_files_properties(src/cpu_check.c PROPERTIES COMPILE_OPTIONS "-march=x86-64")

enable_testing()
add_executable(test_cpu_check tests/test_cpu_check.c src/cpu_check.c)
target_include_directories(test_cpu_check PRIVATE src)
target_compile_options(test_cpu_check PRIVATE -UNDEBUG)
if(NOT SLUICE_SERVER_CORE_ONLY)
    target_compile_definitions(test_cpu_check PRIVATE TEST_FULL_BUILD=1)  # compiled with the -march of the programs
endif()
add_test(NAME cpu_check COMMAND test_cpu_check)
set_tests_properties(cpu_check PROPERTIES TIMEOUT 60)

# The test twins: the programs' own main files on a made-up CPU without AVX-VNNI-INT8 (15: the other four features of src/cpu_check.h).
# src/cpu_check.c is compiled into the twin with the definition, and the linker takes that object before the library's copy.
# The shipped programs never get the definition (the test checks it).
set(_twins "")
if(TARGET sluice-agent)
    # not named sluice-agent-...: tests/agent/test_isolation.cmake takes a command with that word for a test of the agent
    add_executable(sluice_agent_oldcpu src/agent/main.c src/agent/ui.c src/cpu_check.c)
    target_link_libraries(sluice_agent_oldcpu PRIVATE sluice_agent_core)
    list(APPEND _twins sluice_agent_oldcpu)
endif()
if(NOT SLUICE_SERVER_CORE_ONLY AND NOT SLUICE_SYCL)  # in a SYCL build they would be two more device programs
    add_executable(sluice_oldcpu src/main.c src/cpu_check.c)
    target_link_libraries(sluice_oldcpu PRIVATE sluicecore)
    include(${CMAKE_SOURCE_DIR}/cmake/server_web_assets.cmake)
    add_executable(sluice_server_oldcpu bridge/server_main.c src/server/server.c src/server/json.c src/server/request.c src/server/api.c src/server/messages.c src/server/prefix.c src/cpu_check.c ${SLUICE_WEB_ASSETS_C})
    target_include_directories(sluice_server_oldcpu PRIVATE src src/server src/download bridge)
    target_link_libraries(sluice_server_oldcpu PRIVATE sluice_engine_real sluice_catalog)
    list(APPEND _twins sluice_oldcpu sluice_server_oldcpu)
endif()
set(_twin_files "")
foreach(_t ${_twins})
    target_compile_definitions(${_t} PRIVATE SLUICE_TEST_CPU_HAVE=15)
    list(APPEND _twin_files $<TARGET_FILE:${_t}>)
endforeach()
if(SLUICE_SERVER_CORE_ONLY)
    set(_mode core)
else()
    execute_process(COMMAND ${CMAKE_C_COMPILER} -march=${SLUICE_MARCH} -dM -E -x c /dev/null
                    OUTPUT_VARIABLE _cpu_defs RESULT_VARIABLE _cpu_defs_rc)
    if(_cpu_defs_rc EQUAL 0 AND NOT _cpu_defs MATCHES "#define __AVXVNNIINT8__" AND _cpu_defs MATCHES "#define __AVXVNNI__")
        set(_mode full-vnni)
    else()
        set(_mode full)
    endif()
endif()
add_test(NAME cpu_check_start COMMAND ${CMAKE_SOURCE_DIR}/tests/test_cpu_check_start.sh ${CMAKE_BINARY_DIR} ${_mode} ${_twin_files})
set_tests_properties(cpu_check_start PROPERTIES TIMEOUT 300)
