# Fuzz targets of the agent's input handling (tests/fuzz/, docs/dev/fuzzing.md): the reassembly of an event stream, the status, the judging of command lines and the
# AGENTS.md allowlist, the tool calls of the model, and the files the agent reads back (sessions, history, prompt files). The
# server's answer (HTTP, event stream, reply JSON) is tests/agent/fuzz/fuzz_client.c, in agent.cmake. Like fuzz_parsers.cmake:
# replay programs always (tests fuzz_replay_sse, fuzz_replay_status, ..._command, ..._toolcall, ..._files), libFuzzer executables with
# -DSLUICE_SERVER_FUZZ=ON and clang. Each target lists its sources, instrumented, with the engine files that the agent reuses.
if(NOT SLUICE_AGENT)
    return()
endif()
set(_af tests/fuzz)
set(_af_yyjson third_party/yyjson/yyjson.c)
set(_af_reused src/util.c src/term.c src/tools.c src/agent/paths.c src/profile.c src/gguf.c src/sluice_fmt.c)
set(_af_sources_sse ${_af}/fuzz_sse.c ${_af}/support.c src/agent/sse.c)
set(_af_sources_status ${_af}/fuzz_status.c ${_af}/support.c ${_af_yyjson})
set(_af_sources_command ${_af}/fuzz_command.c ${_af}/support.c src/agent/command.c ${_af_yyjson} ${_af_reused})
set(_af_sources_toolcall ${_af}/fuzz_toolcall.c ${_af}/support.c src/agent/toolrun.c src/agent/request.c src/agent/edit.c src/agent/diff.c src/agent/command.c
    src/agent/run.c ${_af_yyjson} ${_af_reused})
set(_af_sources_files ${_af}/fuzz_files.c ${_af}/support.c src/agent/session.c src/agent/history.c src/agent/prompt.c
    ${CMAKE_CURRENT_BINARY_DIR}/agent_default_prompt.c ${_af_yyjson} src/util.c)
set_source_files_properties(${_af}/fuzz_sse.c ${_af}/fuzz_status.c ${_af}/fuzz_command.c ${_af}/fuzz_toolcall.c ${_af}/fuzz_files.c
    PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Wshadow")
set_source_files_properties(${CMAKE_CURRENT_BINARY_DIR}/agent_default_prompt.c PROPERTIES GENERATED TRUE)
foreach(t sse status command toolcall files)
    add_executable(replay_${t} ${_af_sources_${t}} ${CMAKE_SOURCE_DIR}/tests/server/fuzz/replay.c)
    set(_af_targets replay_${t})
    if(SLUICE_SERVER_FUZZ)
        if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
            message(FATAL_ERROR "SLUICE_SERVER_FUZZ needs clang (libFuzzer): configure with -DCMAKE_C_COMPILER=clang")
        endif()
        add_executable(fuzz_${t} ${_af_sources_${t}})
        target_compile_options(fuzz_${t} PRIVATE -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g ${SLUICE_FUZZ_EXTRA})
        target_link_options(fuzz_${t} PRIVATE -fsanitize=fuzzer,address,undefined)
        list(APPEND _af_targets fuzz_${t})
    endif()
    foreach(x ${_af_targets})
        target_compile_options(${x} PRIVATE -UNDEBUG -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0)
        target_compile_definitions(${x} PRIVATE SLUICE_PROFILE_SRC_DIR="${CMAKE_SOURCE_DIR}/profiles")
        target_include_directories(${x} PRIVATE src src/agent ${_af} third_party/yyjson)
        target_link_options(${x} PRIVATE -Wl,--wrap=exit)
        target_link_libraries(${x} PRIVATE m)
    endforeach()
    add_test(NAME fuzz_replay_${t} COMMAND replay_${t} ${CMAKE_SOURCE_DIR}/${_af}/corpus/${t} ${CMAKE_SOURCE_DIR}/${_af}/regress/${t})
    set_tests_properties(fuzz_replay_${t} PROPERTIES TIMEOUT 300 ENVIRONMENT "SLUICE_FUZZ_REACH_CHECK=1;SLUICE_FUZZ_WORK=${CMAKE_BINARY_DIR}/fuzz_replay_${t}_work"
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
endforeach()
# the empty-corpus guard for these too
add_test(NAME fuzz_replay_empty_agent COMMAND sh ${CMAKE_SOURCE_DIR}/${_af}/check_empty.sh ${CMAKE_BINARY_DIR}/fuzz_replay_empty_agent_work
    $<TARGET_FILE:replay_sse> $<TARGET_FILE:replay_status> $<TARGET_FILE:replay_command> $<TARGET_FILE:replay_toolcall> $<TARGET_FILE:replay_files>)
set_tests_properties(fuzz_replay_empty_agent PROPERTIES TIMEOUT 60)
