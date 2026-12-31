# sluice-agent (-DSLUICE_AGENT=ON): a client of sluice-server, docs/dev/agent.md. It needs no engine, no oneAPI and no
# -march=native; it builds with the full program and with -DSLUICE_SERVER_CORE_ONLY=ON.
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)

# the parsers in third_party/: the server core's library when it is there, else a copy of our own
if(TARGET sluice_vendor)
    set(_agent_vendor sluice_vendor)
else()
    set(_all ${CMAKE_SOURCE_DIR}/third_party/llhttp)
    add_library(sluice_agent_vendor STATIC third_party/yyjson/yyjson.c ${_all}/src/llhttp.c ${_all}/src/api.c
        ${_all}/src/http.c)
    target_include_directories(sluice_agent_vendor PUBLIC third_party/yyjson ${_all}/include)
    target_compile_options(sluice_agent_vendor PRIVATE -w)  # third-party code: its warnings are not ours to fix
    set(_agent_vendor sluice_agent_vendor)
endif()

# The engine's own sources that the agent uses as they are: the terminal, the read tools with their path rules, and the
# profile parser (with the GGUF reader that it refers to); and the CPU check at the start (its own -march: cmake/cpu_check.cmake).
add_library(sluice_agent_reused STATIC src/util.c src/term.c src/tools.c src/agent/paths.c src/profile.c src/gguf.c src/sluice_fmt.c src/cpu_check.c)
target_include_directories(sluice_agent_reused PUBLIC src)
target_link_libraries(sluice_agent_reused PUBLIC m ${_agent_vendor})  # profile.c uses floor(); sluice_fmt.c uses yyjson
if(NOT SLUICE_PACKAGE)  # the programs of the package do not look in the source tree (docs/dev/build.md, The package)
    target_compile_definitions(sluice_agent_reused PRIVATE SLUICE_PROFILE_SRC_DIR="${CMAKE_SOURCE_DIR}/profiles")
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    set_source_files_properties(src/util.c PROPERTIES COMPILE_OPTIONS "-msse4.2")  # util.c's crc32c
endif()

# The prompt that ships is the file src/agent/models/default.prompt. A copy is built in, for a run that finds no file anywhere: it
# is made from the file, so there is one text.
set(_prompt_file ${CMAKE_SOURCE_DIR}/src/agent/models/default.prompt)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_prompt_file})
file(READ ${_prompt_file} _prompt_hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _prompt_bytes "${_prompt_hex}")
file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/agent_default_prompt.c
    CONTENT "const unsigned char agent_default_prompt_file[] = {${_prompt_bytes}0};\nconst unsigned long agent_default_prompt_size = sizeof agent_default_prompt_file - 1;\n")
if(NOT SLUICE_PACKAGE)
    set_source_files_properties(src/agent/prompt.c PROPERTIES COMPILE_DEFINITIONS
        SLUICE_AGENT_MODELS_DIR="${CMAKE_SOURCE_DIR}/src/agent/models")
endif()

add_library(sluice_agent_core STATIC src/agent/sse.c src/agent/endpoint.c src/agent/client.c src/agent/autostart.c src/agent/request.c
    src/agent/diff.c src/agent/edit.c
    src/agent/command.c src/agent/run.c src/agent/prompt.c ${CMAKE_CURRENT_BINARY_DIR}/agent_default_prompt.c
    src/agent/session.c src/agent/history.c src/agent/compact.c src/agent/status.c
    src/agent/complete.c src/agent/screen.c src/agent/toolrun.c src/agent/task.c)
target_include_directories(sluice_agent_core PUBLIC src/agent)
target_compile_options(sluice_agent_core PRIVATE -Wall -Wextra -Wshadow)
target_link_libraries(sluice_agent_core PUBLIC sluice_agent_reused sluice_catalog ${_agent_vendor})

add_executable(sluice-agent src/agent/main.c src/agent/ui.c)
set_source_files_properties(src/agent/main.c PROPERTIES COMPILE_DEFINITIONS SLUICE_VERSION="${PROJECT_VERSION}")  # what --version prints
target_compile_options(sluice-agent PRIVATE -Wall -Wextra -Wshadow)
target_link_libraries(sluice-agent PRIVATE sluice_agent_core)
add_custom_command(TARGET sluice-agent POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink sluice-agent $<TARGET_FILE_DIR:sluice-agent>/sluice-cli
    COMMENT "Creating sluice-cli -> sluice-agent symlink")

enable_testing()
add_executable(test_agent tests/agent/test_agent.c)
target_compile_options(test_agent PRIVATE -UNDEBUG -Wall -Wextra -Wshadow)
target_link_libraries(test_agent PRIVATE sluice_agent_core)
add_test(NAME agent_unit COMMAND test_agent ${CMAKE_SOURCE_DIR}/src/agent/models ${CMAKE_BINARY_DIR}/agent_unit.profile)
set_tests_properties(agent_unit PROPERTIES TIMEOUT 120)
add_executable(test_edit tests/agent/test_edit.c)
target_compile_options(test_edit PRIVATE -UNDEBUG -Wall -Wextra -Wshadow)
target_link_libraries(test_edit PRIVATE sluice_agent_core)
add_test(NAME agent_edit COMMAND test_edit ${CMAKE_BINARY_DIR}/agent_edit_work)
set_tests_properties(agent_edit PROPERTIES TIMEOUT 120)
# what a grant of a hidden folder covers
add_executable(test_grant tests/agent/test_grant.c)
target_compile_options(test_grant PRIVATE -UNDEBUG -Wall -Wextra -Wshadow)
target_link_libraries(test_grant PRIVATE sluice_agent_core)
add_test(NAME agent_grant COMMAND test_grant ${CMAKE_BINARY_DIR}/agent_grant_work)
set_tests_properties(agent_grant PROPERTIES TIMEOUT 120)
add_executable(test_screen tests/agent/test_screen.c)
target_compile_options(test_screen PRIVATE -UNDEBUG -Wall -Wextra -Wshadow)
target_link_libraries(test_screen PRIVATE sluice_agent_core)
add_test(NAME agent_screen COMMAND test_screen)
set_tests_properties(agent_screen PROPERTIES TIMEOUT 120)

add_executable(test_ux tests/agent/test_ux.c)
target_compile_options(test_ux PRIVATE -UNDEBUG -Wall -Wextra -Wshadow)
target_link_libraries(test_ux PRIVATE sluice_agent_core)
add_test(NAME agent_ux COMMAND test_ux ${CMAKE_BINARY_DIR}/agent_ux_work)
set_tests_properties(agent_ux PROPERTIES TIMEOUT 120)

# needs bubblewrap, like the commands themselves
add_executable(test_command tests/agent/test_command.c)
target_compile_options(test_command PRIVATE -UNDEBUG -Wall -Wextra -Wshadow)
target_link_libraries(test_command PRIVATE sluice_agent_core)
add_test(NAME agent_command COMMAND test_command ${CMAKE_BINARY_DIR}/agent_command_work)
set_tests_properties(agent_command PROPERTIES TIMEOUT 120)

# The fuzz target of the client's reading (tests/agent/fuzz/). Its replay over the corpus is always a test; the fuzzer needs
# clang and -DSLUICE_SERVER_FUZZ=ON.
set(_afuzz tests/agent/fuzz)
add_executable(replay_agent_client ${_afuzz}/fuzz_client.c src/agent/sse.c tests/server/fuzz/replay.c tests/fuzz/support.c)
target_include_directories(replay_agent_client PRIVATE src/agent)
target_compile_options(replay_agent_client PRIVATE -UNDEBUG)
target_link_options(replay_agent_client PRIVATE -Wl,--wrap=exit)  # tests/fuzz/support.c (F1)
target_link_libraries(replay_agent_client PRIVATE ${_agent_vendor})
add_test(NAME agent_fuzz_replay_client COMMAND replay_agent_client ${CMAKE_SOURCE_DIR}/${_afuzz}/corpus)
set_tests_properties(agent_fuzz_replay_client PROPERTIES TIMEOUT 120 ENVIRONMENT "SLUICE_FUZZ_REACH_CHECK=1")
if(SLUICE_SERVER_FUZZ)
    set(_all ${CMAKE_SOURCE_DIR}/third_party/llhttp)
    # the vendored parsers are compiled in, so that the fuzzer sees their coverage
    add_executable(fuzz_agent_client ${_afuzz}/fuzz_client.c src/agent/sse.c tests/fuzz/support.c third_party/yyjson/yyjson.c ${_all}/src/llhttp.c
        ${_all}/src/api.c ${_all}/src/http.c)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
        target_sources(fuzz_agent_client PRIVATE ${_all}/src/llhttp_sse42.c)
        target_compile_definitions(fuzz_agent_client PRIVATE LLHTTP_SSE42_DISPATCH)
    endif()
    target_include_directories(fuzz_agent_client PRIVATE src/agent third_party/yyjson ${_all}/include)
    target_compile_options(fuzz_agent_client PRIVATE -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all -g)
    target_link_options(fuzz_agent_client PRIVATE -fsanitize=fuzzer,address,undefined -Wl,--wrap=exit)
endif()

# The tests against the server core's stand-in server. A server-core build has it; any other build makes its own copy from
# the same sources, so these tests are registered in every build that has the agent.
if(NOT TARGET test_api_main)
    find_package(Threads REQUIRED)
    include(${CMAKE_SOURCE_DIR}/cmake/server_web_assets.cmake)
    add_executable(test_api_main tests/server/test_api_main.c src/server/server.c src/server/json.c src/server/request.c
        src/server/api.c src/server/messages.c src/server/prefix.c src/server/engine_stub.c ${SLUICE_WEB_ASSETS_C})
    target_include_directories(test_api_main PRIVATE src/server)
    target_compile_options(test_api_main PRIVATE -UNDEBUG)
    target_link_libraries(test_api_main PRIVATE ${_agent_vendor} Threads::Threads)
endif()
find_program(SLUICE_AGENT_PYTHON python3)
if(SLUICE_AGENT_PYTHON)
    add_test(NAME agent_client COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_agent_client.py
        $<TARGET_FILE:sluice-agent> $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_client_work
        ${CMAKE_SOURCE_DIR}/src/agent/models)
    set_tests_properties(agent_client PROPERTIES TIMEOUT 120)
    # transparent auto-start and clean Ctrl-C / shutdown
    add_test(NAME agent_autostart COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_autostart.py
        $<TARGET_FILE:sluice-agent> $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_autostart_work)
    set_tests_properties(agent_autostart PROPERTIES TIMEOUT 120)
    # sluice-cli / --chat mode (no tools, no persona, non-thinking preset, symlink, -p)
    add_test(NAME agent_cli COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_cli_mode.py
        $<TARGET_FILE:sluice-agent> $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_cli_work ${PROJECT_VERSION})
    set_tests_properties(agent_cli PROPERTIES TIMEOUT 120)
    # the chat screen under a pseudo-terminal
    add_test(NAME agent_ui COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_ui.py $<TARGET_FILE:sluice-agent>
        $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_ui_work)
    set_tests_properties(agent_ui PROPERTIES TIMEOUT 120)
    # the tool loop and its cards
    add_test(NAME agent_tools COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_tools.py
        $<TARGET_FILE:sluice-agent> $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_tools_work)
    set_tests_properties(agent_tools PROPERTIES TIMEOUT 120)
    # the persona of the default agent
    add_test(NAME agent_persona COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_persona.py $<TARGET_FILE:sluice-agent>
        $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_persona_work ${CMAKE_SOURCE_DIR}/src/agent/models)
    set_tests_properties(agent_persona PROPERTIES TIMEOUT 300)
    # the telemetry header and the status drawer
    add_test(NAME agent_status COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_status.py $<TARGET_FILE:sluice-agent>
        $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_status_work)
    set_tests_properties(agent_status PROPERTIES TIMEOUT 600)
    # the task set: its checks, references and wrong solutions, with no model and no server
    add_test(NAME agent_tasks_selftest COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_tasks_selftest.py
        ${CMAKE_SOURCE_DIR}/tests/agent/tasks/v1 ${CMAKE_BINARY_DIR}/agent_tasks_work)
    set_tests_properties(agent_tasks_selftest PROPERTIES TIMEOUT 300)
    # task mode: the tool loop without a terminal, the approval policy and the run record; its own scripted server, no stand-in engine
    add_test(NAME agent_task COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_task.py $<TARGET_FILE:sluice-agent>
        ${CMAKE_BINARY_DIR}/agent_task_work)
    set_tests_properties(agent_task PROPERTIES TIMEOUT 300)
    # the options and settings of --help and the sources are all in docs/dev/agent.md, and the runner-only setting is not in --help
    add_test(NAME agent_doc_flags COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_doc_flags.py $<TARGET_FILE:sluice-agent>
        ${CMAKE_SOURCE_DIR})
    set_tests_properties(agent_doc_flags PROPERTIES TIMEOUT 60)
    # the task runner against a scripted server that plays reference solutions (and a wrong script)
    add_test(NAME agent_tasks_standin COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_tasks_standin.py $<TARGET_FILE:sluice-agent>
        ${CMAKE_SOURCE_DIR}/tools/agent_tasks.py ${CMAKE_SOURCE_DIR}/tests/agent/tasks/v1 ${CMAKE_BINARY_DIR}/agent_tasks_standin_work)
    set_tests_properties(agent_tasks_standin PROPERTIES TIMEOUT 300)
    # /compact
    add_test(NAME agent_compact COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_compact.py $<TARGET_FILE:sluice-agent>
        $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_compact_work ${CMAKE_SOURCE_DIR}/src/agent/models)
    set_tests_properties(agent_compact PROPERTIES TIMEOUT 300)
    # compaction without a command: before the limit, and after a length stop
    add_test(NAME agent_autocompact COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_autocompact.py $<TARGET_FILE:sluice-agent>
        $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_autocompact_work)
    set_tests_properties(agent_autocompact PROPERTIES TIMEOUT 300)
    # every option of sluice-agent's and sluice-cli's --help is named in the runbook
    add_test(NAME agent_runbook_flags COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/check_doc_flags.py $<TARGET_FILE:sluice-agent> ${CMAKE_SOURCE_DIR})
    set_tests_properties(agent_runbook_flags PROPERTIES TIMEOUT 60)
    add_test(NAME cli_runbook_flags COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/check_doc_flags.py ${CMAKE_CURRENT_BINARY_DIR}/sluice-cli ${CMAKE_SOURCE_DIR})
    set_tests_properties(cli_runbook_flags PROPERTIES TIMEOUT 60)
    # sessions and the input history
    add_test(NAME agent_session COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_session.py $<TARGET_FILE:sluice-agent>
        $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_session_work)
    set_tests_properties(agent_session PROPERTIES TIMEOUT 300)
    # the system prompt: its file, the lookup, the note, the refusals
    add_test(NAME agent_prompt COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_prompt.py $<TARGET_FILE:sluice-agent>
        $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_prompt_work ${CMAKE_SOURCE_DIR}/src/agent/models)
    set_tests_properties(agent_prompt PROPERTIES TIMEOUT 240)
    # the approval cards, the viewer, undo and the list of changes
    add_test(NAME agent_gate COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_gate.py
        $<TARGET_FILE:sluice-agent> $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_gate_work)
    set_tests_properties(agent_gate PROPERTIES TIMEOUT 240)
    # commands: the cards, system access, elevated commands, the pager
    add_test(NAME agent_cmd COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_cmd.py
        $<TARGET_FILE:sluice-agent> $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_cmd_work)
    set_tests_properties(agent_cmd PROPERTIES TIMEOUT 240)
    # the chat screen inside tmux and inside GNU screen; each is skipped where its program is not installed
    foreach(_mux tmux screen)
        add_test(NAME agent_mux_${_mux} COMMAND ${SLUICE_AGENT_PYTHON} -I ${CMAKE_SOURCE_DIR}/tests/agent/test_mux.py $<TARGET_FILE:sluice-agent>
            $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_mux_${_mux}_work ${_mux})
        set_tests_properties(agent_mux_${_mux} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endforeach()
else()
    foreach(_t agent_client agent_autostart agent_cli agent_ui agent_tools agent_gate agent_prompt agent_session agent_compact agent_autocompact agent_status agent_persona agent_tasks_selftest agent_tasks_standin agent_task agent_doc_flags agent_runbook_flags cli_runbook_flags agent_cmd agent_mux_tmux agent_mux_screen)
        add_test(NAME ${_t} COMMAND ${CMAKE_COMMAND} -E echo "SKIPPED: python3 was not found when cmake ran")
        set_tests_properties(${_t} PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:")
    endforeach()
endif()

# cmake --install: the program, and the prompt and settings files of the models where the lookup of the prompt looks for them
# (<prefix>/share/sluice/agent/, next to the installed program; docs/dev/agent.md, The system prompt).
# (component `agent`: `cmake --install BUILD --component agent` installs these alone, which a machine that cannot build the engine can test)
install(TARGETS sluice-agent RUNTIME DESTINATION bin COMPONENT agent)
install(CODE "execute_process(COMMAND \"${CMAKE_COMMAND}\" -E create_symlink sluice-agent \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/sluice-cli\")" COMPONENT agent)
install(DIRECTORY src/agent/models/ DESTINATION share/sluice/agent COMPONENT agent FILES_MATCHING PATTERN "*.prompt" PATTERN "*.profile")
add_test(NAME agent_install COMMAND sh ${CMAKE_SOURCE_DIR}/tests/agent/test_install.sh ${CMAKE_BINARY_DIR} ${CMAKE_SOURCE_DIR}/src/agent/models
    ${CMAKE_BINARY_DIR}/agent_install_work)
set_tests_properties(agent_install PROPERTIES TIMEOUT 120)

# --version, and the heading of CHANGELOG.md
add_test(NAME agent_version COMMAND ${CMAKE_SOURCE_DIR}/tests/test_version.sh ${CMAKE_BINARY_DIR} ${PROJECT_VERSION} $<TARGET_FILE:sluice-agent> ${CMAKE_CURRENT_BINARY_DIR}/sluice-cli)
set_tests_properties(agent_version PROPERTIES TIMEOUT 300)

# The isolation of every test of the agent, in this one place: the user's own config folder and home folder never reach a test.
# The config folder is empty; the home folder is a throwaway one with a malformed decoy where a stray lookup would find it
# (its first line is text before [system]), so that a test that reads the home folder's config fails instead of passing by chance.
set(_agent_home ${CMAKE_BINARY_DIR}/agent-test-home)
set(_agent_xdg ${CMAKE_BINARY_DIR}/agent-test-xdg)
set(_agent_state ${CMAKE_BINARY_DIR}/agent-test-state)  # holds two decoy files that no test may touch or add to
file(REMOVE_RECURSE ${_agent_home} ${_agent_xdg} ${_agent_state})
file(MAKE_DIRECTORY ${_agent_xdg} ${_agent_home}/.config/sluice/agent ${_agent_state}/sluice/agent/sessions ${_agent_state}/sluice/agent/history)
file(WRITE ${_agent_state}/sluice/agent/sessions/DECOY.jsonl "DECOY: the user's own sessions\n")
file(WRITE ${_agent_state}/sluice/agent/history/DECOY.jsonl "DECOY: the user's own input history\n")
file(WRITE ${_agent_home}/.config/sluice/agent/persona-decoy.prompt "[persona]\nDECOY: the manner of the user's own folder.\n")
file(WRITE ${_agent_home}/.config/sluice/agent/compact-decoy.prompt "[system]\nDECOY system.\n[compact]\nDECOY: the instruction of the user's own folder.\n")
foreach(_f default scripted)
    file(WRITE ${_agent_home}/.config/sluice/agent/${_f}.prompt "DECOY: no prompt\n[system]\nThe user's own folder was read by a test.\n")
endforeach()

# the skip of those tests where there is no python3, seen in a configuration of its own
add_test(NAME agent_nopython COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_SOURCE_DIR} -DWORK=${CMAKE_BINARY_DIR}/agent_nopython_work
    -P ${CMAKE_SOURCE_DIR}/tests/agent/test_nopython.cmake)
set_tests_properties(agent_nopython PROPERTIES TIMEOUT 120)

# the check that every agent test is isolated
add_test(NAME agent_isolation COMMAND ${CMAKE_COMMAND} -DBUILD=${CMAKE_BINARY_DIR} -DCTEST=${CMAKE_CTEST_COMMAND}
    -DHOME=${_agent_home} -DXDG=${_agent_xdg} -DSTATE=${_agent_state} -P ${CMAKE_SOURCE_DIR}/tests/agent/test_isolation.cmake)
set_tests_properties(agent_isolation PROPERTIES TIMEOUT 60)

# Every test of the agent gets the isolated folders. A new test is added to this list; test_isolation.cmake fails if one is missing.
foreach(_t agent_unit agent_edit agent_grant agent_screen agent_ux agent_command agent_fuzz_replay_client agent_client agent_autostart agent_cli agent_ui
        agent_tools agent_gate agent_prompt agent_session agent_compact agent_autocompact agent_status agent_persona agent_tasks_selftest agent_tasks_standin agent_task agent_doc_flags agent_runbook_flags cli_runbook_flags agent_cmd agent_mux_tmux agent_mux_screen agent_nopython agent_install agent_version agent_isolation)
    set_property(TEST ${_t} APPEND PROPERTY ENVIRONMENT HOME=${_agent_home} XDG_CONFIG_HOME=${_agent_xdg} XDG_STATE_HOME=${_agent_state})
    if(NOT _t STREQUAL agent_isolation)
        list(APPEND _agent_others ${_t})
    endif()
endforeach()
# the check of the isolation runs last: it also sees that nothing was written to the decoy state folder
set_tests_properties(agent_isolation PROPERTIES DEPENDS "${_agent_others}")
