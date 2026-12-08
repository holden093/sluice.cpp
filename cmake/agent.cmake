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
# profile parser (with the GGUF reader that it refers to). src/tools.c is compiled inside src/agent/paths.c, which needs
# its private path functions.
add_library(sluice_agent_reused STATIC src/util.c src/term.c src/agent/paths.c src/profile.c src/gguf.c)
target_include_directories(sluice_agent_reused PUBLIC src)
target_compile_definitions(sluice_agent_reused PRIVATE SLUICE_PROFILE_SRC_DIR="${CMAKE_SOURCE_DIR}/profiles")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    set_source_files_properties(src/util.c PROPERTIES COMPILE_OPTIONS "-msse4.2")  # util.c's crc32c
endif()

add_library(sluice_agent_core STATIC src/agent/sse.c src/agent/endpoint.c src/agent/client.c src/agent/request.c
    src/agent/diff.c src/agent/edit.c
    src/agent/command.c src/agent/run.c
    src/agent/screen.c)
target_include_directories(sluice_agent_core PUBLIC src/agent)
target_compile_options(sluice_agent_core PRIVATE -Wall -Wextra -Wshadow)
target_link_libraries(sluice_agent_core PUBLIC sluice_agent_reused ${_agent_vendor})

add_executable(sluice-agent src/agent/main.c src/agent/ui.c)
target_compile_options(sluice-agent PRIVATE -Wall -Wextra -Wshadow)
target_link_libraries(sluice-agent PRIVATE sluice_agent_core)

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
add_executable(test_screen tests/agent/test_screen.c)
target_compile_options(test_screen PRIVATE -UNDEBUG -Wall -Wextra -Wshadow)
target_link_libraries(test_screen PRIVATE sluice_agent_core)
add_test(NAME agent_screen COMMAND test_screen)
set_tests_properties(agent_screen PROPERTIES TIMEOUT 120)

# needs bubblewrap, like the commands themselves
add_executable(test_command tests/agent/test_command.c)
target_compile_options(test_command PRIVATE -UNDEBUG -Wall -Wextra -Wshadow)
target_link_libraries(test_command PRIVATE sluice_agent_core)
add_test(NAME agent_command COMMAND test_command ${CMAKE_BINARY_DIR}/agent_command_work)
set_tests_properties(agent_command PROPERTIES TIMEOUT 120)

# The fuzz target of the client's reading (tests/agent/fuzz/). Its replay over the corpus is always a test; the fuzzer needs
# clang and -DSLUICE_SERVER_FUZZ=ON.
set(_afuzz tests/agent/fuzz)
add_executable(replay_agent_client ${_afuzz}/fuzz_client.c src/agent/sse.c tests/server/fuzz/replay.c)
target_include_directories(replay_agent_client PRIVATE src/agent)
target_compile_options(replay_agent_client PRIVATE -UNDEBUG)
target_link_libraries(replay_agent_client PRIVATE ${_agent_vendor})
add_test(NAME agent_fuzz_replay_client COMMAND replay_agent_client ${CMAKE_SOURCE_DIR}/${_afuzz}/corpus)
set_tests_properties(agent_fuzz_replay_client PROPERTIES TIMEOUT 120)
if(SLUICE_SERVER_FUZZ)
    set(_all ${CMAKE_SOURCE_DIR}/third_party/llhttp)
    # the vendored parsers are compiled in, so that the fuzzer sees their coverage
    add_executable(fuzz_agent_client ${_afuzz}/fuzz_client.c src/agent/sse.c third_party/yyjson/yyjson.c ${_all}/src/llhttp.c
        ${_all}/src/api.c ${_all}/src/http.c)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
        target_sources(fuzz_agent_client PRIVATE ${_all}/src/llhttp_sse42.c)
        target_compile_definitions(fuzz_agent_client PRIVATE LLHTTP_SSE42_DISPATCH)
    endif()
    target_include_directories(fuzz_agent_client PRIVATE src/agent third_party/yyjson ${_all}/include)
    target_compile_options(fuzz_agent_client PRIVATE -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all -g)
    target_link_options(fuzz_agent_client PRIVATE -fsanitize=fuzzer,address,undefined)
endif()

# against the server core's stand-in server, which only a server-core build has
if(TARGET test_api_main)
    add_test(NAME agent_client COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/agent/test_agent_client.py
        $<TARGET_FILE:sluice-agent> $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_client_work
        ${CMAKE_SOURCE_DIR}/src/agent/models)
    set_tests_properties(agent_client PROPERTIES TIMEOUT 120)
    # the chat screen under a pseudo-terminal
    add_test(NAME agent_ui COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/agent/test_ui.py $<TARGET_FILE:sluice-agent>
        $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_ui_work)
    set_tests_properties(agent_ui PROPERTIES TIMEOUT 120)
endif()
