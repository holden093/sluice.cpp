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
    src/agent/diff.c src/agent/edit.c)
target_include_directories(sluice_agent_core PUBLIC src/agent)
target_compile_options(sluice_agent_core PRIVATE -Wall -Wextra -Wshadow)
target_link_libraries(sluice_agent_core PUBLIC sluice_agent_reused ${_agent_vendor})

add_executable(sluice-agent src/agent/main.c)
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
# against the server core's stand-in server, which only a server-core build has
if(TARGET test_api_main)
    add_test(NAME agent_client COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/agent/test_agent_client.py
        $<TARGET_FILE:sluice-agent> $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/agent_client_work
        ${CMAKE_SOURCE_DIR}/src/agent/models)
    set_tests_properties(agent_client PROPERTIES TIMEOUT 120)
endif()
