# The engine-independent server core (src/server/) with its tests: -DSLUICE_SERVER_CORE_ONLY=ON. No oneAPI, no engine
# sources, no -march=native, no network: yyjson and llhttp are in third_party/ (third_party/README.md).
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)

set(SLUICE_SANITIZE "" CACHE STRING "-fsanitize= value for a checking build (address, undefined, ...); empty for none")
if(SLUICE_SANITIZE)
    add_compile_options(-fsanitize=${SLUICE_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=${SLUICE_SANITIZE})
endif()

set(_ll ${CMAKE_SOURCE_DIR}/third_party/llhttp)
add_library(sluice_vendor STATIC third_party/yyjson/yyjson.c ${_ll}/src/llhttp.c ${_ll}/src/api.c ${_ll}/src/http.c)
target_include_directories(sluice_vendor PUBLIC third_party/yyjson ${_ll}/include)
# As llhttp's own build: on x86-64 a second copy of the parser with SSE4.2, chosen at run time.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    target_sources(sluice_vendor PRIVATE ${_ll}/src/llhttp_sse42.c)
    set_source_files_properties(${_ll}/src/llhttp_sse42.c PROPERTIES COMPILE_OPTIONS "-msse4.2")
    target_compile_definitions(sluice_vendor PRIVATE LLHTTP_SSE42_DISPATCH)
endif()

set(_warn -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion)
find_package(Threads REQUIRED)
add_library(sluice_server_core STATIC src/server/server.c src/server/json.c src/server/request.c src/server/api.c
    src/server/messages.c src/server/prefix.c src/server/engine_stub.c)
target_include_directories(sluice_server_core PUBLIC src/server)
target_compile_options(sluice_server_core PRIVATE ${_warn})
target_link_libraries(sluice_server_core PUBLIC sluice_vendor Threads::Threads)

enable_testing()

# assert() and the checks stay active in tests, whatever the build type.
add_executable(test_server tests/server/test_server.c)
add_executable(test_server_main tests/server/test_server_main.c)
add_executable(test_request tests/server/test_request.c)
add_executable(test_api_main tests/server/test_api_main.c)
add_executable(test_engine tests/server/test_engine.c)
add_executable(test_reuse_engine tests/server/test_reuse_engine.c)
add_executable(test_prefix tests/server/test_prefix.c)
foreach(t test_server test_server_main test_request test_api_main test_engine test_reuse_engine test_prefix)
    target_compile_options(${t} PRIVATE -UNDEBUG ${_warn})
    target_link_libraries(${t} PRIVATE sluice_server_core)
endforeach()

# test_server watches bind() and keeps every address on loopback (tests/server/test_server.c)
target_link_options(test_server PRIVATE -Wl,--wrap=bind)

add_test(NAME server_unit COMMAND test_server ${CMAKE_BINARY_DIR}/server_unit_work)
add_test(NAME server_client COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/server/test_server_client.py $<TARGET_FILE:test_server_main> ${CMAKE_BINARY_DIR}/server_client_work)
add_test(NAME server_request COMMAND test_request)
add_test(NAME server_engine COMMAND test_engine)
add_test(NAME server_reuse_engine COMMAND test_reuse_engine)
add_test(NAME server_prefix COMMAND test_prefix)
add_test(NAME server_reuse COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/server/test_reuse_client.py $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/server_reuse_work)
add_test(NAME server_api COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/server/test_api_client.py $<TARGET_FILE:test_api_main> ${CMAKE_BINARY_DIR}/server_api_work)
add_test(NAME server_fixtures COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/server/test_fixtures.py $<TARGET_FILE:test_api_main> ${CMAKE_SOURCE_DIR}/tests/server/fixtures/strata)
add_test(NAME server_soak_rules COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/server/test_soak_rules.py ${CMAKE_SOURCE_DIR})
# 2 minutes of mixed load with the leak rule; not in a sanitizer build, whose memory use says nothing
if(NOT SLUICE_SANITIZE)
    add_test(NAME server_soak COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tools/server_soak.py --spawn $<TARGET_FILE:test_api_main>
        --stub --duration 120 --work ${CMAKE_BINARY_DIR}/server_soak_work --out ${CMAKE_BINARY_DIR}/server_soak.json)
    set_tests_properties(server_soak PROPERTIES TIMEOUT 300)
endif()
add_test(NAME names COMMAND ${CMAKE_SOURCE_DIR}/tests/check_names.sh ${CMAKE_SOURCE_DIR})
add_test(NAME doc_links COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/check_doc_links.py ${CMAKE_SOURCE_DIR})
set_tests_properties(server_unit server_client server_request server_engine server_reuse_engine server_prefix server_api server_fixtures PROPERTIES TIMEOUT 120)
set_tests_properties(server_reuse PROPERTIES TIMEOUT 600)

# Fuzz targets (tests/server/fuzz/). Their replay over the corpus and the reproducers is always a test; the fuzzers
# themselves need clang and -DSLUICE_SERVER_FUZZ=ON.
option(SLUICE_SERVER_FUZZ "Build the libFuzzer targets of the server core (needs clang)" OFF)
set(_fuzz tests/server/fuzz)
set(_sources_http ${_fuzz}/fuzz_http.c src/server/api.c src/server/json.c src/server/request.c src/server/messages.c src/server/prefix.c)
set(_sources_request ${_fuzz}/fuzz_request.c src/server/request.c)
foreach(t http request)
    add_executable(replay_${t} ${_sources_${t}} ${_fuzz}/replay.c)
    set(_targets replay_${t})
    if(SLUICE_SERVER_FUZZ)
        if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
            message(FATAL_ERROR "SLUICE_SERVER_FUZZ needs clang (libFuzzer): configure with -DCMAKE_C_COMPILER=clang")
        endif()
        # the vendored parsers are compiled in, so that the fuzzer sees their coverage
        add_executable(fuzz_${t} ${_sources_${t}} third_party/yyjson/yyjson.c ${_ll}/src/llhttp.c ${_ll}/src/api.c
            ${_ll}/src/http.c)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
            target_sources(fuzz_${t} PRIVATE ${_ll}/src/llhttp_sse42.c)
            target_compile_definitions(fuzz_${t} PRIVATE LLHTTP_SSE42_DISPATCH)
        endif()
        target_include_directories(fuzz_${t} PRIVATE third_party/yyjson ${_ll}/include)
        target_compile_options(fuzz_${t} PRIVATE -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all -g)
        target_link_options(fuzz_${t} PRIVATE -fsanitize=fuzzer,address,undefined)
        list(APPEND _targets fuzz_${t})
    endif()
    target_link_libraries(replay_${t} PRIVATE sluice_vendor)
    foreach(x ${_targets})
        # abort() is how a harness reports; fortified calls would bypass the wrapped functions
        target_compile_options(${x} PRIVATE -UNDEBUG -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0)
        target_include_directories(${x} PRIVATE src/server)
        if(t STREQUAL "http")
            target_link_options(${x} PRIVATE -Wl,--wrap=poll,--wrap=accept4,--wrap=recv,--wrap=send)
        endif()
    endforeach()
    add_test(NAME server_fuzz_replay_${t} COMMAND replay_${t} ${CMAKE_SOURCE_DIR}/${_fuzz}/corpus/${t}
        ${CMAKE_SOURCE_DIR}/${_fuzz}/regress/${t})
    set_tests_properties(server_fuzz_replay_${t} PROPERTIES TIMEOUT 120)
endforeach()
