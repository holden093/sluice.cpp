# Fuzz targets of the engine parsers (tests/fuzz/, docs/dev/fuzzing.md): the GGUF reader, the profile and config parser, the
# tokenizer and the two pre-tokenizers. Each target lists its engine sources; none of them links quant.c, model*.c, arch_qwen*.c,
# a kernel, sycl/ or sluicecore, so they build on a machine without AVX-VNNI-INT8. The architecture registry is a stand-in
# (tests/fuzz/fuzz_arch.c).
#
# Always built: replay_gguf, replay_profile, replay_tokenizer (any compiler), which run every file of the corpus and of
# tests/fuzz/regress/<target>/ once, as the tests fuzz_replay_gguf, fuzz_replay_profile and fuzz_replay_tokenizer.
# With -DSLUICE_SERVER_FUZZ=ON and clang: the libFuzzer executables fuzz_gguf, fuzz_profile and fuzz_tokenizer.
option(SLUICE_SERVER_FUZZ "Build the libFuzzer targets of the server core and of the engine parsers (needs clang)" OFF)
set(SLUICE_FUZZ_EXTRA "" CACHE STRING "Extra compile options of the libFuzzer targets of the engine parsers, a ;-separated list (still accepted, and no longer needed: -fno-sanitize=alignment was how the campaigns got past finding 1 of F1-a, which is fixed; docs/dev/fuzzing.md)")
set(_pf tests/fuzz)
set(_pf_engine src/util.c src/gguf.c src/sluice_fmt.c third_party/yyjson/yyjson.c src/profile.c src/tokenizer.c src/pretok.c src/pretok_qwen35.c src/pretok_qwen4.c src/pretok_tekken.c src/tables.c)
set(_pf_sources_gguf ${_pf}/fuzz_gguf.c ${_pf}/support.c ${_pf}/fuzz_arch.c ${_pf_engine})
set(_pf_sources_profile ${_pf}/fuzz_profile.c ${_pf}/support.c src/util.c src/gguf.c src/sluice_fmt.c third_party/yyjson/yyjson.c src/profile.c)
set(_pf_sources_tokenizer ${_pf}/fuzz_tokenizer.c ${_pf}/support.c ${_pf}/fuzz_arch.c ${_pf_engine})
# util.c's crc32c needs SSE4.2 (the full build adds -march=native to everything)
set_source_files_properties(src/util.c PROPERTIES COMPILE_OPTIONS "-msse4.2")
set_source_files_properties(${_pf}/fuzz_gguf.c ${_pf}/fuzz_profile.c ${_pf}/fuzz_tokenizer.c ${_pf}/support.c ${_pf}/fuzz_arch.c
    PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Wshadow")
foreach(t gguf profile tokenizer)
    add_executable(replay_${t} ${_pf_sources_${t}} ${CMAKE_SOURCE_DIR}/tests/server/fuzz/replay.c)
    set(_pf_targets replay_${t})
    if(SLUICE_SERVER_FUZZ)
        if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
            message(FATAL_ERROR "SLUICE_SERVER_FUZZ needs clang (libFuzzer): configure with -DCMAKE_C_COMPILER=clang")
        endif()
        add_executable(fuzz_${t} ${_pf_sources_${t}})
        target_compile_options(fuzz_${t} PRIVATE -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g ${SLUICE_FUZZ_EXTRA})
        target_link_options(fuzz_${t} PRIVATE -fsanitize=fuzzer,address,undefined)
        list(APPEND _pf_targets fuzz_${t})
    endif()
    foreach(x ${_pf_targets})
        # abort() is how a harness reports; fortified calls would bypass the wrapped exit
        target_compile_options(${x} PRIVATE -UNDEBUG -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0)
        target_compile_definitions(${x} PRIVATE SLUICE_PROFILE_SRC_DIR="${CMAKE_SOURCE_DIR}/profiles")
        target_include_directories(${x} PRIVATE src ${_pf})
        target_include_directories(${x} SYSTEM PRIVATE third_party/yyjson)
        # die() ends in exit(): the wrapper jumps back to the harness while an input runs (tests/fuzz/support.h)
        target_link_options(${x} PRIVATE -Wl,--wrap=exit)
        target_link_libraries(${x} PRIVATE m)  # profile.c uses floor(); a build without optimisation does not inline it
    endforeach()
    add_test(NAME fuzz_replay_${t} COMMAND replay_${t} ${CMAKE_SOURCE_DIR}/${_pf}/corpus/${t}
        ${CMAKE_SOURCE_DIR}/${_pf}/regress/${t})
    set_tests_properties(fuzz_replay_${t} PROPERTIES TIMEOUT 120)
endforeach()
# a replay that finds nothing to run must fail, not pass
add_test(NAME fuzz_replay_empty COMMAND sh ${CMAKE_SOURCE_DIR}/${_pf}/check_empty.sh ${CMAKE_BINARY_DIR}/fuzz_replay_empty_work
    $<TARGET_FILE:replay_gguf> $<TARGET_FILE:replay_profile> $<TARGET_FILE:replay_tokenizer>)
set_tests_properties(fuzz_replay_empty PROPERTIES TIMEOUT 60)
# the vocabulary of the tokenizer replay is the synthetic one: a real one comes only from the environment
# The readers of the GGUF and of the vocabulary lose memory on every refusal (die() ends the process in real use), so with -DSLUICE_SANITIZE
# their replays run without the leak check. The profile parser frees everything: its replay keeps it.
# the word of 64 KiB (finding 10) took 14 to 30 s with the quadratic merge: a replay of more than 20 s fails
set_tests_properties(fuzz_replay_tokenizer PROPERTIES TIMEOUT 20)
set_tests_properties(fuzz_replay_tokenizer PROPERTIES ENVIRONMENT "SLUICE_FUZZ_VOCAB=;ASAN_OPTIONS=detect_leaks=0;SLUICE_FUZZ_REACH_CHECK=1")
# a count that asks for gigabytes must be refused, not allocated: the replay fails on an allocation of more than 256 MiB (findings 3 and 4 of F1-a)
set_tests_properties(fuzz_replay_gguf PROPERTIES ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0:max_allocation_size_mb=256;SLUICE_FUZZ_REACH_CHECK=1")
set_tests_properties(fuzz_replay_profile PROPERTIES ENVIRONMENT "SLUICE_FUZZ_REACH_CHECK=1")

# The merge of one word of the tokenizer against the scan that it replaced (tests/test_bpe_merge.c; finding 10 of F1-a). The test
# includes src/tokenizer.c itself, so that it can call the static bpe_word: tokenizer.c is not in its source list.
set(_bpe_engine src/util.c src/gguf.c src/sluice_fmt.c third_party/yyjson/yyjson.c src/profile.c src/pretok.c src/pretok_qwen35.c src/pretok_qwen4.c src/pretok_tekken.c src/tables.c)
add_executable(test_bpe_merge tests/test_bpe_merge.c ${_pf}/support.c ${_pf}/fuzz_arch.c ${_bpe_engine})
target_compile_options(test_bpe_merge PRIVATE -UNDEBUG -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0 -Wall -Wextra -Wshadow)
target_compile_definitions(test_bpe_merge PRIVATE SLUICE_PROFILE_SRC_DIR="${CMAKE_SOURCE_DIR}/profiles")
target_include_directories(test_bpe_merge PRIVATE src ${_pf})
target_include_directories(test_bpe_merge SYSTEM PRIVATE third_party/yyjson)
target_link_options(test_bpe_merge PRIVATE -Wl,--wrap=exit)
target_link_libraries(test_bpe_merge PRIVATE m)
file(GLOB _bpe_text ${CMAKE_SOURCE_DIR}/src/*.c ${CMAKE_SOURCE_DIR}/profiles/* ${CMAKE_SOURCE_DIR}/docs/dev/*.md ${CMAKE_SOURCE_DIR}/README.md)
add_test(NAME bpe_merge_diff COMMAND test_bpe_merge ${_bpe_text})
add_test(NAME bpe_merge_speed COMMAND test_bpe_merge --speed)
set_tests_properties(bpe_merge_diff bpe_merge_speed PROPERTIES TIMEOUT 600 ENVIRONMENT "SLUICE_FUZZ_VOCAB=;ASAN_OPTIONS=detect_leaks=0")

# The refusal that each reproducer of the findings of F1-a gets (tests/test_gguf_refusals.c): the replay of tests/fuzz/regress/ only sees a
# crash, this test sees a check that was taken out and replaced by a later one.
add_executable(test_gguf_refusals tests/test_gguf_refusals.c ${_pf}/support.c ${_pf}/fuzz_arch.c ${_bpe_engine} src/tokenizer.c)
target_compile_options(test_gguf_refusals PRIVATE -UNDEBUG -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0 -Wall -Wextra -Wshadow)
target_compile_definitions(test_gguf_refusals PRIVATE SLUICE_PROFILE_SRC_DIR="${CMAKE_SOURCE_DIR}/profiles")
target_include_directories(test_gguf_refusals PRIVATE src ${_pf} tests)
target_include_directories(test_gguf_refusals SYSTEM PRIVATE third_party/yyjson)
target_link_options(test_gguf_refusals PRIVATE -Wl,--wrap=exit)
target_link_libraries(test_gguf_refusals PRIVATE m)
add_test(NAME gguf_refusals COMMAND test_gguf_refusals ${CMAKE_SOURCE_DIR}/${_pf}/regress/gguf)
set_tests_properties(gguf_refusals PROPERTIES TIMEOUT 60 ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0:max_allocation_size_mb=256")

# Refusal tests for malformed .sluice v1 containers (mirrors gguf_refusals).
add_executable(test_sluice_refusals tests/test_sluice_refusals.c ${_pf}/support.c ${_pf}/fuzz_arch.c ${_bpe_engine} src/tokenizer.c)
target_compile_options(test_sluice_refusals PRIVATE -UNDEBUG -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0 -Wall -Wextra -Wshadow)
target_compile_definitions(test_sluice_refusals PRIVATE SLUICE_PROFILE_SRC_DIR="${CMAKE_SOURCE_DIR}/profiles")
target_include_directories(test_sluice_refusals PRIVATE src ${_pf} tests)
target_include_directories(test_sluice_refusals SYSTEM PRIVATE third_party/yyjson)
target_link_options(test_sluice_refusals PRIVATE -Wl,--wrap=exit)
target_link_libraries(test_sluice_refusals PRIVATE m)
add_test(NAME sluice_refusals COMMAND test_sluice_refusals)
set_tests_properties(sluice_refusals PROPERTIES TIMEOUT 60 ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0:max_allocation_size_mb=256")
