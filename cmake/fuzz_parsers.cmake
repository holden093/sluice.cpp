# Fuzz targets of the engine parsers (tests/fuzz/, docs/dev/fuzzing.md): the GGUF reader, the profile and config parser, the
# tokenizer and the two pre-tokenizers. Each target lists its engine sources; none of them links quant.c, model*.c, arch_qwen*.c,
# a kernel, sycl/ or sluicecore, so they build on a machine without AVX-VNNI-INT8. The architecture registry is a stand-in
# (tests/fuzz/fuzz_arch.c).
#
# Always built: replay_gguf, replay_profile, replay_tokenizer (any compiler), which run every file of the corpus and of
# tests/fuzz/regress/<target>/ once, as the tests fuzz_replay_gguf, fuzz_replay_profile and fuzz_replay_tokenizer.
# With -DSLUICE_SERVER_FUZZ=ON and clang: the libFuzzer executables fuzz_gguf, fuzz_profile and fuzz_tokenizer.
option(SLUICE_SERVER_FUZZ "Build the libFuzzer targets of the server core and of the engine parsers (needs clang)" OFF)
set(SLUICE_FUZZ_EXTRA "" CACHE STRING "Extra compile options of the libFuzzer targets of the engine parsers, a ;-separated list (the campaigns of docs/dev/fuzzing.md use -fno-sanitize=alignment)")
set(_pf tests/fuzz)
set(_pf_engine src/util.c src/gguf.c src/profile.c src/tokenizer.c src/pretok.c src/pretok_qwen35.c src/pretok_qwen4.c src/tables.c)
set(_pf_sources_gguf ${_pf}/fuzz_gguf.c ${_pf}/support.c ${_pf}/fuzz_arch.c ${_pf_engine})
set(_pf_sources_profile ${_pf}/fuzz_profile.c ${_pf}/support.c src/util.c src/gguf.c src/profile.c)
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
set_tests_properties(fuzz_replay_tokenizer PROPERTIES ENVIRONMENT "SLUICE_FUZZ_VOCAB=;ASAN_OPTIONS=detect_leaks=0;SLUICE_FUZZ_REACH_CHECK=1")
set_tests_properties(fuzz_replay_gguf PROPERTIES ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0;SLUICE_FUZZ_REACH_CHECK=1")
set_tests_properties(fuzz_replay_profile PROPERTIES ENVIRONMENT "SLUICE_FUZZ_REACH_CHECK=1")
