# Q4.12k-a build entries: the block decoders of the expert types (src/sycl/qdecode.h) and the IQ1_S scalar dequantizer. Host only, no model, no GPU.
# test_qdecode compares them with the committed golden set (tests/data/qdecode_blocks.bin: ggml's dequantization hashes). It builds from tables.c and quant_iq1s.c alone
# (not sluicecore) and without FMA contraction: the contract's float expression must round as ggml's does.
add_executable(test_qdecode tests/test_qdecode.c src/tables.c src/quant_iq1s.c)
target_include_directories(test_qdecode PRIVATE src)
target_compile_options(test_qdecode PRIVATE -ffp-contract=off -UNDEBUG)
target_link_libraries(test_qdecode PRIVATE m)
add_test(NAME qdecode COMMAND test_qdecode ${CMAKE_SOURCE_DIR}/tests/data/qdecode_blocks.bin)

# NemoChonk N0.1: IQ1_S and MXFP4 row sizes, decode (bit-exact) and AVX-VNNI-INT8 dot/dot4 checks.
add_executable(test_quant_n01 tests/test_quant_n01.c)
target_link_libraries(test_quant_n01 PRIVATE sluicecore m)
add_test(NAME quant_n01 COMMAND test_quant_n01)

# qdecode_check (the oracle run, tools/qdecode_check.c) links llama.cpp's ggml-base from reference/llama.cpp-qwen4/build; without it the tool and its ctest are not added.
set(SLUICE_REF_GGML_BASE_12K ${CMAKE_SOURCE_DIR}/reference/llama.cpp-qwen4/build/ggml/src/libggml-base.a)
if(NOT EXISTS ${SLUICE_REF_GGML_BASE_12K})
    set(SLUICE_REF_GGML_BASE_12K ${CMAKE_SOURCE_DIR}/reference/llama.cpp-qwen4/build/src/libggml-base.a)
endif()
if(EXISTS ${SLUICE_REF_GGML_BASE_12K})
    add_executable(qdecode_check tools/qdecode_check.c src/tables.c)
    target_include_directories(qdecode_check BEFORE PRIVATE ${CMAKE_SOURCE_DIR}/reference/llama.cpp-qwen4/ggml/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_options(qdecode_check PRIVATE -ffp-contract=off)
    target_link_libraries(qdecode_check PRIVATE ${SLUICE_REF_GGML_BASE_12K} stdc++ m pthread ${CMAKE_DL_LIBS})
    find_package(OpenMP) # the reference llama.cpp may be built with OpenMP (its quantizers then need libgomp)
    if(OpenMP_C_FOUND)
        target_link_libraries(qdecode_check PRIVATE OpenMP::OpenMP_C)
    endif()
    add_test(NAME qdecode_random COMMAND qdecode_check random 3000)
endif()
