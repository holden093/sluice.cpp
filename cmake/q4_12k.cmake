# NemoChonk N0.1: IQ1_S and MXFP4 row sizes, decode (bit-exact) and AVX-VNNI-INT8 dot/dot4 checks.
# (Legacy qdecode.h tests removed with src/sycl/qdecode.h.)
add_executable(test_quant_n01 tests/test_quant_n01.c)
target_link_libraries(test_quant_n01 PRIVATE sluicecore m)
add_test(NAME quant_n01 COMMAND test_quant_n01)
