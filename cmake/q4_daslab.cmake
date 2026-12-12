# Q4.12k-b1: DASLab's GSQ-RCO files on the CPU against recorded llama.cpp dumps (tests/test_q4_daslab_ref.sh). For each file give its part 1, an n-gram table and the dump directory:
#   -DSLUICE_TEST_DASLAB_IQ3XXS="<part1.gguf>;<table.gguf>;<dumps>"   -DSLUICE_TEST_DASLAB_IQ3S="<part1.gguf>;<table.gguf>;<dumps>"
# The IQ3_XXS file's layer 0 and layer 3 p1 limits are reported PENDING b2 floors by the script (evidence file named in its output). SLUICE_TEST_EMULATOR works as for q4_tiny.
foreach(f IQ3XXS IQ3S)
    if(SLUICE_TEST_DASLAB_${f})
        list(GET SLUICE_TEST_DASLAB_${f} 0 _m)
        list(GET SLUICE_TEST_DASLAB_${f} 1 _t)
        list(GET SLUICE_TEST_DASLAB_${f} 2 _d)
        string(TOLOWER ${f} _tag)
        if(_tag STREQUAL "iq3xxs")
            set(_tag iq3_xxs)
        elseif(_tag STREQUAL "iq3s")
            set(_tag iq3_s)
        endif()
        add_test(NAME q4_daslab_${_tag} COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_daslab_ref.sh ${_tag} ${_m} ${_t} ${_d} ${CMAKE_BINARY_DIR})
        set_tests_properties(q4_daslab_${_tag} PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
    endif()
endforeach()

# Q4.12k-b1 round 3: source guard of the batch kernels (two steps for every type with a scale per 16 weights); no model, no GPU.
add_test(NAME lowiq_two_scale COMMAND ${CMAKE_SOURCE_DIR}/tests/check_two_scale.sh ${CMAKE_SOURCE_DIR})

# Q4.12k-b1 round 3: the device-code half of the batch kernels' arithmetic (decode<T> and the two-scale combination as a plain SYCL kernel) on the OpenCL CPU device, which needs no GPU and no matrix
# engine: tests/test_lowiq_cpu_dev.cpp. JIT for the CPU device (no AOT); skipped (77) when the machine has no SYCL CPU device.
if(SLUICE_SYCL)
    add_executable(test_lowiq_cpu_dev tests/test_lowiq_cpu_dev.cpp)
    target_compile_options(test_lowiq_cpu_dev PRIVATE -UNDEBUG -fsycl -fp-model=precise)
    target_link_libraries(test_lowiq_cpu_dev PRIVATE sluicecore)
    add_test(NAME lowiq_cpu_dev COMMAND test_lowiq_cpu_dev ${CMAKE_SOURCE_DIR}/tests/data/qdecode_blocks.bin 300)
    set_tests_properties(lowiq_cpu_dev PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu")
endif()
