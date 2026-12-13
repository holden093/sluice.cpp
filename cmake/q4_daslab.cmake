# Q4.12k-b1: DASLab's GSQ-RCO files on the CPU against recorded llama.cpp dumps (tests/test_q4_daslab_ref.sh). For each file give its part 1, an n-gram table and the dump directory:
#   -DSLUICE_TEST_DASLAB_IQ3XXS="<part1.gguf>;<table.gguf>;<dumps>"   -DSLUICE_TEST_DASLAB_IQ3S="<part1.gguf>;<table.gguf>;<dumps>"
# The IQ3_XXS file's layer 0, 1 and 4 p1 limits are supported floors that the script prints (docs/dev/testing.md). SLUICE_TEST_EMULATOR works as for q4_tiny.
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
        # The forward and layer tests find part 2 by name: the two files are linked under the split names.
        get_filename_component(_name ${_m} NAME)
        string(REPLACE "-00001-of-00002" "-00002-of-00002" _name2 ${_name})
        file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/daslab_${_tag})
        file(CREATE_LINK ${_m} ${CMAKE_BINARY_DIR}/daslab_${_tag}/${_name} SYMBOLIC)
        file(CREATE_LINK ${_t} ${CMAKE_BINARY_DIR}/daslab_${_tag}/${_name2} SYMBOLIC)
        # The whole forward against llama.cpp on the 37- and 1,314-token prompts (tests/test_q4_forward.sh; the dump directory holds those runs and their noise; records: tests/q4_daslab_records.txt).
        foreach(w short long)
            add_test(NAME q4_daslab_forward_${w}_${_tag} COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${CMAKE_BINARY_DIR}/daslab_${_tag}/${_name} ${CMAKE_BINARY_DIR} ${_d} ${w})
            set_tests_properties(q4_daslab_forward_${w}_${_tag} PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
            if(SLUICE_SYCL)
                add_test(NAME q4_gpu_daslab_forward_${w}_${_tag} COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_forward.sh ${CMAKE_BINARY_DIR}/daslab_${_tag}/${_name} ${CMAKE_BINARY_DIR} ${_d} ${w})
                set_tests_properties(q4_gpu_daslab_forward_${w}_${_tag} PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000 ENVIRONMENT "Q4_GPU=1")
            endif()
        endforeach()
        if(SLUICE_SYCL)
            # The GPU forward on the 19-token prompt against llama.cpp, the script of q4_daslab_<tag> with Q4_GPU=1.
            add_test(NAME q4_gpu_daslab_ref_${_tag} COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_daslab_ref.sh ${_tag} ${_m} ${_t} ${_d} ${CMAKE_BINARY_DIR})
            set_tests_properties(q4_gpu_daslab_ref_${_tag} PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000 ENVIRONMENT "Q4_GPU=1")
            # Q4.12k-b2: the file starts on the GPU with no switch and generates, two runs alike.
            add_test(NAME q4_gpu_daslab_${_tag} COMMAND ${CMAKE_SOURCE_DIR}/tests/test_q4_daslab_gpu.sh ${_m} ${_t} ${SLUICE_TEST_QWEN4_ORACLE}/p37.ids ${CMAKE_BINARY_DIR})
            set_tests_properties(q4_gpu_daslab_${_tag} PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000)
            # One layer at a time on the GPU against the CPU (layers 0 to 15, 38, 39); SLUICE_SYCL_PLANAR=0: the CPU cannot read repacked IQ3_S slots.
            add_test(NAME sycl_q4layer_daslab_${_tag} COMMAND test_sycl_q4layer ${CMAKE_BINARY_DIR}/daslab_${_tag}/${_name} ${CMAKE_SOURCE_DIR}/docs/roadmap/epic-evidence/Q4/oracle 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,38,39)
            set_tests_properties(sycl_q4layer_daslab_${_tag} PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000 ENVIRONMENT "SLUICE_SYCL_PLANAR=0")
        endif()
    endif()
endforeach()

# Q4.12k-b2: check_lowiq (the five low-bit types on random blocks, batch and few-member kernels, against the CPU); test_sycl_kernels needs a model file to start.
if(SLUICE_SYCL AND SLUICE_TEST_MODEL)
    add_test(NAME sycl_lowiq COMMAND test_sycl_kernels ${SLUICE_TEST_MODEL})
    set_tests_properties(sycl_lowiq PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK model TIMEOUT 3000 ENVIRONMENT "SYCL_LOWIQ=1;SYCL_LOWIQ_ONLY=1")
endif()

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
