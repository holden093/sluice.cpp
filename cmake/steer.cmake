# Activation steering tests (Backlog E8s): CPU loader/math/fingerprint, extraction tool, and SYCL kernel parity.
add_executable(test_steer tests/test_steer.c)
target_link_libraries(test_steer PRIVATE sluicecore)
add_test(NAME steer COMMAND test_steer)
set_tests_properties(steer PROPERTIES TIMEOUT 60)

add_test(NAME extract_steer COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/test_extract_steer.py)
set_tests_properties(extract_steer PROPERTIES TIMEOUT 60)

if(SLUICE_SYCL)
    add_executable(test_sycl_steer tests/test_sycl_steer.cpp tests/sycl_cpu_dev.cpp)
    target_link_libraries(test_sycl_steer PRIVATE sluicecore)
    target_compile_options(test_sycl_steer PRIVATE -fsycl ${SYCL_AOT} -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
    if(NOT SLUICE_SYCL_TARGET)
        target_compile_definitions(test_sycl_steer PRIVATE Q4SNAP_JIT=1)
    endif()
    add_test(NAME sycl_steer COMMAND test_sycl_steer)
    set_tests_properties(sycl_steer PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
