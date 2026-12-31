# Optional Intel NPU 4 Phase 0 benchmark tool (tools/npu/npu_bench).
# Off by default (-DSLUICE_NPU=OFF); adds zero change or dependency to regular builds.
if(SLUICE_NPU)
    if(NOT SLUICE_SYCL)
        message(FATAL_ERROR "SLUICE_NPU requires SLUICE_SYCL=ON (npu_bench compares against sluice's SYCL GPU kernels).")
    endif()
    add_executable(npu_bench tools/npu/npu_bench.cpp tools/npu/npu_ctx.cpp)
    set_source_files_properties(tools/npu/npu_bench.cpp PROPERTIES
        COMPILE_OPTIONS "-fsycl;${SYCL_AOT};-fp-model=precise;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt")
    target_include_directories(npu_bench PRIVATE src tools/npu)
    target_link_libraries(npu_bench PRIVATE sluicecore)
endif()
