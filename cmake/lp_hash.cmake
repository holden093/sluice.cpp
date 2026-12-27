# Task 19 (BH): bits-unchanged hash test for flash list attention (lp::flash::attn_tokens + reduce).
# Reuses the existing test_sycl_lp executable (already registered in cmake/device_link.cmake as a device program),
# running its --hash mode against the tracked table tests/test_lp_flash_hashes.txt.
# On a Level Zero GPU (laptop) it checks the xmx policy; on OpenCL CPU (carl JIT build) it checks the emu policy.
# Entries marked PENDING_LAPTOP_GPU skip (77) until recorded on the laptop GPU gate.
# Updating expected hashes requires explicit user approval (SLUICE_LP_HASH_APPROVE=1 test_sycl_lp --hash --update ...).
if(SLUICE_SYCL)
    add_test(NAME lp_flash_hash COMMAND test_sycl_lp --hash --table ${CMAKE_SOURCE_DIR}/tests/test_lp_flash_hashes.txt)
    set_tests_properties(lp_flash_hash PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
