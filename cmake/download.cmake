# Standalone model downloader (sluice-download): no dependency on engine, server, or agent.
option(SLUICE_DOWNLOAD_CURL "Enable http:// and https:// transport in sluice-download via libcurl (auto-disabled when absent)" ON)

add_library(sluice_catalog STATIC
    src/download/sha256.c
    src/download/catalog.c)
target_include_directories(sluice_catalog PUBLIC src/download)
target_compile_options(sluice_catalog PRIVATE -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion)
if(NOT SLUICE_PACKAGE)
    target_compile_definitions(sluice_catalog PRIVATE SLUICE_CATALOG_SRC_DIR="${CMAKE_SOURCE_DIR}/catalog")
endif()

add_library(sluice_download_core STATIC
    src/download/fetch.c)
target_include_directories(sluice_download_core PUBLIC src/download)
target_link_libraries(sluice_download_core PUBLIC sluice_catalog)
target_compile_options(sluice_download_core PRIVATE -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion)

if(SLUICE_DOWNLOAD_CURL)
    find_package(CURL QUIET)
    if(CURL_FOUND)
        target_compile_definitions(sluice_download_core PUBLIC SLUICE_HAVE_CURL=1)
        target_link_libraries(sluice_download_core PUBLIC CURL::libcurl)
        message(STATUS "sluice-download: libcurl ${CURL_VERSION_STRING} found; http:// and https:// enabled")
    else()
        message(STATUS "sluice-download: libcurl not found; file:/// transport only (install libcurl-dev for http/https)")
    endif()
else()
    message(STATUS "sluice-download: SLUICE_DOWNLOAD_CURL=OFF; file:/// transport only")
endif()

add_executable(sluice-download src/download/main.c)
set_source_files_properties(src/download/main.c PROPERTIES COMPILE_DEFINITIONS SLUICE_VERSION="${PROJECT_VERSION}")
target_compile_options(sluice-download PRIVATE -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion -Werror=format)
target_link_libraries(sluice-download PRIVATE sluice_download_core)

install(TARGETS sluice-download RUNTIME DESTINATION bin)
install(FILES catalog/models.catalog DESTINATION share/sluice/catalog)

enable_testing()
add_executable(test_download tests/test_download.c)
target_compile_options(test_download PRIVATE -UNDEBUG -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion)
target_link_libraries(test_download PRIVATE sluice_download_core)
add_test(NAME download COMMAND test_download ${CMAKE_BINARY_DIR}/download_test_work ${CMAKE_SOURCE_DIR}/catalog/models.catalog)
add_test(NAME download_sh COMMAND bash ${CMAKE_SOURCE_DIR}/tests/test_download.sh $<TARGET_FILE:sluice-download> ${CMAKE_BINARY_DIR} ${CMAKE_SOURCE_DIR}/catalog/models.catalog)
set_tests_properties(download download_sh PROPERTIES TIMEOUT 120)
if(SLUICE_DOWNLOAD_CURL AND CURL_FOUND)
    add_test(NAME download_http COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/test_download_http.py $<TARGET_FILE:sluice-download> ${CMAKE_BINARY_DIR}/download_http_work)
    set_tests_properties(download_http PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
