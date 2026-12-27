# BLT B3: which device compiler finishes the kernels of an ahead-of-time build (docs/dev/build.md, "The device compile").
# Run as a script: cmake -DICPX=<icpx> -DTARGET=<SLUICE_SYCL_TARGET> -DOUT=<file> [-DLDCONFIG=<ldconfig>] -P cmake/device_compiler.cmake
# Writes to OUT the version of icpx, the version of the ocloc that icpx will call, and the version of Intel's graphics compiler (the library
# libigc, which generates the code inside ocloc and has a package of its own). OUT is written only when that text changes, so that
# its time changes with the versions alone: the objects of src/sycl depend on it (cmake/device_link.cmake), and nothing in the build
# would otherwise see an update of these programs. By version, not by the time of the program files: a package keeps the times of its own files,
# which can be older than the objects. Never fails: what cannot be read is recorded as "not found", and the compile then says what is missing.
cmake_minimum_required(VERSION 3.16)

execute_process(COMMAND "${ICPX}" --version OUTPUT_VARIABLE _icpx ERROR_QUIET RESULT_VARIABLE _rc)
string(REGEX REPLACE "\n.*" "" _icpx "${_icpx}")
if(_rc OR _icpx STREQUAL "")
    set(_icpx "not found")
endif()

# The driver's own answer (-###: print the commands, run none): it searches PATH.
execute_process(COMMAND "${ICPX}" -fsycl -fsycl-targets=${TARGET} -fno-sycl-rdc -x c++ -c /dev/null -o /dev/null -\#\#\#
    OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
set(_ocloc "not found")
if("${_out}${_err}" MATCHES "\"([^\"]*/ocloc)\"")
    execute_process(COMMAND "${CMAKE_MATCH_1}" --version OUTPUT_VARIABLE _ocloc ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(_ocloc STREQUAL "")
        set(_ocloc "not found")
    endif()
endif()

# ocloc does not tell the version of libigc; the file that the library's name leads to carries it (libigc.so.2 -> libigc.so.2.42.14+0).
if(NOT LDCONFIG)
    find_program(LDCONFIG ldconfig PATHS /usr/sbin /sbin)
endif()
set(_igc "")
if(LDCONFIG)
    execute_process(COMMAND ${LDCONFIG} -p OUTPUT_VARIABLE _libs ERROR_QUIET)
    string(REGEX MATCHALL "libigc\\.so[^\n]*=> [^\n]+" _libs "${_libs}")
    foreach(_l ${_libs})
        string(REGEX REPLACE ".*=> " "" _l "${_l}")
        get_filename_component(_l "${_l}" REALPATH)
        get_filename_component(_l "${_l}" NAME)
        list(APPEND _igc ${_l})
    endforeach()
endif()
if(_igc STREQUAL "")
    set(_igc "not found")
endif()

set(_new "icpx: ${_icpx}\nocloc: ${_ocloc}\nlibigc: ${_igc}\n")
set(_old "")
if(EXISTS "${OUT}")
    file(READ "${OUT}" _old)
endif()
if(NOT _new STREQUAL _old)
    file(WRITE "${OUT}" "${_new}")
    if(NOT _old STREQUAL "")
        message(STATUS "sluice: the device compiler changed, the GPU kernels are compiled again. It was:\n${_old}Now:\n${_new}")
    endif()
endif()
