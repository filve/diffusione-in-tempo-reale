# Version information that Windows shows in a binary's properties and in Task Manager. Without it the
# binaries carry no product, publisher or version, which makes them harder to recognize.
set(SD_WINDOWS_COMPANY_NAME "filve" CACHE STRING "Company name in the version information of the Windows binaries")
set(SD_WINDOWS_PRODUCT_NAME "diffusione-in-tempo-reale" CACHE STRING
    "Product name in the version information of the Windows binaries")

# The numeric version holds the commit count, the number in the release names; a shallow clone cannot count.
set(SD_WINDOWS_BUILD_NUMBER 0)
if(MSVC AND GIT_EXE)
    execute_process(COMMAND ${GIT_EXE} rev-parse --is-shallow-repository
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        OUTPUT_VARIABLE sd_windows_shallow
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(sd_windows_shallow STREQUAL "false")
        execute_process(COMMAND ${GIT_EXE} rev-list --count HEAD
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            OUTPUT_VARIABLE sd_windows_count
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(sd_windows_count MATCHES "^[0-9]+$" AND sd_windows_count LESS 65536)
            set(SD_WINDOWS_BUILD_NUMBER ${sd_windows_count})
        endif()
    endif()
endif()

function(sd_add_windows_version_info target description)
    # Only with the MSVC-like compilers (cl, clang-cl): in the ROCm build for Windows, GNU-like Clang with Unix
    # Makefiles, the resource step leaves no .res file and the link fails.
    if(NOT MSVC OR NOT CMAKE_RC_COMPILER)
        return()
    endif()
    get_target_property(type ${target} TYPE)
    if(type STREQUAL "EXECUTABLE")
        set(SD_RC_FILE_TYPE 0x1L)
        set(SD_RC_FILE_NAME "${target}${CMAKE_EXECUTABLE_SUFFIX}")
    elseif(type STREQUAL "SHARED_LIBRARY")
        set(SD_RC_FILE_TYPE 0x2L)
        set(SD_RC_FILE_NAME "${CMAKE_SHARED_LIBRARY_PREFIX}${target}${CMAKE_SHARED_LIBRARY_SUFFIX}")
    else()
        return()
    endif()
    set(SD_RC_DESCRIPTION "${description}")
    set(SD_RC_INTERNAL_NAME "${target}")
    if(SDCPP_BUILD_VERSION STREQUAL "unknown")
        set(SD_RC_VERSION "${SDCPP_BUILD_COMMIT}")
    else()
        set(SD_RC_VERSION "${SDCPP_BUILD_VERSION}")
    endif()
    set(rc "${CMAKE_CURRENT_BINARY_DIR}/${target}_version_info.rc")
    configure_file("${PROJECT_SOURCE_DIR}/cmake/windows_version_info.rc.in" "${rc}" @ONLY)
    target_sources(${target} PRIVATE "${rc}")
endfunction()
