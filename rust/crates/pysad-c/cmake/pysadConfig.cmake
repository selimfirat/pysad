get_filename_component(_PYSAD_CMAKE_DIR "${CMAKE_CURRENT_LIST_FILE}" DIRECTORY)
get_filename_component(_PYSAD_PREFIX "${_PYSAD_CMAKE_DIR}/.." ABSOLUTE)

if(NOT TARGET pysad::pysad)
    set(_PYSAD_LIB_FILE
        "${_PYSAD_PREFIX}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}pysad${CMAKE_STATIC_LIBRARY_SUFFIX}"
    )
    if(NOT EXISTS "${_PYSAD_LIB_FILE}")
        message(FATAL_ERROR "pysad static library not found at ${_PYSAD_LIB_FILE}")
    endif()

    add_library(pysad::pysad STATIC IMPORTED)
    set_target_properties(pysad::pysad PROPERTIES
        IMPORTED_LOCATION "${_PYSAD_LIB_FILE}"
        INTERFACE_INCLUDE_DIRECTORIES "${_PYSAD_PREFIX}/include"
    )

    if(WIN32)
        set_property(TARGET pysad::pysad PROPERTY INTERFACE_LINK_LIBRARIES ws2_32 userenv bcrypt ntdll synchronization)
    elseif(APPLE)
        set_property(TARGET pysad::pysad PROPERTY INTERFACE_LINK_LIBRARIES "-framework Security" "-framework CoreFoundation" m)
    elseif(UNIX)
        set_property(TARGET pysad::pysad PROPERTY INTERFACE_LINK_LIBRARIES pthread dl m)
    endif()
endif()
