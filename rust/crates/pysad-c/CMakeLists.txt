cmake_minimum_required(VERSION 3.20)
project(pysad VERSION 0.2.1 LANGUAGES C CXX)

option(PYSAD_ACCELERATE "Link macOS Accelerate BLAS on Apple platforms" OFF)
set(PYSAD_PREBUILT_LIB "" CACHE FILEPATH "Optional path to a prebuilt pysad static archive")

set(_PYSAD_DEFAULT_PREBUILT
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}pysad${CMAKE_STATIC_LIBRARY_SUFFIX}"
)
set(_PYSAD_SOURCE_BUILT
    "${CMAKE_CURRENT_SOURCE_DIR}/../../target/release/${CMAKE_STATIC_LIBRARY_PREFIX}pysad${CMAKE_STATIC_LIBRARY_SUFFIX}"
)

if(PYSAD_PREBUILT_LIB AND EXISTS "${PYSAD_PREBUILT_LIB}")
    set(PYSAD_STATIC_LIB "${PYSAD_PREBUILT_LIB}")
    set(_PYSAD_USE_PREBUILT TRUE)
elseif(EXISTS "${_PYSAD_DEFAULT_PREBUILT}")
    set(PYSAD_STATIC_LIB "${_PYSAD_DEFAULT_PREBUILT}")
    set(_PYSAD_USE_PREBUILT TRUE)
else()
    set(PYSAD_STATIC_LIB "${_PYSAD_SOURCE_BUILT}")
    set(_PYSAD_USE_PREBUILT FALSE)
endif()

add_library(pysad STATIC IMPORTED GLOBAL)

if(NOT _PYSAD_USE_PREBUILT)
    find_program(CARGO_EXECUTABLE cargo REQUIRED)
    set(PYSAD_CARGO_ARGS
        build -p pysad-c --release
        --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/../../Cargo.toml"
    )
    if(APPLE AND PYSAD_ACCELERATE)
        list(APPEND PYSAD_CARGO_ARGS --features accelerate)
    endif()
    add_custom_target(pysad_cargo ALL
        COMMAND ${CARGO_EXECUTABLE} ${PYSAD_CARGO_ARGS}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.."
        BYPRODUCTS "${PYSAD_STATIC_LIB}"
        COMMENT "Building pysad static library via Cargo"
        VERBATIM
    )
    add_dependencies(pysad pysad_cargo)
endif()

set_target_properties(pysad PROPERTIES
    IMPORTED_LOCATION "${PYSAD_STATIC_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(WIN32)
    set_property(TARGET pysad PROPERTY INTERFACE_LINK_LIBRARIES ws2_32 userenv bcrypt ntdll synchronization)
elseif(APPLE)
    set(PYSAD_APPLE_LIBS "-framework Security" "-framework CoreFoundation" m)
    if(PYSAD_ACCELERATE)
        list(APPEND PYSAD_APPLE_LIBS "-framework Accelerate")
    endif()
    set_property(TARGET pysad PROPERTY INTERFACE_LINK_LIBRARIES "${PYSAD_APPLE_LIBS}")
elseif(UNIX)
    set_property(TARGET pysad PROPERTY INTERFACE_LINK_LIBRARIES pthread dl m)
endif()

add_library(pysad::pysad ALIAS pysad)
add_library(pysad_kernels::pysad_kernels ALIAS pysad)
