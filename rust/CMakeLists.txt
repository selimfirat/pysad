cmake_minimum_required(VERSION 3.20)
project(pysad_kernels LANGUAGES C CXX)

option(PYSAD_ACCELERATE "Link macOS Accelerate BLAS on Apple platforms" OFF)

find_program(CARGO_EXECUTABLE cargo REQUIRED)

set(PYSAD_CARGO_ARGS build --no-default-features --release --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml")
if(APPLE AND PYSAD_ACCELERATE)
    list(APPEND PYSAD_CARGO_ARGS --features accelerate)
endif()

set(PYSAD_STATIC_LIB "${CMAKE_CURRENT_SOURCE_DIR}/target/release/${CMAKE_STATIC_LIBRARY_PREFIX}pysad_kernels${CMAKE_STATIC_LIBRARY_SUFFIX}")

add_custom_target(pysad_kernels_cargo ALL
    COMMAND ${CARGO_EXECUTABLE} ${PYSAD_CARGO_ARGS}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    BYPRODUCTS "${PYSAD_STATIC_LIB}"
    COMMENT "Building libpysad_kernels static library via Cargo"
    VERBATIM
)

add_library(pysad_kernels STATIC IMPORTED GLOBAL)
add_dependencies(pysad_kernels pysad_kernels_cargo)
set_target_properties(pysad_kernels PROPERTIES
    IMPORTED_LOCATION "${PYSAD_STATIC_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(UNIX AND NOT APPLE)
    set_property(TARGET pysad_kernels PROPERTY INTERFACE_LINK_LIBRARIES pthread dl m)
elseif(APPLE)
    set(PYSAD_APPLE_LIBS "-framework Security" "-framework CoreFoundation" m)
    if(PYSAD_ACCELERATE)
        list(APPEND PYSAD_APPLE_LIBS "-framework Accelerate")
    endif()
    set_property(TARGET pysad_kernels PROPERTY INTERFACE_LINK_LIBRARIES "${PYSAD_APPLE_LIBS}")
endif()

add_library(pysad_kernels::pysad_kernels ALIAS pysad_kernels)
