vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO selimfirat/pysad
    REF "v${VERSION}"
    SHA512 0
    HEAD_REF master
)

find_program(CARGO_EXECUTABLE cargo REQUIRED)
set(CARGO_MANIFEST "${SOURCE_PATH}/rust/Cargo.toml")

vcpkg_execute_required_process(
    COMMAND "${CARGO_EXECUTABLE}" build --manifest-path "${CARGO_MANIFEST}" -p pysad-c --release --locked
    WORKING_DIRECTORY "${SOURCE_PATH}/rust"
    LOGNAME "build-pysad-${TARGET_TRIPLET}"
)

file(INSTALL "${SOURCE_PATH}/rust/crates/pysad-c/include/"
     DESTINATION "${CURRENT_PACKAGES_DIR}/include")
file(INSTALL "${SOURCE_PATH}/rust/target/release/${CMAKE_STATIC_LIBRARY_PREFIX}pysad${CMAKE_STATIC_LIBRARY_SUFFIX}"
     DESTINATION "${CURRENT_PACKAGES_DIR}/lib")
file(INSTALL "${SOURCE_PATH}/rust/crates/pysad-c/cmake/pysadConfig.cmake"
     DESTINATION "${CURRENT_PACKAGES_DIR}/share/${PORT}")
vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE")
