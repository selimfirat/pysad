from pathlib import Path

from conan import ConanFile
from conan.tools.files import copy, get


class PysadConan(ConanFile):
    name = "pysad"
    license = "BSD-3-Clause"
    url = "https://github.com/conan-io/conan-center-index"
    homepage = "https://github.com/selimfirat/pysad"
    description = "C11 and C++20 streaming anomaly detection SDK from PySAD"
    topics = ("anomaly-detection", "streaming", "time-series", "machine-learning")
    package_type = "static-library"
    settings = "os", "arch", "compiler", "build_type"

    def source(self):
        get(self, **self.conan_data["sources"][self.version], strip_root=True)

    def build(self):
        self.run(
            f'cargo build --manifest-path "{self.source_folder}/rust/Cargo.toml" -p pysad-c --release --locked'
        )

    def package(self):
        copy(
            self, "LICENSE", src=self.source_folder, dst=str(Path(self.package_folder) / "licenses")
        )
        copy(
            self,
            "*",
            src=str(Path(self.source_folder) / "rust" / "crates" / "pysad-c" / "include"),
            dst=str(Path(self.package_folder) / "include"),
        )
        lib_name = "pysad.lib" if self.settings.os == "Windows" else "libpysad.a"
        copy(
            self,
            lib_name,
            src=str(Path(self.source_folder) / "rust" / "target" / "release"),
            dst=str(Path(self.package_folder) / "lib"),
        )

    def package_info(self):
        self.cpp_info.libs = ["pysad"]
        if self.settings.os == "Linux":
            self.cpp_info.system_libs = ["pthread", "dl", "m"]
        elif self.settings.os == "Macos":
            self.cpp_info.frameworks = ["Security", "CoreFoundation"]
            self.cpp_info.system_libs = ["m"]
        elif self.settings.os == "Windows":
            self.cpp_info.system_libs = ["ws2_32", "userenv", "bcrypt", "ntdll", "synchronization"]
