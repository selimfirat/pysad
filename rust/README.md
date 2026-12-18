# PySAD Rust Workspace

Native Rust streaming anomaly detection engine and language bindings for [PySAD](https://github.com/selimfirat/pysad).

## Crates

| Crate | Path | Artifact | Purpose |
|---|---|---|---|
| `pysad` | [`crates/pysad`](crates/pysad) | `rlib` (crates.io) | Pure-Rust streaming detectors, statistics, transforms, calibrators, metrics, pipelines, and `"PSAD"` snapshots (zero Python dependency). |
| `pysad_kernels` | [`crates/pysad-py`](crates/pysad-py) | `cdylib` (`pysad-kernels` on PyPI) | Python PyO3 + NumPy bindings built via `maturin`. |
| `pysad-c` | [`crates/pysad-c`](crates/pysad-c) | `staticlib` (`libpysad.a` / `pysad.lib`) | C11 ABI (`pysad.h`), header-only C++20 SDK (`pysad.hpp`), CMake, and `pkg-config` support. |
| `pysad-wasm` | [`crates/pysad-wasm`](crates/pysad-wasm) | `cdylib` (`pysad` on npm) | WebAssembly + TypeScript bindings built via `wasm-pack` for Node.js and browsers. |

## Build & Test

```bash
# Test all crates
cargo test --workspace

# Test pure Rust without Rayon
cargo test -p pysad --no-default-features

# Build Python wheel / editable extension
maturin develop --release -m crates/pysad-py/Cargo.toml

# Build C/C++20 static library
cargo build -p pysad-c --release
```
