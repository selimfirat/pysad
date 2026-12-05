# pysad_kernels

Optional Rust (PyO3) native kernels for [PySAD](https://github.com/selimfirat/pysad) streaming anomaly detection.

## Installation

Install alongside PySAD via the `kernels` extra or directly:

```bash
pip install "pysad[kernels]"
# or
pip install pysad-kernels
```

PySAD automatically detects `pysad_kernels` at runtime and transparently falls back to NumPy when it is not installed.

## Accelerated Kernels

- `HalfSpaceTrees`: `half_space_trees_path` routes instances through tree heaps.
- `RobustRandomCutForest`: `rrcf_route_to_leaf` and `rrcf_codisp_sum` accelerate dynamic tree traversal and collusive displacement scoring.
- `LODA`: `loda_neg_log_densities` accelerates projection density scoring.
- `StreamKMPlusPlus`: `streamkm_lloyd` accelerates weighted Lloyd coreset clustering.

## Links

- Documentation: https://pysad.readthedocs.io/
- Repository: https://github.com/selimfirat/pysad
