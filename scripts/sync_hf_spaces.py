"""Stage and deploy all PySAD Hugging Face Spaces from a single source of truth."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_STATIC_SPACES = ("space",)
_README_MD = "README.md"
_INDEX_HTML = "index.html"
_REQUIREMENTS_TXT = "requirements.txt"

SPACE_REPOS: dict[str, dict[str, str]] = {
    "space": {
        "repo_id": "selimfirat/pysad-space",
        "sdk": "static",
    },
    "studio": {
        "repo_id": "selimfirat/pysad-studio",
        "sdk": "docker",
    },
    "mcp": {
        "repo_id": "selimfirat/pysad-mcp",
        "sdk": "docker",
    },
}


def _copy_shared_data(dest_data: Path) -> None:
    """Copy bundled NAB and Arrhythmia datasets needed by offline/runtime demos."""
    nab_dest = dest_data / "nab"
    nab_dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "examples" / "data" / "nab", nab_dest, dirs_exist_ok=True)
    shutil.copy2(REPO_ROOT / "examples" / "data" / "arrhythmia.mat", dest_data / "arrhythmia.mat")


def _build_wheel(out_dir: Path) -> Path:
    """Build the PySAD wheel once into `out_dir` and return its Path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # A prior editable install (`pip install -e .`) leaves a source-tree
    # `pysad.egg-info/` (with `PKG-INFO`). `uv build` re-runs `egg_info` and
    # rewrites `PKG-INFO` via a temp file + os.replace; on Windows overwriting
    # an existing `PKG-INFO` left by the editable install fails with
    # "Access is denied". Start from a clean egg-info so the wheel build does
    # not collide with metadata from the editable install.
    egg_info = REPO_ROOT / "pysad.egg-info"
    if egg_info.exists():
        if egg_info.is_dir():
            shutil.rmtree(egg_info)
        else:
            egg_info.unlink()
    uv_exe = shutil.which("uv")
    if uv_exe:
        subprocess.run(
            [uv_exe, "build", "--wheel", "--out-dir", str(out_dir)],
            cwd=REPO_ROOT,
            check=True,
        )
    else:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                str(out_dir),
                str(REPO_ROOT),
            ],
            cwd=REPO_ROOT,
            check=True,
        )
    wheels = sorted(out_dir.glob("pysad-*.whl"))
    if not wheels:
        raise RuntimeError(f"No pysad wheel generated in {out_dir}")
    return wheels[-1]


_LAB_REDIRECT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Redirecting to PySAD JupyterLite Notebooks</title>
  <script>
    (function () {
      var target = "../notebooks/lab/index.html" + window.location.search + window.location.hash;
      window.location.replace(target);
    })();
  </script>
  <noscript>
    <meta http-equiv="refresh" content="0; url=../notebooks/lab/index.html?path=nyc_taxi_alerts.ipynb" />
  </noscript>
</head>
<body>
  <p>Redirecting to <a href="../notebooks/lab/index.html?path=nyc_taxi_alerts.ipynb">PySAD JupyterLite Notebooks</a>...</p>
</body>
</html>
"""


def stage_space(stage_dir: Path, wheel_path: Path, *, skip_jupyterlite: bool = False) -> Path:
    """Stage the unified static Space (benchmarks, selector, playground, notebooks, datasets)."""
    out = stage_dir / "space"
    out.mkdir(parents=True, exist_ok=True)
    src = REPO_ROOT / "spaces" / "pysad_space"
    for filename in (_INDEX_HTML, "worker.js", "engine.py", _README_MD):
        shutil.copy2(src / filename, out / filename)
    shared_dest = out / "shared"
    shared_dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "spaces" / "shared" / "engine.py", shared_dest / "engine.py")
    _copy_shared_data(out / "data")
    shutil.copy2(wheel_path, out / wheel_path.name)

    subprocess.run(
        [sys.executable, str(src / "build_data.py"), "--out", str(out / "benchmark_data.json")],
        cwd=REPO_ROOT,
        check=True,
    )

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from spaces.pysad_space import engine as space_engine

    (out / "manifest.json").write_text(
        space_engine.build_manifest_json(wheel_path.name, REPO_ROOT / "benchmarks" / "results"),
        encoding="utf-8",
    )
    (out / "initial_snapshot.json").write_text(
        space_engine.build_initial_snapshot_json(),
        encoding="utf-8",
    )

    sw_template = (src / "sw.js").read_text(encoding="utf-8")
    if "__CACHE_VERSION__" not in sw_template:
        raise RuntimeError("Missing __CACHE_VERSION__ placeholder in spaces/pysad_space/sw.js")
    hasher = hashlib.sha256()
    for asset_path in (
        out / wheel_path.name,
        out / "manifest.json",
        out / "worker.js",
        out / "engine.py",
        out / "shared" / "engine.py",
    ):
        hasher.update(asset_path.read_bytes())
    cache_version = f"{wheel_path.stem}-{hasher.hexdigest()[:8]}"
    (out / "sw.js").write_text(
        sw_template.replace("__CACHE_VERSION__", cache_version),
        encoding="utf-8",
    )

    lab_redirect = out / "lab"
    lab_redirect.mkdir(parents=True, exist_ok=True)
    (lab_redirect / _INDEX_HTML).write_text(_LAB_REDIRECT_HTML, encoding="utf-8")

    if not skip_jupyterlite:
        notebooks_dir = out / "notebooks"
        doit_db = REPO_ROOT / ".jupyterlite.doit.db"
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jupyterlite_core",
                    "build",
                    "--contents",
                    str(REPO_ROOT / "examples"),
                    "--output-dir",
                    str(notebooks_dir),
                ],
                cwd=REPO_ROOT,
                check=True,
            )
        finally:
            doit_db.unlink(missing_ok=True)
    return out


def _write_hashed_requirements(src_req: Path, dest_req: Path, wheel_path: Path) -> None:
    """Copy `src_req` to `dest_req` and append the staged wheel with its SHA-256 hash."""
    digest = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    lines = [
        line
        for line in src_req.read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith("pysad")
    ]
    lines.append(f"./wheels/{wheel_path.name} --hash=sha256:{digest}")
    dest_req.write_text("\n".join(lines) + "\n", encoding="utf-8")


def stage_studio(stage_dir: Path, wheel_path: Path) -> Path:
    """Stage the unified Docker Studio + Live SSE Space with exact wheel pinning."""
    out = stage_dir / "studio"
    out.mkdir(parents=True, exist_ok=True)
    src = REPO_ROOT / "spaces" / "studio"
    for filename in ("Dockerfile", "server.py", "app.py", "engine.py", "live.html", _README_MD):
        shutil.copy2(src / filename, out / filename)
    shared_dest = out / "shared"
    shared_dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "spaces" / "shared" / "engine.py", shared_dest / "engine.py")
    _copy_shared_data(out / "data")
    shutil.copy2(REPO_ROOT / "benchmarks" / "results" / "summary.csv", out / "data" / "summary.csv")
    wheels_dir = out / "wheels"
    wheels_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wheel_path, wheels_dir / wheel_path.name)
    _write_hashed_requirements(src / _REQUIREMENTS_TXT, out / _REQUIREMENTS_TXT, wheel_path)
    return out


def _stage_docker_space(name: str, stage_dir: Path, wheel_path: Path) -> Path:
    out = stage_dir / name
    out.mkdir(parents=True, exist_ok=True)
    src = REPO_ROOT / "spaces" / name
    for filename in ("Dockerfile", "server.py", _INDEX_HTML, _README_MD):
        shutil.copy2(src / filename, out / filename)
    _copy_shared_data(out / "data")
    wheels_dir = out / "wheels"
    wheels_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wheel_path, wheels_dir / wheel_path.name)
    _write_hashed_requirements(src / _REQUIREMENTS_TXT, out / _REQUIREMENTS_TXT, wheel_path)
    return out


def stage_spaces(
    selected: list[str],
    stage_dir: Path,
    *,
    skip_jupyterlite: bool = False,
) -> dict[str, Path]:
    """Build wheel once and stage all requested Spaces into `stage_dir`."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = _build_wheel(stage_dir / "_wheel") if selected else Path()

    staged: dict[str, Path] = {}
    if "space" in selected:
        staged["space"] = stage_space(stage_dir, wheel_path, skip_jupyterlite=skip_jupyterlite)
    if "studio" in selected:
        staged["studio"] = stage_studio(stage_dir, wheel_path)
    if "mcp" in selected:
        staged["mcp"] = _stage_docker_space("mcp", stage_dir, wheel_path)
    return staged


def deploy_spaces(staged: dict[str, Path]) -> dict[str, Any]:
    """Upload staged Space folders to Hugging Face Hub via HfApi."""
    from huggingface_hub import HfApi

    api = HfApi()
    results: dict[str, Any] = {}
    for name, folder in staged.items():
        cfg = SPACE_REPOS[name]
        repo_id = cfg["repo_id"]
        sdk = cfg["sdk"]
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk=sdk,
            exist_ok=True,
        )
        delete_patterns = ["pysad-*.whl", "wheels/pysad-*.whl", "**/__pycache__/*"]
        if name == "space":
            delete_patterns.extend(
                [
                    "lab/lab/**",
                    "lab/api/**",
                    "lab/build/**",
                    "lab/extensions/**",
                    "lab/files/**",
                    "lab/kernelspecs/**",
                    "lab/repl/**",
                    "lab/schemas/**",
                    "lab/static/**",
                    "lab/themes/**",
                    "lab/tree/**",
                    "lab/jupyter-lite.json",
                    "lab/config-utils.js",
                ]
            )
        commit = api.upload_folder(
            repo_id=repo_id,
            folder_path=str(folder),
            repo_type="space",
            commit_message=f"Sync PySAD {name} Space",
            ignore_patterns=[
                ".gitignore",
                "**/__pycache__/*",
                "__pycache__/*",
                "*.pyc",
                ".jupyterlite.doit.db",
            ],
            delete_patterns=delete_patterns,
        )
        results[name] = {"repo_id": repo_id, "sdk": sdk, "commit_url": str(commit)}
        print(f"Deployed {name} -> https://huggingface.co/spaces/{repo_id}")
    return results


def _parse_spaces(raw: str) -> list[str]:
    norm = raw.strip().lower()
    if norm == "all":
        return list(SPACE_REPOS.keys())
    if norm == "static":
        return list(_STATIC_SPACES)
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    unknown = [item for item in items if item not in SPACE_REPOS]
    if unknown:
        raise ValueError(f"Unknown space(s): {unknown}. Choose from {list(SPACE_REPOS.keys())}.")
    return items


def main() -> None:
    """CLI entry point for staging and deploying PySAD Hugging Face Spaces."""
    parser = argparse.ArgumentParser(description="Stage and deploy PySAD Hugging Face Spaces.")
    parser.add_argument(
        "--spaces",
        default="static",
        help="Comma-separated space names (space,studio,mcp), 'static' (default), or 'all'.",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=None,
        help="Directory to write staged files into (defaults to a temporary directory).",
    )
    parser.add_argument(
        "--stage-only",
        action="store_true",
        help="Stage files without uploading to Hugging Face.",
    )
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="Upload staged Spaces to Hugging Face Hub.",
    )
    parser.add_argument(
        "--skip-jupyterlite",
        action="store_true",
        help="Skip building JupyterLite notebooks inside the unified Space.",
    )
    args = parser.parse_args()
    selected = _parse_spaces(args.spaces)

    if args.stage_dir is not None:
        staged = stage_spaces(selected, args.stage_dir, skip_jupyterlite=args.skip_jupyterlite)
        print(json.dumps({k: str(v) for k, v in staged.items()}, indent=2))
        if args.deploy and not args.stage_only:
            deploy_spaces(staged)
        return

    with tempfile.TemporaryDirectory(prefix="pysad-spaces-") as tmp:
        staged = stage_spaces(selected, Path(tmp), skip_jupyterlite=args.skip_jupyterlite)
        print(json.dumps({k: str(v) for k, v in staged.items()}, indent=2))
        if args.deploy and not args.stage_only:
            deploy_spaces(staged)


if __name__ == "__main__":
    main()
