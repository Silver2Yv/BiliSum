"""Unit tests for the portable macOS runtime module path wiring."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from video_sum_infra import runtime as runtime_module


def _load_build_onedir():
    path = Path(__file__).resolve().parents[2] / "packaging" / "pyinstaller" / "build_onedir.py"
    spec = importlib.util.spec_from_file_location("_bilisum_build_onedir", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _python_version_dir() -> str:
    return f"python{sys.version_info.major}.{sys.version_info.minor}"


def test_macos_pythonpath_entries_include_lib_dynload(tmp_path: Path) -> None:
    module = _load_build_onedir()
    runtime_dir = tmp_path / "runtime"
    stdlib = runtime_dir / "stdlib"
    site_packages = runtime_dir / "lib" / _python_version_dir() / "site-packages"
    (stdlib / "lib-dynload").mkdir(parents=True)
    site_packages.mkdir(parents=True)

    entries = module.macos_runtime_pythonpath_entries(runtime_dir, stdlib, site_packages)

    assert [Path(entry).as_posix() for entry in entries] == [
        "stdlib",
        f"lib/{_python_version_dir()}/site-packages",
        "stdlib/lib-dynload",
    ]


def test_macos_pythonpath_entries_skip_missing_lib_dynload(tmp_path: Path) -> None:
    module = _load_build_onedir()
    runtime_dir = tmp_path / "runtime"
    stdlib = runtime_dir / "stdlib"
    site_packages = runtime_dir / "lib" / _python_version_dir() / "site-packages"
    stdlib.mkdir(parents=True)
    site_packages.mkdir(parents=True)

    entries = module.macos_runtime_pythonpath_entries(runtime_dir, stdlib, site_packages)

    assert [Path(entry).as_posix() for entry in entries] == [
        "stdlib",
        f"lib/{_python_version_dir()}/site-packages",
    ]


def test_make_portable_macos_runtime_writes_dynamic_module_path(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_build_onedir()
    pyver = _python_version_dir()
    major_minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    python_root = tmp_path / "base-python"
    source_stdlib = python_root / "lib" / pyver
    (source_stdlib / "lib-dynload").mkdir(parents=True)
    (source_stdlib / "os.py").write_text("# stdlib", encoding="utf-8")
    (source_stdlib / "lib-dynload" / "math.so").write_bytes(b"so")
    (python_root / "lib" / f"libpython{major_minor}.dylib").write_bytes(b"dylib")

    runtime_dir = tmp_path / "runtime"
    (runtime_dir / "bin").mkdir(parents=True)
    (runtime_dir / "bin" / "python").write_text("", encoding="utf-8")
    (runtime_dir / "pyvenv.cfg").write_text("home = old", encoding="utf-8")
    site_packages = runtime_dir / "lib" / pyver / "site-packages"
    site_packages.mkdir(parents=True)
    verified: list[Path] = []

    monkeypatch.setattr(module, "macos_base_python_root", lambda: python_root)
    monkeypatch.setattr(module, "site_packages_dir", lambda python_exe: site_packages)
    monkeypatch.setattr(
        module,
        "verify_portable_macos_runtime",
        lambda runtime: verified.append(runtime),
    )

    module.make_portable_macos_runtime(runtime_dir)

    entries = (runtime_dir / "pythonpath.pth").read_text(encoding="utf-8").splitlines()
    assert [Path(entry).as_posix() for entry in entries] == [
        "stdlib",
        f"lib/{pyver}/site-packages",
        "stdlib/lib-dynload",
    ]
    assert not (runtime_dir / "pyvenv.cfg").exists()
    assert (runtime_dir / "stdlib" / "lib-dynload" / "math.so").read_bytes() == b"so"
    assert (runtime_dir / "lib" / f"libpython{major_minor}.dylib").exists()
    assert verified == [runtime_dir]


def test_runtime_pythonpath_dirs_includes_lib_dynload_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("VIDEO_SUM_APP_DATA_ROOT", str(tmp_path))
    base_dir = tmp_path / "runtime" / "base"
    dynamic_modules = base_dir / "stdlib" / "lib-dynload"
    dynamic_modules.mkdir(parents=True)
    site_packages = base_dir / "lib" / _python_version_dir() / "site-packages"
    site_packages.mkdir(parents=True)

    dirs = runtime_module.runtime_pythonpath_dirs("base")

    assert dynamic_modules.resolve() in dirs
    assert site_packages.resolve() in dirs


def test_runtime_pythonpath_dirs_reads_lib_dynload_entry_from_pth(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("VIDEO_SUM_APP_DATA_ROOT", str(tmp_path))
    base_dir = tmp_path / "runtime" / "base"
    base_dir.mkdir(parents=True)
    dynamic_modules = base_dir / "stdlib" / "lib-dynload"
    dynamic_modules.mkdir(parents=True)
    (base_dir / "pythonpath.pth").write_text("stdlib/lib-dynload\n", encoding="utf-8")

    dirs = runtime_module.runtime_pythonpath_dirs("base")

    assert dirs[0] == dynamic_modules.resolve()
