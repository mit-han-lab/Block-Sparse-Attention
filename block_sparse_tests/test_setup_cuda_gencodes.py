import ast
from pathlib import Path

import pytest
from packaging.version import Version

_SETUP = Path(__file__).resolve().parents[1] / "setup.py"


def _load_add_cuda_gencodes():
    tree = ast.parse(_SETUP.read_text())
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "add_cuda_gencodes"
    )
    module = ast.Module(body=[fn], type_ignores=[])
    ns = {"Version": Version}
    exec(compile(module, str(_SETUP), "exec"), ns)
    return ns["add_cuda_gencodes"]


def test_no_ptx_for_arch_unsupported_by_toolkit():
    add_cuda_gencodes = _load_add_cuda_gencodes()
    cc = add_cuda_gencodes([], {"80", "90", "100", "120"}, Version("12.6"))
    assert "arch=compute_90,code=compute_90" in cc
    assert "arch=compute_120,code=compute_120" not in cc
    assert "arch=compute_100,code=compute_100" not in cc
    assert "compute_120" not in " ".join(cc)


def test_cuda_128_emits_ptx_for_new_supported_arch():
    add_cuda_gencodes = _load_add_cuda_gencodes()
    cc = add_cuda_gencodes([], {"80", "90", "100", "120"}, Version("12.8"))
    assert "arch=compute_120,code=sm_120" in cc
    assert "arch=compute_120,code=compute_120" in cc


def test_thor_ptx_uses_renamed_arch_on_cuda_129():
    add_cuda_gencodes = _load_add_cuda_gencodes()
    cc = add_cuda_gencodes([], {"110"}, Version("12.9"))
    assert "arch=compute_101,code=sm_101" in cc
    assert "arch=compute_101,code=compute_101" in cc


def test_thor_ptx_uses_110_on_cuda_13():
    add_cuda_gencodes = _load_add_cuda_gencodes()
    cc = add_cuda_gencodes([], {"110"}, Version("13.0"))
    assert "arch=compute_110f,code=sm_110" in cc
    assert "arch=compute_110,code=compute_110" in cc
