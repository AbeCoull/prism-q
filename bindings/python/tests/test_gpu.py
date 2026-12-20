"""GPU reach from Python.

Without the `gpu` feature compiled in, or without a usable device, the device
cases skip, so a green run on such a build means "not tested". Set
`PRISM_REQUIRE_GPU=1` to turn either absence into a failure.

These cases pin reachability and results, not device residency. Routing is soft
by design: below the family crossover, and after a device allocation that
fails, the run degrades to the host and no Python-visible signal says which
happened, so a case here cannot assert that a kernel ran. Per-kernel device
coverage is `tests/golden_gpu.rs` on the Rust side.
"""

import math
import os
import subprocess
import sys

import numpy as np
import pytest

from prism_q import (
    BackendKind,
    CircuitBuilder,
    GpuContext,
    NoiseModel,
    PrismError,
    circuits,
    gpu_info,
    simulate,
)

SUPPORTED = GpuContext.is_supported()
AVAILABLE = GpuContext.is_available()

requires_device = pytest.mark.skipif(not AVAILABLE, reason="no usable CUDA device")


def _entangled_chain(n):
    builder = CircuitBuilder(n).h(0)
    for q in range(n - 1):
        builder = builder.cx(q, q + 1)
    return builder.rz(0.3, 0).build()


def test_prism_require_gpu_is_honoured():
    if os.environ.get("PRISM_REQUIRE_GPU") is None:
        pytest.skip("PRISM_REQUIRE_GPU not set")
    assert SUPPORTED, "PRISM_REQUIRE_GPU is set but this build lacks the `gpu` feature"
    assert AVAILABLE, "PRISM_REQUIRE_GPU is set but no usable CUDA device was found"


def test_gpu_surface_exists_in_every_build():
    for name in ("statevector_gpu", "stabilizer_gpu", "density_matrix_gpu", "auto_gpu"):
        assert hasattr(BackendKind, name)


@pytest.mark.skipif(SUPPORTED, reason="build has the `gpu` feature")
def test_context_without_feature_raises_named_error():
    assert AVAILABLE is False
    with pytest.raises(PrismError, match="built without GPU support"):
        GpuContext()


@pytest.mark.skipif(not SUPPORTED or AVAILABLE, reason="build has the `gpu` feature and a device")
def test_context_without_device_raises_rather_than_falling_back():
    with pytest.raises(PrismError):
        GpuContext()


def test_gpu_info_reports_a_device_or_a_reason():
    info = gpu_info()
    if info.available:
        assert info.device and info.reason is None
    else:
        assert info.device is None and info.reason
    if not SUPPORTED:
        assert "built without GPU support" in info.reason


@requires_device
def test_gpu_info_names_the_context_device():
    assert gpu_info(0).device == GpuContext(0).device_name


@requires_device
@pytest.mark.parametrize("name", ["statevector_gpu", "auto_gpu"])
def test_gpu_statevector_above_the_crossover_matches_host(name):
    circuit = _entangled_chain(16)
    context = GpuContext(0)
    device = simulate(circuit).backend(getattr(BackendKind, name)(context)).seed(42).run()
    host = simulate(circuit).backend(BackendKind.statevector()).seed(42).run()
    np.testing.assert_allclose(device.probabilities, host.probabilities, atol=1e-12)


@requires_device
def test_gpu_statevector_below_the_crossover_matches_host():
    circuit = _entangled_chain(4)
    context = GpuContext(0)
    device = simulate(circuit).backend(BackendKind.statevector_gpu(context)).seed(42).run()
    host = simulate(circuit).backend(BackendKind.statevector()).seed(42).run()
    np.testing.assert_allclose(device.probabilities, host.probabilities, atol=1e-12)


@requires_device
def test_gpu_density_matrix_matches_host_mixture():
    circuit = _entangled_chain(6)
    model = NoiseModel.uniform_depolarizing(circuit, 0.05)
    context = GpuContext(0)
    device = simulate(circuit).backend(BackendKind.density_matrix_gpu(context)).noise(model).seed(42)
    host = simulate(circuit).backend(BackendKind.density_matrix()).noise(model).seed(42)
    np.testing.assert_allclose(device.run().probabilities, host.run().probabilities, atol=1e-12)
    observables = [[(0, "Z")], [(1, "X"), (2, "Z")]]
    np.testing.assert_allclose(
        device.expectation(observables).values,
        host.expectation(observables).values,
        atol=1e-12,
    )


@requires_device
def test_gpu_stabilizer_matches_host_tableau():
    ghz = circuits.ghz(6)
    context = GpuContext(0)
    device = simulate(ghz).backend(BackendKind.stabilizer_gpu(context)).seed(42).run()
    host = simulate(ghz).backend(BackendKind.stabilizer()).seed(42).run()
    np.testing.assert_allclose(device.probabilities, host.probabilities, atol=1e-12)
    assert math.isclose(device.probabilities[0], 0.5, abs_tol=1e-12)


@requires_device
def test_gpu_stabilizer_rejects_non_clifford():
    circuit = CircuitBuilder(3).h(0).t(0).cx(0, 1).build()
    context = GpuContext(0)
    with pytest.raises(PrismError, match="non-Clifford"):
        simulate(circuit).backend(BackendKind.stabilizer_gpu(context)).seed(42).run()


@requires_device
def test_one_context_serves_repeated_runs():
    context = GpuContext(0)
    circuit = _entangled_chain(16)
    first = simulate(circuit).backend(BackendKind.auto_gpu(context)).seed(42).run().probabilities
    second = simulate(circuit).backend(BackendKind.auto_gpu(context)).seed(42).run().probabilities
    np.testing.assert_allclose(first, second, atol=1e-12)


@requires_device
def test_gpu_shots_stay_on_the_ghz_support():
    circuit = CircuitBuilder(4, 4).h(0).cx(0, 1).cx(1, 2).cx(2, 3).measure_all().build()
    context = GpuContext(0)
    counts = simulate(circuit).backend(BackendKind.auto_gpu(context)).seed(42).shots(512).counts()
    assert set(counts) <= {"0000", "1111"}
    assert sum(counts.values()) == 512


_OPEN_AND_REPORT_NVRTC = """
import ctypes, sys
from prism_q import GpuContext
GpuContext(0)
if sys.platform == "win32":
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    print(bool(kernel32.GetModuleHandleW("nvrtc64_120_0.dll")))
else:
    with open("/proc/self/maps") as maps:
        print(any("libnvrtc" in line for line in maps))
"""


@requires_device
def test_warm_cubin_cache_opens_without_loading_nvrtc(tmp_path):
    env = dict(os.environ, XDG_CACHE_HOME=str(tmp_path))

    def open_context():
        return subprocess.run(
            [sys.executable, "-c", _OPEN_AND_REPORT_NVRTC],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    open_context()
    if not any(tmp_path.glob("prism-q-ptx/*.cubin")):
        pytest.skip("NVRTC cannot emit SASS for this device")
    assert open_context() == "False"


@requires_device
def test_context_repr_names_the_device():
    assert repr(GpuContext(0)) == "GpuContext(device_id=0)"


_SESSION_PRELOAD_PROBE = """
import prism_q
from prism_q import PrismError, Session, _cuda

called = 0
orig = _cuda.preload_nvrtc
def tracked():
    global called
    called += 1
    return orig()

_cuda.preload_nvrtc = tracked
try:
    s = Session(2, backend={backend!r})
    s.apply_gate(prism_q.Gate.h(), [0])
    print(f"ok={{len(s.probabilities())}} called={{called}}")
except PrismError as err:
    print(f"err={{err}} called={{called}}")
"""


@pytest.mark.skipif(not SUPPORTED, reason="build lacks the `gpu` feature")
@pytest.mark.parametrize("backend", ["gpu", "statevector_gpu", "density_matrix_gpu"])
def test_session_gpu_uses_nvrtc_preload_path(tmp_path, backend):
    # Cold PTX cache forces NVRTC compilation; stripping nvrtc from PATH ensures
    # Session(n, backend=...) routes through prism_q._cuda.preload_nvrtc() just
    # like GpuContext(0) does.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith("CUDA_PATH")
    }
    env["XDG_CACHE_HOME"] = str(tmp_path)
    env["LOCALAPPDATA"] = str(tmp_path)
    path_parts = [
        p
        for p in env.get("PATH", "").split(os.pathsep)
        if "cuda" not in p.lower() and "nvrtc" not in p.lower()
    ]
    env["PATH"] = os.pathsep.join(path_parts)
    proc = subprocess.run(
        [sys.executable, "-c", _SESSION_PRELOAD_PROBE.format(backend=backend)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout.strip()
    if AVAILABLE:
        assert out.startswith("ok=4 "), out
        # When NVRTC is not already on the system loader path, preload_nvrtc runs.
        if os.name == "nt":
            assert "called=1" in out, out
    else:
        assert "called=1" in out, out
        assert "prism-q[cuda12]" in out or "err=" in out, out


def test_gpu_context_introspection_surface_exists_in_every_build():
    for name in (
        "vram_bytes",
        "vram_available",
        "max_qubits_for_statevector",
        "max_qubits_for_real_statevector",
        "fits_statevector",
        "fits_statevector_with_scratch",
        "fits_real_statevector",
        "fits_real_statevector_with_scratch",
        "fits_tableau",
        "fits_spectral_dm",
        "synchronize",
        "cublas_available",
        "cusolver_available",
    ):
        assert hasattr(GpuContext, name), name
    assert isinstance(GpuContext.cublas_available(), bool)
    assert isinstance(GpuContext.cusolver_available(), bool)
    if not SUPPORTED:
        assert GpuContext.cublas_available() is False
        assert GpuContext.cusolver_available() is False


@requires_device
def test_gpu_context_introspection_values_are_consistent():
    ctx = GpuContext(0)
    total = ctx.vram_bytes()
    free = ctx.vram_available()
    assert total > 0
    assert 0 < free <= total

    max_c = ctx.max_qubits_for_statevector()
    max_r = ctx.max_qubits_for_real_statevector()
    assert max_c >= 1
    assert max_r >= max_c

    assert ctx.fits_statevector(1) is True
    assert ctx.fits_statevector_with_scratch(1) is True
    assert ctx.fits_real_statevector(1) is True
    assert ctx.fits_real_statevector_with_scratch(1) is True
    assert ctx.fits_tableau(16) is True
    assert ctx.fits_spectral_dm(2, 4) is True

    assert ctx.fits_statevector(60) is False
    assert ctx.fits_statevector_with_scratch(60) is False
    assert ctx.fits_real_statevector(61) is False
    assert ctx.fits_real_statevector_with_scratch(61) is False
    assert ctx.fits_spectral_dm(60, 4) is False

    assert ctx.synchronize() is None


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _patch_cuda_env(monkeypatch, root, platform, failing=()):
    import ctypes
    import types

    from prism_q import _cuda

    _cuda.preload_nvrtc.cache_clear()
    _cuda.preload_linalg.cache_clear()
    loaded = []
    fake_nvidia = types.ModuleType("nvidia")
    fake_nvidia.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, "nvidia", fake_nvidia)
    monkeypatch.setattr(_cuda.sys, "platform", platform)

    def fake_cdll(path):
        if os.path.basename(path) in failing:
            raise OSError(f"mock failure for {path}")
        loaded.append(os.path.basename(path))
        return object()

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    return _cuda, loaded


@pytest.mark.parametrize(
    ("platform", "rel_paths", "expected_loaded", "expected_dir_parts"),
    [
        (
            "win32",
            [
                "cuda_nvrtc/bin/nvrtc64_120_0.dll",
                "cuda_nvrtc/bin/nvrtc-builtins64_128.dll",
            ],
            ["nvrtc-builtins64_128.dll", "nvrtc64_120_0.dll"],
            ("cuda_nvrtc", "bin"),
        ),
        (
            "linux",
            [
                "cuda_nvrtc/lib/libnvrtc.so.12",
                "cuda_nvrtc/lib/libnvrtc-builtins.so.12.8",
            ],
            ["libnvrtc-builtins.so.12.8", "libnvrtc.so.12"],
            ("cuda_nvrtc", "lib"),
        ),
        (
            "win32",
            [
                "cu13/bin/x86_64/nvrtc64_130_0.dll",
                "cu13/bin/x86_64/nvrtc-builtins64_130.dll",
            ],
            ["nvrtc-builtins64_130.dll", "nvrtc64_130_0.dll"],
            ("cu13", "bin", "x86_64"),
        ),
        (
            "win32",
            ["cu13/bin/nvrtc64_130_0.dll"],
            ["nvrtc64_130_0.dll"],
            ("cu13", "bin"),
        ),
        (
            "linux",
            [
                "cu13/lib/libnvrtc.so.13",
                "cu13/lib/libnvrtc-builtins.so.13.0",
            ],
            ["libnvrtc-builtins.so.13.0", "libnvrtc.so.13"],
            ("cu13", "lib"),
        ),
    ],
)
def test_cuda_preload_nvrtc_discovers_cuda12_and_cuda13_wheels(
    tmp_path, monkeypatch, platform, rel_paths, expected_loaded, expected_dir_parts
):
    for rel in rel_paths:
        _touch(tmp_path / rel)
    _cuda, loaded = _patch_cuda_env(monkeypatch, tmp_path, platform)
    try:
        directory = _cuda.preload_nvrtc()
        assert directory == os.path.join(str(tmp_path), *expected_dir_parts)
        assert loaded == expected_loaded
    finally:
        _cuda.preload_nvrtc.cache_clear()


def test_cuda_preload_nvrtc_prefers_cuda12_over_cuda13_and_falls_back_on_error(
    tmp_path, monkeypatch
):
    _touch(tmp_path / "cuda_nvrtc/lib/libnvrtc.so.12")
    _touch(tmp_path / "cu13/lib/libnvrtc.so.13")

    _cuda, loaded = _patch_cuda_env(monkeypatch, tmp_path, "linux")
    try:
        assert _cuda.preload_nvrtc() == os.path.join(str(tmp_path), "cuda_nvrtc", "lib")
        assert loaded == ["libnvrtc.so.12"]
    finally:
        _cuda.preload_nvrtc.cache_clear()

    _cuda, loaded = _patch_cuda_env(
        monkeypatch, tmp_path, "linux", failing=("libnvrtc.so.12",)
    )
    try:
        assert _cuda.preload_nvrtc() == os.path.join(str(tmp_path), "cu13", "lib")
        assert loaded == ["libnvrtc.so.13"]
    finally:
        _cuda.preload_nvrtc.cache_clear()


@pytest.mark.parametrize(
    ("platform", "rel_paths", "expected_order", "expected_keys"),
    [
        (
            "win32",
            [
                "nvjitlink/bin/nvJitLink_120_0.dll",
                "cublas/bin/cublasLt64_12.dll",
                "cublas/bin/cublas64_12.dll",
                "cusparse/bin/cusparse64_12.dll",
                "cusolver/bin/cusolver64_12.dll",
            ],
            [
                "nvJitLink_120_0.dll",
                "cublasLt64_12.dll",
                "cublas64_12.dll",
                "cusparse64_12.dll",
                "cusolver64_12.dll",
            ],
            {"cublas", "cusolver"},
        ),
        (
            "linux",
            [
                "nvjitlink/lib/libnvJitLink.so.12",
                "cublas/lib/libcublasLt.so.12",
                "cublas/lib/libcublas.so.12",
                "cusparse/lib/libcusparse.so.12",
                "cusolver/lib/libcusolver.so.12",
            ],
            [
                "libnvJitLink.so.12",
                "libcublasLt.so.12",
                "libcublas.so.12",
                "libcusparse.so.12",
                "libcusolver.so.12",
            ],
            {"cublas", "cusolver"},
        ),
        (
            "win32",
            [
                "cu13/bin/x86_64/nvJitLink_130_0.dll",
                "cu13/bin/x86_64/cublasLt64_13.dll",
                "cu13/bin/x86_64/cublas64_13.dll",
                "cu13/bin/x86_64/cusparse64_13.dll",
                "cu13/bin/x86_64/cusolver64_13.dll",
            ],
            [
                "nvJitLink_130_0.dll",
                "cublasLt64_13.dll",
                "cublas64_13.dll",
                "cusparse64_13.dll",
                "cusolver64_13.dll",
            ],
            {"cublas", "cusolver"},
        ),
        (
            "linux",
            [
                "cu13/lib/libnvJitLink.so.13",
                "cu13/lib/libcublasLt.so.13",
                "cu13/lib/libcublas.so.13",
                "cu13/lib/libcusparse.so.13",
                "cu13/lib/libcusolver.so.13",
            ],
            [
                "libnvJitLink.so.13",
                "libcublasLt.so.13",
                "libcublas.so.13",
                "libcusparse.so.13",
                "libcusolver.so.13",
            ],
            {"cublas", "cusolver"},
        ),
        (
            "linux",
            ["cuda_nvrtc/lib/libnvrtc.so.12"],
            [],
            set(),
        ),
    ],
)
def test_cuda_preload_linalg_loads_in_dependency_order(
    tmp_path, monkeypatch, platform, rel_paths, expected_order, expected_keys
):
    for rel in rel_paths:
        _touch(tmp_path / rel)
    _cuda, loaded = _patch_cuda_env(monkeypatch, tmp_path, platform)
    try:
        result = _cuda.preload_linalg()
        assert set(result) == expected_keys
        assert loaded == expected_order
    finally:
        _cuda.preload_linalg.cache_clear()



