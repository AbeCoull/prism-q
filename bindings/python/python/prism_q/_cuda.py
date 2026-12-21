"""Load packaged CUDA runtime libraries from NVIDIA PyPI wheels.

The extension opens NVRTC, cuBLAS, and cuSOLVER by file name through the platform
loader's default search, which never looks inside site-packages. Loading a packaged copy
by full path makes that lookup resolve to it, since both loaders return an already loaded
library whose name matches.

``GpuContext`` calls ``preload_nvrtc`` only after opening a device failed for want of
NVRTC, so a cached kernel image or a toolkit NVRTC on the loader path comes first and the
packaged copy stays unloaded otherwise. ``preload_linalg`` preloads packaged cuBLAS and
cuSOLVER wheels (from ``prism-q[cuda12-linalg]`` or CUDA 13 packages) when present.
"""

import ctypes
import functools
import glob
import os
import sys

_handles = []


def _nvidia_roots():
    try:
        import nvidia
    except ImportError:
        return ()
    return tuple(nvidia.__path__)


def _find_library(roots, subdirs, pattern):
    for root in roots:
        for subdir in subdirs:
            directory = os.path.join(root, *subdir)
            matches = sorted(
                p for p in glob.glob(os.path.join(directory, pattern)) if os.path.isfile(p)
            )
            if matches:
                return directory, matches[0]
    return None, None


def _load_library(path):
    try:
        _handles.append(ctypes.CDLL(path))
        return True
    except OSError:
        return False


def _nvrtc_candidates():
    # CUDA 12 is tried first: NVRTC 13 refuses architectures older than Turing.
    if sys.platform == "win32":
        return (
            (("cuda_nvrtc", "bin"), "nvrtc64_120_0.dll", "nvrtc-builtins64_*.dll"),
            (("cu13", "bin", "x86_64"), "nvrtc64_130_0.dll", "nvrtc-builtins64_*.dll"),
            (("cu13", "bin"), "nvrtc64_130_0.dll", "nvrtc-builtins64_*.dll"),
            (("cuda_nvrtc", "bin"), "nvrtc64_130_0.dll", "nvrtc-builtins64_*.dll"),
        )
    return (
        (("cuda_nvrtc", "lib"), "libnvrtc.so.12", "libnvrtc-builtins.so.12*"),
        (("cu13", "lib"), "libnvrtc.so.13", "libnvrtc-builtins.so.13*"),
        (("cuda_nvrtc", "lib"), "libnvrtc.so.13", "libnvrtc-builtins.so.13*"),
    )


def _linalg_specs():
    if sys.platform == "win32":
        cu13_dirs = (("cu13", "bin", "x86_64"), ("cu13", "bin"))
        return (
            {
                "nvjitlink": ((("nvjitlink", "bin"), ("nvjitlink", "lib")), "nvJitLink_12*.dll"),
                "cublasLt": ((("cublas", "bin"), ("cublas", "lib")), "cublasLt64_12.dll"),
                "cublas": ((("cublas", "bin"), ("cublas", "lib")), "cublas64_12.dll"),
                "cusparse": ((("cusparse", "bin"), ("cusparse", "lib")), "cusparse64_12.dll"),
                "cusolver": ((("cusolver", "bin"), ("cusolver", "lib")), "cusolver64_12.dll"),
            },
            {
                "nvjitlink": (
                    cu13_dirs + (("nvjitlink", "bin"), ("nvjitlink", "lib")),
                    "nvJitLink_13*.dll",
                ),
                "cublasLt": (
                    cu13_dirs + (("cublas", "bin"), ("cublas", "lib")),
                    "cublasLt64_13.dll",
                ),
                "cublas": (
                    cu13_dirs + (("cublas", "bin"), ("cublas", "lib")),
                    "cublas64_13.dll",
                ),
                "cusparse": (
                    cu13_dirs + (("cusparse", "bin"), ("cusparse", "lib")),
                    "cusparse64_13.dll",
                ),
                "cusolver": (
                    cu13_dirs + (("cusolver", "bin"), ("cusolver", "lib")),
                    "cusolver64_13.dll",
                ),
            },
        )
    return (
        {
            "nvjitlink": ((("nvjitlink", "lib"),), "libnvJitLink.so.12"),
            "cublasLt": ((("cublas", "lib"),), "libcublasLt.so.12"),
            "cublas": ((("cublas", "lib"),), "libcublas.so.12"),
            "cusparse": ((("cusparse", "lib"),), "libcusparse.so.12"),
            "cusolver": ((("cusolver", "lib"),), "libcusolver.so.12"),
        },
        {
            "nvjitlink": ((("cu13", "lib"), ("nvjitlink", "lib")), "libnvJitLink.so.13"),
            "cublasLt": ((("cu13", "lib"), ("cublas", "lib")), "libcublasLt.so.13"),
            "cublas": ((("cu13", "lib"), ("cublas", "lib")), "libcublas.so.13"),
            "cusparse": ((("cu13", "lib"), ("cusparse", "lib")), "libcusparse.so.13"),
            "cusolver": ((("cu13", "lib"), ("cusolver", "lib")), "libcusolver.so.13"),
        },
    )


@functools.cache
def preload_nvrtc():
    """Load the packaged NVRTC once; return its directory, or ``None`` when absent."""
    roots = _nvidia_roots()
    if not roots:
        return None
    for subdir, library, companions in _nvrtc_candidates():
        for root in roots:
            directory = os.path.join(root, *subdir)
            path = os.path.join(directory, library)
            if not os.path.isfile(path):
                continue
            if companions:
                for companion in sorted(glob.glob(os.path.join(directory, companions))):
                    if os.path.isfile(companion):
                        _load_library(companion)
            if _load_library(path):
                return directory
    return None


@functools.cache
def preload_linalg():
    """Load packaged cuBLAS and cuSOLVER libraries once in dependency order.

    Returns a mapping from loaded library name (``"cublas"``, ``"cusolver"``) to its
    directory, or an empty dict when neither wheel is present.
    """
    roots = _nvidia_roots()
    if not roots:
        return {}
    loaded = {}
    for spec in _linalg_specs():
        need_cublas = "cublas" not in loaded
        need_cusolver = "cusolver" not in loaded
        if not need_cublas and not need_cusolver:
            break
        cublas_dir, cublas_path = (
            _find_library(roots, *spec["cublas"]) if need_cublas else (None, None)
        )
        cusolver_dir, cusolver_path = (
            _find_library(roots, *spec["cusolver"]) if need_cusolver else (None, None)
        )
        if not cublas_path and not cusolver_path:
            continue
        if cusolver_path:
            _, nvjitlink_path = _find_library(roots, *spec["nvjitlink"])
            if nvjitlink_path:
                _load_library(nvjitlink_path)
        _, cublaslt_path = _find_library(roots, *spec["cublasLt"])
        if cublaslt_path:
            _load_library(cublaslt_path)
        if cublas_path and _load_library(cublas_path):
            loaded["cublas"] = cublas_dir
        if cusolver_path:
            _, cusparse_path = _find_library(roots, *spec["cusparse"])
            if cusparse_path:
                _load_library(cusparse_path)
            if _load_library(cusolver_path):
                loaded["cusolver"] = cusolver_dir
    return loaded
