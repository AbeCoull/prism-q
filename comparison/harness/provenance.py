"""Host, toolchain, and simulator version capture.

Every published number carries this block. A reader comparing their own run
against a committed reference needs it to tell a hardware difference apart from
a discrepancy in the claim.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import glob
import importlib.util
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import time
import warnings
from importlib import metadata
from typing import Any

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRACKED_PACKAGES = (
    "prism-q",
    "qiskit",
    "qiskit-aer",
    "qsimcirq",
    "cirq-core",
    "numpy",
    "psutil",
    "scipy",
    "stim",
    "quimb",
    "cotengra",
    "cotengrust",
    "autoray",
    "numba",
    "llvmlite",
    "cytoolz",
    "kahypar",
    "pymatching",
    "pennylane",
    "pennylane-lightning",
)


def _run(cmd: list[str], cwd: str | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def _win_cpu_model() -> str | None:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        text = str(value).strip()
        if text:
            return text
    except OSError:
        pass
    return _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])


def _cpu_model() -> str:
    if sys.platform == "linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "unknown"
    elif sys.platform == "win32":
        return _win_cpu_model() or os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or "unknown"
    return platform.processor() or "unknown"


def _host() -> dict[str, Any]:
    return {
        "cpu_model": _cpu_model(),
        "arch": platform.machine(),
        "logical_cores": os.cpu_count(),
        "physical_cores": psutil.cpu_count(logical=False) if psutil else None,
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1) if psutil else None,
        "os": f"{platform.system()} {platform.release()}",
    }


def _read_toolchain_channel(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return None
    match = re.search(r'^\s*channel\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return match.group(1).strip() if match else None


def _parse_rustc_release(out: str | None) -> str | None:
    if not out:
        return None
    match = re.search(r"^release:\s*(.+)$", out, re.MULTILINE)
    return match.group(1).strip() if match else out.splitlines()[0]


def _rustup_toolchain_rustc(toolchain: str | None) -> str | None:
    exe_name = "rustc.exe" if os.name == "nt" else "rustc"
    rustup_home = os.environ.get("RUSTUP_HOME") or os.path.join(os.path.expanduser("~"), ".rustup")
    toolchains_dir = os.path.join(rustup_home, "toolchains")
    if not os.path.isdir(toolchains_dir):
        return None
    channel = toolchain
    if channel is None:
        channel = _read_toolchain_channel(os.path.join(REPO_ROOT, "rust-toolchain.toml"))
    elif channel == "nightly":
        channel = (
            _read_toolchain_channel(os.path.join(REPO_ROOT, "comparison", "peers", "rust-toolchain.toml")) or channel
        )
    entries = sorted(os.listdir(toolchains_dir), reverse=True)
    prefixes = [f"{channel}-", channel] if channel else ["stable-", ""]
    for prefix in prefixes:
        for entry in entries:
            if not prefix or entry == prefix or entry.startswith(prefix):
                candidate = os.path.join(toolchains_dir, entry, "bin", exe_name)
                if os.path.isfile(candidate):
                    return candidate
    return None


def _rustc_version(toolchain: str | None = None) -> str | None:
    exe_name = "rustc.exe" if os.name == "nt" else "rustc"
    candidates: list[str] = []
    if toolchain is None:
        env_rustc = os.environ.get("RUSTC")
        if env_rustc and os.path.isfile(env_rustc):
            candidates.append(env_rustc)
    which_rustc = shutil.which("rustc")
    if which_rustc:
        candidates.append(which_rustc)
    cargo_home = os.environ.get("CARGO_HOME") or os.path.join(os.path.expanduser("~"), ".cargo")
    for base in (cargo_home, os.path.join(os.path.expanduser("~"), ".cargo")):
        candidate = os.path.join(base, "bin", exe_name)
        if os.path.isfile(candidate) and candidate not in candidates:
            candidates.append(candidate)

    cwd = os.path.join(REPO_ROOT, "comparison", "peers") if toolchain == "nightly" else REPO_ROOT
    for exe in candidates:
        cmd = [exe, "-vV"] if toolchain is None else [exe, f"+{toolchain}", "-vV"]
        version = _parse_rustc_release(_run(cmd, cwd=cwd))
        if version:
            return version

    direct = _rustup_toolchain_rustc(toolchain)
    if direct:
        return _parse_rustc_release(_run([direct, "-vV"], cwd=cwd))
    return None


def _cxx_version() -> str | None:
    """Compiler id and version from the CMake build tree of the QuEST comparator."""
    build_dirs = [os.path.join(REPO_ROOT, "comparison", "quest", "build")]
    quest_override = os.environ.get("PRISMQ_CMP_QUEST")
    if quest_override:
        parent = os.path.dirname(os.path.abspath(quest_override))
        for candidate in (parent, os.path.dirname(parent)):
            if candidate not in build_dirs:
                build_dirs.append(candidate)
    for build_dir in build_dirs:
        pattern = os.path.join(build_dir, "CMakeFiles", "*", "CMakeCXXCompiler.cmake")
        for path in sorted(glob.glob(pattern)):
            try:
                with open(path, encoding="utf-8") as handle:
                    text = handle.read()
            except OSError:
                continue
            compiler = re.search(r'set\(CMAKE_CXX_COMPILER_ID "([^"]+)"\)', text)
            version = re.search(r'set\(CMAKE_CXX_COMPILER_VERSION "([^"]+)"\)', text)
            if version:
                return f"{compiler.group(1) if compiler else 'unknown'} {version.group(1)}"
    return None


def _toolchain(features: str) -> dict[str, Any]:
    dirty = _run(["git", "status", "--porcelain"], cwd=REPO_ROOT)
    return {
        "rustc": _rustc_version(),
        "rustc_peers": _rustc_version("nightly"),
        "cxx_compiler": _cxx_version(),
        "cargo_profile": "release",
        "cargo_features": features,
        "rustflags": os.environ.get("RUSTFLAGS", ""),
        "git_sha": _run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT),
        "git_dirty": bool(dirty) if dirty is not None else None,
    }


def _packages() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def contraction_optimizer() -> dict[str, Any] | None:
    """The cotengra `auto` settings quimb's tensor network runs with on this host, kahypar included."""
    if importlib.util.find_spec("cotengra") is None:
        return None
    from cotengra.hyperoptimizers.hyper import get_default_hq_methods, get_default_optlib

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        methods = list(get_default_hq_methods())
    return {
        "preset": "auto, a fresh optimizer per observable with cache=False",
        "hyper_methods": methods,
        "optlib": get_default_optlib(),
        "kahypar_available": importlib.util.find_spec("kahypar") is not None,
        "cotengrust_available": importlib.util.find_spec("cotengrust") is not None,
    }


def stim_build() -> dict[str, Any] | None:
    """Which of Stim's extension modules this interpreter loads; `_stim_avx2` uses 256-bit SIMD words."""
    if importlib.util.find_spec("stim") is None:
        return None
    import stim  # noqa: F401

    loaded = sorted(name for name in sys.modules if name.startswith("stim._stim_"))
    return {"version": metadata.version("stim"), "module": loaded[0] if loaded else None}


def collect(
    features: str, threads: int, simulators: dict[str, str | None], child_env: dict[str, str]
) -> dict[str, Any]:
    """Provenance block; `child_env` is the thread environment a child at the headline thread count gets."""
    return {
        "host": _host(),
        "toolchain": _toolchain(features),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "packages": _packages(),
            "contraction_optimizer": contraction_optimizer(),
            "stim_build": stim_build(),
        },
        "simulators": simulators,
        "threads": {
            "requested": threads,
            "rayon_num_threads": child_env.get("RAYON_NUM_THREADS"),
            "omp_num_threads": child_env.get("OMP_NUM_THREADS"),
        },
    }


ENV_KEYS = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "RUSTFLAGS",
    "PRISM_MAX_SV_QUBITS",
    "PRISM_AVX512",
    "PRISM_NO_QFT_BLOCK",
    "OMP_PROC_BIND",
    "KMP_AFFINITY",
    "PRISMQ_CMP_AFFINITY",
)


def detect_p_cores() -> list[int] | None:
    """Logical processor indices of the performance cores on a hybrid CPU, or None if homogeneous."""
    cores: list[tuple[int, int]] = []
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            size = ctypes.c_ulong(0)
            k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), 0, 0)
            if not size.value:
                return None
            buf = (ctypes.c_ubyte * size.value)()
            if not k32.GetSystemCpuSetInformation(buf, size.value, ctypes.byref(size), 0, 0):
                return None
            off = 0
            while off + 8 <= size.value:
                entry_size, entry_type = struct.unpack_from("<II", buf, off)
                if entry_size == 0:
                    break
                if entry_type == 0 and entry_size >= 24:
                    cores.append((int(buf[off + 14]), int(buf[off + 18])))
                off += entry_size
        except Exception:  # noqa: BLE001
            return None
    elif sys.platform == "linux":
        try:
            base = "/sys/devices/system/cpu"
            for entry in os.listdir(base):
                if not (entry.startswith("cpu") and entry[3:].isdigit()):
                    continue
                cap_path = os.path.join(base, entry, "cpu_capacity")
                if os.path.exists(cap_path):
                    with open(cap_path, encoding="utf-8") as handle:
                        cores.append((int(entry[3:]), int(handle.read().strip())))
        except OSError:
            return None
    classes = {eff for _, eff in cores}
    if len(classes) <= 1:
        return None
    top = max(classes)
    return sorted(cpu for cpu, eff in cores if eff == top)


def secondary_python(executable: str | None) -> dict[str, Any] | None:
    """Version and tracked packages of an optional secondary Python environment, if installed."""
    if not executable or not os.path.exists(executable):
        return None
    probe = (
        "import json, platform; from importlib import metadata; "
        f"pkgs = {list(TRACKED_PACKAGES)!r}; "
        "out = {}; "
        "\nfor p in pkgs:\n"
        "  try: out[p] = metadata.version(p)\n"
        "  except metadata.PackageNotFoundError: out[p] = None\n"
        "print(json.dumps({'version': platform.python_version(), 'packages': out}))"
    )
    out = _run([executable, "-c", probe])
    if not out:
        return None
    try:
        return json.loads(out.splitlines()[-1])
    except ValueError:
        return None


HIGH_PERFORMANCE_POWER_GUIDS = (
    "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c",
    "e9a42b02-d5df-448d-aa00-03f14749eb61",
)


def cpu_flags() -> list[str] | None:
    """CPU SIMD feature flags detected by NumPy, or None if unavailable."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__

        wanted = ("SSE42", "AVX", "F16C", "FMA3", "AVX2", "AVX512F", "AVX512BW", "AVX512VL", "ASIMD", "SVE")
        return sorted(k for k in wanted if __cpu_features__.get(k))
    except ImportError:
        return None


def stim_simd_warning(build: dict[str, Any] | None = None, flags: list[str] | None = None) -> str | None:
    """Warning when Stim fell back to a scalar extension on an AVX2 host."""
    detected_flags = cpu_flags() if flags is None else flags
    if not detected_flags or "AVX2" not in detected_flags:
        return None
    info = stim_build() if build is None else build
    if not info:
        return None
    module = info.get("module")
    if module and module != "stim._stim_avx2":
        return (
            f"Stim loaded `{module}` on an AVX2 host (MSVC SSE2 wheels drop to 64-bit scalar words on Windows); "
            "run `python comparison/build_stim.py` to build `_stim_avx2`"
        )
    return None


def power_plan_warning(plan: str | None = None) -> str | None:
    """Warning when a Windows host is not on High performance or Ultimate performance."""
    if sys.platform != "win32" and plan is None:
        return None
    active = _run(["powercfg", "/getactivescheme"]) if plan is None else plan
    if not active:
        return None
    low = active.lower()
    if any(guid in low for guid in HIGH_PERFORMANCE_POWER_GUIDS):
        return None
    if "high performance" in low or "ultimate performance" in low:
        return None
    return f"Windows power plan is not High performance ({active}); CPU boost clocks may throttle"


def host_details() -> dict[str, Any]:
    """CPU features, affinity, clock, power plan, GPU, NumPy BLAS and the relevant environment."""
    info: dict[str, Any] = {"cpu_flags": cpu_flags()}
    if psutil is not None:
        proc = psutil.Process()
        info["cpu_affinity"] = proc.cpu_affinity() if hasattr(proc, "cpu_affinity") else None
        freq = psutil.cpu_freq()
        info["cpu_freq_mhz"] = {"current": freq.current, "max": freq.max} if freq else None
    info["p_cores"] = detect_p_cores()
    if sys.platform == "win32":
        info["power_plan"] = _run(["powercfg", "/getactivescheme"])
    gpu = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    info["gpu"] = gpu.splitlines() if gpu else None
    try:
        import numpy as np

        blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
        info["numpy_blas"] = f"{blas['name']} {blas.get('version', '')}".strip() if blas.get("name") else None
    except Exception:  # noqa: BLE001
        info["numpy_blas"] = None
    info["environment"] = {k: os.environ.get(k) for k in ENV_KEYS}
    info["timer"] = (
        "time.perf_counter in Python, std::time::Instant in Rust; QuEST, Spinoza, qip use their own monotonic clocks"
    )
    return info


def quiet_machine_warnings() -> list[str]:
    """Load and power plan checks that catch the most common sources of noisy numbers."""
    out: list[str] = []
    plan_warn = power_plan_warning()
    if plan_warn:
        out.append(plan_warn)
    if psutil is None:
        out.append("psutil not installed; skipped CPU load checks")
        return out
    load = psutil.cpu_percent(interval=1.0)
    if load > 25.0:
        out.append(f"CPU was {load:.0f}% busy before the run started; timings will be noisy")
    for proc in psutil.process_iter(["name"]):
        name = (proc.info.get("name") or "").lower()
        if name.startswith("cargo") or "criterion" in name:
            out.append(f"another cargo process is running ({name})")
            break
    return out


def bench_lock_path(repo_root: str = REPO_ROOT) -> str:
    """Measurement lock path shared with `scripts/bench_lock.sh`."""
    override = os.environ.get("PRISM_BENCH_LOCK")
    if override:
        return override
    common = _run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=repo_root)
    base = os.path.dirname(common) if common else repo_root
    return os.path.join(base, "bench_results", "MEASURING")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if psutil is not None:
        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_lock_pid(path: str) -> int | None:
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("pid:"):
                    return int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        return None
    return None


class BenchLock:
    """Acquire and release the measurement lock using the same protocol as `scripts/bench_lock.sh`."""

    def __init__(self, task: str, out: str, force: bool = False, repo_root: str = REPO_ROOT) -> None:
        self.task = task
        self.out = out
        self.force = force
        self.repo_root = repo_root
        self.path: str | None = None
        self.held = False
        self._prev_env: str | None = None

    def acquire(self) -> tuple[bool, str | None]:
        if os.environ.get("PRISM_BENCH_LOCK_HELD"):
            return True, None
        path = bench_lock_path(self.repo_root)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        pid = os.getpid()
        started = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        body = f"pid: {pid}\nby: matrix.py\ntask: {self.task}\nout: {self.out}\nstarted: {started}\n"
        for _ in range(5):
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(body)
                break
            except FileExistsError:
                holder = _read_lock_pid(path)
                if holder is None:
                    time.sleep(0.2)
                    holder = _read_lock_pid(path)
                if holder is not None and _pid_alive(holder):
                    if not self.force:
                        try:
                            with open(path, encoding="utf-8") as handle:
                                content = handle.read().strip()
                        except OSError:
                            content = f"pid: {holder}"
                        return (
                            False,
                            f"a measurement is running on this host ({path}):\n"
                            + "\n".join(f"    {line}" for line in content.splitlines())
                            + "\nWait for it to finish, or pass --force-lock to measure anyway.",
                        )
                    with open(path, "w", encoding="utf-8", newline="\n") as handle:
                        handle.write(body)
                    break
                if _read_lock_pid(path) == holder:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
        if _read_lock_pid(path) != pid:
            return False, f"could not acquire {path}; another process keeps replacing it"
        self.path = path
        self.held = True
        self._prev_env = os.environ.get("PRISM_BENCH_LOCK_HELD")
        os.environ["PRISM_BENCH_LOCK_HELD"] = "1"
        return True, None

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        if self._prev_env is None:
            os.environ.pop("PRISM_BENCH_LOCK_HELD", None)
        else:
            os.environ["PRISM_BENCH_LOCK_HELD"] = self._prev_env
        if self.path and os.path.exists(self.path) and _read_lock_pid(self.path) == os.getpid():
            try:
                os.unlink(self.path)
            except OSError:
                pass
