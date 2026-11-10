"""Machine description, thread control and the processor's own energy counters.

Why this exists: on the first two machines CodeCarbon *estimated* power from the
CPU's rated maximum (TDP). On a cloud VM that rating belongs to the whole server
chip (240 W for a 128-thread AMD EPYC), while the VM gets a slice of it, so the
estimate was 3-14x too high. To make numbers comparable across machines:

  * every run uses the same number of threads (`limit_threads`);
  * every run records CPU-seconds, which measure work done independent of power;
  * where the CPU's RAPL counters can be read (Linux on Intel/AMD), the measured
    package energy is recorded too, net of the idle power taken just before;
  * every record carries a full machine description (`machine_info`).
"""
from __future__ import annotations

import os
import platform
import re
import subprocess
import time
from pathlib import Path

# Rated power (W) and hardware threads of chips we have run on. Used for the
# "CPU-time x per-thread power" estimate. Add a row when you run on a new chip;
# unknown chips get no estimate rather than a guessed one.
KNOWN_CHIPS = {
    "i3-1115G4": {"tdp_w": 15.0, "threads": 4, "source": "Intel ARK (base TDP 15 W, 2C/4T)"},
    "EPYC 7B12": {"tdp_w": 240.0, "threads": 128, "source": "AMD (64C/128T, default TDP 240 W)"},
}

_LIMITER = None  # keeps the threadpoolctl limit alive for the whole process


def limit_threads(n: int | None) -> int | None:
    """Use at most `n` threads in NumPy/SciPy BLAS, OpenMP (scikit-learn) and PyTorch."""
    global _LIMITER
    if not n:
        return None
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(n)                       # for any child processes
    from threadpoolctl import threadpool_limits
    _LIMITER = threadpool_limits(limits=n)
    try:
        import torch
        torch.set_num_threads(n)
        try:
            torch.set_num_interop_threads(n)
        except RuntimeError:                           # allowed only once per process
            pass
    except ImportError:
        pass
    return n


def cpu_model() -> str:
    system = platform.system()
    try:
        if system == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if system == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or platform.machine()


def known_chip(model: str) -> tuple[str, dict] | tuple[None, None]:
    for key, spec in KNOWN_CHIPS.items():
        if key.lower() in model.lower():
            return key, spec
    return None, None


def machine_label(model: str, logical: int) -> str:
    """Short folder-safe name, e.g. 'i3-1115g4-4t' or 'xeon-2.10ghz-2t'. GREENSIGN_MACHINE overrides."""
    if os.environ.get("GREENSIGN_MACHINE"):
        return re.sub(r"[^a-z0-9.\-]+", "-", os.environ["GREENSIGN_MACHINE"].lower()).strip("-")
    key, _ = known_chip(model)
    if key:
        base = key
    else:
        base = re.sub(r"\((r|tm)\)|cpu|processor|\d+th gen|intel|amd|core", " ", model, flags=re.I)
        base = base.replace("@", " ")
    base = re.sub(r"[^a-z0-9.]+", "-", base.lower()).strip("-")
    return f"{base}-{logical}t"


class Rapl:
    """Energy counters from Linux powercap (Intel RAPL; also AMD on recent kernels).

    kind="package": the CPU package domains (one per socket). Laptops also expose the
    same package counter a second time through the MMIO interface
    (intel-rapl-mmio:0, named "package-0"), and a "psys" domain covering the whole
    platform, which already contains the package. Summing every top-level domain
    therefore double counts; v0.2.0 did that. Domains are now chosen by their `name`
    file, each name is counted once (MSR interface preferred), and psys is kept
    separate (kind="psys").

    The counters cover the whole machine (every process), so callers subtract idle
    power. Needs read permission (root on most kernels since 2020).
    """
    ROOT = Path("/sys/class/powercap")

    def __init__(self, kind: str = "package"):
        self.kind = kind
        self.domains = []          # (path, max_range_uj)
        self.names = []
        if not self.ROOT.exists():
            return
        found = {}
        for d in sorted(self.ROOT.glob("*-rapl*:*"), key=lambda p: ("mmio" in p.name, p.name)):
            if d.name.count(":") != 1:                # skip sub-domains (core, uncore, dram)
                continue
            try:
                name = (d / "name").read_text().strip() if (d / "name").exists() else d.name
                int((d / "energy_uj").read_text())
                rng = int((d / "max_energy_range_uj").read_text())
            except (OSError, ValueError):
                continue
            if not name.startswith(kind) or name in found:  # MSR copy wins over the MMIO copy
                continue
            found[name] = (d, rng)
        for name, dom in sorted(found.items()):
            self.names.append(f"{name} ({dom[0].name})")
            self.domains.append(dom)

    @property
    def available(self) -> bool:
        return bool(self.domains)

    def read_uj(self) -> list[int]:
        return [int((d / "energy_uj").read_text()) for d, _ in self.domains]

    def joules_between(self, a: list[int], b: list[int]) -> float:
        total = 0
        for (_, rng), x, y in zip(self.domains, a, b):
            total += y - x if y >= x else y + rng - x
        return total / 1e6

    def idle_watts(self, seconds: float = 10.0) -> float:
        a = self.read_uj()
        t0 = time.perf_counter()
        time.sleep(seconds)
        return self.joules_between(a, self.read_uj()) / (time.perf_counter() - t0)


def powercap_inventory() -> list[dict]:
    """Every powercap zone with its name and whether it can be read (for the record)."""
    out = []
    root = Rapl.ROOT
    if not root.exists():
        return out
    for d in sorted(root.glob("*-rapl*:*")):
        item = {"zone": d.name}
        try:
            item["name"] = (d / "name").read_text().strip()
        except OSError:
            item["name"] = None
        try:
            int((d / "energy_uj").read_text())
            item["readable"] = True
        except (OSError, ValueError):
            item["readable"] = False
        out.append(item)
    return out


def rapl_status() -> str:
    """'readable', 'present-no-permission' or 'absent'."""
    if Rapl().available:
        return "readable"
    if Rapl.ROOT.exists() and any(Rapl.ROOT.glob("*-rapl*:*")):
        return "present-no-permission"
    return "absent"


def machine_info(threads: int | None = None) -> dict:
    import psutil
    model = cpu_model()
    logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or logical
    try:
        usable = len(os.sched_getaffinity(0))
    except AttributeError:                            # Windows / macOS
        usable = logical
    key, spec = known_chip(model)
    tdp_cc = None
    try:
        import logging
        from codecarbon.core.cpu import TDP
        logging.getLogger("codecarbon").setLevel(logging.ERROR)   # after import: it resets its level
        tdp_cc = TDP().tdp
    except Exception:  # noqa: BLE001
        pass
    info = {
        "label": machine_label(model, usable),
        "cpu_model": model,
        "physical_cores": int(physical),
        "logical_cpus": int(logical),
        "usable_cpus": int(usable),
        "threads_limit": threads,
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "virtualised": _virtualised(),
        "rapl": rapl_status(),
        "rapl_domains": Rapl().names,
        "psys_domains": Rapl("psys").names,
        "powercap_zones": powercap_inventory(),
        "codecarbon_assumed_tdp_w": tdp_cc,
        "known_chip": key,
        "watts_per_thread": None,
        "watts_per_thread_source": None,
    }
    if os.environ.get("GREENSIGN_WATTS_PER_THREAD"):
        info["watts_per_thread"] = float(os.environ["GREENSIGN_WATTS_PER_THREAD"])
        info["watts_per_thread_source"] = "GREENSIGN_WATTS_PER_THREAD"
    elif spec:
        info["watts_per_thread"] = spec["tdp_w"] / spec["threads"]
        info["watts_per_thread_source"] = spec["source"]
    return info


def _virtualised() -> bool | None:
    try:
        if platform.system() == "Linux":
            flags = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            return " hypervisor" in flags
    except OSError:
        pass
    return None
