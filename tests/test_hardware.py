import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from greensign import hardware
from greensign.config import ExperimentConfig
from greensign.energy import EnergyMeter
from greensign.runner import run

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model,logical,label", [
    ("11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz", 4, "i3-1115g4-4t"),
    ("AMD EPYC 7B12", 8, "epyc-7b12-8t"),
    ("Intel(R) Xeon(R) Processor @ 2.10GHz", 2, "xeon-2.10ghz-2t"),
])
def test_machine_label(model, logical, label, monkeypatch):
    monkeypatch.delenv("GREENSIGN_MACHINE", raising=False)
    assert hardware.machine_label(model, logical) == label


def test_machine_label_override(monkeypatch):
    monkeypatch.setenv("GREENSIGN_MACHINE", "My Laptop (Ubuntu)")
    assert hardware.machine_label("anything", 4) == "my-laptop-ubuntu"


def test_known_chip_watts_per_thread(monkeypatch):
    monkeypatch.setattr(hardware, "cpu_model", lambda: "11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz")
    info = hardware.machine_info(2)
    assert info["watts_per_thread"] == pytest.approx(15 / 4)
    assert info["threads_limit"] == 2
    monkeypatch.setattr(hardware, "cpu_model", lambda: "Mystery CPU 9000")
    assert hardware.machine_info(2)["watts_per_thread"] is None        # no guessing


needs_linux_paths = pytest.mark.skipif(sys.platform == "win32",
                                       reason="RAPL is Linux-only; ':' is not allowed in Windows folder names")


def _fake_rapl(tmp_path, energies, max_range=1000, extra=True):
    for i, e in enumerate(energies):
        d = tmp_path / f"intel-rapl:{i}"
        d.mkdir()
        (d / "name").write_text(f"package-{i}\n")
        (d / "energy_uj").write_text(str(e))
        (d / "max_energy_range_uj").write_text(str(max_range))
    if extra:
        # what a Tiger Lake laptop also shows: core sub-domain, the package again via
        # MMIO, and psys (whole platform). None may be added to the package total.
        for zone, name in (("intel-rapl:0:0", "core"), ("intel-rapl-mmio:0", "package-0"),
                           (f"intel-rapl:{len(energies)}", "psys")):
            d = tmp_path / zone
            d.mkdir()
            (d / "name").write_text(name + "\n")
            (d / "energy_uj").write_text("5")
            (d / "max_energy_range_uj").write_text(str(max_range))
    return tmp_path


@needs_linux_paths
def test_rapl_counts_each_package_once_and_keeps_psys_apart(tmp_path, monkeypatch):
    root = _fake_rapl(tmp_path, [0])
    monkeypatch.setattr(hardware.Rapl, "ROOT", root)
    pkg, psys = hardware.Rapl(), hardware.Rapl("psys")
    assert [d.name for d, _ in pkg.domains] == ["intel-rapl:0"]          # not the MMIO copy
    assert [d.name for d, _ in psys.domains] == ["intel-rapl:1"]
    zones = {z["zone"]: z["name"] for z in hardware.powercap_inventory()}
    assert zones["intel-rapl-mmio:0"] == "package-0" and zones["intel-rapl:1"] == "psys"


@needs_linux_paths
def test_rapl_sums_packages_and_handles_wraparound(tmp_path, monkeypatch):
    root = _fake_rapl(tmp_path, [100, 900])
    monkeypatch.setattr(hardware.Rapl, "ROOT", root)
    r = hardware.Rapl()
    assert len(r.domains) == 2
    a = r.read_uj()
    (root / "intel-rapl:0" / "energy_uj").write_text("400")    # +300
    (root / "intel-rapl:1" / "energy_uj").write_text("100")    # wrapped: 1000 - 900 + 100 = +200
    assert r.joules_between(a, r.read_uj()) == pytest.approx(500e-6)


@needs_linux_paths
def test_meter_records_cpu_time_and_rapl(tmp_path, monkeypatch):
    root = _fake_rapl(tmp_path, [0])
    monkeypatch.setattr(hardware.Rapl, "ROOT", root)
    meter = EnergyMeter(use_codecarbon=False, watts_per_thread=2.0, rapl=hardware.Rapl(), idle_watts=0.0)
    with meter.measure():
        s = 0.0
        for i in range(300000):
            s += i ** 0.5
        (root / "intel-rapl:0" / "energy_uj").write_text("3600000000")   # 3600 J = 1 Wh
    r = meter.last
    assert r.cpu_seconds > 0
    assert r.kwh_cpu_time == pytest.approx(r.cpu_seconds * 2.0 / 3.6e6)
    assert r.rapl_kwh_gross == pytest.approx(0.001)
    assert r.rapl_kwh_net == pytest.approx(0.001)


def test_meter_without_extras_leaves_them_empty():
    meter = EnergyMeter(use_codecarbon=False)
    with meter.measure():
        pass
    assert meter.last.kwh_cpu_time is None and meter.last.rapl_kwh_net is None
    assert meter.last.cpu_seconds is not None


def test_limit_threads_applies_to_blas_and_torch():
    code = ("from greensign import hardware; hardware.limit_threads(1); "
            "from threadpoolctl import threadpool_info; import numpy; "
            "assert all(i['num_threads'] == 1 for i in threadpool_info()), threadpool_info()\n"
            "try:\n import torch; assert torch.get_num_threads() == 1\nexcept ImportError: pass\nprint('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert out.stdout.strip().endswith("ok"), out.stderr


def test_run_writes_record_under_machine_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("GREENSIGN_MACHINE", "test-box")
    cfg = ExperimentConfig(name="hw", model="svm", seeds=[0], use_codecarbon=False, inference_min_seconds=0.2)
    cfg.data.synthetic = {"n_classes": 4, "n_signers": 4, "reps": 2}
    cfg.split.n_test_signers = 1
    rec = run(cfg.validate(), tmp_path)
    path = Path(rec["path"])
    assert path.parent == tmp_path / "test-box"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["machine"]["label"] == "test-box" and saved["machine"]["threads_limit"] == 2
    assert saved["seeds"][0]["train_energy"]["cpu_seconds"] >= 0
    assert "cpu_seconds_per_1k" in saved["seeds"][0]["inference"]


def test_summarize_groups_by_machine(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import summarize

    def rec(machine, model, acc, kwh, rapl=None):
        e = {"kwh": kwh, "seconds": 1.0, "method": "codecarbon", "cpu_seconds": 2.0,
             "kwh_cpu_time": None, "rapl_kwh_net": rapl}
        return {"run_id": f"final-{model}-{machine}", "created_unix": 1,
                "config": {"name": "final", "model": model, "split": {"protocol": "signers"}, "threads": 2},
                "data": {"synthetic": False}, "machine": {"label": machine, "cpu_model": "x"},
                "summary": {"accuracy_mean": acc, "accuracy_std": 0.0},
                "seeds": [{"macro_f1": acc, "train_energy": e,
                           "inference": {"kwh_per_1k": 1e-6, "ms_per_item": 1.0, "rapl_kwh_net_per_1k": None},
                           "n_parameters": 1, "model_bytes": 1000}]}
    for m, rapl in (("a-2t", None), ("b-4t", 5e-5)):
        (tmp_path / "res" / m).mkdir(parents=True)
        for model, acc in (("svm", 0.7), ("transformer", 0.84)):
            (tmp_path / "res" / m / f"{model}.json").write_text(json.dumps(rec(m, model, acc, 1e-4, rapl)))
    (tmp_path / "res" / "archive_v1").mkdir()
    (tmp_path / "res" / "archive_v1" / "old.json").write_text(json.dumps(rec("old", "svm", 0.1, 1e-4)))
    rows = summarize.load(tmp_path / "res")
    assert {r["machine"] for r in rows} == {"a-2t", "b-4t"}                  # archive ignored
    assert {r["energy_method"] for r in rows if r["machine"] == "b-4t"} == {"rapl"}
    assert summarize.main([str(tmp_path / "res"), str(tmp_path / "rep")]) == 0
    md = (tmp_path / "rep" / "results.md").read_text(encoding="utf-8")
    assert "## a-2t" in md and "## b-4t" in md and "Across machines" in md
    assert (tmp_path / "rep" / "accuracy_vs_cpu_seconds.png").exists()
    assert np.isclose(rows[0]["train_cpu_seconds"], 2.0)
