# Running the benchmark on a Windows laptop

Tested target: Dell Inspiron 15 3000, Intel Core i3-1115G4 (2 cores / 4 threads, 15 W), 12 GB RAM.
Total time: about 3.5-4 hours. You can stop and restart at any point.

## 1. Install Python (once)

1. Download **Python 3.12** (64-bit) from https://www.python.org/downloads/windows/
2. In the installer, tick **"Add python.exe to PATH"**, then Install.

## 2. Put the files in place

```
D:\DataSet\greensign\
    data\bdslw60_clips_pose_hands.npz    <- the Kaggle file, exactly this name
    src\  configs\  scripts\  ...
```

## 3. Open PowerShell in the project folder

In File Explorer, open `D:\DataSet\greensign`, click the address bar, type `powershell`, press Enter.

## 4. Create an environment and install (once, ~5 min)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,deep]"
```

If `Activate.ps1` is blocked ("running scripts is disabled"), run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Every new PowerShell window needs `.venv\Scripts\Activate.ps1` again (the prompt then starts with `(.venv)`).

## 5. Check it works

```powershell
python -m pytest -q
python scripts/run_all.py --dry-run
```

Tests: all pass; the PyTransKit-equivalence tests are *skipped* (PyTransKit is not installed here, which is fine).
The dry run's first line must show the machine and power figure, e.g.

```
machine: i3-1115g4-4t | 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz | 4 CPUs | ... | threads used: 2 | RAPL: absent | watts/thread: 3.75
```

## 6. Prepare the laptop (this matters for the energy numbers)

- Charger **plugged in**, battery full.
- Settings > System > Power: **Power mode = Best performance**; **Screen and sleep: Never** (when plugged in).
- Close the browser and other apps. Pause Windows Update for the day.
- Laptop on a hard surface (not a bed or lap) so it does not overheat and slow down.

## 7. Run everything

```powershell
python scripts/run_all.py --with-tuning
```

Progress shows as `[3/26] ... start: final: lot_ns`. If anything interrupts it (sleep, restart, Ctrl+C),
open PowerShell again, activate, and run **the same command**: finished jobs are skipped.

## 8. Send back the results

When it prints the summary table:

```powershell
Compress-Archive -Path results\i3-1115g4-4t, reports, logs\i3-1115g4-4t -DestinationPath greensign_laptop_results.zip
```

Send `greensign_laptop_results.zip`.

## What is measured on Windows

Windows does not expose the CPU's energy counters to Python, so the laptop records:
- **CPU-seconds** (exact, machine-neutral);
- **CPU-seconds x 3.75 W per thread** (the i3-1115G4's 15 W rating / 4 threads);
- CodeCarbon's estimate, for comparison.

For *measured* energy, run the same steps from an Ubuntu USB stick (see `docs/RUN_ON_UBUNTU_USB.md`).
