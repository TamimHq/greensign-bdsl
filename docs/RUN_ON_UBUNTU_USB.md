# Measured energy: running from an Ubuntu USB stick

On Linux, Intel CPUs expose RAPL counters: the processor's own measurement of the
energy it used. Booting Ubuntu from a USB stick ("Try Ubuntu", nothing installed,
Windows untouched) gives measured energy. Tested on a Dell Inspiron 15 3000
(i3-1115G4) with Ubuntu 24.04.5.1.

Use v0.2.1 or later. v0.2.0 summed every top-level RAPL zone, which on laptops
includes "psys" (the whole platform) on top of the CPU package.

## Make the stick (Windows)

1. Download Ubuntu **24.04 LTS** desktop from releases.ubuntu.com/24.04/ (its Python 3.12
   matches the Windows run). Check it: `Get-FileHash .\ubuntu-24.04*.iso -Algorithm SHA256`
   must equal the line in that page's SHA256SUMS.
2. Rufus: the stick (8 GB+, erased), the ISO, Partition scheme **GPT**, Target **UEFI**,
   advanced options: tick **Check device for bad blocks** (1 pass). START, ISO mode.
   The log must say `0 bad blocks found`.
3. Use a **USB 3 port** directly on the laptop. If Rufus says the device is
   "operating at lower speed", move it: a slow or loose link caused SQUASHFS read errors.

## Boot

4. Restart, tap **F12** at the Dell logo, choose the stick, **Try Ubuntu**.
5. A passphrase box for the hard disk means BitLocker: click **Cancel**; the files come
   from Google Drive instead.
6. Wi-Fi on; Settings > Power: Screen Blank **Never**, no automatic suspend; charger in.
7. Terminal (Ctrl+Alt+T; paste with **Ctrl+Shift+V**). Check the stick reads cleanly:
   ```bash
   sudo dmesg | grep -i -E "squashfs error|i/o error" | wc -l      # must be 0
   ```

## Set up

8. In Firefox, download `greensign-v0.2.1.zip` and `bdslw60_clips_pose_hands.npz` from Google Drive.
   ```bash
   sudo apt update && sudo apt install -y python3-venv unzip
   cd ~ && unzip -q ~/Downloads/greensign-v0.2.1.zip
   mkdir -p ~/greensign/data && mv ~/Downloads/bdslw60_clips_pose_hands.npz ~/greensign/data/
   md5sum ~/greensign/data/bdslw60_clips_pose_hands.npz        # 7a39d189fea621f4b79ff5a8506063c7
   cd ~/greensign && python3 -m venv .venv && . .venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -e ".[dev]"
   python -m pytest -q
   ```

## Run

9. Check the counters (2 minutes, prints the watts of every RAPL zone):
   ```bash
   sudo env "PATH=$PATH" GREENSIGN_MACHINE=i3-1115g4-ubuntu python scripts/rapl_check.py
   ```
10. Dry run: the first line must say `RAPL: readable`.
    ```bash
    sudo env "PATH=$PATH" GREENSIGN_MACHINE=i3-1115g4-ubuntu python scripts/run_all.py --dry-run | head -2
    ```
11. Full run (about 2 hours; don't use the laptop meanwhile):
    ```bash
    sudo env "PATH=$PATH" GREENSIGN_MACHINE=i3-1115g4-ubuntu python scripts/run_all.py --with-tuning
    ```
12. Before shutting down (the live session forgets everything), zip and upload to Drive:
    ```bash
    cd ~/greensign && zip -r ~/greensign_ubuntu_results.zip results/i3-1115g4-ubuntu reports logs/i3-1115g4-ubuntu
    ```
