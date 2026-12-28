# greensign-bdsl

How much energy does it take to recognise a Bangla sign, and do we really need a
neural network for it?

[![Open the reproduce notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TamimHq/greensign-bdsl/blob/main/notebooks/reproduce.ipynb)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25705314.svg)](https://doi.org/10.5281/zenodo.25705314)

This repo benchmarks five classifiers on BdSLW60 (60 Bangla Sign Language words,
18 signers): two transport-based methods (SCDT-NS and LOT-NS, from the optimal
transport / PyTransKit line of work), an SVM, a Bi-LSTM and a small transformer.
All of them get exactly the same input, MediaPipe pose and hand landmarks, so any
difference comes from the classifier. For each one I report accuracy on signers
the model has never seen, and the energy used to train it and to run it, measured
on a laptop CPU.

No GPU anywhere. The point is to see what is possible on ordinary hardware.

## In short

![Accuracy vs measured training energy](reports/accuracy_vs_train_energy_sizes_i3-1115g4-ubuntu.png)

- **The transport models are 10-25x cheaper to train than the neural models**, but a
  plain SVM is cheaper still and more accurate at every amount of training data. The
  best accuracy for a given energy budget comes from the SVM up to about 0.01 Wh and
  from the transformer above it.
- **The transformer is the most accurate (84.2% on unseen signers)** and also the
  cheapest per prediction.
- **Energy estimators are off by 2-3x.** CodeCarbon read 1.7-2x high and a CPU-time
  estimate 2-3x low against the laptop's own energy counters, though both ranked the
  models the same way.
- **Accuracy reproduces across four machines** (Windows and Ubuntu laptop, Colab, a
  cloud VM): exactly for the SVM and transport models, within about a point for the
  neural ones.

## Main result

Dell Inspiron 15 (Intel i3-1115G4), Ubuntu 24.04, 2 threads. Test signers U2, U4,
U13 and U17 are never used for training or tuning. Mean of 3 seeds. Energy is the
CPU package counter (Intel RAPL) with idle power subtracted.

| Model | Accuracy | Train energy | Energy per 1,000 predictions | Model size |
| --- | --- | --- | --- | --- |
| Transformer | 84.2% | 0.83 Wh | 0.42 mWh | 0.4 MB |
| SVM | 71.2% | 0.012 Wh | 7.8 mWh | 37 MB |
| Bi-LSTM | 66.9% | 1.04 Wh | 0.66 mWh | 1.0 MB |
| SCDT-NS | 65.0% | 0.094 Wh | 14.8 mWh | 121 MB |
| LOT-NS | 57.6% | 0.042 Wh | 9.2 mWh | 206 MB |

With a 5-fold rotation where every signer is tested once: SVM 73.2% ± 8.5,
SCDT-NS 67.8% ± 8.1, LOT-NS 61.4% ± 7.0.

What I take from this so far:

- The transport models train with 9-25x less energy than the neural models.
  SCDT-NS is within 2 points of the Bi-LSTM at a tenth of its training energy.
- The transformer is still the most accurate, and it is also the cheapest per
  prediction, so the trade-off depends on how often a model is retrained versus used.
- Transport models are big on disk (one subspace per class). Shrinking them helps
  only a little; see below.

All numbers: [`reports/results.md`](reports/results.md). Plots are in `reports/`.

## Less data, smaller models

Two follow-up experiments on the same laptop setup (Ubuntu, RAPL, 2 threads). I
also ran them on the 2-core cloud VM, which gives the same accuracy to the decimal
(one Bi-LSTM cell differs by 0.2 points); its figures are in `reports/` too.

**Less training data.** Same test signers, but each model trains on a random 10%,
25% or 50% of the training clips (all 14 training signers kept, 3 seeds).

![Learning curves](reports/learning_curves_i3-1115g4-ubuntu.png)

| Model | 10% | 25% | 50% | 100% |
| --- | --- | --- | --- | --- |
| Transformer | 65.6% | 76.6% | 80.7% | 84.2% |
| SVM | 57.7% | 65.4% | 69.0% | 71.2% |
| Bi-LSTM | 45.7% | 58.1% | 64.3% | 66.9% |
| SCDT-NS | 43.7% | 51.6% | 59.7% | 65.0% |
| LOT-NS | 45.5% | 52.1% | 55.7% | 57.6% |

I expected the transport models to hold up better with little data. They don't
at 10% they are level with the Bi-LSTM and well behind the transformer and SVM.

Putting accuracy against measured training energy makes the picture sharper:

![Accuracy vs training energy](reports/accuracy_vs_train_energy_sizes_i3-1115g4-ubuntu.png)

Two models make up the whole best-accuracy-for-the-energy frontier. Below about
0.01 Wh it is the SVM, and above it the transformer. The SVM on half the data
(69.0%, 0.004 Wh) beats the full SCDT-NS (65.0%, 0.094 Wh) for 25 times less
energy. The transport models are far cheaper to train than the neural ones, but
on these pooled-landmark features the SVM is cheaper still and more accurate. If
the transport methods are to earn a place, it has to be through something else
(better features or a different input than landmarks, say), and that is now the
main open question.

**Smaller transport models.** Each class subspace capped at 5, 10 or 20 directions
(full data).

![Size vs accuracy](reports/transport_size_i3-1115g4-ubuntu.png)

| Model | Cap | Size | Accuracy | Per 1,000 predictions |
| --- | --- | --- | --- | --- |
| SCDT-NS | full | 121 MB | 65.0% | 14.8 mWh |
| SCDT-NS | 20 | 69 MB | 63.4% | 12.2 mWh |
| LOT-NS | full | 206 MB | 57.6% | 9.2 mWh |
| LOT-NS | 20 | 35 MB | 60.1% | 7.3 mWh |
| LOT-NS | 10 | 17 MB | 55.6% | 7.0 mWh |

SCDT-NS loses 1.6 points at about half the size. LOT-NS at 20 directions looks
both 6x smaller and 2.5 points more accurate than the full model on the test
signers, but see below. The cap saves 15-20% of the prediction energy
but none of the training energy (the decomposition is computed either way).
Choosing the cap properly (on the three validation signers, `scripts/tune.py
--caps`, same rule as the other tuning: the smallest cap within 0.5 points of the
best) changes the story:

| Model | Validation picks | Test accuracy | Size |
| --- | --- | --- | --- |
| SCDT-NS | 30 directions | 65.7% (full: 65.0%) | 104 MB (full: 121 MB) |
| LOT-NS | no cap | 57.6% | 206 MB |

So the LOT-NS gain at 20 directions does not survive a clean choice: on validation
signers the full model is best, and the 20-direction result on the test signers
should be read as luck in that one comparison. SCDT-NS gets a small, honest
reduction in size. (Tuning ran on the cloud VM; accuracy does not depend on the
machine for these models.) Even at their smallest, the
transport models are much bigger than the transformer (0.4 MB).

## Measuring energy is harder than it looks

I ran the same code on four setups: the laptop on Windows, the laptop on Ubuntu,
Google Colab, and a 2-core cloud VM. Accuracy came out the same everywhere (the
SVM and transport models to the decimal; the neural models within about one point).
The energy numbers did not.

Most papers use CodeCarbon. Without hardware counters it estimates power from the
chip's rated maximum, so the same transformer training was reported as 1.5 Wh on
the VM, 2.1 Wh on the laptop and 4.9 Wh on Colab, where the Colab VM is charged
for a whole 240 W server chip while it only gets 8 of its 128 threads.

On Ubuntu the laptop's own counters can be read, which gives a reference to check
against:

![Measured vs estimated energy](reports/energy_methods_ubuntu.png)

CodeCarbon came out 1.7-2x too high on this laptop, and a simple CPU-seconds x rated-watts
estimate came out 2-3x too low, because the chip turbos well past its 15 W rating. Both
still rank the models the same way. So relative comparisons hold up, but absolute Wh figures
from an estimator alone should be taken with care.

How the runs are kept comparable:

- every run is limited to 2 threads (NumPy/BLAS and PyTorch);
- every record stores CPU-seconds, CodeCarbon's figure, the CPU-time estimate and,
  where readable, RAPL package and whole-board (`psys`) energy, both net of idle;
- every record carries a description of the machine, the config, its hash and a
  fingerprint of the data.

One mistake worth mentioning: my first Ubuntu run added up every RAPL zone, and on
laptops that includes `psys`, which already contains the CPU package. The result was
2.37x too high. `scripts/rapl_check.py` prints what each counter reads, and the
old run is kept in `results/archive_v0.2.0_rapl_double_count/` with a note.

## Evaluation setup

- **Unseen signers.** The four test signers are fixed. Hyperparameters are chosen on
  three validation signers taken from the training set (`scripts/tune.py`), with a
  fixed rule: the cheapest setting within 0.5 points of the best.
- **No leakage.** Every split is checked before use. A random clip split gives the SVM
  about 98%, because repetitions of the same recording end up on both sides; it is
  only reported to show why that split is misleading.
- **Left-handed signers are mirrored**, so every clip is signed with the right hand.
- Also reported: held-out recordings, and the 5-fold signer rotation above.

## Running it

You need the BdSLW60 clips from Kaggle and the landmark file built from them (see
[DATA.md](DATA.md); the data is not in this repo).

```bash
pip install -e ".[dev,deep]"
python -m pytest -q

# with data/bdslw60_clips_pose_hands.npz in place
python scripts/run_all.py --dry-run        # shows the machine and the job list
python scripts/run_all.py --with-tuning    # about 2 hours on a 4-thread laptop
```

The run can be stopped and restarted; finished jobs are skipped. Results go to
`results/<machine>/`, and `scripts/summarize.py` rebuilds `reports/`.

To reproduce the published numbers, open [`notebooks/reproduce.ipynb`](notebooks/reproduce.ipynb)
(Colab or local Jupyter). It checks the data file, runs the benchmark into a new
`results/repro-<machine>/` folder and compares the accuracy with the reference runs
(`scripts/compare_runs.py`): SVM, SCDT-NS and LOT-NS should match to 0.1 point, the neural
models within about 1.5.

Without the data, `configs/smoke_synthetic.yaml` runs the whole pipeline on a
synthetic dataset (marked as synthetic in every record; its numbers mean nothing
about BdSL).

Step-by-step guides for the two laptop setups: [`docs/RUN_ON_WINDOWS.md`](docs/RUN_ON_WINDOWS.md)
and [`docs/RUN_ON_UBUNTU_USB.md`](docs/RUN_ON_UBUNTU_USB.md) (measured energy needs Linux and `sudo`).

## Layout

```
src/greensign/   data loading, preprocessing, splits, models, energy meter, hardware info
configs/         one YAML per model, plus a synthetic smoke test
scripts/         run_all, tune, run_experiment, summarize, compare_runs, rapl_check, plots
results/         one JSON per run, per machine (archive_*: earlier rounds)
reports/         tables and plots
notebooks/       reproduce.ipynb, landmark extraction on Kaggle / Colab
tests/           unit and end-to-end tests, incl. equivalence with PyTransKit
```

## Known issues

- Signer U12's hands are detected in only ~31% of frames, and every model scores
  25-32% on them. Re-extracting at a lower detection threshold may help.
- Neural-model tuning is not stable across machines (60 vs 100 epochs depending on
  the CPU); the final runs use 60 epochs everywhere.
- The CO2 figures use CodeCarbon's offline value for Bangladesh (~0.69 kg/kWh) and
  should be checked against a published national figure.

## Status

An independent project; I am not affiliated with the dataset authors or the
PyTransKit authors. The open question is how transport-based methods would need to
be applied to this kind of data to compete with the SVM. If you work on transport
methods or sign language recognition and have ideas, please open an issue.

## Citing

If you use this benchmark, please cite the archived release:

> Haque, M. T. (2026). *GreenSign: an energy and accuracy benchmark for Bangla Sign
> Language recognition on CPU* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25705314

## License

Code: MIT, see [LICENSE](LICENSE). The BdSLW60 dataset (Rubaiyeat, Mahmud, Habib and
Hasan) is CC BY-NC-ND 4.0 and is not included; see [DATA.md](DATA.md).

I used an AI assistant (Claude) while writing parts of the code, tests and docs, and
the `xeon-2.10ghz-2t` and `xeon-2.30ghz-2t` runs were done in its cloud workspace. I reviewed the design
decisions and checked the results.
