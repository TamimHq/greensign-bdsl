# Data: BdSLW60

This repository contains **code and results only**. It does not contain, and must not
be used to redistribute, the BdSLW60 videos or anything extracted from them.

**Dataset.** BdSLW60: a word-level Bangla Sign Language dataset (60 words, 18 signers),
by Husne Ara Rubaiyeat, Hasan Mahmud, Ahsan Habib and Md. Kamrul Hasan. The experiments use the pre-cut clips release:

- Clips (used here): https://www.kaggle.com/datasets/hasaniut/bdslw60videoclips
- Full videos: https://www.kaggle.com/datasets/hasaniut/bdslw60
- Paper: Rubaiyeat, Mahmud, Habib & Hasan, *BdSLW60: A Word-Level Bangla Sign Language Dataset*,
  Multimedia Tools and Applications (2025), https://doi.org/10.1007/s11042-025-20792-4
  (preprint: https://arxiv.org/abs/2402.08635)

**License.** Both Kaggle releases are licensed **CC BY-NC-ND 4.0** (attribution,
non-commercial, no derivatives). Therefore:

- Download the clips yourself from Kaggle and accept their terms.
- The MediaPipe landmark file this code builds (`data/bdslw60_clips_pose_hands.npz`)
  is a derivative of the videos. It is not included and should not be shared;
  regenerate it with `notebooks/phase1_kaggle_clips.ipynb`.
- Trained model weights are not published for the same reason.
- `results/` holds aggregate metrics only (accuracy, energy, timing). Per-clip quality
  statistics (`reports/quality.json`) are excluded; `scripts/data_report.py` rebuilds them.
- This work is non-commercial research. Cite the dataset paper when you use it.

The MIT license in `LICENSE` covers this repository's own code only.
