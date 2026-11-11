# BdSLW60 results
Fixed test signers U2, U4, U13, U17: mean ± std over 3 seeds. 5-fold rotation: mean ± std across folds (every signer tested once, seed 0). Deep models: fixed 60-epoch cosine recipe. CPU-s = process CPU time summed over threads. Energy method: rapl = measured, cpu_time = CPU-s x rated W per thread, codecarbon = CodeCarbon estimate.

## epyc-7b12-8t

CPU: AMD EPYC 7B12; threads: 2.

| Model | Protocol | Accuracy | Macro-F1 | Train energy (Wh) | Method | Train CPU-s | Train wall-s | Inference (mWh / 1k) | ms / clip | Size (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transformer | unseen signers | 84.0% ± 0.4% | 0.833 | 0.265 | cpu_time | 508.7 | 254.2 | 0.085 | 0.088 | 0.36 |
| SVM | unseen signers | 71.2% ± 0.0% | 0.703 | 0.002 | cpu_time | 3.7 | 3.7 | 1.739 | 3.323 | 37.16 |
| Bi-LSTM | unseen signers | 67.1% ± 1.2% | 0.660 | 0.300 | cpu_time | 575.6 | 287.4 | 0.193 | 0.191 | 1.03 |
| SCDT-NS | unseen signers | 65.0% ± 0.0% | 0.640 | 0.023 | cpu_time | 44.7 | 24.6 | 2.603 | 2.793 | 120.96 |
| LOT-NS | unseen signers | 57.6% ± 0.2% | 0.558 | 0.016 | cpu_time | 30.2 | 15.6 | 2.348 | 2.327 | 206.34 |
| SVM | unseen signers, 5-fold rotation | 73.2% ± 8.5% | 0.727 | 0.002 | cpu_time | 4.2 | 4.2 | 1.967 | 3.761 | 39.00 |
| SCDT-NS | unseen signers, 5-fold rotation | 67.8% ± 8.1% | 0.663 | 0.025 | cpu_time | 47.2 | 26.0 | 2.855 | 3.026 | 135.48 |
| LOT-NS | unseen signers, 5-fold rotation | 61.4% ± 7.0% | 0.594 | 0.016 | cpu_time | 31.6 | 16.4 | 2.431 | 2.404 | 214.46 |
| Transformer | held-out recordings | 83.1% ± 2.1% | 0.820 | 0.284 | cpu_time | 546.1 | 273.0 | 0.092 | 0.095 | 0.36 |
| Bi-LSTM | held-out recordings | 68.9% ± 1.9% | 0.666 | 0.322 | cpu_time | 619.0 | 309.2 | 0.200 | 0.198 | 1.03 |
| SVM | held-out recordings | 67.9% ± 1.6% | 0.667 | 0.002 | cpu_time | 4.2 | 4.2 | 1.985 | 3.797 | 39.22 |
| SCDT-NS | held-out recordings | 58.4% ± 1.5% | 0.546 | 0.026 | cpu_time | 49.0 | 26.9 | 2.975 | 3.147 | 152.06 |
| LOT-NS | held-out recordings | 50.2% ± 3.0% | 0.480 | 0.018 | cpu_time | 34.1 | 17.7 | 2.383 | 2.361 | 214.62 |

## i3-1115g4-4t

CPU: 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz; threads: 2.

| Model | Protocol | Accuracy | Macro-F1 | Train energy (Wh) | Method | Train CPU-s | Train wall-s | Inference (mWh / 1k) | ms / clip | Size (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transformer | unseen signers | 83.9% ± 0.0% | 0.831 | 0.594 | cpu_time | 570.1 | 287.0 | 0.310 | 0.150 | 0.36 |
| SVM | unseen signers | 71.2% ± 0.0% | 0.703 | 0.003 | cpu_time | 3.3 | 3.3 | 2.923 | 2.814 | 37.15 |
| Bi-LSTM | unseen signers | 68.0% ± 1.2% | 0.669 | 0.630 | cpu_time | 604.4 | 303.8 | 0.355 | 0.172 | 1.03 |
| SCDT-NS | unseen signers | 65.0% ± 0.0% | 0.640 | 0.043 | cpu_time | 40.9 | 27.5 | 7.890 | 5.555 | 120.96 |
| LOT-NS | unseen signers | 57.6% ± 0.2% | 0.558 | 0.020 | cpu_time | 18.8 | 12.0 | 4.887 | 3.138 | 206.34 |
| SVM | unseen signers, 5-fold rotation | 73.2% ± 8.5% | 0.727 | 0.004 | cpu_time | 3.8 | 3.8 | 3.125 | 3.004 | 39.00 |
| SCDT-NS | unseen signers, 5-fold rotation | 67.8% ± 8.1% | 0.663 | 0.046 | cpu_time | 44.1 | 29.3 | 8.028 | 5.623 | 135.48 |
| LOT-NS | unseen signers, 5-fold rotation | 61.4% ± 7.0% | 0.594 | 0.020 | cpu_time | 19.1 | 12.3 | 4.803 | 3.092 | 214.46 |
| Transformer | held-out recordings | 83.0% ± 1.9% | 0.817 | 0.615 | cpu_time | 590.5 | 297.2 | 0.306 | 0.149 | 0.36 |
| Bi-LSTM | held-out recordings | 69.5% ± 0.8% | 0.679 | 0.644 | cpu_time | 617.9 | 311.0 | 0.352 | 0.171 | 1.03 |
| SVM | held-out recordings | 67.9% ± 1.6% | 0.667 | 0.004 | cpu_time | 3.5 | 3.6 | 3.063 | 2.938 | 39.22 |
| SCDT-NS | held-out recordings | 58.4% ± 1.5% | 0.546 | 0.046 | cpu_time | 43.7 | 29.1 | 7.957 | 5.584 | 152.06 |
| LOT-NS | held-out recordings | 50.2% ± 3.0% | 0.480 | 0.021 | cpu_time | 20.0 | 12.7 | 4.784 | 3.102 | 214.62 |

## i3-1115g4-ubuntu

CPU: 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz; threads: 2.

| Model | Protocol | Accuracy | Macro-F1 | Train energy (Wh) | Method | Train CPU-s | Train wall-s | Inference (mWh / 1k) | ms / clip | Size (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transformer | unseen signers | 84.2% ± 0.1% | 0.835 | 0.833 | rapl | 406.2 | 202.7 | 0.424 | 0.099 | 0.36 |
| Transformer | unseen signers (50% data) | 80.7% ± 0.5% | 0.799 | 0.423 | rapl | 204.4 | 102.1 | 0.431 | 0.099 | 0.36 |
| Transformer | unseen signers (25% data) | 76.6% ± 1.3% | 0.758 | 0.210 | rapl | 103.0 | 51.5 | 0.430 | 0.099 | 0.36 |
| SVM | unseen signers | 71.2% ± 0.0% | 0.703 | 0.012 | rapl | 3.5 | 3.5 | 7.777 | 2.574 | 37.15 |
| SVM | unseen signers (50% data) | 69.0% ± 1.0% | 0.681 | 0.004 | rapl | 1.3 | 1.2 | 4.793 | 1.662 | 22.78 |
| Bi-LSTM | unseen signers | 66.9% ± 1.0% | 0.658 | 1.038 | rapl | 492.6 | 245.6 | 0.656 | 0.163 | 1.03 |
| Transformer | unseen signers (10% data) | 65.6% ± 1.0% | 0.644 | 0.086 | rapl | 40.7 | 20.5 | 0.418 | 0.096 | 0.36 |
| SVM | unseen signers (25% data) | 65.4% ± 0.8% | 0.644 | 0.001 | rapl | 0.5 | 0.5 | 2.698 | 0.932 | 12.86 |
| SCDT-NS | unseen signers | 65.0% ± 0.0% | 0.640 | 0.094 | rapl | 38.1 | 21.2 | 14.776 | 3.538 | 120.96 |
| Bi-LSTM | unseen signers (50% data) | 64.3% ± 0.3% | 0.632 | 0.532 | rapl | 255.7 | 127.5 | 0.669 | 0.170 | 1.03 |
| SCDT-NS | unseen signers (max 20 dims) | 63.4% ± 0.0% | 0.634 | 0.086 | rapl | 35.3 | 19.8 | 12.210 | 3.003 | 69.12 |
| LOT-NS | unseen signers (max 20 dims) | 60.1% ± 0.3% | 0.597 | 0.043 | rapl | 18.8 | 9.9 | 7.332 | 1.720 | 34.77 |
| SCDT-NS | unseen signers (50% data) | 59.7% ± 1.2% | 0.587 | 0.025 | rapl | 9.5 | 5.8 | 14.825 | 3.590 | 69.12 |
| Bi-LSTM | unseen signers (25% data) | 58.1% ± 1.7% | 0.569 | 0.264 | rapl | 128.8 | 64.3 | 0.651 | 0.169 | 1.03 |
| SVM | unseen signers (10% data) | 57.7% ± 0.4% | 0.568 | 0.000 | rapl | 0.1 | 0.1 | 0.972 | 0.309 | 5.48 |
| LOT-NS | unseen signers | 57.6% ± 0.2% | 0.558 | 0.042 | rapl | 18.8 | 9.9 | 9.206 | 2.377 | 206.34 |
| LOT-NS | unseen signers (50% data) | 55.7% ± 0.4% | 0.543 | 0.028 | rapl | 12.6 | 6.5 | 7.911 | 1.888 | 103.71 |
| LOT-NS | unseen signers (max 10 dims) | 55.6% ± 0.5% | 0.549 | 0.042 | rapl | 19.1 | 10.0 | 6.974 | 1.710 | 17.41 |
| LOT-NS | unseen signers (25% data) | 52.1% ± 0.6% | 0.505 | 0.021 | rapl | 9.6 | 4.8 | 7.554 | 1.730 | 52.04 |
| SCDT-NS | unseen signers (max 10 dims) | 52.1% ± 0.0% | 0.516 | 0.088 | rapl | 36.1 | 20.1 | 12.868 | 3.229 | 34.56 |
| SCDT-NS | unseen signers (25% data) | 51.6% ± 1.4% | 0.504 | 0.008 | rapl | 3.1 | 2.1 | 14.254 | 3.563 | 38.02 |
| LOT-NS | unseen signers (max 5 dims) | 48.0% ± 0.1% | 0.463 | 0.043 | rapl | 19.0 | 10.0 | 7.018 | 1.705 | 8.74 |
| Bi-LSTM | unseen signers (10% data) | 45.7% ± 0.4% | 0.442 | 0.111 | rapl | 51.6 | 25.8 | 0.667 | 0.167 | 1.03 |
| LOT-NS | unseen signers (10% data) | 45.5% ± 1.0% | 0.434 | 0.008 | rapl | 3.8 | 1.8 | 6.734 | 1.666 | 20.86 |
| SCDT-NS | unseen signers (max 5 dims) | 44.8% ± 0.0% | 0.427 | 0.095 | rapl | 38.7 | 21.6 | 12.278 | 3.120 | 17.28 |
| SCDT-NS | unseen signers (10% data) | 43.7% ± 1.8% | 0.420 | 0.002 | rapl | 1.0 | 0.7 | 14.326 | 3.622 | 24.19 |
| SVM | unseen signers, 5-fold rotation | 73.2% ± 8.5% | 0.727 | 0.013 | rapl | 3.8 | 3.8 | 8.261 | 2.843 | 39.00 |
| SCDT-NS | unseen signers, 5-fold rotation | 67.8% ± 8.1% | 0.663 | 0.094 | rapl | 37.8 | 21.0 | 14.301 | 3.429 | 135.48 |
| LOT-NS | unseen signers, 5-fold rotation | 61.4% ± 7.0% | 0.594 | 0.047 | rapl | 19.3 | 10.2 | 9.489 | 2.333 | 214.46 |
| Transformer | held-out recordings | 83.1% ± 2.0% | 0.821 | 0.845 | rapl | 415.9 | 207.5 | 0.400 | 0.093 | 0.36 |
| Bi-LSTM | held-out recordings | 69.2% ± 2.5% | 0.669 | 1.056 | rapl | 506.0 | 252.3 | 0.579 | 0.150 | 1.03 |
| SVM | held-out recordings | 67.9% ± 1.6% | 0.667 | 0.012 | rapl | 3.8 | 3.8 | 8.108 | 2.720 | 39.22 |
| SCDT-NS | held-out recordings | 58.4% ± 1.5% | 0.546 | 0.095 | rapl | 38.6 | 21.5 | 13.966 | 3.327 | 152.06 |
| LOT-NS | held-out recordings | 50.2% ± 3.0% | 0.480 | 0.047 | rapl | 20.4 | 10.7 | 9.379 | 2.323 | 214.62 |

## xeon-2.10ghz-2t

CPU: Intel(R) Xeon(R) Processor @ 2.10GHz; threads: 2.

| Model | Protocol | Accuracy | Macro-F1 | Train energy (Wh) | Method | Train CPU-s | Train wall-s | Inference (mWh / 1k) | ms / clip | Size (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transformer | unseen signers | 84.2% ± 0.1% | 0.835 | 1.460 | codecarbon | 580.0 | 294.8 | 0.469 | 0.100 | 0.36 |
| SVM | unseen signers | 71.2% ± 0.0% | 0.703 | 0.020 | codecarbon | 5.2 | 5.3 | 14.189 | 3.662 | 37.15 |
| Bi-LSTM | unseen signers | 66.9% ± 1.0% | 0.658 | 1.614 | codecarbon | 641.5 | 325.8 | 0.915 | 0.190 | 1.03 |
| SCDT-NS | unseen signers (max 30 dims) | 65.7% ± 0.0% | 0.649 | 0.097 | codecarbon | 33.8 | 21.3 | 18.114 | 3.923 | 103.68 |
| SCDT-NS | unseen signers | 65.0% ± 0.0% | 0.640 | 0.121 | codecarbon | 43.8 | 26.2 | 25.383 | 5.367 | 120.96 |
| LOT-NS | unseen signers | 57.6% ± 0.2% | 0.558 | 0.096 | codecarbon | 36.6 | 20.0 | 14.009 | 2.885 | 206.34 |
| SVM | unseen signers, 5-fold rotation | 73.2% ± 8.5% | 0.727 | 0.022 | codecarbon | 5.7 | 5.7 | 14.744 | 3.797 | 39.00 |
| SCDT-NS | unseen signers, 5-fold rotation | 67.8% ± 8.1% | 0.663 | 0.139 | codecarbon | 50.0 | 30.1 | 25.647 | 5.466 | 135.48 |
| LOT-NS | unseen signers, 5-fold rotation | 61.4% ± 7.0% | 0.594 | 0.105 | codecarbon | 39.7 | 22.0 | 16.468 | 3.382 | 214.46 |
| Transformer | held-out recordings | 83.1% ± 2.0% | 0.821 | 1.595 | codecarbon | 634.6 | 321.9 | 0.514 | 0.108 | 0.36 |
| Bi-LSTM | held-out recordings | 68.7% ± 1.9% | 0.667 | 1.630 | codecarbon | 648.1 | 328.9 | 0.997 | 0.208 | 1.03 |
| SVM | held-out recordings | 67.9% ± 1.6% | 0.667 | 0.023 | codecarbon | 5.8 | 5.8 | 13.779 | 3.562 | 39.22 |
| SCDT-NS | held-out recordings | 58.4% ± 1.5% | 0.546 | 0.136 | codecarbon | 48.9 | 29.5 | 24.698 | 5.225 | 152.06 |
| LOT-NS | held-out recordings | 50.2% ± 3.0% | 0.480 | 0.120 | codecarbon | 44.6 | 25.6 | 14.906 | 3.061 | 214.62 |

## xeon-2.30ghz-2t

CPU: Intel(R) Xeon(R) Processor @ 2.30GHz; threads: 2.

| Model | Protocol | Accuracy | Macro-F1 | Train energy (Wh) | Method | Train CPU-s | Train wall-s | Inference (mWh / 1k) | ms / clip | Size (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transformer | unseen signers | 84.2% ± 0.1% | 0.835 | 0.930 | codecarbon | 370.9 | 186.7 | 0.303 | 0.064 | 0.36 |
| Transformer | unseen signers (50% data) | 80.7% ± 0.5% | 0.799 | 0.463 | codecarbon | 184.7 | 93.1 | 0.327 | 0.069 | 0.36 |
| Transformer | unseen signers (25% data) | 76.6% ± 1.3% | 0.758 | 0.222 | codecarbon | 88.6 | 44.7 | 0.317 | 0.067 | 0.36 |
| SVM | unseen signers | 71.2% ± 0.0% | 0.703 | 0.012 | codecarbon | 3.1 | 3.1 | 7.886 | 2.029 | 37.15 |
| SVM | unseen signers (50% data) | 69.0% ± 1.0% | 0.681 | 0.005 | codecarbon | 1.4 | 1.4 | 5.227 | 1.345 | 22.78 |
| Bi-LSTM | unseen signers | 66.9% ± 1.0% | 0.658 | 1.100 | codecarbon | 438.7 | 220.9 | 0.754 | 0.155 | 1.03 |
| Transformer | unseen signers (10% data) | 65.6% ± 1.0% | 0.644 | 0.088 | codecarbon | 35.2 | 17.8 | 0.300 | 0.063 | 0.36 |
| SVM | unseen signers (25% data) | 65.4% ± 0.8% | 0.644 | 0.002 | codecarbon | 0.5 | 0.5 | 3.119 | 0.807 | 12.86 |
| SCDT-NS | unseen signers | 65.0% ± 0.0% | 0.640 | 0.099 | codecarbon | 36.4 | 21.1 | 19.372 | 4.051 | 120.96 |
| Bi-LSTM | unseen signers (50% data) | 64.3% ± 0.3% | 0.632 | 0.513 | codecarbon | 204.6 | 103.1 | 0.653 | 0.134 | 1.03 |
| SCDT-NS | unseen signers (max 20 dims) | 63.4% ± 0.0% | 0.634 | 0.082 | codecarbon | 29.9 | 17.7 | 17.572 | 3.672 | 69.12 |
| LOT-NS | unseen signers (max 20 dims) | 60.1% ± 0.3% | 0.597 | 0.069 | codecarbon | 26.7 | 14.3 | 6.944 | 1.424 | 34.77 |
| SCDT-NS | unseen signers (50% data) | 59.7% ± 1.2% | 0.587 | 0.042 | codecarbon | 15.4 | 9.0 | 19.557 | 4.078 | 69.12 |
| Bi-LSTM | unseen signers (25% data) | 58.3% ± 2.1% | 0.572 | 0.259 | codecarbon | 103.1 | 52.0 | 0.663 | 0.137 | 1.03 |
| SVM | unseen signers (10% data) | 57.7% ± 0.4% | 0.568 | 0.001 | codecarbon | 0.2 | 0.2 | 1.459 | 0.376 | 5.48 |
| LOT-NS | unseen signers | 57.6% ± 0.2% | 0.558 | 0.068 | codecarbon | 26.4 | 14.1 | 10.117 | 2.061 | 206.34 |
| LOT-NS | unseen signers (50% data) | 55.7% ± 0.4% | 0.543 | 0.040 | codecarbon | 15.6 | 8.3 | 7.365 | 1.505 | 103.71 |
| LOT-NS | unseen signers (max 10 dims) | 55.6% ± 0.5% | 0.549 | 0.060 | codecarbon | 23.3 | 12.4 | 5.877 | 1.206 | 17.41 |
| LOT-NS | unseen signers (25% data) | 52.1% ± 0.6% | 0.505 | 0.029 | codecarbon | 11.3 | 6.0 | 7.118 | 1.460 | 52.04 |
| SCDT-NS | unseen signers (max 10 dims) | 52.1% ± 0.0% | 0.516 | 0.091 | codecarbon | 33.4 | 19.4 | 14.365 | 3.021 | 34.56 |
| SCDT-NS | unseen signers (25% data) | 51.6% ± 1.4% | 0.504 | 0.013 | codecarbon | 4.7 | 3.0 | 20.519 | 4.279 | 38.02 |
| LOT-NS | unseen signers (max 5 dims) | 48.0% ± 0.1% | 0.463 | 0.073 | codecarbon | 28.1 | 15.0 | 7.085 | 1.453 | 8.74 |
| Bi-LSTM | unseen signers (10% data) | 45.7% ± 0.4% | 0.442 | 0.127 | codecarbon | 46.4 | 27.4 | 0.703 | 0.144 | 1.03 |
| LOT-NS | unseen signers (10% data) | 45.5% ± 1.0% | 0.434 | 0.011 | codecarbon | 4.1 | 2.2 | 6.522 | 1.337 | 20.86 |
| SCDT-NS | unseen signers (max 5 dims) | 44.8% ± 0.0% | 0.427 | 0.094 | codecarbon | 34.8 | 19.9 | 12.845 | 2.704 | 17.28 |
| SCDT-NS | unseen signers (10% data) | 43.7% ± 1.8% | 0.420 | 0.004 | codecarbon | 1.3 | 0.9 | 20.985 | 4.367 | 24.19 |

## Across machines (unseen signers)

| Model | epyc-7b12-8t: acc / CPU-s / Wh | i3-1115g4-4t: acc / CPU-s / Wh | i3-1115g4-ubuntu: acc / CPU-s / Wh | xeon-2.10ghz-2t: acc / CPU-s / Wh | xeon-2.30ghz-2t: acc / CPU-s / Wh |
| --- | --- | --- | --- | --- | --- |
| SVM | 71.2% / 4 / 0.002 (cpu_time) | 71.2% / 3 / 0.003 (cpu_time) | 71.2% / 4 / 0.012 (rapl) | 71.2% / 5 / 0.020 (codecarbon) | 71.2% / 3 / 0.012 (codecarbon) |
| Bi-LSTM | 67.1% / 576 / 0.300 (cpu_time) | 68.0% / 604 / 0.630 (cpu_time) | 66.9% / 493 / 1.038 (rapl) | 66.9% / 642 / 1.614 (codecarbon) | 66.9% / 439 / 1.100 (codecarbon) |
| Transformer | 84.0% / 509 / 0.265 (cpu_time) | 83.9% / 570 / 0.594 (cpu_time) | 84.2% / 406 / 0.833 (rapl) | 84.2% / 580 / 1.460 (codecarbon) | 84.2% / 371 / 0.930 (codecarbon) |
| SCDT-NS | 65.0% / 45 / 0.023 (cpu_time) | 65.0% / 41 / 0.043 (cpu_time) | 65.0% / 38 / 0.094 (rapl) | 65.0% / 44 / 0.121 (codecarbon) | 65.0% / 36 / 0.099 (codecarbon) |
| LOT-NS | 57.6% / 30 / 0.016 (cpu_time) | 57.6% / 19 / 0.020 (cpu_time) | 57.6% / 19 / 0.042 (rapl) | 57.6% / 37 / 0.096 (codecarbon) | 57.6% / 26 / 0.068 (codecarbon) |
