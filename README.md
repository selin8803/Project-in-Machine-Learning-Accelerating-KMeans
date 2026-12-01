# Project in Machine Learning
## Accelerating K-Means using CUDA

This project implements K-Means (Lloyd's algorithm) from scratch on the CPU and on the GPU with CUDA, then studies when GPU acceleration actually improves the complete algorithm, and later whether faster runs lead to better clustering within the same time budget.

The project has three cumulative stages:

| Stage | Question | Status |
|---|---|---|
| 1 | Where is Lloyd's algorithm slow, and does GPU acceleration speed up the *entire* run? | Done |
| 2 | Which GPU optimization improves end-to-end K-Means, and when does it fail to help? | Planned |
| 3 | For the same runtime budget: one fast run, more restarts, or a better initialization? | Planned |

---

## Repository contents

| File | Description |
|---|---|
| `Stage1_Baseline.ipynb` | Stage 1 notebook. Reproduces all Stage 1 tables and figures. |
| `kmeans.cu` | CUDA source of the first GPU version (Part A). The notebook also writes it with `%%writefile`. |
| `README.md` | This file. |

The notebook writes and compiles its CUDA sources itself (`kmeans.cu` for Part A, `kmeans_gpu.cu` for Part B), so no separate build step is needed.

---

## How to run

1. Open `Stage1_Baseline.ipynb` in Google Colab: **File → Open notebook → GitHub** → this repository.
2. Select a GPU: **Runtime → Change runtime type → T4 GPU**.
3. Run everything: **Runtime → Run all**. A full run takes about 10–15 minutes.

Run the cells **in order** (Run all). The CUDA libraries are compiled by earlier cells, so running a later cell on its own fails with "cannot open shared object file".

Fashion-MNIST is downloaded automatically through `torchvision`.

---

## Environment used for the reported results

| Component | Version |
|---|---|
| GPU | NVIDIA Tesla T4 (compute capability 7.5, 15 GB) |
| CUDA | 13.0 (nvcc V13.0.88), driver 580.82.07 |
| Python | 3.13.16 |
| NumPy | 2.4.6 |
| CPU threads available | 2 (Google Colab) |
| Precision | float32 for data, centers and distances; inertia summed in float64 on the GPU |

---

## Data and experimental settings

- **Dataset:** official Fashion-MNIST split — 60,000 training images, 10,000 test images. Each 28×28 image is flattened to a 784-dimensional vector and scaled to [0, 1].
- **Stage 1 uses the training split only.** Subsets of size N are the first N training images, so they are reproducible. The test split is reserved for the final evaluation in Stage 3.
- **Labels are not used** for fitting, initialization or any decision.
- **Settings:** K = 10 (K = 5, 20, 50 in the K-scaling experiment), `max_iter = 100`, `tol = 1e-4` on the Frobenius norm of the center shift.
- **Seeds:** 42 for all experiments; 123 as the second initialization in the correctness tests.
- **Identical starts:** CPU and GPU runs always start from the same precomputed centers, with the same empty-cluster policy (an empty cluster keeps its previous center) and the same tie rule (lowest cluster index wins).
- **Final assignments and inertia** are recomputed for the returned centers after the last update.

### Timing policy

- One warm-up run, then 5 timed trials (3 trials in the scaling experiments); we report mean ± standard deviation.
- GPU phases are timed with **CUDA events**, because kernel launches are asynchronous.
- **End-to-end GPU time** includes memory allocation, the host→device copy of the data, all iterations and copying the results back. The one-time data copy is also reported separately.
- CPU and GPU are also compared **per iteration**, because different settings converge in different numbers of iterations.

---

## Stage 1 summary

The notebook has two parts:

- **Part A:** NumPy CPU baseline, correctness tests, and a first CUDA version (assignment kernel + `atomicAdd` centroid update), called from Python through `ctypes`.
- **Part B:** a full CUDA implementation in which the data is copied to the GPU **once** and the whole Lloyd loop runs on the GPU, with per-phase CUDA-event timing, scaling in N and K, a failure case and the bottleneck analysis.

**Key results (Part B, K = 10):**

| N | CPU (s) | GPU (s) | Iterations | Speedup |
|---|---|---|---|---|
| 5,000 | 0.350 ± 0.008 | 0.060 ± 0.011 | 22 | 5.8× |
| 10,000 | 4.104 ± 1.919 | 0.366 ± 0.028 | 85 | 11.2× |

- **Correctness:** from identical centers, CPU and GPU give 0 label mismatches, the same number of iterations, and inertia equal up to ~1e-7 relative difference.
- **Fair baseline:** the original CPU update used `np.add.at`, which took ~90% of CPU time and inflated the speedup to 42–51×. It was replaced by an equivalent one-hot matrix product with identical results.
- **Failure case:** the GPU is slower than the CPU for N ≤ 200 and breaks even around N = 500, because fixed GPU overheads do not shrink with N.
- **Bottleneck:** assignment takes ~88–92% of GPU time; the atomic centroid update ~5–6%; data transfers are small because the data is copied once.
- **Implication for Stage 2:** tiling / centroid reuse targets the dominant assignment step; a two-pass reduction targets the update and can save at most ~6% end-to-end at K = 10.

Full analysis: section **B9** at the end of `Stage1_Baseline.ipynb`.

---

## Team and contributions

Contributions of each team member are documented in the Git history and pull requests of this repository.
