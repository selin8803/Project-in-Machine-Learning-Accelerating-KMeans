# Project in Machine Learning
## Accelerating K-Means using CUDA

This project implements K-Means (Lloyd's algorithm) from scratch on the CPU and on the GPU with CUDA, then studies when GPU acceleration actually improves the complete algorithm, and later whether faster runs lead to better clustering within the same time budget.

The project has three cumulative stages:

| Stage | Question | Status |
|---|---|---|
| 1 | Where is Lloyd's algorithm slow, and does GPU acceleration speed up the *entire* run? | Done |
| 2 | Which GPU optimization improves end-to-end K-Means, and when does it fail to help? | Done |
| 3 | For the same runtime budget: one fast run, more restarts, or a better initialization? | Planned |

---

## Repository contents

| File | Description |
|---|---|
| `Stage1_Baseline.ipynb` | Stage 1 (Parts A + B), plus the Stage 2 **centroid-update** study at the end (sections S2.1–S2.6). |
| `Stage2_Tiling_CentroidReuse.ipynb` | Stage 2 **assignment** study: centroid tiling in shared memory. |
| `kmeans.cu` | CUDA source of the first GPU version (Stage 1, Part A). |
| `kmeans_gpu.cu` | CUDA source of the Stage 1 Part B implementation (the Stage 2 baseline). |
| `kmeans_gpu_tiled.cu`, `kmeans_gpu_tile{1,2,4,5,10}.cu` | Tiled assignment kernel, one file per centroid tile size. |
| `README.md` | This file. |

The notebooks write and compile their CUDA sources themselves (`%%writefile` + `nvcc`), so no separate build step is needed. The update study writes `kmeans_gpu_v2.cu`.

---

## How to run

1. Open a notebook in Google Colab: **File → Open notebook → GitHub** → this repository.
2. Select a GPU: **Runtime → Change runtime type → T4 GPU**.
3. Run it:
   - `Stage1_Baseline.ipynb`: **Runtime → Run all** (Stage 1 + the Stage 2 update study, about 30 minutes).
   - `Stage2_Tiling_CentroidReuse.ipynb`: select the cell **"Cell 42 – Check Git Status"** and use **Runtime → Run before** (about 10–15 minutes). The cells from Cell 42 on are Git commands, not experiments.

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

## Stage 2 summary

Stage 1 showed that on the GPU the assignment step takes ~91% of the time and the atomic centroid update ~5%.
Stage 2 optimized both, with the same data, the same seed-42 initial centers, tolerance and iteration limit for every comparison.

**Centroid update** (`Stage1_Baseline.ipynb`, S2.1–S2.6). Three update modes in `kmeans_gpu_v2.cu`: Stage 1 global atomics (baseline), a two-pass reduction (per-block partial sums in shared memory + a cross-block pass), and privatized atomics (shared-memory sums + one atomic per block and element).

| N = 60,000, K = 10 | Update per iteration | vs. atomics |
|---|---|---|
| Global atomics (Stage 1) | 1.29 ms | 1.00× |
| Two-pass reduction | 1.74 ms | 0.74× |
| Privatized atomics | 1.70 ms | 0.76× |

- Both reductions are slower on the update for every N and K tested (about 0.26× at N = 5,000 and 0.3× at K = 50); end-to-end time changes stay within run-to-run noise (±6%), because the update is ~5% of runtime.
- The atomic update time is almost flat in K (1.24 ms at K = 2 vs 1.50 ms at K = 50): atomics on 7,840 *different* addresses are cheap on the T4. Atomics on a *single* address are not: 32 µs vs 7 µs for a block reduction (Nsight Compute).
- Nsight Compute: the shared-memory pass reaches only 48.7% occupancy (31.7 KB of shared memory per block, 2 blocks per SM) and reads ~25% more DRAM data than the atomic kernel. Reading X once already costs ≥ 0.59 ms at peak bandwidth, so even an ideal update could gain at most ~2× on 5% of the runtime.

**Assignment** (`Stage2_Tiling_CentroidReuse.ipynb`). Centroids are loaded into shared memory in tiles of `TILE_K` centers; each thread then computes its distances from shared memory.

| Assignment speedup vs. baseline | N = 1,000 | 5,000 | 20,000 | 60,000 |
|---|---|---|---|---|
| TILE_K = 2 | 1.01× | 1.00× | 1.03× | 1.07× |
| TILE_K = 4 | 0.96× | 0.88× | 0.93× | 0.93× |

- All tiled variants reproduce the baseline exactly (0 label mismatches, identical iterations, inertia relative difference ≤ 3.4e-9).
- The gain is at most 7%: in the baseline, all threads of a warp already read the same centroid value at once (a cached broadcast), so centroid reuse saves little, while the main cost, each thread reading its own row of X (uncoalesced), is unchanged.

**Conclusion.** Neither optimization gives a substantial end-to-end speedup on the T4. The update is too small a share of the runtime and is already handled efficiently by global atomics; the assignment is limited by uncoalesced reads of X, which centroid tiling does not change. A larger gain would need a different data layout or a matrix-product formulation of the distances (not tested). Full analyses: S2.2–S2.6 in `Stage1_Baseline.ipynb` and Cell 41b in `Stage2_Tiling_CentroidReuse.ipynb`.

---

## Team and contributions

| Stage | selin8803 | rashaod |
|---|---|---|
| 1 | Part A: CPU K-Means baseline, correctness tests, first CUDA version | Part B: CUDA K-Means with data resident on the GPU, CUDA-event timing breakdown, N/K scaling, failure case, fair CPU baseline |
| 2 | Centroid tiling / reuse in the assignment kernel | Two-pass reduction and privatized atomics in the centroid update, ablation, Nsight Compute profiling |

Details are in the Git history and pull requests of this repository.
