// kmeans_gpu.cu  -  Stage 1: full CUDA K-Means (Lloyd)
//
// Design: the dataset X is copied to the GPU ONCE (kmeans_init) and stays there.
// The whole Lloyd loop then runs on the GPU; per iteration only ONE float
// (the centroid shift) is copied back to the CPU for the convergence check.
// Every phase is timed with CUDA events.
//
// Policies (identical to the CPU baseline):
//   * tie rule     : strict '<'  -> lowest cluster index wins (same as np.argmin)
//   * empty cluster: keeps its previous centroid
//   * stopping     : ||C_new - C_old||_F < tol   or   max_iter reached
//   * after the last update, assignments + inertia are recomputed for the
//     returned centroids (not taken from the previous iteration)

#include <cuda_runtime.h>
#include <math.h>

// ---------------------------------------------------------------- kernels


// Tiling configuration
#define TILE_K 10
#define MAX_D 784

// Tiled assignment kernel using shared memory
__global__ void assign_kernel(const float* X, const float* C, int* labels,
                              float* min_dist, int N, int K, int D) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Current implementation supports D <= 784
    if (D > MAX_D) return;

    // Shared memory stores one tile of centroids
    __shared__ float shared_centroids[TILE_K][MAX_D];

    bool valid_point = (i < N);

    float best = INFINITY;
    int best_k = 0;

    // Process all centroids in tiles
    for (int tile_start = 0; tile_start < K; tile_start += TILE_K) {

        int remaining = K - tile_start;
        int tile_count = (remaining < TILE_K) ? remaining : TILE_K;

        int total_elements = tile_count * D;

        // Cooperatively load centroid values into shared memory
        for (int idx = threadIdx.x;
             idx < total_elements;
             idx += blockDim.x) {

            int local_k = idx / D;
            int j = idx % D;

            shared_centroids[local_k][j] =
                C[(size_t)(tile_start + local_k) * D + j];
        }

        // Wait until the entire tile is loaded
        __syncthreads();

        if (valid_point) {

            const float* x = X + (size_t)i * D;

            // Calculate distances to the centroids in this tile
            for (int local_k = 0; local_k < tile_count; local_k++) {

                float d = 0.0f;

                for (int j = 0; j < D; j++) {
                    float diff = x[j] - shared_centroids[local_k][j];
                    d += diff * diff;
                }

                int global_k = tile_start + local_k;

                // Preserve the original strict tie-breaking rule
                if (d < best) {
                    best = d;
                    best_k = global_k;
                }
            }
        }

        // Ensure all threads finish using the current tile
        __syncthreads();
    }

    if (valid_point) {
        labels[i] = best_k;

        if (min_dist != nullptr) {
            min_dist[i] = best;
        }
    }
}

// One thread per (point, feature): add X[i][j] into sums[label][j].
// Simple baseline reduction with atomics (Stage 2 will optimize this).
__global__ void accumulate_kernel(const float* X, const int* labels,
                                  float* sums, int* counts, int N, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * D) return;
    int i = (int)(idx / D);
    int j = (int)(idx % D);
    int k = labels[i];
    atomicAdd(&sums[(size_t)k * D + j], X[idx]);
    if (j == 0) atomicAdd(&counts[k], 1);
}

// One thread per (cluster, feature): new mean, or keep old centroid if empty.
// Also accumulates the squared centroid shift for the convergence test.
__global__ void update_kernel(const float* sums, const int* counts,
                              float* C, float* shift_sq, int K, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * D) return;
    int k = idx / D;
    float old_v = C[idx];
    float new_v = (counts[k] > 0) ? sums[idx] / (float)counts[k] : old_v;
    C[idx] = new_v;
    float diff = new_v - old_v;
    atomicAdd(shift_sq, diff * diff);
}

// Sum of the per-point squared distances (double for accuracy).
__global__ void inertia_kernel(const float* min_dist, double* inertia, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    atomicAdd(inertia, (double)min_dist[i]);
}

// ---------------------------------------------------------------- state

static float  *d_X = nullptr, *d_C = nullptr, *d_sums = nullptr,
              *d_min = nullptr, *d_shift = nullptr;
static int    *d_labels = nullptr, *d_counts = nullptr;
static double *d_inertia = nullptr;
static int g_N = 0, g_D = 0, g_K = 0;

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) return (int)e; } while (0)

extern "C" int kmeans_free() {
    cudaFree(d_X); cudaFree(d_C); cudaFree(d_sums); cudaFree(d_min);
    cudaFree(d_shift); cudaFree(d_labels); cudaFree(d_counts); cudaFree(d_inertia);
    d_X = d_C = d_sums = d_min = d_shift = nullptr;
    d_labels = d_counts = nullptr; d_inertia = nullptr;
    g_N = g_D = g_K = 0;
    return 0;
}

// Allocate GPU buffers and copy X once.  h2d_ms <- time of the X transfer.
extern "C" int kmeans_init(const float* h_X, int N, int D, int K, float* h2d_ms) {
    kmeans_free();
    g_N = N; g_D = D; g_K = K;
    size_t xb = (size_t)N * D * sizeof(float), cb = (size_t)K * D * sizeof(float);
    CK(cudaMalloc(&d_X, xb));        CK(cudaMalloc(&d_C, cb));
    CK(cudaMalloc(&d_sums, cb));     CK(cudaMalloc(&d_min, (size_t)N * sizeof(float)));
    CK(cudaMalloc(&d_shift, sizeof(float)));
    CK(cudaMalloc(&d_labels, (size_t)N * sizeof(int)));
    CK(cudaMalloc(&d_counts, (size_t)K * sizeof(int)));
    CK(cudaMalloc(&d_inertia, sizeof(double)));

    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    CK(cudaMemcpy(d_X, h_X, xb, cudaMemcpyHostToDevice));
    cudaEventRecord(b); cudaEventSynchronize(b);
    cudaEventElapsedTime(h2d_ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return 0;
}

// Run Lloyd from the given initial centroids (data must already be on GPU).
// times_ms[0]=assignment  [1]=centroid update (incl. zeroing + shift)
//         [2]=small transfers (centroids in/out, shift scalar, labels out)
//         [3]=final assignment + inertia
extern "C" int kmeans_run(const float* h_C0, int max_iter, float tol,
                          float* h_C_out, int* h_labels_out,
                          double* h_inertia, int* h_iters, float* times_ms) {
    int N = g_N, D = g_D, K = g_K;
    if (!d_X) return -1;
    size_t cb = (size_t)K * D * sizeof(float);
    const int T = 256;
    int gN  = (N + T - 1) / T;
    int gND = (int)(((size_t)N * D + T - 1) / T);
    int gKD = (K * D + T - 1) / T;

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
    float t_assign = 0, t_update = 0, t_xfer = 0, t_final = 0, ms;

    cudaEventRecord(e0);
    CK(cudaMemcpy(d_C, h_C0, cb, cudaMemcpyHostToDevice));
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1); t_xfer += ms;

    int it = 0;
    for (it = 0; it < max_iter; it++) {
        // --- assignment
        cudaEventRecord(e0);
        assign_kernel<<<gN, T>>>(d_X, d_C, d_labels, nullptr, N, K, D);
        cudaEventRecord(e1);
        // --- centroid update
        cudaMemsetAsync(d_sums, 0, cb);
        cudaMemsetAsync(d_counts, 0, (size_t)K * sizeof(int));
        cudaMemsetAsync(d_shift, 0, sizeof(float));
        accumulate_kernel<<<gND, T>>>(d_X, d_labels, d_sums, d_counts, N, D);
        update_kernel<<<gKD, T>>>(d_sums, d_counts, d_C, d_shift, K, D);
        cudaEventRecord(e2);
        // --- copy one float back for the convergence test
        float shift_sq = 0.0f;
        CK(cudaMemcpy(&shift_sq, d_shift, sizeof(float), cudaMemcpyDeviceToHost));
        cudaEventRecord(e3); cudaEventSynchronize(e3);
        CK(cudaGetLastError());

        cudaEventElapsedTime(&ms, e0, e1); t_assign += ms;
        cudaEventElapsedTime(&ms, e1, e2); t_update += ms;
        cudaEventElapsedTime(&ms, e2, e3); t_xfer   += ms;

        if (sqrtf(shift_sq) < tol) { it++; break; }
    }
    if (it > max_iter) it = max_iter;

    // --- final assignment + inertia for the RETURNED centroids
    cudaEventRecord(e0);
    CK(cudaMemset(d_inertia, 0, sizeof(double)));
    assign_kernel<<<gN, T>>>(d_X, d_C, d_labels, d_min, N, K, D);
    inertia_kernel<<<gN, T>>>(d_min, d_inertia, N);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    CK(cudaGetLastError());
    cudaEventElapsedTime(&ms, e0, e1); t_final += ms;

    cudaEventRecord(e0);
    CK(cudaMemcpy(h_C_out, d_C, cb, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_labels_out, d_labels, (size_t)N * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_inertia, d_inertia, sizeof(double), cudaMemcpyDeviceToHost));
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1); t_xfer += ms;

    *h_iters = it;
    times_ms[0] = t_assign; times_ms[1] = t_update;
    times_ms[2] = t_xfer;   times_ms[3] = t_final;
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    return 0;
}