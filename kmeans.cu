
#include <cuda_runtime.h>
#include <stdio.h>

// CUDA Kernel: Assign each data point to its nearest centroid
__global__ void assign_clusters(
    const float* X,
    const float* centroids,
    int* labels,
    int N,
    int K,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    float best_dist = 1e30f;
    int best_cluster = 0;

    for (int k = 0; k < K; k++) {
        float dist = 0.0f;

        for (int j = 0; j < D; j++) {
            float diff = X[i * D + j] - centroids[k * D + j];
            dist += diff * diff;
        }

        if (dist < best_dist) {
            best_dist = dist;
            best_cluster = k;
        }
    }

    labels[i] = best_cluster;
}


// C++ function called from Python using ctypes
extern "C" int run_assignment(
    const float* h_X,
    const float* h_centroids,
    int* h_labels,
    int N,
    int K,
    int D
) {
    float *d_X = nullptr;
    float *d_centroids = nullptr;
    int *d_labels = nullptr;

    size_t data_size = (size_t)N * D * sizeof(float);
    size_t centroid_size = (size_t)K * D * sizeof(float);
    size_t labels_size = (size_t)N * sizeof(int);

    cudaError_t err;

    // Allocate GPU memory
    err = cudaMalloc(&d_X, data_size);
    if (err != cudaSuccess) return (int)err;

    err = cudaMalloc(&d_centroids, centroid_size);
    if (err != cudaSuccess) {
        cudaFree(d_X);
        return (int)err;
    }

    err = cudaMalloc(&d_labels, labels_size);
    if (err != cudaSuccess) {
        cudaFree(d_X);
        cudaFree(d_centroids);
        return (int)err;
    }

    // Copy input data from CPU to GPU
    err = cudaMemcpy(d_X, h_X, data_size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) goto cleanup;

    err = cudaMemcpy(
        d_centroids, h_centroids,
        centroid_size, cudaMemcpyHostToDevice
    );
    if (err != cudaSuccess) goto cleanup;

    // Launch CUDA Kernel
    {
        int threads = 256;
        int blocks = (N + threads - 1) / threads;

        assign_clusters<<<blocks, threads>>>(
            d_X, d_centroids, d_labels, N, K, D
        );
    }

    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) goto cleanup;

    // Copy labels back from GPU to CPU
    err = cudaMemcpy(
        h_labels, d_labels,
        labels_size, cudaMemcpyDeviceToHost
    );

cleanup:
    cudaFree(d_X);
    cudaFree(d_centroids);
    cudaFree(d_labels);

    return (int)err;
}

// CUDA Kernel 1: Accumulate points into cluster sums
__global__ void accumulate_clusters(
    const float* X,
    const int* labels,
    float* sums,
    int* counts,
    int N,
    int K,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    int cluster = labels[i];

    atomicAdd(&counts[cluster], 1);

    for (int j = 0; j < D; j++) {
        atomicAdd(
            &sums[cluster * D + j],
            X[i * D + j]
        );
    }
}


// CUDA Kernel 2: Calculate new centroids
__global__ void update_centroids(
    const float* sums,
    const int* counts,
    const float* old_centroids,
    float* new_centroids,
    int K,
    int D
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= K * D) return;

    int cluster = index / D;

    if (counts[cluster] > 0) {
        new_centroids[index] =
            sums[index] / counts[cluster];
    } else {
        // Preserve the previous centroid if the cluster is empty
        new_centroids[index] = old_centroids[index];
    }
}


// C++ function called from Python using ctypes
extern "C" int run_update(
    const float* h_X,
    const int* h_labels,
    const float* h_old_centroids,
    float* h_new_centroids,
    int N,
    int K,
    int D
) {
    float *d_X = nullptr;
    float *d_sums = nullptr;
    float *d_old_centroids = nullptr;
    float *d_new_centroids = nullptr;
    int *d_labels = nullptr;
    int *d_counts = nullptr;

    size_t data_size = (size_t)N * D * sizeof(float);
    size_t centroid_size = (size_t)K * D * sizeof(float);
    size_t labels_size = (size_t)N * sizeof(int);
    size_t counts_size = (size_t)K * sizeof(int);

    cudaError_t err = cudaSuccess;

    err = cudaMalloc(&d_X, data_size);
    if (err != cudaSuccess) goto cleanup;

    err = cudaMalloc(&d_labels, labels_size);
    if (err != cudaSuccess) goto cleanup;

    err = cudaMalloc(&d_old_centroids, centroid_size);
    if (err != cudaSuccess) goto cleanup;

    err = cudaMalloc(&d_new_centroids, centroid_size);
    if (err != cudaSuccess) goto cleanup;

    err = cudaMalloc(&d_sums, centroid_size);
    if (err != cudaSuccess) goto cleanup;

    err = cudaMalloc(&d_counts, counts_size);
    if (err != cudaSuccess) goto cleanup;

    // Copy inputs to GPU
    err = cudaMemcpy(d_X, h_X, data_size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) goto cleanup;

    err = cudaMemcpy(d_labels, h_labels, labels_size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) goto cleanup;

    err = cudaMemcpy(
        d_old_centroids, h_old_centroids,
        centroid_size, cudaMemcpyHostToDevice
    );
    if (err != cudaSuccess) goto cleanup;

    // Initialize sums and counts to zero
    err = cudaMemset(d_sums, 0, centroid_size);
    if (err != cudaSuccess) goto cleanup;

    err = cudaMemset(d_counts, 0, counts_size);
    if (err != cudaSuccess) goto cleanup;

    {
        int threads = 256;
        int blocks = (N + threads - 1) / threads;

        // Accumulate cluster sums and counts
        accumulate_clusters<<<blocks, threads>>>(
            d_X, d_labels, d_sums, d_counts, N, K, D
        );
    }

    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;

    {
        int threads = 256;
        int total = K * D;
        int blocks = (total + threads - 1) / threads;

        // Calculate the new centroids
        update_centroids<<<blocks, threads>>>(
            d_sums, d_counts, d_old_centroids,
            d_new_centroids, K, D
        );
    }

    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) goto cleanup;

    // Copy updated centroids back to CPU
    err = cudaMemcpy(
        h_new_centroids, d_new_centroids,
        centroid_size, cudaMemcpyDeviceToHost
    );

cleanup:
    if (d_X) cudaFree(d_X);
    if (d_labels) cudaFree(d_labels);
    if (d_old_centroids) cudaFree(d_old_centroids);
    if (d_new_centroids) cudaFree(d_new_centroids);
    if (d_sums) cudaFree(d_sums);
    if (d_counts) cudaFree(d_counts);

    return (int)err;
}

extern "C" int measure_data_transfer(
    const float* h_X,
    const float* h_centroids,
    int N,
    int K,
    int D,
    float* transfer_time_ms
) {
    float *d_X, *d_centroids;

    size_t X_size = (size_t)N * D * sizeof(float);
    size_t C_size = (size_t)K * D * sizeof(float);

    cudaMalloc(&d_X, X_size);
    cudaMalloc(&d_centroids, C_size);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    cudaMemcpy(d_X, h_X, X_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_centroids, h_centroids, C_size,
               cudaMemcpyHostToDevice);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(transfer_time_ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_X);
    cudaFree(d_centroids);

    return 0;
}
