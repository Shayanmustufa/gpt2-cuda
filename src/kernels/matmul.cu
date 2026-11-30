// Owner: Saad Hussain (F3)
#include "kernels/matmul.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <cublas_v2.h>

#include "common/cuda_check.h"

namespace gpt2::kernels {

namespace {

// =====================================================================================================
// GEMM 1 — naive (Phase 3 baseline)
// C[m, n] = sum_k A[m, k] * B[k, n]. threadIdx.x walks n, so a warp reads 32 consecutive floats of a B row
// (coalesced) and all read the same A[m, k] (broadcast). No reuse beyond the caches: every thread streams a full
// row of A and a full column of B from global memory.
// =====================================================================================================
__global__ void matmul_naive_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                    int M, int K, int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    const float* a = A + static_cast<size_t>(m) * K;
    const float* b = B + n;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += a[k] * b[static_cast<size_t>(k) * N];
    C[static_cast<size_t>(m) * N + n] = acc;
}

// =====================================================================================================
// GEMM 2 — tiled shared memory (PMPP ch. 5)
// Each block computes a 32x32 tile of C. The K dimension is walked in 32-wide phases: the block cooperatively
// loads a 32x32 tile of A and of B into shared memory (each element loaded ONCE per block instead of 32 times),
// then every thread does 32 multiply-adds from shared memory. Global traffic drops by a factor of TILE.
// Bank conflicts: As[ty][k] is the same address for a whole warp (broadcast); Bs[k][tx] is 32 consecutive words.
// =====================================================================================================
constexpr int kTile = 32;
__global__ void matmul_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                    int M, int K, int N) {
    __shared__ float As[kTile][kTile];
    __shared__ float Bs[kTile][kTile];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * kTile + ty, col = blockIdx.x * kTile + tx;
    float acc = 0.0f;
    for (int t = 0; t < K; t += kTile) {
        As[ty][tx] = (row < M && t + tx < K) ? A[static_cast<size_t>(row) * K + t + tx] : 0.0f;
        Bs[ty][tx] = (t + ty < K && col < N) ? B[static_cast<size_t>(t + ty) * N + col] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTile; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[static_cast<size_t>(row) * N + col] = acc;
}

// =====================================================================================================
// GEMM 3 — register tiling / thread coarsening
// Block tile 64x64, K-step 16, 256 threads; each thread computes a 4x4 sub-tile held in REGISTERS.
// Per k, a thread loads 4 values of A and 4 of B from shared memory and does 16 FMAs (vs 1 FMA per 2 loads in
// GEMM 2), so the kernel is no longer limited by shared-memory bandwidth.
// Thread (tx, ty) owns rows ty + 16*i and columns tx + 16*j (strided, not contiguous): within a warp the B reads
// are 16 consecutive words and the A reads are 2 distinct words => no shared-memory bank conflicts.
// As is stored transposed ([k][m]) and padded (+4) so the coalesced global loads write it with at most 2-way
// conflicts.
// =====================================================================================================
constexpr int kBM = 64, kBN = 64, kBK = 16, kTM = 4, kTN = 4, kRegThreads = 256;
__global__ void __launch_bounds__(kRegThreads)
    matmul_tiled_reg_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M,
                            int K, int N) {
    __shared__ float As[kBK][kBM + 4];
    __shared__ float Bs[kBK][kBN];
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const int row0 = blockIdx.y * kBM, col0 = blockIdx.x * kBN;
    float acc[kTM][kTN] = {};

    for (int k0 = 0; k0 < K; k0 += kBK) {
        // A tile 64x16: consecutive threads read consecutive k of one row (coalesced 64-byte segments)
        for (int i = tid; i < kBM * kBK; i += kRegThreads) {
            const int m = i / kBK, k = i % kBK, gr = row0 + m, gk = k0 + k;
            As[k][m] = (gr < M && gk < K) ? A[static_cast<size_t>(gr) * K + gk] : 0.0f;
        }
        // B tile 16x64: consecutive threads read consecutive n (coalesced)
        for (int i = tid; i < kBK * kBN; i += kRegThreads) {
            const int k = i / kBN, n = i % kBN, gk = k0 + k, gc = col0 + n;
            Bs[k][n] = (gk < K && gc < N) ? B[static_cast<size_t>(gk) * N + gc] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kBK; ++k) {
            float a[kTM], b[kTN];
#pragma unroll
            for (int i = 0; i < kTM; ++i) a[i] = As[k][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < kTN; ++j) b[j] = Bs[k][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < kTM; ++i)
#pragma unroll
                for (int j = 0; j < kTN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kTM; ++i) {
        const int r = row0 + ty + 16 * i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
            const int c = col0 + tx + 16 * j;
            if (c < N) C[static_cast<size_t>(r) * N + c] = acc[i][j];
        }
    }
}

// =====================================================================================================
// GEMV 1 — naive (Phase 3 baseline): one thread per output column, K-loop.
// Weak spot: only N threads exist. For N = 768 that is 3 blocks of 256 on a 48-SM GPU => most of the GPU idles
// and the memory system is far from saturated.
// =====================================================================================================
__global__ void gemv_naive_kernel(const float* __restrict__ x, const float* __restrict__ W, float* __restrict__ y,
                                  int K, int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += x[k] * W[static_cast<size_t>(k) * N + n];
    y[n] = acc;
}

// =====================================================================================================
// GEMV 2 — split-K (decode path)
// Grid = (column tiles) x (K slices). A block = 8 warps; each warp walks every 8th row of its K slice and each
// lane owns VEC consecutive columns, so one warp-iteration reads 32*VEC*4 contiguous bytes of W (float4 loads when
// VEC = 4: 512 B per warp per row). Splitting K multiplies the number of blocks so all 48 SMs stream W at once.
// The 8 warps' partial sums are combined in shared memory in a FIXED order, and the K slices are summed by a
// second small kernel in a fixed order => deterministic results (no atomics).
// =====================================================================================================
constexpr int kGemvWarps = 8;
template <int VEC>
__global__ void __launch_bounds__(32 * kGemvWarps)
    gemv_splitk_kernel(const float* __restrict__ x, const float* __restrict__ W, float* __restrict__ out, int K, int N,
                       int k_chunk) {
    constexpr int kCols = 32 * VEC;
    __shared__ float part[kGemvWarps][kCols];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int n0 = blockIdx.x * kCols + lane * VEC;
    const int k_begin = blockIdx.y * k_chunk, k_end = min(K, k_begin + k_chunk);

    float acc[VEC] = {};
    if (n0 < N) {
        for (int k = k_begin + warp; k < k_end; k += kGemvWarps) {
            const float xv = x[k];
            const float* w = W + static_cast<size_t>(k) * N + n0;
            if constexpr (VEC == 4) {
                const float4 v = *reinterpret_cast<const float4*>(w);
                acc[0] += xv * v.x; acc[1] += xv * v.y; acc[2] += xv * v.z; acc[3] += xv * v.w;
            } else {
                acc[0] += xv * w[0];
            }
        }
    }
#pragma unroll
    for (int v = 0; v < VEC; ++v) part[warp][lane * VEC + v] = acc[v];
    __syncthreads();
    // threads 0..kCols-1 each finish one column: sum the 8 warps in order
    for (int c = threadIdx.x; c < kCols; c += blockDim.x) {
        const int n = blockIdx.x * kCols + c;
        if (n >= N) continue;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < kGemvWarps; ++w) s += part[w][c];
        out[static_cast<size_t>(blockIdx.y) * N + n] = s;  // slice blockIdx.y of the partial buffer (or y itself)
    }
}

__global__ void sum_slices_kernel(const float* __restrict__ partial, float* __restrict__ y, int slices, int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float s = 0.0f;
    for (int i = 0; i < slices; ++i) s += partial[static_cast<size_t>(i) * N + n];
    y[n] = s;
}

// Lazily grown device workspace for split-K partial sums (engine is single-stream).
float* gemv_workspace(size_t floats) {
    static float* buf = nullptr;
    static size_t cap = 0;
    if (floats > cap) {
        if (buf) CUDA_CHECK(cudaFree(buf));
        CUDA_CHECK(cudaMalloc(&buf, floats * sizeof(float)));
        cap = floats;
    }
    return buf;
}

cublasHandle_t cublas_handle() {
    static cublasHandle_t h = [] {
        cublasHandle_t handle;
        CUBLAS_CHECK(cublasCreate(&handle));
        // Plain FP32 (no TF32 tensor-core math) so cuBLAS is a fair FP32 reference (decision Q15).
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
        return handle;
    }();
    return h;
}

}  // namespace

MatmulImpl parse_matmul_impl(const std::string& s) {
    if (s == "naive") return MatmulImpl::Naive;
    if (s == "tiled") return MatmulImpl::Tiled;
    if (s == "tiled_reg") return MatmulImpl::TiledReg;
    if (s == "cublas") return MatmulImpl::Cublas;
    throw std::invalid_argument("unknown --matmul '" + s + "' (naive|tiled|tiled_reg|cublas)");
}

const char* to_string(MatmulImpl impl) {
    switch (impl) {
        case MatmulImpl::Naive: return "naive";
        case MatmulImpl::Tiled: return "tiled";
        case MatmulImpl::TiledReg: return "tiled_reg";
        case MatmulImpl::Cublas: return "cublas";
    }
    return "?";
}

void matmul_naive(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(ceil_div(N, block.x), ceil_div(M, block.y));
    matmul_naive_kernel<<<grid, block, 0, stream>>>(A, B, C, M, K, N);
    CUDA_CHECK_LAST();
}

void matmul_tiled(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream) {
    const dim3 block(kTile, kTile);
    const dim3 grid(ceil_div(N, kTile), ceil_div(M, kTile));
    matmul_tiled_kernel<<<grid, block, 0, stream>>>(A, B, C, M, K, N);
    CUDA_CHECK_LAST();
}

void matmul_tiled_reg(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream) {
    const dim3 grid(ceil_div(N, kBN), ceil_div(M, kBM));
    matmul_tiled_reg_kernel<<<grid, kRegThreads, 0, stream>>>(A, B, C, M, K, N);
    CUDA_CHECK_LAST();
}

void matmul_cublas(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream) {
    // cuBLAS is column-major. Row-major C = A·B is column-major C^T = B^T·A^T, and a row-major matrix IS its
    // transpose in column-major, so: C(col-major NxM) = B(col-major NxK) * A(col-major KxM), no copies needed.
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(cublas_handle(), stream));
    CUBLAS_CHECK(cublasSgemm(cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N));
}

void gemv_naive(const float* x, const float* W, float* y, int K, int N, cudaStream_t stream) {
    constexpr int kBlock = 256;
    gemv_naive_kernel<<<ceil_div(N, kBlock), kBlock, 0, stream>>>(x, W, y, K, N);
    CUDA_CHECK_LAST();
}

void gemv_splitk(const float* x, const float* W, float* y, int K, int N, cudaStream_t stream) {
    const bool vec4 = (N % 4 == 0) && (reinterpret_cast<uintptr_t>(W) % 16 == 0);
    const int cols_per_block = vec4 ? 128 : 32;
    const int col_blocks = ceil_div(N, cols_per_block);
    // Enough blocks to keep every SM busy (~8 blocks per SM), but each K slice keeps >= 8 rows per warp-group.
    constexpr int kTargetBlocks = 48 * 8;
    int slices = std::max(1, std::min(ceil_div(kTargetBlocks, col_blocks), ceil_div(K, 2 * kGemvWarps)));
    int k_chunk = ceil_div(ceil_div(K, slices), kGemvWarps) * kGemvWarps;  // multiple of the warp count
    slices = ceil_div(K, k_chunk);
    float* out = slices == 1 ? y : gemv_workspace(static_cast<size_t>(slices) * N);
    const dim3 grid(col_blocks, slices);
    if (vec4) gemv_splitk_kernel<4><<<grid, 32 * kGemvWarps, 0, stream>>>(x, W, out, K, N, k_chunk);
    else gemv_splitk_kernel<1><<<grid, 32 * kGemvWarps, 0, stream>>>(x, W, out, K, N, k_chunk);
    CUDA_CHECK_LAST();
    if (slices > 1) {
        sum_slices_kernel<<<ceil_div(N, 256), 256, 0, stream>>>(out, y, slices, N);
        CUDA_CHECK_LAST();
    }
}

void gemv_cublas(const float* x, const float* W, float* y, int K, int N, cudaStream_t stream) {
    // Row-major W[K,N] is column-major Wc[N,K] (ld = N); y[n] = sum_k Wc[n,k] x[k]  =>  y = Wc · x.
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(cublas_handle(), stream));
    CUBLAS_CHECK(cublasSgemv(cublas_handle(), CUBLAS_OP_N, N, K, &alpha, W, N, x, 1, &beta, y, 1));
}

void matmul(const float* A, const float* B, float* C, int M, int K, int N, MatmulImpl impl, cudaStream_t stream) {
    if (M == 1) {
        switch (impl) {
            case MatmulImpl::Naive: gemv_naive(A, B, C, K, N, stream); return;
            case MatmulImpl::Tiled:
            case MatmulImpl::TiledReg: gemv_splitk(A, B, C, K, N, stream); return;
            case MatmulImpl::Cublas: gemv_cublas(A, B, C, K, N, stream); return;
        }
    }
    switch (impl) {
        case MatmulImpl::Naive: matmul_naive(A, B, C, M, K, N, stream); return;
        case MatmulImpl::Tiled: matmul_tiled(A, B, C, M, K, N, stream); return;
        case MatmulImpl::TiledReg: matmul_tiled_reg(A, B, C, M, K, N, stream); return;
        case MatmulImpl::Cublas: matmul_cublas(A, B, C, M, K, N, stream); return;
    }
}

}  // namespace gpt2::kernels
