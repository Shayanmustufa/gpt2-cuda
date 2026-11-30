// Owner: Saad Hussain (F3)
#include "kernels/matmul.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <cublas_v2.h>

#include "common/cuda_check.h"
#include "kernels/half_util.cuh"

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
// Fused epilogues (Phase 7): EPI decides what happens to a finished output element (see matmul.h). The arithmetic is the
// same, in the same order, as the separate bias_add / gelu / residual_add kernels (tested for bit-identity).
template <Epilogue EPI>
__device__ __forceinline__ void store(float* C, size_t idx, float v, const float* bias, int n) {
    if constexpr (EPI == Epilogue::None) {
        C[idx] = v;
    } else {
        v += bias[n];
        if constexpr (EPI == Epilogue::BiasGelu) {
            const float c = 0.7978845608028654f;  // sqrt(2 / pi), same expression as gelu_kernel
            v = 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
        }
        if constexpr (EPI == Epilogue::BiasResidual) C[idx] += v;
        else C[idx] = v;
    }
}

// tiled_reg : BM=BN=64,  TM=TN=4, one slice (Phase 6)
// tiled_regk: BM=BN=128, TM=TN=8, K sliced over blockIdx.z (Phase 7). 8x8 outputs per thread = 64 FMAs per 16 shared loads.
//   Large tiles mean few blocks (fc-proj of Small at T=253: 2x6 = 12 blocks for 48 SMs), so K is cut into slices that run
//   as independent blocks; a second kernel sums the slices in a fixed order (deterministic) and applies the epilogue.
constexpr int kBK = 16;
template <int BM, int BN, int TM, int TN, Epilogue EPI, typename W>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    matmul_regtile_kernel(const float* __restrict__ A, const W* __restrict__ B, float* __restrict__ C, int M, int K,
                          int N, const float* __restrict__ bias, int k_chunk, int ldb) {
    constexpr int GY = BM / TM, GX = BN / TN, kThreads = GX * GY;
    __shared__ float As[kBK][BM + 4];
    __shared__ float Bs[kBK][BN];
    const int tid = threadIdx.x, tx = tid % GX, ty = tid / GX;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int k_begin = blockIdx.z * k_chunk, k_end = min(K, k_begin + k_chunk);
    float* Cz = C + static_cast<size_t>(blockIdx.z) * M * N;  // slice z of the partial buffer (or C itself)
    float acc[TM][TN] = {};

    for (int k0 = k_begin; k0 < k_end; k0 += kBK) {
        // A tile BM x 16: consecutive threads read consecutive k of one row (coalesced 64-byte segments)
        for (int i = tid; i < BM * kBK; i += kThreads) {
            const int m = i / kBK, k = i % kBK, gr = row0 + m, gk = k0 + k;
            As[k][m] = (gr < M && gk < k_end) ? A[static_cast<size_t>(gr) * K + gk] : 0.0f;
        }
        // B tile 16 x BN: consecutive threads read consecutive n (coalesced)
        for (int i = tid; i < kBK * BN; i += kThreads) {
            const int k = i / BN, n = i % BN, gk = k0 + k, gc = col0 + n;
            Bs[k][n] = (gk < k_end && gc < N) ? to_f(B[static_cast<size_t>(gk) * ldb + gc]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kBK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[k][ty + GY * i];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx + GX * j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = row0 + ty + GY * i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = col0 + tx + GX * j;
            if (c < N) store<EPI>(Cz, static_cast<size_t>(r) * N + c, acc[i][j], bias, c);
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
// lane owns VEC consecutive columns read with one 16-byte load (FP32: VEC = 4, FP16: VEC = 8), so one warp-iteration
// streams 512 contiguous bytes of W.  ldw = row stride of W (> N when the FP16 LM head is padded). Splitting K multiplies the number of blocks so all 48 SMs stream W at once.
// The 8 warps' partial sums are combined in shared memory in a FIXED order, and the K slices are summed by a
// second small kernel in a fixed order => deterministic results (no atomics).
// =====================================================================================================
constexpr int kGemvWarps = 8;
template <int VEC, typename T>
__global__ void __launch_bounds__(32 * kGemvWarps)
    gemv_splitk_kernel(const float* __restrict__ x, const T* __restrict__ W, float* __restrict__ out, int K, int N,
                       int k_chunk, int ldw) {
    constexpr int kCols = 32 * VEC;
    __shared__ float part[kGemvWarps][kCols];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int n0 = blockIdx.x * kCols + lane * VEC;
    const int k_begin = blockIdx.y * k_chunk, k_end = min(K, k_begin + k_chunk);

    float acc[VEC] = {};
    if (n0 < N) {
        for (int k = k_begin + warp; k < k_end; k += kGemvWarps) {
            const float xv = x[k];
            float v[VEC];
            load_vec<VEC>(W + static_cast<size_t>(k) * ldw + n0, v);
#pragma unroll
            for (int i = 0; i < VEC; ++i) acc[i] += xv * v[i];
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

// y[m, n] = epilogue(sum over K slices), summed in slice order. Shared by split-K GEMV (M = 1) and tiled_regk GEMM.
template <Epilogue EPI>
__global__ void sum_slices_kernel(const float* __restrict__ partial, float* __restrict__ y, int slices, int M, int N,
                                  const float* __restrict__ bias) {
    const size_t n = static_cast<size_t>(M) * N;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float s = 0.0f;
        for (int z = 0; z < slices; ++z) s += partial[z * n + i];
        store<EPI>(y, i, s, bias, static_cast<int>(i % N));
    }
}

// Lazily grown device workspace for K-slice partial sums (engine is single-stream).
float* slice_workspace(size_t floats) {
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
    if (s == "tiled_regk") return MatmulImpl::TiledRegK;
    if (s == "cublas") return MatmulImpl::Cublas;
    throw std::invalid_argument("unknown --matmul '" + s + "' (naive|tiled|tiled_reg|tiled_regk|cublas)");
}

const char* to_string(MatmulImpl impl) {
    switch (impl) {
        case MatmulImpl::Naive: return "naive";
        case MatmulImpl::Tiled: return "tiled";
        case MatmulImpl::TiledReg: return "tiled_reg";
        case MatmulImpl::TiledRegK: return "tiled_regk";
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

template <Epilogue EPI>
static void launch_sum_slices(const float* partial, float* y, int slices, int M, int N, const float* bias,
                              cudaStream_t stream) {
    const int grid = static_cast<int>(std::min<size_t>((static_cast<size_t>(M) * N + 255) / 256, 65535));
    sum_slices_kernel<EPI><<<grid, 256, 0, stream>>>(partial, y, slices, M, N, bias);
    CUDA_CHECK_LAST();
}

template <Epilogue EPI>
static void launch_tiled_reg(const float* A, const float* B, float* C, int M, int K, int N, const float* bias,
                             cudaStream_t stream) {
    const dim3 grid(ceil_div(N, 64), ceil_div(M, 64));
    matmul_regtile_kernel<64, 64, 4, 4, EPI, float><<<grid, 256, 0, stream>>>(A, B, C, M, K, N, bias, K, N);
    CUDA_CHECK_LAST();
}

template <Epilogue EPI, typename W>
static void launch_tiled_regk(const float* A, const W* B, float* C, int M, int K, int N, const float* bias, int ldb,
                              cudaStream_t stream) {
    constexpr int kTileRK = 128, kTargetBlocks = 128;  // ~2.7 blocks per SM: best or near-best on all shapes swept
    const int blocks = ceil_div(N, kTileRK) * ceil_div(M, kTileRK);
    int slices = std::max(1, std::min(ceil_div(kTargetBlocks, blocks), ceil_div(K, 4 * kBK)));
    const int k_chunk = ceil_div(ceil_div(K, slices), kBK) * kBK;
    slices = ceil_div(K, k_chunk);
    const dim3 grid(ceil_div(N, kTileRK), ceil_div(M, kTileRK), slices);
    if (slices == 1) {
        matmul_regtile_kernel<128, 128, 8, 8, EPI, W><<<grid, 256, 0, stream>>>(A, B, C, M, K, N, bias, k_chunk, ldb);
        CUDA_CHECK_LAST();
        return;
    }
    float* partial = slice_workspace(static_cast<size_t>(slices) * M * N);
    matmul_regtile_kernel<128, 128, 8, 8, Epilogue::None, W><<<grid, 256, 0, stream>>>(A, B, partial, M, K, N, nullptr,
                                                                                      k_chunk, ldb);
    CUDA_CHECK_LAST();
    launch_sum_slices<EPI>(partial, C, slices, M, N, bias, stream);
}

void matmul_tiled_reg(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream) {
    launch_tiled_reg<Epilogue::None>(A, B, C, M, K, N, nullptr, stream);
}

void matmul_tiled_regk(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream) {
    launch_tiled_regk<Epilogue::None>(A, B, C, M, K, N, nullptr, N, stream);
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

// Launches the split-K kernel; returns the number of K slices. `direct`: with a single slice, write straight to y.
template <typename T>
static int gemv_splitk_partials(const float* x, const T* W, float* y, int K, int N, int ldw, bool direct,
                                float** partial, cudaStream_t stream) {
    constexpr int kVec = 16 / sizeof(T);  // 16-byte loads: 4 floats or 8 halves
    const bool wide = (ldw % kVec == 0) && (reinterpret_cast<uintptr_t>(W) % 16 == 0);
    const int cols_per_block = wide ? 32 * kVec : 32;
    const int col_blocks = ceil_div(N, cols_per_block);
    // Enough blocks to keep every SM busy (~8 blocks per SM), but each K slice keeps >= 8 rows per warp-group.
    constexpr int kTargetBlocks = 48 * 8;
    int slices = std::max(1, std::min(ceil_div(kTargetBlocks, col_blocks), ceil_div(K, 2 * kGemvWarps)));
    int k_chunk = ceil_div(ceil_div(K, slices), kGemvWarps) * kGemvWarps;  // multiple of the warp count
    slices = ceil_div(K, k_chunk);
    float* out = (slices == 1 && direct) ? y : slice_workspace(static_cast<size_t>(slices) * N);
    *partial = out;
    const dim3 grid(col_blocks, slices);
    if (wide) gemv_splitk_kernel<kVec, T><<<grid, 32 * kGemvWarps, 0, stream>>>(x, W, out, K, N, k_chunk, ldw);
    else gemv_splitk_kernel<1, T><<<grid, 32 * kGemvWarps, 0, stream>>>(x, W, out, K, N, k_chunk, ldw);
    CUDA_CHECK_LAST();
    return slices;
}

void gemv_splitk(const float* x, const float* W, float* y, int K, int N, cudaStream_t stream) {
    float* partial;
    const int slices = gemv_splitk_partials(x, W, y, K, N, N, true, &partial, stream);
    if (slices > 1) launch_sum_slices<Epilogue::None>(partial, y, slices, 1, N, nullptr, stream);
}

template <Epilogue EPI>
static void linear_fused_impl(const float* A, const float* B, const float* bias, float* C, int M, int K, int N,
                              MatmulImpl impl, cudaStream_t stream) {
    if (M == 1) {
        float* partial;
        const int slices = gemv_splitk_partials(A, B, C, K, N, N, false, &partial, stream);
        launch_sum_slices<EPI>(partial, C, slices, 1, N, bias, stream);
    } else if (impl == MatmulImpl::TiledRegK) {
        launch_tiled_regk<EPI>(A, B, C, M, K, N, bias, N, stream);
    } else {
        launch_tiled_reg<EPI>(A, B, C, M, K, N, bias, stream);
    }
}

void linear_fused(const float* A, const float* B, const float* bias, float* C, int M, int K, int N, Epilogue epi,
                  MatmulImpl impl, cudaStream_t stream) {
    if (!supports_fused_epilogue(impl)) throw std::invalid_argument("linear_fused: tiled_reg / tiled_regk only");
    switch (epi) {
        case Epilogue::None: matmul(A, B, C, M, K, N, impl, stream); return;
        case Epilogue::Bias: linear_fused_impl<Epilogue::Bias>(A, B, bias, C, M, K, N, impl, stream); return;
        case Epilogue::BiasGelu: linear_fused_impl<Epilogue::BiasGelu>(A, B, bias, C, M, K, N, impl, stream); return;
        case Epilogue::BiasResidual:
            linear_fused_impl<Epilogue::BiasResidual>(A, B, bias, C, M, K, N, impl, stream);
            return;
    }
}

template <Epilogue EPI>
static void linear_half_impl(const float* A, const __half* B, int ldb, const float* bias, float* C, int M, int K, int N,
                             cudaStream_t stream) {
    if (M == 1) {
        float* partial;
        const bool direct = EPI == Epilogue::None;
        const int slices = gemv_splitk_partials(A, B, C, K, N, ldb, direct, &partial, stream);
        if (!direct || slices > 1) launch_sum_slices<EPI>(partial, C, slices, 1, N, bias, stream);
    } else {
        launch_tiled_regk<EPI>(A, B, C, M, K, N, bias, ldb, stream);
    }
}

void linear_half(const float* A, const half_bits* Bh, int ldb, const float* bias, float* C, int M, int K, int N,
                 Epilogue epi, cudaStream_t stream) {
    const __half* B = reinterpret_cast<const __half*>(Bh);
    switch (epi) {
        case Epilogue::None: linear_half_impl<Epilogue::None>(A, B, ldb, nullptr, C, M, K, N, stream); return;
        case Epilogue::Bias: linear_half_impl<Epilogue::Bias>(A, B, ldb, bias, C, M, K, N, stream); return;
        case Epilogue::BiasGelu: linear_half_impl<Epilogue::BiasGelu>(A, B, ldb, bias, C, M, K, N, stream); return;
        case Epilogue::BiasResidual: linear_half_impl<Epilogue::BiasResidual>(A, B, ldb, bias, C, M, K, N, stream); return;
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
            case MatmulImpl::TiledReg:
            case MatmulImpl::TiledRegK: gemv_splitk(A, B, C, K, N, stream); return;
            case MatmulImpl::Cublas: gemv_cublas(A, B, C, K, N, stream); return;
        }
    }
    switch (impl) {
        case MatmulImpl::Naive: matmul_naive(A, B, C, M, K, N, stream); return;
        case MatmulImpl::Tiled: matmul_tiled(A, B, C, M, K, N, stream); return;
        case MatmulImpl::TiledReg: matmul_tiled_reg(A, B, C, M, K, N, stream); return;
        case MatmulImpl::TiledRegK: matmul_tiled_regk(A, B, C, M, K, N, stream); return;
        case MatmulImpl::Cublas: matmul_cublas(A, B, C, M, K, N, stream); return;
    }
}

}  // namespace gpt2::kernels
