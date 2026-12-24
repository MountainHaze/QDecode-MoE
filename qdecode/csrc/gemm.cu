#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {
constexpr int kTile = 32;
constexpr int kFrag = 16;
constexpr int kThreads = 128;
// 每行多留 8 个元素，错开相邻行访问的共享内存 bank。
// 40 是 8 的倍数，16×16 子块的起始地址均满足 WMMA 的 32 字节对齐要求。
constexpr int kPitch = kTile + 8;
static_assert(kThreads * 8 == kTile * kTile);

template <typename T>
__device__ __forceinline__ float widen(T v) {
  if constexpr (std::is_same_v<T, __half>) return __half2float(v);
  else return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T narrow(float v) {
  if constexpr (std::is_same_v<T, __half>) return __float2half_rn(v);
  else return __float2bfloat16_rn(v);
}

template <typename T>
__device__ __forceinline__ unsigned int raw_bits(T v) {
  if constexpr (std::is_same_v<T, __half>) return __half_as_ushort(v);
  else return __bfloat16_as_ushort(v);
}

// 组宽为 128 时，一个压缩字的 8 个码共用一对 scale/zero。
// 先按目标精度舍入，再将 8 个元素打成一次 16 字节共享内存写入。
template <typename T>
__device__ __forceinline__ uint4 unpack8(uint32_t bits, float scale, int zero) {
  unsigned int pairs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int lo = static_cast<int>((bits >> (8 * j)) & 15u) - zero;
    const int hi = static_cast<int>((bits >> (8 * j + 4)) & 15u) - zero;
    pairs[j] = raw_bits(narrow<T>(lo * scale)) | (raw_bits(narrow<T>(hi * scale)) << 16);
  }
  return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// 每个线程块产生 32×32 输出。四个 warp 各计算一个 16×16 子块，
// 同一片激活被两个列方向的 warp 复用，反量化后的权重同理。
template <typename T, bool Aligned128>
__global__ void w4_tensor_gemm(
    const T* __restrict__ x, const int32_t* __restrict__ packed,
    const T* __restrict__ scales, const uint8_t* __restrict__ zeros,
    T* __restrict__ output, int64_t m, int64_t n, int64_t k,
    int64_t group_size, int64_t words, int64_t groups, int64_t tiles_n,
    int64_t tile_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  namespace wmma = nvcuda::wmma;
  __shared__ __align__(32) T a[kTile * kPitch];
  __shared__ __align__(32) T b[kTile * kPitch];
  __shared__ __align__(32) float c[kTile * kTile];
  const int tid = threadIdx.x;
  const int warp_m = (tid / 64) * kFrag;
  const int warp_n = ((tid / 32) % 2) * kFrag;
  // 每四个线程负责同一行的 32 列，每个线程搬运 8 个激活和一个 INT4 字。
  const int row = tid / 4;
  const int col = (tid % 4) * 8;
  const int shared_offset = row * kPitch + col;
  for (int64_t tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
    const int64_t m0 = (tile / tiles_n) * kTile;
    const int64_t n0 = (tile % tiles_n) * kTile;
    const int64_t mr = m0 + row;
    const int64_t nr = n0 + row;
    wmma::fragment<wmma::accumulator, kFrag, kFrag, kFrag, float> accum;
    wmma::fill_fragment(accum, 0.0f);
    for (int64_t k0 = 0; k0 < k; k0 += kTile) {
      const int64_t first = k0 + col;
      // 尾块的无效行与无效列均写零。不能提前退出，后续有块内同步和 warp 集合运算。
      if constexpr (Aligned128) {
        uint4 xv = make_uint4(0, 0, 0, 0);
        uint4 wv = make_uint4(0, 0, 0, 0);
        if (mr < m && first < k) {
          xv = *reinterpret_cast<const uint4*>(x + mr * k + first);
        }
        if (nr < n && first < k) {
          const int64_t g = nr * groups + first / 128;
          const uint32_t word = static_cast<uint32_t>(packed[nr * words + first / 8]);
          wv = unpack8<T>(word, widen(scales[g]), zeros[g]);
        }
        *reinterpret_cast<uint4*>(a + shared_offset) = xv;
        *reinterpret_cast<uint4*>(b + shared_offset) = wv;
      } else {
        // 非对齐地址、末字补位和跨组的字逐元素处理，仍保留 Tensor Core 计算。
        const bool valid_word = nr < n && first < k;
        const uint32_t word = valid_word
            ? static_cast<uint32_t>(packed[nr * words + first / 8]) : 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int64_t kk = first + j;
          T value = narrow<T>(0.0f);
          if (nr < n && kk < k) {
            const int64_t g = nr * groups + kk / group_size;
            const int q = static_cast<int>((word >> (4 * j)) & 15u);
            value = narrow<T>((q - zeros[g]) * widen(scales[g]));
          }
          a[shared_offset + j] = (mr < m && kk < k) ? x[mr * k + kk] : narrow<T>(0.0f);
          b[shared_offset + j] = value;
        }
      }
      __syncthreads();
#pragma unroll
      for (int kk = 0; kk < kTile; kk += kFrag) {
        wmma::fragment<wmma::matrix_a, kFrag, kFrag, kFrag, T, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, kFrag, kFrag, kFrag, T, wmma::col_major> bf;
        wmma::load_matrix_sync(af, a + warp_m * kPitch + kk, kPitch);
        // 权重按 [N,K] 行主序放入共享内存，按 [K,N] 列主序读取即可直接得到转置。
        wmma::load_matrix_sync(bf, b + warp_n * kPitch + kk, kPitch);
        wmma::mma_sync(accum, af, bf, accum);
      }
      __syncthreads();  // 所有 warp 读完才能覆盖下一块。
    }

    // WMMA 的片段到 lane 的映射随架构变化。先统一写出 FP32，再按真实形状裁边。
    wmma::store_matrix_sync(c + warp_m * kTile + warp_n, accum, kTile, wmma::mem_row_major);
    __syncthreads();
#pragma unroll
    for (int q = tid; q < kTile * kTile; q += kThreads) {
      const int64_t i = m0 + q / kTile;
      const int64_t j = n0 + q % kTile;
      if (i < m && j < n) output[i * n + j] = narrow<T>(c[q]);
    }
    __syncthreads();
  }
#else
  // 混合架构构建时保留旧卡上的 GEMV。C++ 入口会拒绝在 SM80 以下调用此算子。
  asm volatile("trap;");
#endif
}

template <typename T>
void launch_typed_gemm(
    const void* x, const int32_t* packed, const void* scales, const uint8_t* zeros,
    void* output, int64_t m, int64_t n, int64_t k, int64_t group_size,
    cudaStream_t stream) {
  const int64_t tiles_n = (n - 1) / kTile + 1;
  const int64_t count = ((m - 1) / kTile + 1) * tiles_n;
  const int blocks = static_cast<int>(std::min<int64_t>(count, 65535));
  const auto* input = static_cast<const T*>(x);
  const auto* scale = static_cast<const T*>(scales);
  auto* out = static_cast<T*>(output);
  const int64_t words = (k - 1) / 8 + 1;
  const int64_t groups = (k - 1) / group_size + 1;
  if (group_size == 128 && k % 8 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0) {
    w4_tensor_gemm<T, true><<<blocks, kThreads, 0, stream>>>(
        input, packed, scale, zeros, out, m, n, k, group_size, words, groups, tiles_n, count);
  } else {
    w4_tensor_gemm<T, false><<<blocks, kThreads, 0, stream>>>(
        input, packed, scale, zeros, out, m, n, k, group_size, words, groups, tiles_n, count);
  }
}
}  // namespace

void launch_qdecode_gemm(
    const void* x, const int32_t* packed, const void* scales, const uint8_t* zeros,
    void* output, int64_t m, int64_t n, int64_t k, int64_t group_size,
    bool bf16, cudaStream_t stream) {
  if (bf16) {
    launch_typed_gemm<__nv_bfloat16>(x, packed, scales, zeros, output, m, n, k, group_size, stream);
  } else {
    launch_typed_gemm<__half>(x, packed, scales, zeros, output, m, n, k, group_size, stream);
  }
}
