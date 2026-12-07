#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {
constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = 4;

// 不把 BF16 缩放值转存成 FP16，避免在宽动态范围的 MoE 输入上额外溢出。
template <typename T>
__device__ inline float widen(T x) {
  if constexpr (std::is_same_v<T, __half>) return __half2float(x);
  else return __bfloat162float(x);
}

template <typename T>
__device__ inline float widen_bits(unsigned short raw) {
  if constexpr (std::is_same_v<T, __half>) return __half2float(__ushort_as_half(raw));
  else return __uint_as_float(static_cast<unsigned int>(raw) << 16);
}

template <typename T>
__device__ inline T narrow_result(float x) {
  if constexpr (std::is_same_v<T, __half>) return __float2half_rn(x);
  else return __float2bfloat16_rn(x);
}

// 每个 warp 独立计算一个输出元素；相邻 lane 顺序读取压缩权重，避免展开整张权重矩阵。
// 仅在 K 和 x 的首地址满足 16 字节对齐时，才能使用 128 分组的向量化路径。
template <bool Group128, typename T>
__global__ void qdecode_w4_gemv(
    const T* __restrict__ x, const int32_t* __restrict__ packed,
    const T* __restrict__ scales, const uint8_t* __restrict__ zeros,
    T* __restrict__ output, int64_t tasks, int64_t n, int64_t k,
    int64_t group_size, int64_t words, int64_t groups) {
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
  for (int64_t task = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
       task < tasks; task += stride) {
    const int64_t row = task / n;
    const int64_t col = task % n;
    const T* input = x + row * k;
    const int64_t group_base = col * groups;
    float sum = 0.0f;
    // 例：K=896 时只有 112 个字。第 4 次迭代中 lane 16..31 不可读取第 8 组。
    // 不在循环外预取 scale/zero，本轮无有效字的 lane 仍携带已有累加值参加归约。
    for (int64_t word = lane; word < words; word += kWarp) {
      const int64_t begin = word * 8;
      const uint32_t bits = static_cast<uint32_t>(packed[col * words + word]);
      if constexpr (Group128) {
        const int64_t g = group_base + word / 16;
        const float scale = widen(scales[g]);
        const int zero = zeros[g];
        const uint4 a = *reinterpret_cast<const uint4*>(input + begin);
        const uint32_t pairs[] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const unsigned short raw = static_cast<unsigned short>(
              pairs[i / 2] >> (16 * (i & 1)));
          const float xi = widen_bits<T>(raw);
          const int q = static_cast<int>((bits >> (i * 4)) & 15u);
          sum = fmaf(xi, (q - zero) * scale, sum);
        }
      } else {
        // 非对齐输入和任意分组。一个字可能跨多个组，尾字的补位不参与计算。
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int64_t idx = begin + i;
          if (idx >= k) break;
          const int64_t g = group_base + idx / group_size;
          const int q = static_cast<int>((bits >> (i * 4)) & 15u);
          const float weight = (q - zeros[g]) * widen(scales[g]);
          sum = fmaf(widen(input[idx]), weight, sum);
        }
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) output[task] = narrow_result<T>(sum);
  }
}
}  // namespace

template <typename T>
void launch_typed_gemv(
    const void* x, const int32_t* packed, const void* scales, const uint8_t* zeros,
    void* output, int64_t m, int64_t n, int64_t k, int64_t group_size,
    cudaStream_t stream) {
  // 输出已由 ATen 成功分配，调用方排除了空张量。
  const int64_t tasks = m * n;
  const int blocks = static_cast<int>(
      std::min<int64_t>((tasks - 1) / kWarpsPerBlock + 1, 65535));
  const int threads = kWarpsPerBlock * kWarp;
  const auto* input = static_cast<const T*>(x);
  const auto* scale = static_cast<const T*>(scales);
  auto* out = static_cast<T*>(output);
  const int64_t words = (k - 1) / 8 + 1;
  const int64_t groups = (k - 1) / group_size + 1;
  if (group_size == 128 && k % 8 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0) {
    qdecode_w4_gemv<true><<<blocks, threads, 0, stream>>>(
        input, packed, scale, zeros, out, tasks, n, k, group_size, words, groups);
  } else {
    qdecode_w4_gemv<false><<<blocks, threads, 0, stream>>>(
        input, packed, scale, zeros, out, tasks, n, k, group_size, words, groups);
  }
}

void launch_qdecode_gemv(
    const void* x, const int32_t* packed, const void* scales, const uint8_t* zeros,
    void* output, int64_t m, int64_t n, int64_t k, int64_t group_size,
    bool bf16, cudaStream_t stream) {
  if (bf16) {
    launch_typed_gemv<__nv_bfloat16>(x, packed, scales, zeros, output, m, n, k, group_size, stream);
  } else {
    launch_typed_gemv<__half>(x, packed, scales, zeros, output, m, n, k, group_size, stream);
  }
}
