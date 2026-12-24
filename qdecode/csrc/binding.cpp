#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

void launch_qdecode_gemv(
    const void* x, const int32_t* packed, const void* scales, const uint8_t* zeros,
    void* output, int64_t m, int64_t n, int64_t k, int64_t group_size,
    bool bf16, cudaStream_t stream);
void launch_qdecode_gemm(
    const void* x, const int32_t* packed, const void* scales, const uint8_t* zeros,
    void* output, int64_t m, int64_t n, int64_t k, int64_t group_size,
    bool bf16, cudaStream_t stream);

namespace {
// 两个算子共用同一套存档布局、参数校验和流管理，禁止在设备端猜测分组数。
template <bool UseGemm>
at::Tensor w4_cuda(const at::Tensor& x, const at::Tensor& packed,
                   const at::Tensor& scales, const at::Tensor& zeros,
                   int64_t group_size) {
  TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
  for (auto* tensor : {&x, &packed, &scales, &zeros}) {
    TORCH_CHECK(tensor->device() == x.device(), "all inputs must share a CUDA device");
    TORCH_CHECK(tensor->dim() == 2 && tensor->is_contiguous(),
                "all inputs must be contiguous matrices");
  }
  const bool bf16 = x.scalar_type() == at::kBFloat16;
  TORCH_CHECK((x.scalar_type() == at::kHalf || bf16) && scales.scalar_type() == x.scalar_type(),
              "x and scales must have matching float16 or bfloat16 dtype");
  TORCH_CHECK(packed.scalar_type() == at::kInt && zeros.scalar_type() == at::kByte,
              "packed must be int32 and zeros must be uint8");
  const int64_t m = x.size(0), k = x.size(1), n = packed.size(0);
  TORCH_CHECK(group_size > 0 && k > 0, "group_size and K must be positive");
  // 先减一再除，避免传入极大的 group_size 时加法溢出。
  TORCH_CHECK(packed.size(1) == (k - 1) / 8 + 1,
              "packed must have shape [N, ceil(K/8)]");
  TORCH_CHECK(scales.size(0) == n && scales.size(1) == (k - 1) / group_size + 1 &&
                  zeros.sizes() == scales.sizes(),
              "scales and zeros must have shape [N, ceil(K/group_size)]");

  // TP 每个 rank 可以绑定不同设备，不能假设进程的默认设备就是 x 所在设备。
  const c10::cuda::CUDAGuard guard(x.device());
  if constexpr (UseGemm) {
    TORCH_CHECK(at::cuda::getDeviceProperties(x.get_device())->major >= 8,
                "W4A16 Tensor Core GEMM requires SM80 or newer");
  }
  auto output = at::empty({m, n}, x.options());
  if (output.numel() == 0) return output;
  const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
  constexpr auto launch = UseGemm ? launch_qdecode_gemm : launch_qdecode_gemv;
  launch(
      x.data_ptr(), packed.data_ptr<int32_t>(), scales.data_ptr(),
      zeros.data_ptr<uint8_t>(), output.data_ptr(), m, n, k, group_size,
      bf16, stream.stream());
  // 仅检查提交错误，不在每个算子末尾同步整张卡。
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
}  // namespace

TORCH_LIBRARY(qdecode_native, m) {
  m.def("gemv(Tensor x, Tensor packed, Tensor scales, Tensor zeros, int group_size) -> Tensor");
  m.def("gemm(Tensor x, Tensor packed, Tensor scales, Tensor zeros, int group_size) -> Tensor");
}
TORCH_LIBRARY_IMPL(qdecode_native, CUDA, m) {
  m.impl("gemv", TORCH_FN(w4_cuda<false>));
  m.impl("gemm", TORCH_FN(w4_cuda<true>));
}
