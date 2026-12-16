# 量化与权重布局

设浮点线性层的输入形状为 `[..., K]`，权重形状为 `[N, K]`。每个输出通道独立量化，偏置沿用原值。下表中的显存描述只涉及线性层的量化权重，推理时还需要激活、KV 缓存、工作区和未量化的模型参数。

| 模式 | 权重存储 | 输入处理 | 计算路径 |
| --- | --- | --- | --- |
| `w4a16` | 分组非对称 4 位，每行独立打包 | 除以逐输入通道校准向量 | 可选 FP16/BF16 CUDA GEMV 或分块还原后调用 PyTorch |
| `w8a8` | 逐输出通道有符号 INT8 | 按通道平滑后，逐 token 对称 INT8 量化 | 量化码转为 FP32 计算点积，然后乘以双侧步长 |
| `fp8` | 逐输出通道 E4M3FN | 逐 token 动态 E4M3FN 量化 | 量化码转为 FP32 计算点积，然后乘以双侧步长 |

8 位路径用于检查量化误差和存储布局。它们没有调用原生 INT8 或 FP8 Tensor Core GEMM。切换设备时使用 `module.to(device)`，避免在量化后统一转换浮点类型而改变 E4M3 权重的存储。

## W4 的校准与打包

以向量 `s` 表示输入通道的缩放。量化前将权重第 j 列乘以 `s[j]`，推理时将同一输入通道除以 `s[j]`。两步在浮点运算中相互抵消，量化后会产生不同的舍入误差。

1. 稠密模型沿 token 轴均匀选取至多 256 行，统计各输入通道的平均绝对值。[全专家校准](moe-calibration.md)统计全部位置，每条序列保留一个位置进行候选打分，256 行仅是其默认分块大小。
2. 以最大和最小通道统计量的几何均值归一化，候选指数取 0、0.25、0.5、0.75、1。缩放限制在 [1/16, 16]。
3. 每个候选都经过 4 位分组量化和还原。计算其线性输出与原层 FP32 参考输出的平方误差和。选择误差最小的候选，平局时优先选择排在前面的候选。指数 0 代表恒等缩放。
4. 缺少校准输入时，直接采用恒等缩放。该实现采用 AWQ 的激活感知缩放思路，省略了独立的裁剪阈值搜索。打包格式为项目自定义格式，不能直接加载其他 AWQ 推理库的二进制权重。

分组宽度为 G。每个分组的上下界包含 0，尾组用 0 补齐。步长先转换为实际存储精度，再计算零点与量化码。全零组使用步长 1 和零点 0。正、负常量组均可表示。

```text
scale = (max(0, max(w)) - min(0, min(w))) / 15
zero  = clamp(round(-min(0, min(w)) / scale), 0, 15)
q     = clamp(round(w / scale) + zero, 0, 15)
w_hat = (q - zero) * scale
```

第 j 个输入通道的量化码位于 `packed[n, j // 8]` 的第 `4 * (j % 8)` 位起。低四位存放最早的输入通道。即使 G 不是 8 的倍数，零点仍由 `j // G` 索引。一个 32 位字可以跨越多个分组。

| 张量 | 形状 | 存储 |
| --- | --- | --- |
| `packed` | [N, ceil(K/8)] | INT32 |
| `scales` | [N, ceil(K/G)] | 原浮点类型 |
| `zeros` | [N, ceil(K/G)] | UINT8，数值范围 0 到 15 |
| `input_scale` | [K] | 原浮点类型 |
| `bias` | [N] | 原浮点类型，可省略 |

K 为 896 且 G 为 128 时，每行有 112 个字与 7 个步长。读取第 8 组会越界。K 为 893 时，最后一个字只有 5 个有效通道。两者都在参考路径的测试用例中。

以 FP16 且无偏置为例，权重总字节数为 `4*N*ceil(K/8) + 3*N*ceil(K/G) + 2*K`。行并行切分时，分片边界需要同时满足字和组对齐；列并行切分时，按输出通道切分各参数并复制完整的 `input_scale`。

## INT8 与 E4M3

INT8 模式有校准数据时，采用 SmoothQuant 的逐输入通道平滑，α 取 0.5。用输入与权重的逐通道绝对最大值计算 `sqrt(amax(x) / amax(w))`，限制在 [1/64, 64]。无信号通道或无校准数据时采用 1。FP8 直接进行动态量化，忽略静态校准输入。

两种模式都保存 `qweight[N,K]`、`scales[N]`、`input_scale[K]` 和可选偏置。输入每个 token 的步长在运行时生成。逐输出通道切分时需要同步切分 `scales`，沿 K 轴切分时保留完整的 `scales`。在行并行下，各分片会分别估算本地激活的动态步长，多卡结果可能与全宽单卡量化略有差异。

## 用同一份权重比较两条解码路径

```python
import torch
from torch import nn
from qdecode.quant import linear_from_state_dict, quantize_linear

layer = nn.Linear(896, 128, dtype=torch.float16, device="cuda")
x = torch.randn(1, 1, 896, dtype=torch.float16, device="cuda")
calib = torch.randn(32, 896, dtype=torch.float16, device="cuda")
with torch.inference_mode():
    ref = quantize_linear(layer, "w4a16", calibration=calib, group_size=128)
    fused = linear_from_state_dict(
        ref.state_dict(), "w4a16", group_size=128, use_cuda_kernel=True
    )
    y_ref, y_cuda = ref(x), fused(x)
    print("最大绝对误差", (y_ref.float() - y_cuda.float()).abs().max().item())
```

只有请求启用 CUDA 扩展、设备为 CUDA、输入与步长同为 FP16 或同为 BF16 且展平后有 1 至 8 行时，W4 才调用融合内核。其他输入走参考路径。若首次编译失败，会直接抛出异常，避免在基准测试中掩盖后端选择错误。

`W4Linear.dequantize()` 会分配完整的浮点权重，只适合离线对照。常规推理和量化搜索均按输出通道分块处理。用于对照的公式为 `F.linear(x / q.input_scale, q.dequantize(), q.bias)`。保存时需在模型元数据中另外记录模式和组宽，以便使用 `linear_from_state_dict` 重建。

W8A8 和 FP8 的 O/down 行并行层在计算激活步长前对每个 token 的绝对最大值做一次跨卡 MAX 归约。这样不同分片使用相同的输入尺度。W4A16 仅量化权重，不需要这次额外通信。

参考路径的测试入口是 `python -m pytest tests/test_quant.py`。该文件中涉及真实编译的集成用例需先设置环境变量 `QDECODE_TEST_CUDA=1`。示例和测试用例均不代表实测结果。
