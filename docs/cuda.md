# W4A16 投影算子

此页说明编译目标与验证方法。尚未在 RTX 5060 或双 H200 上运行，未生成数值对照结果或 Compute Sanitizer 通过记录。

## 计算与格式

`qdecode.cuda_ext.gemv` 和 `qdecode.cuda_ext.gemm` 接收相同的 `(x, packed, scales, zeros, group_size)`。所有张量必须是同一 CUDA 设备上的连续二维张量，分组沿输入维度 K 进行。激活和缩放必须同为 FP16 或同为 BF16。不同来源的 AWQ 检查点可能采用不同的打包方向、置换或零点约定，导入前需转换到下表格式。

| 参数 | 类型 | 形状 |
| --- | --- | --- |
| x | float16 / bfloat16 | M × K |
| packed | int32 | N × ceil(K / 8) |
| scales | float16 / bfloat16 | N × ceil(K / group_size) |
| zeros | uint8 | N × ceil(K / group_size) |
| 输出 | float16 / bfloat16 | M × N |

对输入列 `k` 和输出通道 `n`，以无符号方式解释一个 32 位字。低四位存储该字中的第一项，零点是未打包的 0 到 15 整数。

```python
word = int(packed[n, k // 8]) & 0xffffffff
q = (word >> (4 * (k % 8))) & 15
g = k // group_size
w = (q - int(zeros[n, g])) * float(scales[n, g])
```

## 两种计算路径

- [GEMV](../qdecode/csrc/gemv.cu) 让每个 warp 计算一个输出元素，按字读取权重，在寄存器中反量化，以 FP32 累加并归约，最后以输入精度写回。它支持多行输入。
- [Tensor Core GEMM](../qdecode/csrc/gemm.cu) 要求 SM80 及以上。每个线程块计算 32 × 32 个输出，沿 K 每次推进 32 列。四个 warp 各负责一个 16 × 16 子块，共享激活和反量化后的权重。共享内存中每行留 40 个元素，块内线程在写入后和复用缓冲前同步。WMMA 的乘数为 FP16 或 BF16，累加器为 FP32。权重在乘法前已舍入到激活精度，因此输出可能与 GEMV 有差异。

启用原生路径后，[自动分派](w4-dispatch.md)优先使用离线表。未命中时，1 ≤ M ≤ 8 选择 GEMV，M > 8 在 SM80 及以上选择 GEMM，较早架构使用 PyTorch。`legacy` 对 M > 8 始终使用 PyTorch。M 为本次投影的实际输入行数。

## 边界与执行流

- GEMV 在 `K = 896`、`group_size = 128` 时，每个通道含 7 组、112 个压缩字。第 4 轮只有 lane 0 到 15 持有有效字。其余 lane 跳过读取，保留此前的累加值并参加归约。提前退出 warp 会使归约结果错误。
- GEMM 对 M、N、K 的不完整分块补零，写回时仅保留有效输出。全部线程都参加块内同步。权重按 [N, K] 行主序写入共享内存，WMMA 将其按 [K, N] 列主序读取。
- 组宽为 128、K 为 8 的整数倍且输入起始地址按 16 字节对齐时，一次读取 8 个 16 位激活值。其余情形按有效元素索引读取，支持不满 8 项的尾字、跨组压缩字和带偏移的连续张量。
- C++ 入口检查形状、数据类型、连续性及设备。设备保护器临时切换到输入卡，算子在该卡的当前 PyTorch 流执行，返回后恢复原设备。启动错误立即检查，异步错误由后续同步点暴露。

## 编译

在仓库根目录使用已安装 CUDA 版 PyTorch、对应 CUDA Toolkit、兼容主机编译器和 Ninja 的 Linux 环境。示例目标为 CUDA 13.0。PyTorch 和 nvcc 都须支持所选架构。只给一类 GPU 构建时，H200 选 `9.0`，RTX 5060 选 `12.0`。两张 H200 仍然只需 `9.0`。

```bash
export TORCH_CUDA_ARCH_LIST="9.0;12.0"
export TORCH_EXTENSIONS_DIR="$HOME/.cache/qdecode/cu130"
export MAX_JOBS=2
export QDECODE_BUILD_VERBOSE=1
python -c 'from qdecode.cuda_ext import load_extension; load_extension()'
```

切换 PyTorch、CUDA 或 C++ ABI 时请使用独立缓存目录。双进程推理前可先完成上述单进程编译。加载和编译不会在导入包时触发。

## GEMV 数值与访存验证

下列命令均从项目根目录执行，pytest 需要安装开发依赖。

```bash
python -m pytest -q tests/test_cuda_ext.py
CUDA_VISIBLE_DEVICES=0 python -m scripts.sanitize --tool numeric --out reports/cuda/card0
CUDA_VISIBLE_DEVICES=0 python -m scripts.sanitize --tool all --out reports/cuda/card0
CUDA_VISIBLE_DEVICES=1 python -m scripts.sanitize --tool all --out reports/cuda/card1
```

最后一条只适用于存在第二张 GPU 的机器。单卡检查应保留各自的报告目录。跨卡保护测试要求同时可见两张卡。双卡张量并行的通信与生成一致性需单独验证。

数值对照以固定种子独立生成 10 组数据。参考端在 CPU 上使用解包前的整数值、FP16 量化参数及 FP32 矩阵乘，最终舍入到 FP16。比较阈值为 `atol=1e-3`、`rtol=2e-3`，每组记录最大绝对误差。这项检查只衡量内核与同一组量化权重的参考实现之间的差异，不能替代模型量化质量评估。

| 工具 | 要查看的问题 |
| --- | --- |
| memcheck | 非法地址、错位访存 |
| initcheck | 全局内存未初始化读取 |
| synccheck | 无效同步或线程参与掩码 |
| racecheck | 共享内存访问竞争 |

`--tool all` 逐项启动独立进程，也可以将 `all` 换成任一工具名。每一项保留独立的 `.log`，只有外层检查进程成功退出才发布对应的数值对照 `.json`。日志和清单需要结合起来查看，尤其应核对是否存在设备不支持、未插桩、警告以及跳过检查等情况。

`run_status.json` 仅记录本次命令所选的项目。键是工具名称，值为未结束时的 `null` 或完成后的退出码。0 表示工具退出正常且已收到数值文件，86 是约定的 Sanitizer 错误码，87 表示未收到数值文件，127 表示未能启动进程。其他非零退出码原样保留。重复执行会替换本次选中的同名报告，建议每次运行使用单独目录。

GEMV 不在共享内存中交换数据。上面 10 组数值对照和四种 Sanitizer 仅针对 GEMV，不能据此判断 GEMM 的共享内存访问是否正确。`racecheck` 也无法验证跨流依赖。固定投影的流间等待及输出缓冲生命周期见 [CUDA Graph 说明](cuda-graph.md)。
