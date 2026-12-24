# W4A16 形状分派与离线选核

对一张卡上的一次投影，输入形状为 `[M, K]`，权重为 `[N, K]`，输出为 `[M, N]`。`M` 是该投影实际收到的行数。MoE 先做 Top-8 路由，再依据每个专家自己的行数选核。同一个预填充请求中，不同专家可以走不同路径。

## 1　开关与行为

`generate` 和 `bench` 在 CUDA W4A16 权重上使用 `--native` 启用分派。省略该开关时走原有 PyTorch 路径。`--backend` 只控制注意力实现。

| `--w4-kernel` | 行为 |
|---|---|
| `auto`（默认） | 优先查 `--w4-table`，未命中时 M 为 1 到 8 选 GEMV，M 大于 8 且 GPU 为 SM80 及以上选 GEMM，其余走 PyTorch |
| `legacy` | M 为 1 到 8 选 GEMV，其他大小使用 PyTorch，方便与旧版本比较 |
| `gemv` | 强制使用 [warp 归约内核](../qdecode/csrc/gemv.cu) |
| `gemm` | 强制使用 [Tensor Core 内核](../qdecode/csrc/gemm.cu)，不支持的 GPU 会报错 |
| `torch` | 强制使用分块反量化和 `F.linear`，便于固定其他参数做对照 |

8 行是初始经验阈值，尚无目标设备的交叉点测量。`--w4-table` 只能与 `auto` 一起使用。表在模型加载时读取一次，所有 W4 层共享只读映射。推理中没有在线试跑、计时或文件写入。

### 两种 CUDA 路径怎样复用权重

- **GEMV**　一个 warp 负责一个输出元素。每个 lane 解包一个 32 位字内的 8 个 INT4 码，用 FP32 反量化、乘加并归约。只有仍持有有效字的 lane 才读取对应组的 scale 和 zero。
- **GEMM**　每个线程块用 4 个 warp 计算 32 × 32 输出，沿 K 每次推进 32。激活与反量化权重放在两块行跨度为 40 的共享内存中。每个 warp 计算 16 × 16 子块，使用 WMMA 进行 FP16 或 BF16 乘法和 FP32 累加。不展开整层浮点权重。权重在进入 WMMA 前舍入，输出与 GEMV 可能有小幅差异。
- **访存**　组宽为 128、K 可被 8 整除且激活首地址按 16 字节对齐时，每个线程用 `uint4` 读取 8 个激活。GEMM 将解包后的 8 个权重也按 16 字节写入共享内存。其他布局逐元素处理，尾部填零或跳过。完整布局见[算子说明](cuda.md)。

## 2　选择本卡形状

表键包括 `M、N、K、group_size、dtype`。下表按仓库的 [MoE](../configs/h200x2-moe.json) 和[稠密](../configs/h200x2.json) 配置列出分片后的 `N × K`。以模型实际导出精度和分组宽度为准。

| 投影 | Qwen3 MoE，TP=2 | Qwen3 MoE，EP=2 | Qwen2.5 32B，TP=2 |
|---|---|---|---|
| Q | 2048 × 2048 | 2048 × 2048 | 2560 × 5120 |
| K、V 各自 | 256 × 2048 | 256 × 2048 | 512 × 5120 |
| O | 2048 × 2048 | 2048 × 2048 | 5120 × 2560 |
| gate、up 各自 | 384 × 2048 | 768 × 2048 | 13824 × 5120 |
| down | 2048 × 384 | 2048 × 768 | 5120 × 13824 |

MoE 的 EP 只改变专家归属，注意力仍按 TP 切分。以 down 投影为例，TP 拆分 768 维中间结果，每张卡只接收 384 维。EP 把完整专家放在一张卡上，因此同一投影的输入为 768 维。两种形状需要各自的记录。

## 3　显式生成调优表

以下命令供目标设备使用。先按[部署文档](deployment.md)准备目录和镜像。调优会占用一张卡并触发扩展编译。脚本生成合成输入，无需模型或校准集。不要在另一张卡上同时运行共享同一输出文件的任务。

```bash
# H200 上按 BF16 调优，包含两种专家布局与注意力。单进程默认使用容器内设备 0。
docker compose run --rm h200x2-moe python -m scripts.tune_w4 \
  --dtype bfloat16 --rows 1 2 4 8 9 16 32 64 128 512 \
  --projection 2048x384 --projection 2048x768 \
  --projection 384x2048 --projection 768x2048 \
  --projection 2048x2048 --projection 256x2048 \
  --group-size 128 --warmup 3 --repeats 15 --graph \
  --out /artifacts/h200-w4.json

# RTX 5060 上的 FP16 小模型示例，896 对应 7 个 128 宽的分组。
docker compose run --rm rtx5060 python -m scripts.tune_w4 \
  --dtype float16 --rows 1 4 8 9 16 32 128 \
  --projection 896x896 --projection 128x896 \
  --projection 4864x896 --projection 896x4864 \
  --out /artifacts/5060-w4.json
```

省略 `--projection` 时只调优 `2048x384` 和 `2048x768`。稠密 32B 可按上表指定投影，用 `h200x2` 和 `--dtype float16` 生成独立表。每次输出使用新文件名。

[调优脚本](../scripts/tune_w4.py)为每个形状生成同一份随机输入与 INT4 权重，用 PyTorch 投影作为参考。FP16 合成输入的绝对和相对容差分别为 0.005、0.01，BF16 均为 0.04。任一候选超差即停止，不发布该轮调优表。

每个候选先预热，再用当前流的 CUDA 事件逐次计时。计时包含输入缩放、投影及输出整形，合成层不含偏置。`samples_ms` 保存原始样本，`median_ms` 保存三条路径的中位数，`winner` 取普通执行时中位耗时最小的实现。可选的 `--graph` 只对胜出实现另计单投影重放耗时，包含静态输入更新和输出复制，单列于 `graph`。该结果不能直接用于推算整模型吞吐或双卡通信开销。

## 4　加载与回退

示例使用已导出的 MoE 模型。两张同型号 H200 可以读取同一份表。

```bash
docker compose run --rm h200x2-moe \
  torchrun --standalone --nproc-per-node=2 -m qdecode generate \
  --model /artifacts/h200x2-moe/moe01/results/weights --native \
  --w4-table /artifacts/h200-w4.json --expert-layout ep --chat --interactive
```

- [加载器](../qdecode/dispatch.py)校验 GPU 型号、计算能力、PyTorch 和 CUDA 版本以及算子源码摘要。遇到版本不符、重复形状、未通过数值核验、计时缺失或胜出记录不一致会报错。双卡入口核对各 rank 加载的表摘要与策略。
- 表本身有效但没有对应的形状或精度时，使用 `auto` 阈值。基准日志中的 `w4_dispatch.entries` 是加载的记录条数，不代表实际命中次数。
- 移除 `--w4-table` 可以恢复默认阈值策略。要回到旧版预填充路径，使用 `--native --w4-kernel legacy`。如需[单 token Q/K/V 图重放](cuda-graph.md)，在生成或基准命令中另加 `--qkv-graph`。
