# 固定形状的 W4 投影与 Q/K/V 图重放

`W4ProjectionGraph` 支持单个 `W4Linear` 或一组共用输入的 W4 投影。构造时在独立流上预热并捕获，后续更新静态输入并重放。每个投影保留自己的输入缩放、打包权重和偏置。

## 接入日常生成

在 `generate` 或 `bench` 上加 `--native --qkv-graph` 即可显式开启。示例沿用[部署指南](deployment.md)中的量化权重路径。

```bash
docker compose run --rm h200x2-moe \
  torchrun --standalone --nproc-per-node=2 -m qdecode generate \
  --model /artifacts/h200x2-moe/moe01/results/weights \
  --native --qkv-graph --expert-layout ep --chat --interactive
```

[模型加载后](../qdecode/cli.py)，每个 rank 为每层注意力建立一张本卡 Q/K/V 图。每张图接收一个 `[1, 1, hidden_size]` 张量，三个投影共享一次输入复制。只有 batch 和序列长度均为 1 时重放。多 token 预填充仍使用普通的[形状分派](w4-dispatch.md)。Q/K 归一化、旋转位置编码、KV 缓存、注意力、MoE 路由和跨卡通信均在图外执行。

默认关闭此选项。`bench` 在计时前完成捕获，日志用 `qkv_graph_layers` 记录启用的层数。移除 `--qkv-graph` 即可使用相同选核策略的普通执行路径。离线调优脚本的 `--graph` 仅记录单个投影的重放时间，无法替代对整模型的评估。

## 最小对照

先按 [项目说明](../README.md) 安装 CUDA 版 PyTorch、编译器和扩展依赖。在当前进程尚未开始并发推理时构造图。下面用随机权重检查七组边界，CPU 对照可以设置 `enabled=False`，同时将模型与输入放到 CPU 并使用 FP32。

```python
import torch
from qdecode.cuda_graph import W4ProjectionGraph
from qdecode.quant import quantize_linear

dense = torch.nn.Linear(896, 256, device="cuda", dtype=torch.float16)
layer = quantize_linear(dense, "w4a16", group_size=128, use_cuda_kernel=True)
example = torch.randn(1, 896, device="cuda", dtype=torch.float16)
run = W4ProjectionGraph(layer, example, warmup=3)
assert run.captured

x = torch.randn_like(example)
first = run(x)
second = run(torch.zeros_like(x))
torch.testing.assert_close(first, layer(x))
torch.testing.assert_close(second, layer(torch.zeros_like(x)))
```

## 使用约束

- 一张图绑定固定的投影、完整输入形状、数据类型和设备。重放支持非连续输入，内部会复制到连续的静态缓冲。需要不同的批量时，按实际热度为少量常用形状单独构造实例，其余形状直接调用原层。
- 捕获前先加载目标权重并配置好调度策略。权重地址、分组参数、原生开关或调度对象变化后，需要重新捕获。不要在推理期间并发修改权重或对层做原地迁移。图会固定当时的算子选择，重放不会重新查询离线调优表。
- 预热完成后才开始捕获，首次 JIT 编译和初始化发生在预热阶段。捕获时应暂停进程中的其他 CUDA 工作。不要在外层 CUDA Graph 捕获区域中创建或调用该包装器。详情见 [PyTorch CUDA Graph 使用限制](https://docs.pytorch.org/docs/2.9/notes/cuda.html#constraints)。
- 每个实例在固定的非默认流上串行重放。调用流通过事件等待结果，无需每步同步整卡。传入的张量应已在调用流就绪。返回值为独立推理张量，下一次重放不会覆盖它。若继续跨流传递输出，调用方仍需建立自己的流依赖。
- `enabled=False` 显式运行普通前向。捕获错误会抛出异常，避免基准中把回退路径误计为 CUDA Graph。每个实例持有静态缓冲和图关联的显存，避免为每个专家和所有可能的批量预建图。

## 怎样验收

```bash
python -m pytest -q tests/test_cuda_graph.py -k 'eager_and_input_contract or rejects_invalid'
QDECODE_TEST_CUDA=1 python -m pytest -q -ra tests/test_cuda_graph.py
```

CUDA 用例覆盖 FP16/BF16、1/8/9/32 行、K=384/768/896/897，以及跨流调用、输出独立性和失效的权重绑定。需要 NVIDIA GPU 与完整工具链。测试对照的是同一层在普通前向和重放时的结果，原生内核自身的数值误差另行检查。

性能比较固定同一权重、输入形状、精度与所选内核。分别记录首次构造成本和稳态延迟。稳态计时要包含输入复制、输出克隆和流间等待，并单列图占用的显存。单次小投影节省的启动开销可能低于这些成本，是否启用应以目标设备上的端到端结果决定。
