# 双卡张量并行验收

该入口使用本地随机模型检查 W4 权重切分、行并行归约和 KV 缓存解码。它不需要模型下载、原始语料或 tokenizer。以下命令供实际验收使用，仓库没有预置通过结果。

## 双 H200

在同一台机器的仓库根目录执行。需可见两张 GPU、已安装支持 NCCL 的 CUDA 版 PyTorch、匹配的 CUDA Toolkit 和 Ninja。默认启用原生 W4A16 扩展。

```bash
export CUDA_VISIBLE_DEVICES=0,1
export TORCH_CUDA_ARCH_LIST=9.0
torchrun --standalone --nproc-per-node=2 -m scripts.check_tp \
  --device cuda --steps 8 --out reports/tp_check.json
```

若希望分离编译问题与张量切分问题，可以追加 `--no-native`，并使用独立的报告路径。该路径通过 PyTorch 反量化后执行矩阵乘法。

## 双进程 CPU 检查

```bash
torchrun --standalone --nproc-per-node=2 -m scripts.check_tp \
  --device cpu --out reports/tp_cpu.json
```

CPU 路径使用 Gloo、INT4 权重和 FP32 激活，只覆盖分片和通信逻辑。该结果无法证明 NCCL、FP16 或 CUDA 内核通过。

## 验收范围

1. 仅 rank 0 启动单进程导出器。固定种子的两层 Qwen2 风格模型使用 256 维隐藏层、8 个 Q 头、2 个 KV 头和 1792 维 FFN。使用 2 × 16 个随机 token 校准，并以 128 为组宽生成一份本地临时存档。两进程共享同一路径，结束时清理。
2. rank 0 以 TP=1 读取该存档取得基准。两个 rank 以 TP=2 分片读取同一份量化结果。O 投影每卡 K=128，down 投影每卡 K=896，后者恰有七组。注意力统一使用 PyTorch 显式计算，避免把切换后端的差异混入检查。
3. 两边从相同的 5 个输入 token 开始，各自贪心解码。第一个生成步骤比较完整提示词的 logits，此后每次使用独立的 KV 缓存。两个 rank 每步先计算下一个 token 再交换结果，出现分歧时同时停下。
4. `passed` 要求两卡的全部 logits 均有限且接近 TP=1，两个 rank 的输出序列完全相同，且与 TP=1 一致。CUDA 使用 `atol=rtol=0.005`，CPU 使用 `atol=rtol=0.00002`。判据为逐元素绝对差不超过 `atol + rtol × abs(reference)`。

报告中的 `max_abs` 取两个 rank 相对于参考 logits 的最大绝对差，非有限值出现时为 `null`。`tokens_equal` 仅比较两个 rank，`matches_tp1` 还检查单卡参考。若 `status` 为 `incomplete`，说明执行未完成；请结合 torchrun 的退出码和日志排查。该验收不测量真实 32B 模型的准确率或吞吐量。
