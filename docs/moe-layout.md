# Qwen3-Coder 专家布局与验收

对照脚本使用一个合成的 Qwen3 稀疏前馈层，保留专家中间宽度 768、Top-8 和 W4 分组宽度 128。将专家数缩小到 16、隐藏宽度缩小到 128。验证对象是分片与算子逻辑，不能据此推断 Qwen3-Coder-30B-A3B-Instruct 整模的生成质量、吞吐量或显存。

## 两种布局

投影权重按 `[输出, 输入]` 存储。每个 int32 压缩字存 8 个连续的 INT4 码，输入列索引最小的码占低四位。零点按组以 uint8 保存。路由门和输入在两卡复制。

| 每个 rank | TP=2 | EP=2 |
| --- | --- | --- |
| 专家编号 | 全部 0–15 | 0–7 或 8–15 |
| gate 和 up | 切输出通道，各 384 行 | 每个本地专家保留 768 行 |
| down 输入宽度 K | 384 | 768 |
| down 每行压缩字 | 48 | 96 |
| down 每行分组数 | 3 | 6 |

TP 同步切分 gate 和 up 的输出行以及 down 的输入列。down 的激活尺度沿 K 切，gate 和 up 的激活尺度复制。EP 按全局专家号连续分区，保留本地专家的完整投影。输入已复制，各卡先累加本地贡献，再对 FP32 输出求和。即使某个 rank 本次未被路由选中，也必须带着全零贡献参与归约。

## 无集群检查

从项目根目录执行以下命令，无需初始化进程组。

```bash
python -m pytest -q tests/test_moe_layout.py
```

用固定十六进制字验证低位顺序、有符号字及尾部补位。测试在单进程中分别构造两个逻辑 rank，重建打包权重、零点、组尺度和激活尺度。将两个局部贡献相加，与原始码值直接展开的 FP32 结果比较。这部分测试不能代替跨卡通信检查。

## 双进程检查

```bash
# 双 H200，默认 BF16 和原生 W4 解码
export TORCH_CUDA_ARCH_LIST=9.0
torchrun --standalone --nproc-per-node=2 -m scripts.check_moe \
  --device cuda --out reports/moe_check.json

# 可选的 CPU / Gloo 路径
torchrun --standalone --nproc-per-node=2 -m scripts.check_moe \
  --device cpu --out reports/moe_cpu.json
```

可用 `--dtype float16` 切换 FP16，或以 `--no-native` 对照 PyTorch 反量化路径。更换配置时应另指定报告路径。脚本直接在内存中从同一组原始码值构建投影，未走模型下载、校准和检查点导入流程。

1. 两个 rank 分别加载分片，再从实际模块的 buffer 跨卡收集并重建。检查压缩字与各类尺度是否逐项一致，再通过整除和取余独立解包，验证所有码值。
2. 路由分数按 1/8 递增并循环错位，避免 Top-8 临界处并列。比较全局专家编号及重新归一化后的 FP32 权重。
3. 先运行 8 个 token 的混合路由，再单独运行仅选中编号 8–15 的首个 token。后者检查 EP 的 rank 0 零命中。两个 rank 的最终结果必须一致。
4. FP32 基准从原始码和量化参数直接构造稠密权重，计算全部专家，再按对应概率加权求和。逐元素容差为 `atol + rtol × abs(reference)`。BF16 的绝对与相对容差为 0.005、0.02，FP16 为 0.0008、0.003，FP32 为 0.00001、0.00003。

报告使用 `layouts.tp` 和 `layouts.ep` 分别保存本地专家数量、K、分组数、打包一致性、路由一致性、跨卡一致性和输出最大绝对误差。顶层 `passed` 仅在两种布局均满足全部判据时为真。`status=incomplete` 表示尚未完成或运行中断。仓库没有预填实测数据。
