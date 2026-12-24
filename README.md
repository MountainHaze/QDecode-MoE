# QDecode Runtime · 大模型量化推理与 MoE 优化

QDecode 通过 PyTorch C++/CUDA Extension 实现 W4A16 推理，支持 Qwen3-Coder-30B-A3B 稀疏推理和 Qwen2.5-Coder-32B 稠密基准。运行时直接读取本地 safetensors，逐层校准和导出，按张量并行分片加载。W4A16 投影可按本卡输入形状选择 GEMV、Tensor Core GEMM 或 PyTorch 参考实现。

**验证状态**　当前版本包含算子对照、双卡测试和基准采集脚本。目标 GPU 的测试结果尚未采集。

| 入口 | 适用范围 |
|---|---|
| [Docker 与 Compose 部署](docs/deployment.md) | 单卡 RTX 5060、双 H200 稠密模型与双 H200 MoE 共用开发镜像 |
| [W4A16 分派与调优](docs/w4-dispatch.md) | 按形状离线选核，推理时查表，支持手动指定路径 |
| [CUDA Graph](docs/cuda-graph.md) | `--qkv-graph` 为单 token 解码重放每层 Q/K/V 投影，也可单独捕获 W4 投影 |
| [Qwen3-Coder-30B-A3B](configs/h200x2-moe.json) | 48 层、每层 128 个专家、Top-8 路由、BF16 和 W4A16 混合精度、TP 与 EP 对照 |
| [全专家校准](docs/moe-calibration.md) | 每个专家都用全样本统计，验证 gate/up 与 down 两类覆盖计数 |
| [专家布局](docs/moe-layout.md) | 下投影 K=384 和 768，校验 INT4 打包复原与稀疏输出 |
| [RTX 5060 配置](configs/rtx5060.json) | 单卡 SM120。使用较小的 Qwen2.5 模型验证构建、生成和量化流程 |
| [双 H200 配置](configs/h200x2.json) | Linux、CUDA 13.0、SM90、NCCL。目标为 Qwen2.5-Coder-32B，TP=2 |
| [CUDA 说明](docs/cuda.md) | 打包格式、尾部分组、当前流、GEMV 的 10 组数值对照及四种 Sanitizer |
| [量化设计](docs/quantization.md) | W4A16 激活感知校准、W8A8 SmoothQuant、E4M3 FP8 |
| [注意力](docs/attention.md) | GQA、缓存偏移、softcap、掩码、SDPA 及 FlashAttention 2/4 |
| [并行检查](docs/tp-check.md) | 以同一份权重比较 TP=1 和 TP=2，校验跨卡 token |
| [逐步运行](docs/commands.md) | 独立构建、校准、中文交互、基准、错误定位 |
| [参考资料](docs/references.md) | 官方接口、算法来源和格式差异 |

## Docker 快速入口

按[部署指南](docs/deployment.md)配置挂载目录并构建镜像。Compose 提供 `rtx5060`（单卡小模型）、`h200x2`（双卡稠密模型）、`h200x2-moe`（双卡 MoE）三个服务。`docker compose run --rm rtx5060` 默认只显示命令行帮助。完整验收需显式指定 `python docker/verify.py`，例如 `docker compose run --rm rtx5060 python docker/verify.py`，会占用 GPU 并写入权重和日志。

## W4A16 投影路径

启用 `--native` 后，`auto` 优先查找匹配本卡投影的调优记录。未命中时，1–8 行走 GEMV，超过 8 行在 SM80 及以上走 WMMA GEMM，较早架构回退到 PyTorch。MoE 中行数指单个专家收到的 token 数。`--w4-kernel legacy` 保留原来的 1–8 行 GEMV、其余行 PyTorch 策略。默认阈值尚未在目标卡上测量。

- **Python**　[扩展加载器](qdecode/cuda_ext.py)通过 `torch.utils.cpp_extension.load` 编译绑定和两个 CUDA 源文件。[投影层](qdecode/quant.py)按[分派策略](qdecode/dispatch.py)调用 `torch.ops.qdecode_native.gemv`、`torch.ops.qdecode_native.gemm` 或 PyTorch 参考路径。
- **C++**　[算子绑定](qdecode/csrc/binding.cpp)通过 `TORCH_LIBRARY` 定义算子，注册 CUDA 实现，检查张量形状、类型和设备，并在输入设备的当前 CUDA 流上启动内核。
- **CUDA C++**　[GEMV 内核](qdecode/csrc/gemv.cu)在寄存器中解包权重并用 warp 归约。[GEMM 内核](qdecode/csrc/gemm.cu)在共享内存中复用激活和反量化权重，使用 WMMA 做矩阵乘法。两者均以 FP32 累加。

## 技术笔记

- [32B 量化基准](reports/01-性能基准与指标口径.md)和 [CUDA GEMV 越界复盘](reports/02-CUDA越界复盘.md)
- [MoE 全专家校准](reports/03-MoE量化与校准.md)和 [双卡并行与注意力](reports/04-双卡并行与注意力.md)
- [常见问题与调试](reports/05-踩坑与Bug清单.md)和 [复现与验收手册](reports/06-复现与验收手册.md)

## 安装

建议在 Linux 独立 Python 环境中使用。先按目标 GPU 安装带 CUDA 的 PyTorch、匹配的 CUDA Toolkit、宿主 C++ 编译器和 Compute Sanitizer。安装 PyTorch wheel 后仍需可用的 nvcc。双 H200 的验收入口要求 cu130 和 CUDA Toolkit 13.0，RTX 5060 要求编译器支持 compute_120。以下命令均从本仓库的根目录执行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[dev]"
```

模型目录需包含 config.json、本地 tokenizer、原始浮点 model.safetensors 或分片索引和对应权重。支持稠密 Qwen2 和每层均为稀疏 FFN 的 Qwen3 MoE，未实现滑动窗口或缩放 RoPE。项目不携带模型、密钥或训练语料，不会自动拉取模型。若选择外部 FlashAttention，请另行安装与硬件及 PyTorch 匹配的版本。

## Qwen3-Coder-30B-A3B · 双 H200

这里以官方 Instruct 权重为例。使用单独存放的原始 BF16 safetensors 和独立专家键名。模型投影宽度为 32 × 128 = 4096，残差宽度为 2048。注意力和专家投影按组量化为 INT4，路由器、归一化、嵌入和输出头保留 BF16。

```bash
export CUDA_VISIBLE_DEVICES=0,1
export QDECODE_MODEL=/models/Qwen3-Coder-30B-A3B-Instruct
python -m scripts.make_proxy --model "$QDECODE_MODEL" --out artifacts/moe-proxy.txt
python -m scripts.acceptance --profile h200x2-moe --model "$QDECODE_MODEL" \
  --text artifacts/moe-proxy.txt --chat --out artifacts/moe-run01
```

全模型验收包含单进程逐层校准、布局小用例、以相同输入分别测量 BF16 和 W4A16 下的 TP=2 和 EP=2。`weights/expert-coverage.json` 按层、按专家保存覆盖计数。完整配置有 6144 条专家记录。报告分开列出两种布局及其精度对照。

仅需检查专家分片和打包时，下面的独立用例使用小型随机权重。它不加载 30B 模型。

```bash
torchrun --standalone --nproc-per-node=2 -m scripts.check_moe --device cuda --out artifacts/moe_check.json
torchrun --standalone --nproc-per-node=2 -m qdecode generate --model artifacts/moe-run01/weights \
  --expert-layout ep --native --chat --interactive
```

第二条命令需要先导出权重。将 `--expert-layout ep` 改成 `--expert-layout tp` 即可切换专家布局。两种布局下注意力均按头切分。全专家校准的成本显著高于仅观察命中专家，建议先用小规模配置验证存档路径。

## Qwen2.5-Coder-32B · 稠密模型双卡验收

替换下方模型路径。也可跳过代理文本生成，直接用自备 UTF-8 校准语料。使用新的输出目录，确保可容纳量化权重和日志。

```bash
export CUDA_VISIBLE_DEVICES=0,1
export QDECODE_MODEL=/models/Qwen2.5-Coder-32B
python -m scripts.make_proxy --model "$QDECODE_MODEL" --out artifacts/proxy.txt
python -m scripts.acceptance --profile h200x2 --model "$QDECODE_MODEL" \
  --text artifacts/proxy.txt --out artifacts/h200-run01
```

入口先核对硬件和模型维度，再依次执行扩展构建、四种 Sanitizer、小模型并行对照、128 × 512 校准、浮点与 W4A16 测量、中文问答及报告生成。任一阶段失败会停止后续步骤。原始日志和权重均在输出目录，比较结果写入 `report.md`。中文回答见 `chinese.log`，需另外判断内容质量。

## RTX 5060 单卡

```bash
export CUDA_VISIBLE_DEVICES=0
export QDECODE_MODEL=/models/Qwen2.5-Coder-0.5B
python -m scripts.make_proxy --model "$QDECODE_MODEL" --tokens 1024 --out artifacts/small.txt
python -m scripts.acceptance --profile rtx5060 --model "$QDECODE_MODEL" \
  --text artifacts/small.txt --out artifacts/rtx-run01
```

单卡默认使用 8 × 128 校准样本，跳过跨卡对照。禁止将单卡小模型的结果标成双 H200 或 32B 数据。完整硬件验收会占用 GPU 和磁盘，普通开发只需选用下面的小型测试。

## 测试入口

```bash
python -m pytest -q tests/test_attention.py tests/test_model.py tests/test_quant.py tests/test_checkpoint.py tests/test_report.py
python -m pytest -q tests/test_moe*.py
python -m pytest -q tests/test_cuda_ext.py tests/test_bf16_cuda.py
python -m scripts.sanitize --tool all --out artifacts/sanitizer
torchrun --standalone --nproc-per-node=2 -m scripts.check_tp --device cuda --out artifacts/tp_check.json
```

CPU 部分用小型随机模型。启用额外对照时，`QDECODE_TEST_HF=1` 用本地随机 Qwen2 对齐 Transformers，`QDECODE_TEST_CUDA=1` 比较校准后的解码内核，`QDECODE_TEST_FLASH=flash2` 或 `flash4` 选择外部后端。

## 源码导航

1. [校准](qdecode/calibrate.py) 使用前向钩子采样，按层释放权重，保存分片索引和 token 摘要。
2. [量化](qdecode/quant.py) 依据校准误差选择输入缩放，导出 INT4、INT8 或 FP8 存储。
3. [加载](qdecode/weights.py) 按 rank 切片。[模型](qdecode/model.py) 串起 RoPE、GQA、SwiGLU 和 KV 缓存。
4. [C++ 绑定](qdecode/csrc/binding.cpp) 负责 GEMV 和 GEMM 的形状校验和 CUDA 流选择。[投影图](qdecode/cuda_graph.py) 管理固定形状的输入和图重放。
5. [生成和计时](qdecode/generation.py) 共用同一条生成路径。[报告](scripts/report.py) 读取每轮原始记录重新计算指标。
