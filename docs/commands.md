# 分步调用

所有示例均使用本地文件。先在项目根目录按 [README](../README.md) 安装依赖。输出文件由脚本运行时生成，仓库不预置测试结果。

## 构建

Linux 双 H200 使用下面的环境。若一份构建要覆盖两种架构，且 nvcc 支持它们，可设 `TORCH_CUDA_ARCH_LIST='9.0;12.0'`。变更工具链时请切换缓存目录。

```bash
export CUDA_VISIBLE_DEVICES=0,1
export TORCH_CUDA_ARCH_LIST='9.0'
export TORCH_EXTENSIONS_DIR="$PWD/.cache/sm90"
export QDECODE_MODEL=/models/Qwen2.5-Coder-32B
python -m qdecode build
```

Windows 单卡可在装好 MSVC 的 x64 开发者 PowerShell 中配置。源代码和构建缓存宜在短英文路径下，避免编译器路径编码差异。单卡只用本地能放下的小模型。双卡 NCCL 命令用于 Linux。

```powershell
$env:TORCH_CUDA_ARCH_LIST = '12.0'
$env:TORCH_EXTENSIONS_DIR = 'D:\qdecode-cache\sm120'
$env:QDECODE_MODEL = 'D:\models\Qwen2.5-Coder-0.5B'
python -m qdecode build
```

模型命令也能单独指定 `--model`、`--cache-dir` 和 `--arch`。可用 `QDECODE_BUILD_VERBOSE=1` 查看 JIT 编译细节。

## 校准与压缩

```bash
python -m scripts.make_proxy --model "$QDECODE_MODEL" --out artifacts/programming.txt
python -m qdecode quantize --model "$QDECODE_MODEL" --text artifacts/programming.txt \
  --samples 128 --length 512 --rows 256 --group-size 128 --batch-size 1 \
  --mode w4a16 --out artifacts/w4
```

校准在单进程中运行。128 × 512 指输入语料的样本数与序列长度，每层每个采样点最多选择 256 行参与缩放决策。记录在 `artifacts/w4/qdecode.json`。使用 `--mode w8a8` 或 `--mode fp8` 时请另设输出目录。FP8 使用运行时动态激活缩放，不依赖离线激活搜索。

## 中文交互

```bash
torchrun --standalone --nproc-per-node=2 -m qdecode generate \
  --model artifacts/w4 --native --backend auto --interactive --tokens 128
```

只有 rank 0 接收输入。每次问题独立建缓存，输入 `/quit` 退出。Instruct 模型可加 `--chat` 使用本地对话模板，基础版不强制套用。若要留存单次回答，可用以下命令。

```bash
torchrun --standalone --nproc-per-node=2 -m qdecode generate \
  --model artifacts/w4 --native --prompt '用中文解释为什么矩阵乘法可以按列拆分。' \
  --tokens 128 > artifacts/chinese.log
```

单卡将 `torchrun --standalone --nproc-per-node=2` 换成 `python`。W8A8、FP8 或浮点模型都要省略 `--native`。`--backend auto` 默认使用 SDPA。使用 `--softcap 30` 时自动改走显式 PyTorch 路径。

W4A16 的 `generate` 和 `bench` 支持 `--native --w4-kernel auto`，可指定 `--w4-table` 加载[离线选核表](w4-dispatch.md)，或加 `--qkv-graph` 启用[单 token 投影图](cuda-graph.md)。容器内的模型与结果路径见[部署指南](deployment.md)。

## 逐项验收

```bash
python -m scripts.sanitize --tool numeric --out artifacts/numeric
python -m scripts.sanitize --tool all --out artifacts/run01/cuda
torchrun --standalone --nproc-per-node=2 -m scripts.check_tp \
  --device cuda --out artifacts/run01/tp_check.json
```

四种工具对应各自的日志、退出码和十组数值对照。退出时如果工具补报错误，脚本不会将临时数值文件当作成功记录发布。双卡小模型对照通过相同的加载器分别解码，检查 logits 差值和逐步 token。

## 两组独立的端到端测量

```bash
PROMPT='用中文解释张量并行中的 all-reduce。'
torchrun --standalone --nproc-per-node=2 -m qdecode bench \
  --model "$QDECODE_MODEL" --prompt "$PROMPT" --tokens 64 --repeats 3 \
  --warmup 1 --backend auto --out artifacts/run01/float.json
torchrun --standalone --nproc-per-node=2 -m qdecode bench \
  --model artifacts/w4 --native --prompt "$PROMPT" --tokens 64 --repeats 3 \
  --warmup 1 --backend auto --out artifacts/run01/quant.json
python -m scripts.report artifacts/run01
```

若要记录分析器数据，可另起独立轮次。不要将带插桩的计时混入对照。

```bash
nsys profile --trace=cuda,nvtx,osrt --output=artifacts/trace \
  torchrun --standalone --nproc-per-node=2 -m qdecode generate \
  --model artifacts/w4 --native --tokens 16
```

## 结果异常时

| 现象 | 先检查 |
|---|---|
| 原生扩展无法编译 | 对比 nvcc 和 torch.version.cuda，确认当前 SM 在编译目标内，检查 ninja 与宿主编译器 |
| TP 分片被拒绝 | 确认每卡 KV 头数为整数。O/down 的每卡 K 维必须同时对齐 8 和 group_size |
| 显存不足 | 用小模型确认流程，降低块长和校准 batch；全精度基线本身必须能放入硬件 |
| 缓存解码偏差 | 使用 torch 后端比对首个不一致位置，再依次排查 RoPE 位置、KV 追加与非方阵掩码 |
| 自动报告拒绝比较 | 逐项查看输入 ID 摘要、模型名与大小、硬件、软件版本、后端、生成长度和重复次数 |
