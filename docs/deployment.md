# Docker 与 Compose 部署

这套配置用于编译 W4A16 扩展、离线生成、量化和分布式验收。任务执行结束后容器退出。模型来自本地挂载，镜像不包含模型权重、校准文本或性能结果。下列命令是操作说明，未在目标设备执行。

## 1　选择运行环境

| Compose 服务及同名 profile | GPU 与架构 | 默认模型子目录 | 验收范围 |
|---|---|---|---|
| `rtx5060` | 1 × RTX 5060，SM120 | `Qwen2.5-Coder-0.5B` | 8 × 128 个校准 token，单卡构建和生成 |
| `h200x2` | 2 × H200，SM90 | `Qwen2.5-Coder-32B` | 128 × 512 个校准 token，TP=2 |
| `h200x2-moe` | 2 × H200，SM90 | `Qwen3-Coder-30B-A3B-Instruct` | 全专家校准，TP=2 与 EP=2 分别比较浮点和 W4A16 |

三个服务复用 [Dockerfile](../Dockerfile) 定义的 Linux 开发镜像 `qdecode:dev-cu130`。基础镜像为 `nvidia/cuda:13.0.3-devel-ubuntu24.04`，容器内使用 Python 虚拟环境和 PyTorch 2.9.1 cu130。保留 nvcc、C++ 编译器、Ninja、Python 开发头文件和 Compute Sanitizer。项目在首次调用原生算子时用 PyTorch 编译扩展，构建镜像阶段无需挂载 GPU。

- **Windows 本地 5060**　使用支持 WSL 2 的 NVIDIA Windows 驱动、Docker Desktop 的 Linux 容器模式和 WSL 2 后端。启用当前发行版的 WSL Integration，以下 Bash 命令在该发行版终端执行。建议将源码与扩展缓存放在 Linux 文件系统，降低跨文件系统编译开销。Windows D 盘模型目录可写成 `/mnt/d/models`。见 [Docker Desktop GPU 配置](https://docs.docker.com/desktop/features/gpu/)。
- **Linux 双 H200**　宿主安装兼容 CUDA 13.0 的 NVIDIA 驱动、Docker Engine、Compose v2 和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)，配置 Docker 的 NVIDIA 运行时。GPU 驱动由宿主提供，容器自带编译工具链。两张卡需要同时分配给同一个容器。

版本依据见 [NVIDIA 镜像列表](https://gitlab.com/nvidia/container-images/cuda/-/blob/master/doc/supported-tags.md) 与 [PyTorch cu130 发行包](https://pytorch.org/get-started/previous-versions/)。默认注意力后端为 `auto`，镜像未安装外部 FlashAttention。

## 2　准备宿主目录和模型

在含有 `compose.yaml` 的仓库根目录操作。首次配置使用下面的命令。已有 `.env` 时保留原文件并按需更新。

```bash
mkdir -p models/calibration artifacts .cache/docker
cp -n .env.example .env
id -u
id -g
```

将 `.env` 中的 `QDECODE_UID`、`QDECODE_GID` 改成当前用户的数值，默认均为 1000。四个挂载目录在容器启动前都要存在，即使只构建算子也要创建空目录。更换宿主路径时，按 [.env.example](../.env.example) 分别设置四个变量。

| 宿主变量 | 宿主默认目录 | 容器路径 | 用途 |
|---|---|---|---|
| `QDECODE_MODELS_DIR` | `./models` | `/models` | 只读。各档位模型子目录的上一级 |
| `QDECODE_CALIBRATION_DIR` | `./models/calibration` | `/calibration` | 只读。自备 UTF-8 校准语料 |
| `QDECODE_ARTIFACTS_DIR` | `./artifacts` | `/artifacts` | 可写。导出权重、日志和报告 |
| `QDECODE_CACHE_DIR` | `./.cache/docker` | `/cache` | 可写。按架构及档位隔离 JIT 缓存 |

只需放置目标档位的浮点模型，目录下应有 `config.json`、分词器文件、原始 `model.safetensors` 或分片索引与对应分片。MoE 模型要求独立专家键。若使用本地模型快照，应确保符号链接在容器挂载路径内也可访问。模型名可通过 `QDECODE_SMALL_MODEL`、`QDECODE_DENSE_MODEL`、`QDECODE_MOE_MODEL` 修改，值相对于 `/models`。

在 `.env` 中用 `QDECODE_5060_GPU` 选择单卡，用 `QDECODE_H200_GPU0` 和 `QDECODE_H200_GPU1` 指定两张不同的宿主 GPU。默认分别使用 `0` 和 `0,1`。不要在容器中再次按宿主物理编号过滤可见卡。Compose 的设备选择见 [GPU 资源声明](https://docs.docker.com/compose/how-tos/gpu-support/)。

## 3　构建一次，按需启动

```bash
# 两个构建命令任选一个，按部署机器选择服务名。
docker compose build rtx5060
# docker compose build h200x2-moe
```

构建需要访问基础镜像仓库、系统软件源、PyTorch cu130 源和 PyPI。运行时使用本地镜像。源码通过 COPY 进入镜像，修改仓库后需要重新构建。直接指定服务名会激活对应的 [Compose profile](https://docs.docker.com/compose/how-tos/profiles/)，无需启动全部服务。

### 仅编译原生扩展

```bash
# 任选目标环境的一条，无需模型权重。
docker compose run --rm rtx5060 python -m qdecode build
# docker compose run --rm h200x2 python -m qdecode build
```

省略服务名之后的命令时只显示 CLI 帮助。单独执行 `build` 只编译和加载扩展，不触发量化、生成、基准或四项 Sanitizer。

### 单卡小模型生成

```bash
docker compose run --rm rtx5060 python -m qdecode generate \
  --tokens 32 --prompt '用中文简要解释矩阵乘法。'
```

这条命令使用 `QDECODE_MODEL` 指向的原始浮点权重。使用量化权重时显式指定 `--model`。只有 W4A16 的原生路径使用 `--native`。

### 完整验收

完整验收会实际编译、运行四类检查、执行离线量化和多轮生成，双 H200 还会执行双卡对照。先确认硬件空闲及磁盘可容纳导出权重。以下三个档位按需选择，避免同时占用同一对 GPU。

```bash
docker compose run --rm -e QDECODE_RUN_ID=small01 rtx5060 python docker/verify.py
docker compose run --rm -e QDECODE_RUN_ID=dense01 h200x2 python docker/verify.py
docker compose run --rm -e QDECODE_RUN_ID=moe01 h200x2-moe python docker/verify.py
```

[容器入口](../docker/verify.py) 从 [硬件配置](../configs) 读取校准规模。默认调用 `scripts.make_proxy` 在实验目录生成编程代理文本。若有自己的数据，放入校准目录并显式指定相对文件名。自备文本不存在时会报错，原脚本不会重复短语料来凑长度。

```bash
docker compose run --rm \
  -e QDECODE_CALIBRATION_FILE=code.txt \
  -e QDECODE_RUN_ID=moe02 h200x2-moe python docker/verify.py
```

每个档位由一个容器启动一个 [scripts.acceptance](../scripts/acceptance.py) 进程。量化阶段使用单进程，双卡对照和基准阶段由该脚本启动两个 rank。外层无需再次添加 `torchrun`。运行结果位于宿主 `artifacts/<服务名>/<实验名>/results/`。未指定实验名时，自动以 UTC 时间创建目录。显式名称重复会拒绝覆盖，失败日志会留在原目录。

| 文件 | 说明 |
|---|---|
| `environment.json`、`build.log` | 设备、工具链、模型规格及扩展构建日志 |
| `cuda/run_status.json` | 四项工具的退出状态，原始输出在同级目录 |
| `weights/qdecode.json` | 量化清单。MoE 另有 `weights/expert-coverage.json` |
| `float.json`、`quant.json` | 默认布局对照。MoE 还需要 `float_ep.json`、`quant_ep.json` |
| `report.md`、`chinese.log` | 汇总与生成样例 |

### 使用已导出的权重

下列路径对应上面的 `small01` 和 `moe01`。如果改过实验名，请同步更新路径。直接调用生成命令时，双卡任务自行使用 `torchrun`。

```bash
docker compose run --rm rtx5060 python -m qdecode generate \
  --model /artifacts/rtx5060/small01/results/weights --native --interactive

docker compose run --rm h200x2-moe \
  torchrun --standalone --nproc-per-node=2 -m qdecode generate \
  --model /artifacts/h200x2-moe/moe01/results/weights \
  --native --expert-layout ep --chat --interactive
```

输入 `/quit` 结束交互。移除容器不会删除宿主目录中的日志和权重。

### 按需开启 W4 优化

`generate` 和 `bench` 在指定 `--native` 后默认按每次投影的实际形状选择 GEMV 或 GEMM。指定 `--w4-kernel legacy` 可以恢复旧策略。要应用[离线调优表](w4-dispatch.md)，将 JSON 放入宿主的结果目录，传入容器路径 `--w4-table /artifacts/h200-w4.json`。单 token 解码还可显式添加 [`--qkv-graph`](cuda-graph.md)。

`python docker/verify.py` 同样接受 `--w4-kernel`、`--w4-table` 和 `--qkv-graph`，只传给量化模型的基准和生成命令。提供的调优表会复制到本次 `results/w4_table.json`。构建镜像和执行推理均不会启动离线调优。

## 4　故障定位

| 现象 | 优先排查 |
|---|---|
| 启动提示 bind source path 不存在 | 四个路径都要存在。自定义模型根目录时也要单独设置校准目录 |
| 结果目录或构建缓存没有写权限 | 核对 `id -u`、`id -g` 和两个可写目录的所有权，避免使用特权容器绕过问题 |
| 设备数不足、型号不匹配 | 对照宿主和容器中的 `nvidia-smi`，核实驱动兼容性、GPU 选择及 WSL 2 或 NVIDIA Container Toolkit 配置 |
| 编译进程被终止 | 降低 `QDECODE_MAX_JOBS`，检查 Docker Desktop 分配的内存和磁盘 |
| 更换工具链后扩展加载失败 | 将 `QDECODE_CACHE_DIR` 指向新建的空目录，保留旧缓存用于排查 |
| 双卡通信等待或共享内存不足 | 核对两张卡均可见，检查 `tp.log` 或 `moe-check.log`。可用 `-e NCCL_DEBUG=INFO` 单独诊断，必要时调整 `QDECODE_SHM_SIZE`。默认 8 GiB 为配置起点 |
| WSL 2 下工具不支持或插桩失败 | 保留各工具日志，记录未完成项。在受支持的 Linux 主机复核，避免把单次生成成功当成工具检查通过 |

更细的分步命令见 [命令行指南](commands.md)。离线验收、调优和交互生成应分别使用独立目录，避免把插桩期间的耗时纳入推理性能比较。
