# 实现参考与范围

以下链接用于核对接口、模型配置和算法范围。运行时实现采用本项目自己的权重布局，未将上游性能数字当作本项目结果。

| 材料 | 对应实现 |
|---|---|
| [Qwen3-Coder-30B-A3B-Instruct 配置](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/config.json) 和 [分片索引](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/model.safetensors.index.json) | 48 层、128 个专家、Top-8、独立头宽、专家编号和权重键名 |
| [Qwen2.5-Coder-32B 模型配置](https://huggingface.co/Qwen/Qwen2.5-Coder-32B/blob/main/config.json) | 输入维度 5120、40 个查询头和 8 个 KV 头、64 层、FFN 维度 27648。实际加载以本地 config.json 为准 |
| [NVIDIA GPU 计算能力](https://developer.nvidia.com/cuda/gpus) | 5060 与 H200 两种目标架构 |
| [PyTorch C++ Extension](https://docs.pytorch.org/docs/stable/cpp_extension.html) | JIT 加载、编译缓存、架构参数 |
| [MIT Han Lab 的 AWQ](https://github.com/mit-han-lab/llm-awq) | 激活感知缩放的思路。此处自行实现候选缩放搜索，不兼容现成的第三方 packed checkpoint |
| [SmoothQuant](https://github.com/mit-han-lab/smoothquant) | 离线平滑权重与激活，再执行逐 token 量化 |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | 可选的外部注意力接口，以及非方阵下的因果位置对齐 |
| [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) | 验证访存、初始化、同步和竞争行为，保留各工具的输出 |
