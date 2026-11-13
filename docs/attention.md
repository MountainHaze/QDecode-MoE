# 预填充与增量解码共用的因果注意力

入口在 [qdecode/attention.py](../qdecode/attention.py)。Q 的形状为 `[B,Hq,Tq,D]`，
K 和 V 的形状为 `[B,Hkv,Tkv,D]`。返回值的形状、设备与类型都与 Q 相同。
调用方负责追加 KV 缓存，传入的 K、V 必须包含当前块。若缓存预先分配，
只传入已经写好的部分。多卡模型按各 rank 的本地头数传参。

## 一次追加两个 token

假设缓存已有三个位置，当前追加两个位置。两个查询的绝对位置分别为 3 和 4，
键的绝对位置从 0 到 4。第一个查询只能看到前四个键，第二个查询能看到所有键。

| 查询位置 | 键 0 | 键 1 | 键 2 | 键 3 | 键 4 |
| --- | --- | --- | --- | --- | --- |
| 3 | 可见 | 可见 | 可见 | 可见 | 屏蔽 |
| 4 | 可见 | 可见 | 可见 | 可见 | 可见 |

实现用 `j <= Tkv - Tq + i` 判断第 i 个查询是否能看到第 j 个键。
因此普通预填充可以直接使用 SDPA 的因果模式，单 token 解码无须分配三角掩码，
带历史的多 token 分块则显式生成右下角对齐的掩码。

```python
import torch
from qdecode.attention import attention

q = torch.randn(1, 4, 5, 64)
k = torch.randn(1, 2, 5, 64)
v = torch.randn_like(k)
full = attention(q, k, v)
tail = attention(q[:, :, 3:], k, v)
torch.testing.assert_close(tail, full[:, :, 3:], atol=1e-5, rtol=1e-5)
```

## 后端选择

| backend | 适用情况 | 约束 |
| --- | --- | --- |
| `auto` | 常规请求使用 PyTorch SDPA，由其决定具体内核。需要 softcap 时转到参考实现 | 无须安装外部 FlashAttention |
| `sdpa` | CPU 或 CUDA 的常规推理，支持自定义 mask | 不接受 softcap |
| `torch` | 核对小样本数值、检查掩码、验证 softcap | 显式构建完整分数矩阵，长上下文注意显存 |
| `flash2` | 显式使用 `flash_attn.flash_attn_func` | 需要兼容环境和 flash-attn 2.1 或更高版本 |
| `flash4` | 显式使用 `flash_attn.cute.flash_attn_func` | 需要兼容的 CuTeDSL 实现 |
| `flash` | 优先导入 FA2，导入失败时尝试 FA4 | 内核执行错误直接传给调用方 |

外部 FlashAttention 路径限定为 CUDA 上的 FP16/BF16 纯因果注意力。
实际可用的 GPU 架构、头维度与工具链取决于安装的扩展版本。右下角对齐规则和
FA4 入口可查 [FlashAttention 接口说明](https://github.com/Dao-AILab/flash-attention#changelog)
及 [CuTe 实现](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute)。
同一模型切换后端时，每组连续的 `Hq / Hkv` 个查询头仍共享一个 KV 头。

## 外部掩码与分数封顶

布尔值 `True` 表示允许关注。浮点掩码作为分数偏置，使用有限值或负无穷，
其中负无穷表示完全屏蔽。全屏蔽行的输出为零。掩码应能广播至 `[B,Hq,Tq,Tkv]`，
例如批内不同长度的填充掩码应从 `[B,Tkv]` 转为 `mask[:, None, None, :]`。
二维掩码默认沿查询和键两个维度解释。外部掩码只能进一步限制可见范围。

给定正的 `softcap=c`，参考实现对缩放后的打分 `s` 计算 `c * tanh(s / c)`，
再合并偏置和屏蔽位置。先做遮罩会把负无穷压成有限数，导致被屏蔽位置参与输出。

## 复核入口

[测试用例](../tests/test_attention.py) 包括按位置切片的独立数值基准、
增量分块、全掩码行、非连续输入和可选 GPU 对照。以下命令只说明如何复核。

```bash
python -m pytest tests/test_attention.py -q
QDECODE_TEST_FLASH=flash2 python -m pytest tests/test_attention.py -k gpu -q
QDECODE_TEST_FLASH=flash4 python -m pytest tests/test_attention.py -k gpu -q
```

PowerShell 中可先设置 `$env:QDECODE_TEST_FLASH = "flash4"`，再执行同一条 pytest 命令。
没有 CUDA 时会跳过 GPU 用例，未指定外部扩展时只在 GPU 上检查 SDPA。
