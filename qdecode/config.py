"""区分稠密 Qwen2 与每层稀疏的 Qwen3 MoE，避免对不支持的变体静默推理。"""

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int = 32768
    rope_theta: float = 1000000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    model_type: str = "qwen2"
    head_dim: int | None = None
    attention_bias: bool | None = None
    moe_intermediate_size: int = 0
    num_experts: int = 0
    num_experts_per_tok: int = 0
    norm_topk_prob: bool = True

    def __post_init__(self):
        if self.num_attention_heads <= 0:
            raise ValueError("查询头数必须为正")
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads:
                raise ValueError("无法从隐藏维度推断 head_dim")
            object.__setattr__(self, "head_dim", self.hidden_size // self.num_attention_heads)
        if self.attention_bias is None:
            object.__setattr__(self, "attention_bias", not self.is_moe)

    @property
    def is_moe(self):
        return self.model_type == "qwen3_moe"

    @classmethod
    def load(cls, folder):
        raw = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
        if raw.get("model_type") not in ("qwen2", "qwen3_moe") or raw.get("hidden_act", "silu") != "silu":
            raise ValueError("需要使用 SiLU 的 Qwen2 稠密模型或 Qwen3 MoE")
        if raw.get("decoder_sparse_step", 1) != 1 or raw.get("mlp_only_layers"):
            raise ValueError("暂不支持稠密与稀疏 FFN 交替的模型")
        if raw.get("use_sliding_window") or raw.get("rope_scaling"):
            raise ValueError("当前不支持滑动窗口或缩放 RoPE，请先核对模型配置")
        rope = raw.get("rope_parameters") or {}
        if not isinstance(rope, dict) or rope.get("rope_type", "default") != "default":
            raise ValueError("仅支持默认旋转位置编码")
        if "rope_theta" in rope:
            raw["rope_theta"] = rope["rope_theta"]
        if any(t != "full_attention" for t in (raw.get("layer_types") or [])):
            raise ValueError("当前只支持全注意力层")
        if raw.get("quantization_config"):
            raise ValueError("请传入原始浮点模型，或 qdecode 导出的目录，不能混用第三方打包格式")
        cfg = cls(**{f.name: raw[f.name] for f in fields(cls) if f.name in raw})
        cfg.check(1)
        return cfg

    def check(self, tp, expert_layout="tp"):
        if self.model_type not in ("qwen2", "qwen3_moe"):
            raise ValueError("模型架构不受支持")
        if expert_layout not in ("tp", "ep") or (expert_layout == "ep" and not self.is_moe):
            raise ValueError("EP 只适用于 MoE 模型")
        if self.is_moe:
            if not 0 < self.num_experts_per_tok <= self.num_experts or self.moe_intermediate_size <= 0:
                raise ValueError("专家数、路由数或专家中间维无效")
            shard_dim = self.num_experts if expert_layout == "ep" else self.moe_intermediate_size
        else:
            shard_dim = self.intermediate_size
        dims = (self.num_attention_heads, self.num_key_value_heads, shard_dim)
        if min(*dims, self.hidden_size, self.num_hidden_layers, self.vocab_size, tp) < 1:
            raise ValueError("模型维度和 TP 必须为正")
        if self.head_dim <= 0 or self.head_dim % 2:
            raise ValueError("RoPE 需要整偶数 head_dim")
        if not self.is_moe and self.hidden_size != self.num_attention_heads * self.head_dim:
            raise ValueError("稠密 Qwen2 的头宽度与 hidden_size 不一致")
        if self.is_moe and self.attention_bias:
            raise ValueError("Qwen3-Coder 需要不带偏置的注意力层")
        if self.num_attention_heads % self.num_key_value_heads or any(v % tp for v in dims):
            raise ValueError("并行度必须整分 Q/KV 头和所选分片轴，Q 头数须为 KV 头数的整数倍")
