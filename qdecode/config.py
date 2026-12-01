"""仅接受支持的 Qwen2 结构，避免未实现的模型变体静默产生错误输出。"""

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

    @classmethod
    def load(cls, folder):
        raw = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
        if raw.get("model_type") != "qwen2" or raw.get("hidden_act", "silu") != "silu":
            raise ValueError("需要使用 SiLU 的 Qwen2/Qwen2.5 稠密模型")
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
        if raw.get("head_dim", cfg.head_dim) != cfg.head_dim:
            raise ValueError("暂不支持独立设置 head_dim 的变体")
        cfg.check(1)
        return cfg

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    def check(self, tp):
        dims = (self.num_attention_heads, self.num_key_value_heads, self.intermediate_size)
        if min(*dims, self.hidden_size, self.num_hidden_layers, self.vocab_size, tp) < 1:
            raise ValueError("模型维度和 TP 必须为正")
        if self.hidden_size % self.num_attention_heads or self.head_dim % 2:
            raise ValueError("RoPE 需要整偶数 head_dim")
        if self.num_attention_heads % self.num_key_value_heads or any(v % tp for v in dims):
            raise ValueError("TP 要整分 Q/KV 头和 FFN 维度，且 Q 头数应是 KV 头数的整数倍")
