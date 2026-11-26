"""用内置编程任务构造可复现的代理文本。只生成校准输入，不产生模型输出或指标。"""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import random

TASKS = (
    ("合并有序区间", "先按左端点排序，边界相接时合并", "重叠区间、相邻区间、空输入"),
    ("实现带过期时间的缓存", "把过期条目与未命中区分开", "时钟回退、重复写入、容量为零"),
    ("把 DAG 划分成可并行执行的层", "每次取出所有入度为零的节点", "环、孤立节点、重复的边"),
    ("分块计算矩阵乘", "最后一个分块长度可以小于块宽", "非连续矩阵、空列、奇数维度"),
    ("合并稀疏向量", "使用双指针，索引相同的项相加", "重复索引、全零值、不等长度"),
    ("流式计算均值与方差", "累加器要能合并两个数据分片", "大偏置、相近值、单个样本"),
    ("实现一个定长环形队列", "写指针超过末尾时回到开头", "回绕、空队列、队列满"),
    ("解析增量读取的 UTF-8 行", "不能在多字节字符中间截断", "跨块字符、空行、末尾无换行"),
    ("实现滑动窗口最大值", "维护单调队列并清理过期下标", "相等值、负数、窗口长度为一"),
    ("按内存预算分配批次", "保持样本顺序，每批大小按最长序列估算", "超长样本、全短样本、预算不足"),
    ("在前缀树中查询补全结果", "相同频率按字典序排序", "空前缀、未命中、Unicode 规范化"),
    ("按行打包四位无符号整数", "最低位存第一个值，最后一个字补零", "不足八个值、截断、非法值"),
)
LANGS = ("Python", "C++17", "Rust", "Go", "Java", "TypeScript")
SIZES = (1, 7, 31, 128, 511, 896, 1025, 4096)
INSTRUCTIONS = (
    "先说明输入约束，再给出可编译或可解释执行的实现。解释运行时间与额外空间。",
    "Write the implementation and three unit tests. Explain which invariant holds after each iteration.",
    "给出直接实现和优化实现。列出会使优化失效的一种情况，保留明确的错误返回值。",
    "Design the API, document its failure modes, and show one complete input-output example.",
)


def entries(seed):
    cases = list(product(TASKS, LANGS, SIZES, INSTRUCTIONS))
    rng = random.Random(seed)
    rng.shuffle(cases)
    for (task, rule, edges), language, size, instruction in cases:
        yield (f"请使用 {language} {task}。输入规模约为 {size}。{rule}。"
               f"测试范围包括{edges}。{instruction}\n")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tokens", type=int, default=128 * 512)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=False)
    if a.tokens <= 0:
        p.error("目标 token 数量必须大于零")
    total, lines = 0, []
    for line in entries(a.seed):
        total += len(tok.encode(line, add_special_tokens=False))
        lines.append(line)
        if total >= a.tokens:
            break
    if total < a.tokens:
        p.error(f"代理语料只有 {total} 个 token，请改用自备文本")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"合成校准文本共 {len(lines)} 行、{total} 个 token。仅作代理校准，不用于评测。")


if __name__ == "__main__":
    main()
