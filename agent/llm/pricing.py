"""每百万 token 的美元价格，用于预算保护和成本面板。

未知模型使用中档价格回退，而不是报告零成本；与近似值相比，运行过程静默报告
$0.00 的误导更严重。
"""

from __future__ import annotations

# 每百万 token 的（输入、输出、缓存读取）价格
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-sonnet-5": (3.00, 15.00, 0.30),
    "claude-haiku-4-5": (1.00, 5.00, 0.10),
}

_FALLBACK = PRICES["claude-sonnet-5"]


def _rates(model: str) -> tuple[float, float, float]:
    for prefix, rates in PRICES.items():
        if model.startswith(prefix):
            return rates
    return _FALLBACK


def estimate_cost(
    model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0
) -> float:
    inp, out, cached = _rates(model)
    total = (
        input_tokens * inp + output_tokens * out + cache_read_tokens * cached
    ) / 1_000_000
    return round(total, 6)
