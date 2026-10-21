"""每百万 token 的美元单价。使用官网峰时价格估算预算，支持配置覆盖。"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

# 2026-10-18 峰时价格：未缓存输入、输出、缓存输入；实际费用以供应商账单为准。
PRICES: dict[str, tuple[float, float, float]] = {
    "deepseek-flash": (0.30, 1.20, 0.006),
    "deepseek-v4-flash": (0.30, 1.20, 0.006),
    "deepseek-v4-pro": (1.32, 3.96, 0.044),
}


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    *,
    rates: tuple[float, ...] | None = None,
) -> float:
    if rates is None:
        rates = PRICES.get(model)
        if rates is None:
            log.warning("unknown model %s; estimating with DeepSeek Pro peak rates", model)
            rates = PRICES["deepseek-v4-pro"]
    inp, out, cached = rates
    return round(
        (input_tokens * inp + output_tokens * out + cache_read_tokens * cached) / 1_000_000,
        6,
    )
