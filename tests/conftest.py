"""测试夹具：用合成数据，不依赖网络。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def make_panel(symbols=("000001", "000002", "600000"), n_days: int = 320,
               seed: int = 42, start: str = "2020-01-01") -> pd.DataFrame:
    """生成 OHLC 自洽的合成行情。随机游走 + 微噪声。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    rows = []
    for sym in symbols:
        px = 10.0 + rng.uniform(-3, 3)
        for d in dates:
            px = max(1.0, px * (1.0 + rng.normal(0.0003, 0.012)))
            o = px * (1.0 + rng.normal(0, 0.003))
            c = px
            hi = max(o, c) * (1.0 + abs(rng.normal(0, 0.004)))
            lo = min(o, c) * (1.0 - abs(rng.normal(0, 0.004)))
            vol = float(rng.integers(10_000, 500_000))
            rows.append({
                "date": d, "symbol": sym,
                "open": round(o, 4), "high": round(hi, 4),
                "low": round(lo, 4), "close": round(c, 4),
                "volume": vol, "amount": round(vol * 100 * c, 2),
            })
    return pd.DataFrame(rows)


def make_benchmark(n_days: int = 320, seed: int = 7, start: str = "2020-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    px = 3000.0
    rows = []
    for d in dates:
        px = max(100.0, px * (1.0 + rng.normal(0.0002, 0.008)))
        o = px * (1.0 + rng.normal(0, 0.002))
        c = px
        hi = max(o, c) * (1.0 + abs(rng.normal(0, 0.003)))
        lo = min(o, c) * (1.0 - abs(rng.normal(0, 0.003)))
        vol = float(rng.integers(1_000_000, 9_000_000))
        rows.append({
            "date": d, "open": round(o, 2), "high": round(hi, 2),
            "low": round(lo, 2), "close": round(c, 2),
            "volume": vol, "amount": round(vol * c, 2),
        })
    return pd.DataFrame(rows)


@pytest.fixture
def panel():
    return make_panel()


@pytest.fixture
def benchmark():
    return make_benchmark()
