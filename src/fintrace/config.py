"""FinTrace 全局配置。

设计原则：所有会影响回测结果的参数必须集中在这里，且被写入快照 hash 的
`params_fingerprint` 字段——改一个参数，快照 ID 就变，实验结果不可能被静默污染。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date


# ---------------------------------------------------------------------------
# 标的池
# ---------------------------------------------------------------------------
# 说明（重要，面试会被问）：
# 这 20 只是**主观选定的行业龙头**，不是全市场筛出来的。因此存在两个偏差：
#   1. 幸存者偏差：它们今天还活着且是大盘股，历史上可能并非如此；
#   2. 选择偏差：我按行业覆盖挑的，隐含了"这些行业会持续存在"的判断。
# 结论：本项目的回测结果**只用于架构评测（可复现性、可追溯性、可靠性），
# 不用于策略优劣评价**。这一点写进 README 和评测报告，不许含糊。
UNIVERSE: tuple[str, ...] = (
    "600519",  # 贵州茅台 - 食品饮料
    "000858",  # 五粮液   - 食品饮料
    "600887",  # 伊利股份 - 食品饮料
    "601318",  # 中国平安 - 非银金融
    "600030",  # 中信证券 - 非银金融
    "600036",  # 招商银行 - 银行
    "601166",  # 兴业银行 - 银行
    "000001",  # 平安银行 - 银行
    "000333",  # 美的集团 - 家用电器
    "000651",  # 格力电器 - 家用电器
    "600900",  # 长江电力 - 公用事业
    "601088",  # 中国神华 - 煤炭
    "600028",  # 中国石化 - 石油石化
    "601899",  # 紫金矿业 - 有色金属
    "600585",  # 海螺水泥 - 建筑材料
    "002415",  # 海康威视 - 电子
    "601012",  # 隆基绿能 - 电力设备
    "002594",  # 比亚迪   - 汽车
    "600276",  # 恒瑞医药 - 医药生物
    "601888",  # 中国中免 - 商贸零售
)

# 基准：000300 沪深300 指数。
# 曾尝试用 510300 ETF（可交易、含分红），但 stock_zh_a_hist_em 是纯股票接口，
# 对 ETF 返回空，需要另走 fund 接口。P1 用指数：口径最标准，且不需要处理 ETF 折溢价。
BENCHMARK_SYMBOL: str = "000300"
BENCHMARK_KIND: str = "index"


@dataclass(frozen=True)
class DataConfig:
    start: str = "20190101"
    end: str = "20251231"
    adjust: str = "hfq"          # 后复权。见下方说明，这是 P1 的一个重要取舍
    cache_dir: str = "data_cache"


# 关于复权口径（这段解释保留，面试会被问）：
#
# 一开始用的是 qfq（前复权），校验层立刻报错：601088 中国神华有 22 行价格为负，
# 最低 -0.89 元。原因是前复权以"最新价"为基准向前反推，当累计分红+送转超过
# 历史股价时，反推出来的历史价会变成负数——高股息股必然踩中。
#
# 三个选项：
#   1. qfq + 剔除负价行  -> 丢失数据，不可接受
#   2. hfq（后复权）     -> 价格恒正、收益率正确。代价是价格绝对值失真，
#                          按手取整(100股)时会产生轻微的资金分配误差。
#   3. 不复权 + 复权因子  -> 最严谨，但要自己处理分红再投资，P1 不做。
#
# P1 选 2。已知局限：成交价与真实挂单价不同，取整误差在高价股上约 1~2%。
# 这个偏差方向是随机的（不系统性偏向盈利），因此不影响本项目的验收目标
# （可复现性 / 可追溯性 / 可靠性），但**不能拿来评价策略优劣**。


@dataclass(frozen=True)
class CostConfig:
    """A 股交易成本模型。

    数值来源（务必核实，不要沿用二手数字）：
      - 佣金：万 2.5，双边，单笔最低 5 元（券商实际可议，此处取常见档）
      - 印花税：卖出千分之 0.5（0.05%），2023-08-28 起由千分之一减半
      - 过户费：成交金额 0.001%，双边（2022-04-29 起沪深统一）
      - 滑点：按单笔成交额分档，见 slippage_bps
    """
    commission_rate: float = 0.00025
    commission_min: float = 5.0
    stamp_duty_sell: float = 0.0005
    transfer_fee: float = 0.00001
    # 单笔成交额(元) 下限 -> 滑点(基点)。取不到精确冲击模型，用保守分档。
    slippage_tiers: tuple[tuple[float, float], ...] = (
        (0.0, 10.0),          # < 100 万：10bp
        (1_000_000.0, 5.0),   # 100 万 ~ 1000 万：5bp
        (10_000_000.0, 2.0),  # > 1000 万：2bp
    )


@dataclass(frozen=True)
class StrategyConfig:
    """基线策略：横截面动量轮动。P1 只求跑通，不求有效。"""
    lookback_days: int = 20
    rebalance_days: int = 5
    top_k: int = 5
    initial_cash: float = 1_000_000.0


@dataclass(frozen=True)
class LLMConfig:
    """LLM 接入配置。

    key 只从环境变量读，绝不落盘、绝不进 git。

    模型选型实测（2026-11-27，同一代理，不同 key 对应不同模型池）：

    | 指标 | gpt-6.1-terra | deepseek-v4.1-flash-1017 |
    |---|---|---|
    | prompt tokens（发 "hi"） | 10,301 | **31** |
    | 隐藏注入 | ~11,438 | **0** |
    | 完整 JSON 调用耗时 | 49.4 s | **6.0 s** |
    | 输出结构 | 无 reasoning | 含 ~300 reasoning tokens |

    gpt-6.1-terra 能用（决策质量正常、evidence 合法），但它每次调用
    固定注入约 1 万 token 的不可见系统提示 —— 成本高 300 倍，
    而且那段输入我们看不到，是"可追溯"的一个真实缺口。
    flash 没有注入，input 成本几乎为零，代价是输出带 reasoning tokens。

    结论：默认用 flash。terra 留作"高价值决策点"的对照。
    """

    base_url: str = "https://codeauv.com/v1"
    model: str = "deepseek-v4.1-flash-1017"
    api_key_env: str = "FINTRACE_API_KEY"
    timeout_s: int = 120
    max_retries: int = 3
    temperature: float = 0.0
    user_agent: str = "curl/8.4.0"   # 默认 Python UA 会被代理 WAF 拦成 502


@dataclass(frozen=True)
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    universe: tuple[str, ...] = UNIVERSE
    benchmark: str = BENCHMARK_SYMBOL

    def fingerprint(self) -> dict:
        """参数字典，进快照 hash。不含时间戳等易变字段。"""
        d = asdict(self)
        # asdict 会把 tuple 转 list，统一回 tuple 保证 hash 稳定
        d["universe"] = tuple(d["universe"])
        d["cost"]["slippage_tiers"] = tuple(tuple(x) for x in d["cost"]["slippage_tiers"])
        return d


DEFAULT_RUN = RunConfig()
