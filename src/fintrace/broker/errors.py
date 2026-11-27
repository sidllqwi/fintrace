"""券商接口异常。

分类原则：**区分「订单没到券商」和「订单到了但结果未知」。**
这两类必须走不同的恢复策略，搞混了就会重复下单。

  - 没到券商（限流、连接失败）-> 可以安全重试，同一个 key
  - 到了但结果未知（超时）    -> 必须回查，绝不能直接重试
  - 到了且明确失败（停牌、涨跌停、拒单）-> 终结，幂等键占用
"""
from __future__ import annotations


class BrokerError(Exception):
    """所有券商侧异常的基类。"""


class BrokerTimeout(TimeoutError, BrokerError):
    """请求已发出但对端无响应。**结果未知**，必须回查。"""


class BrokerRateLimited(BrokerError):
    """被限流，请求没有进入撮合。可以安全重试。"""


class BrokerConnectionLost(BrokerError):
    """连接中断，请求没有送达。可以安全重试。"""


class BrokerRejected(BrokerError):
    """明确拒单（停牌 / 涨跌停 / 参数非法）。终结态，不重试。"""
