"""券商适配层。

**全系统只有 `fintrace.guard` 允许 import 这个包。** 这条边界由
`tests/test_boundary.py` 静态断言，不是靠约定。

P2/P3 只有 MockBroker。真实券商（QMT / Ptrade）需要私盘权限 +
程序化交易报告义务，本项目不接。
"""
from .base import BrokerAdapter, FaultProfile, MockBroker, Order, OrderResult  # noqa: F401
from .errors import (  # noqa: F401
    BrokerConnectionLost,
    BrokerError,
    BrokerRateLimited,
    BrokerRejected,
    BrokerTimeout,
)

__all__ = [
    "BrokerAdapter", "MockBroker", "Order", "OrderResult", "FaultProfile",
    "BrokerError", "BrokerTimeout", "BrokerRateLimited", "BrokerConnectionLost",
    "BrokerRejected",
]
