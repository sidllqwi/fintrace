"""边界断言：全系统只有 `fintrace.guard` 能碰券商接口。

两道独立的检查：
  1. 静态：AST 扫描源码，找 `from ..broker import` / `import fintrace.broker`；
  2. 运行时：在干净子进程里 import engine，断言 broker 模块没有被加载。

为什么要有第 2 道：静态扫描会被 `__import__`、字符串导入之类绕过。
运行时检查是真的执行一遍，看模块表里有没有。
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
PKG = SRC / "fintrace"

ALLOWED = {"guard", "broker"}   # 这两个包内部可以互相引用


def _iter_py_files():
    for p in PKG.rglob("*.py"):
        rel = p.relative_to(PKG)
        if rel.parts and rel.parts[0] in ALLOWED:
            continue
        yield p, rel


def test_static_no_broker_import_outside_guard():
    offenders: list[str] = []
    for path, rel in _iter_py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0 and mod.startswith("fintrace.broker"):
                    offenders.append(f"{rel}:{node.lineno} from {mod}")
                elif node.level > 0 and "broker" in mod:
                    offenders.append(f"{rel}:{node.lineno} from {'.' * node.level}{mod}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("fintrace.broker"):
                        offenders.append(f"{rel}:{node.lineno} import {alias.name}")
    assert not offenders, "broker 被 guard 之外的模块导入了:\n" + "\n".join(offenders)


def test_runtime_engine_does_not_load_broker():
    code = (
        "import sys;"
        "import fintrace.engine.backtest;"
        "import fintrace.engine.costs;"
        "import fintrace.engine.indicators;"
        "import fintrace.data.snapshot;"
        "mods=[m for m in sys.modules if m.startswith('fintrace.broker')];"
        "print('LEAK:'+','.join(mods) if mods else 'CLEAN')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True,
        env={"PYTHONPATH": str(SRC), "PATH": ""},
        timeout=120,
    )
    assert "CLEAN" in out.stdout, f"broker 被间接加载了: {out.stdout} {out.stderr}"


def test_runtime_agent_does_not_load_broker():
    """P4 的核心断言：**Agent 层物理上拿不到下单接口**。

    静态扫描不够——agent 可能通过 engine 间接拿到。这里真的 import 一遍，
    检查 sys.modules 里有没有 broker。
    """
    code = (
        "import sys;"
        "import fintrace.agent.decider;"
        "import fintrace.agent.schema;"
        "import fintrace.agent.llm;"
        "mods=[m for m in sys.modules if m.startswith('fintrace.broker')];"
        "print('LEAK:'+','.join(mods) if mods else 'CLEAN')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True,
        env={"PYTHONPATH": str(SRC), "PATH": ""},
        timeout=120,
    )
    assert "CLEAN" in out.stdout, f"agent 间接加载了 broker: {out.stdout} {out.stderr}"


def test_agent_cannot_construct_gateway():
    """agent 包里不应该出现 RiskGateway 的名字（连 import 都拿不到）。"""
    offenders: list[str] = []
    for path in (PKG / "agent").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "guard" in node.module:
                offenders.append(f"{path.name}:{node.lineno}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "guard" in alias.name or "broker" in alias.name:
                        offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"agent 包引用了 guard/broker: {offenders}"


def test_guard_exposes_gateway():
    from fintrace.guard import RiskGateway  # noqa: F401
    assert RiskGateway is not None


def test_no_module_imports_gateway_from_engine():
    """反向也要防：engine 不应反向依赖 guard（避免循环）。"""
    offenders: list[str] = []
    for path, rel in _iter_py_files():
        if rel.parts[0] != "engine":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "guard" in node.module:
                offenders.append(f"{rel}:{node.lineno}")
    assert not offenders, f"engine 反向依赖 guard: {offenders}"
