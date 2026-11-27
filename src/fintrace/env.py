"""极简 .env 加载器（不引第三方依赖）。

规则：
  1. 只补缺失的变量（setdefault），不覆盖已存在的环境变量
  2. `.env` 已在 .gitignore 中，**永远不会进 git**
  3. 缺失 key 时给出明确指引，而不是让请求跑到一半 401
"""
from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: str | Path = ".env", override: bool = False) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    loaded: dict[str, str] = {}
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if not k:
            continue
        if override or k not in os.environ:
            os.environ[k] = v
            loaded[k] = v
    return loaded


def require_api_key(env_name: str = "FINTRACE_API_KEY") -> str:
    load_dotenv()
    key = os.environ.get(env_name, "")
    if not key:
        raise SystemExit(
            f"[FATAL] 缺少 {env_name}。\n"
            f"  做法一：export {env_name}=sk-...\n"
            f"  做法二：在项目根目录建 .env，写一行 {env_name}=sk-...（已被 .gitignore 排除）\n"
            f"  **不要把 key 写进任何会被提交的文件。**"
        )
    return key
