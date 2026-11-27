"""审计日志。每个 draft 的完整生命周期都要留痕。

为什么单独一个模块：可追溯率（M1）不是"事后补日志"能做出来的。
审计必须是执行路径上的**必经环节**，不能是旁路——否则漏记了也没人知道。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path


@dataclass
class AuditEvent:
    event: str
    draft_id: str
    audit_id: str
    ts: str = field(default_factory=lambda: datetime.now().isoformat(timespec="milliseconds"))
    payload: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class AuditLog:
    """内存 + 可选 JSONL 落盘。"""

    def __init__(self, path: str | Path | None = None) -> None:
        self._events: list[AuditEvent] = []
        self._path = Path(path) if path else None
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: str, draft_id: str, audit_id: str, **payload) -> AuditEvent:
        e = AuditEvent(event=event, draft_id=draft_id, audit_id=audit_id, payload=payload)
        self._events.append(e)
        if self._path:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")
        return e

    def for_draft(self, draft_id: str) -> list[AuditEvent]:
        return [e for e in self._events if e.draft_id == draft_id]

    def events_of(self, name: str) -> list[AuditEvent]:
        return [e for e in self._events if e.event == name]

    def all(self) -> list[AuditEvent]:
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)
