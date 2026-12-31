"""Tool registry: what Alice is allowed to DO. Explicit named tools, validated args, risk levels."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

_LOG = logging.getLogger(__name__)


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., str]
    parameters: dict = field(default_factory=lambda: {"type": "object", "properties": {}, "required": []})
    risk: str = "safe"                       # "safe" | "confirm"

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Tool] = {}
        self.confirmer: Callable[[Tool, dict], bool] = lambda tool, args: False

    def __bool__(self) -> bool:
        return bool(self._tools)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return sorted(self._tools)

    def schemas(self) -> List[dict]:
        return [t.schema() for t in self._tools.values()]

    def execute(self, name: str, args) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: there is no tool called '{name}'."
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                return "Error: tool arguments were not valid JSON."
        args = dict(args or {})
        props = tool.parameters.get("properties", {})
        for req in tool.parameters.get("required", []):
            if req not in args or args[req] in (None, ""):
                return f"Error: missing required argument '{req}'."
        clean = {}
        for k, v in args.items():
            if k not in props:
                continue
            t = props[k].get("type")
            try:
                if t == "number":
                    v = float(v)
                elif t == "integer":
                    v = int(float(v))
                elif t == "string":
                    v = str(v)
            except (TypeError, ValueError):
                return f"Error: argument '{k}' must be a {t}."
            clean[k] = v
        if tool.risk != "safe" and not self.confirmer(tool, clean):
            return "That action needs confirmation and wasn't confirmed, so I didn't do it."
        try:
            result = tool.func(**clean)
            _LOG.info("tool %s(%s) -> %s", name, clean, str(result)[:120])
            return str(result)
        except Exception as exc:
            _LOG.exception("tool %s failed", name)
            return f"Error: {name} failed ({exc})."
