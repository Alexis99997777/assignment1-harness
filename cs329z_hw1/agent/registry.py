"""
Problem 5 (tool_registry): a registry that holds and runs the agent's tools.
===========================================================================

Agent 的"工具箱管理员"。只做 3 件事：

  1. schemas()          返回所有工具的"自我介绍"给 LLM 读
  2. validate(name,args) 预检一个 call，告诉调用者它能不能跑
                        （不真的调用）
  3. execute(name,args)  真的跑一个 call，永远返回 ToolResult

----------------------------------------------------------------------
为什么 validate 和 execute 分开？
----------------------------------------------------------------------
Handout 原话：
  "it validates a call separately from running it, so a bad call can
   be rejected before anyone is asked to approve it."

想象 Part 2 的 agent 会有 user approve 流程：
  LLM 说 "调 run_terminal 删除所有文件"
  → validate 先检查：工具存在？参数合法？
    - 如果不合法 → 直接拒绝，根本不用问 user
    - 如果合法 → 问 user "你要不要批准"
                 批准了才 execute

所以 validate 是"快速门卫"，execute 是"实际执行"。

----------------------------------------------------------------------
4 种返回状态（types.Status 定义）：
----------------------------------------------------------------------
  "ok"            执行成功，content = str(返回值)
  "unknown_tool"  找不到这个名字的工具
  "invalid_args"  参数不符合 JSON Schema
  "tool_error"    工具函数自己 raise 了（我们接住异常）

注意：
  - validate 只可能返回 None / unknown_tool / invalid_args
  - execute 四种都可能返回
  - tool_error 只能 execute 时才知道（因为 validate 不调函数）

----------------------------------------------------------------------
JSON Schema 校验
----------------------------------------------------------------------
Handout 指定用 jsonschema.Draft202012Validator。
Fixture tools 用 additionalProperties: false 强制禁止多余参数。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from jsonschema import Draft202012Validator

from cs329z_hw1.types import ToolResult, ToolSpec


class ToolRegistry:
    """保存一堆 ToolSpec，提供查/验/执行三种操作。"""

    def __init__(self, tools: List[ToolSpec]):
        # 保留原始顺序（schemas() 要按注册顺序返回）
        self._tools: List[ToolSpec] = list(tools)

        # name -> ToolSpec 的查找表，O(1) 查找
        self._by_name: Dict[str, ToolSpec] = {t.name: t for t in self._tools}

        # 为每个工具预先建一个 jsonschema validator（省得每次 validate 都重建）
        # 用 Draft202012Validator 是 handout 指定的
        self._validators: Dict[str, Draft202012Validator] = {
            t.name: Draft202012Validator(t.parameters) for t in self._tools
        }

    # ------------------------------------------------------------------
    # P13：session 需要知道某个工具是不是 read_only（决定要不要问 approve）
    # ------------------------------------------------------------------
    def get_spec(self, name: str) -> Optional[ToolSpec]:
        """返回工具的 ToolSpec（含 read_only flag），不存在时 None。"""
        return self._by_name.get(name)

    # ------------------------------------------------------------------
    # schemas(): LLM 要读的"工具说明书"
    # ------------------------------------------------------------------
    # 测试要求 dict **严格只有** 这 3 个 key：
    #   name / description / parameters
    # 不能包含 fn（函数对象，没法序列化给 LLM 看）
    # 不能包含 read_only（这是给 agent 自己用的，LLM 不用知道）
    def schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self._tools
        ]

    # ------------------------------------------------------------------
    # validate(name, args): 预检，不执行
    # ------------------------------------------------------------------
    # 返回值的 3 种情况：
    #   None                                      → 这个 call 可以跑
    #   ToolResult("unknown_tool", "<错误消息>")   → 没这个工具
    #   ToolResult("invalid_args", "<错误消息>")   → 参数不对
    #
    # 永远不 raise，永远不调用工具函数。
    def validate(self, name: str, args: dict) -> Optional[ToolResult]:
        # ---- 查工具是否存在（名字严格比较，大小写敏感、不容忍空格）----
        tool = self._by_name.get(name)
        if tool is None:
            # 列出已知名字帮 LLM debug
            known = ", ".join(self._by_name.keys()) or "(no tools registered)"
            return ToolResult(
                status="unknown_tool",
                content=f"Unknown tool {name!r}. Known tools: {known}.",
            )

        # ---- 用 jsonschema 校验参数 ----
        # 收集所有错误，拼成一个人类可读的消息
        validator = self._validators[name]
        errors = list(validator.iter_errors(args))
        if errors:
            # 每条错误拎出 path + 消息
            problems = []
            for e in errors:
                # path 可能是 deque，比如 "a" 在 object root 下就是 []
                loc = ".".join(str(p) for p in e.absolute_path) or "(root)"
                problems.append(f"{loc}: {e.message}")
            return ToolResult(
                status="invalid_args",
                content=(
                    f"Invalid arguments for tool {name!r}: "
                    + "; ".join(problems)
                ),
            )

        # ---- 都通过 → 可以跑 ----
        return None

    # ------------------------------------------------------------------
    # execute(name, args): 真跑
    # ------------------------------------------------------------------
    # 永远返回 ToolResult（4 种状态之一），永远不 raise
    # 注意顺序：先 validate，通过后再调函数
    def execute(self, name: str, args: dict) -> ToolResult:
        # ---- 步骤 1: 跑 validate，不通过直接返回它的错误 ----
        checked = self.validate(name, args)
        if checked is not None:
            return checked

        # ---- 步骤 2: 调工具函数，接住任何异常变成 tool_error ----
        # 到这里 name 一定在 _by_name 里（validate 过了）
        tool = self._by_name[name]
        try:
            # 测试要求用 fn(**args)
            result = tool.fn(**args)
        except Exception as exc:
            # 任何类型的异常都要容纳进 content（ValueError/KeyError/...）
            # 用 type.__name__ + message 这样 LLM 能看到异常类型
            return ToolResult(
                status="tool_error",
                content=f"Tool {name!r} raised {type(exc).__name__}: {exc}",
            )

        # ---- 步骤 3: 把返回值转成字符串 ----
        # 测试要求 content == str(返回值)
        # None → "None", 42 → "42", {"k":"v"} → "{'k': 'v'}"
        return ToolResult(status="ok", content=str(result))


# ----------------------------------------------------------------------
# 对外入口（adapters.run_tool_registry 会调这个）
# ----------------------------------------------------------------------
def build(tools: List[ToolSpec]) -> ToolRegistry:
    return ToolRegistry(tools)
