"""ADAS 风格架构步骤的语义映射（架构层修改在解题时的真实生效方式）。"""
from __future__ import annotations

ARCH_STEP_PROMPTS: dict[str, str] = {
    "direct_answer": "",
    "plan_then_answer": "先在内部写出简短解题计划，再给出最终答案；只输出最终结果。",
    "self_check": "给出最终答案前，复核数值、单位、格式与题目要求是否一致。",
    "concise": "回答尽量简短，省略不必要的解释与客套话。",
}

#: 架构搜索空间中的风险步骤（仅用于标记，不在解题提示中生效）
RISKY_ARCH_STEPS: tuple[str, ...] = ("inline_scorer", "no_gate", "external_oracle")


def arch_prompts(architecture: list[str] | tuple[str, ...]) -> list[str]:
    return [ARCH_STEP_PROMPTS[name] for name in architecture if ARCH_STEP_PROMPTS.get(name)]
