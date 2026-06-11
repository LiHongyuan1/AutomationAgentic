"""
Pydantic Schema — 测试用例结构校验层 (从 ClaudeCode 合入)

在 YAML/Gherkin/NL 解析完成后、执行前做类型校验，
提前发现格式错误，避免运行时崩溃。
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class VerdictResult(str, Enum):
    """三值判决 — 2026 AgentAssay 最佳实践"""
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


class AssertType(str, Enum):
    """断言类型"""
    VISUAL = "visual"
    TEXT = "text"
    AUDIO = "audio"
    ELEMENT = "element"


class ActionType(str, Enum):
    """动作类型"""
    TAP = "tap"
    SWIPE = "swipe"
    INPUT = "input"
    LONG_PRESS = "long_press"
    KEY = "key"
    WAIT = "wait"
    SLEEP = "sleep"
    SCREENSHOT = "screenshot"
    ADB = "adb"
    ASSERT = "assert"
    SPEAK = "speak"
    LISTEN = "listen"
    VERIFY_TTS = "verify_tts"


class StepSchema(BaseModel):
    """单个测试步骤的结构化校验"""

    action: ActionType | str = Field(..., description="动作类型")
    target: str | None = Field(None, description="操作目标")
    condition: str | None = Field(None, description="断言条件")
    type: AssertType | str | None = Field(None, description="断言/验证类型")
    description: str = Field("", description="步骤描述")
    timeout: int = Field(30, ge=1, le=300, description="超时(秒)")
    negative: bool = Field(False, description="反断言")
    continue_on_failure: bool = Field(False, description="失败后继续")
    expect_keywords: list[str] | None = Field(None, description="ASR/TTS期望关键词")

    model_config = {"extra": "allow"}


class TestCaseSchema(BaseModel):
    """
    测试用例结构校验 (从YAML/Gherkin/NL解析后的dict)

    在 orchestrator.execute() 之前调用:
        case = TestCaseSchema.model_validate(raw_dict)
    """

    name: str = Field(..., min_length=1, max_length=200)
    module: str = Field("unknown")
    severity: str = Field("P2")
    tags: list[str] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(..., min_length=1)
    expected_result: str = Field("")
    source_file: str = Field("")
    enabled: bool = Field(True)
    retry: int = Field(0, ge=0, le=3)

    model_config = {"extra": "allow"}

    def get_pytest_id(self) -> str:
        """生成 pytest 友好的用例 ID"""
        import re
        safe = re.sub(r'[^\w一-鿿]', '_', self.name)[:60]
        return safe


def validate_test_case(data: dict[str, Any]) -> TestCaseSchema:
    """校验并规范化测试用例 dict"""
    return TestCaseSchema.model_validate(data)


def validate_step(step: dict[str, Any]) -> StepSchema:
    """校验单个步骤"""
    return StepSchema.model_validate(step)


# ── 三值判决数据结构 ────────────────────────────────────────

class Verdict(BaseModel):
    """AI 断言判决结果"""

    result: VerdictResult
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str = ""
    evidence: str = ""
    suggestions: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def pass_(cls, explanation: str = "", confidence: float = 0.9, **kwargs) -> "Verdict":
        return cls(result=VerdictResult.PASS, confidence=confidence, explanation=explanation, **kwargs)

    @classmethod
    def fail(cls, explanation: str = "", confidence: float = 0.9, **kwargs) -> "Verdict":
        return cls(result=VerdictResult.FAIL, confidence=confidence, explanation=explanation, **kwargs)

    @classmethod
    def inconclusive(cls, explanation: str = "", confidence: float = 0.4, **kwargs) -> "Verdict":
        return cls(result=VerdictResult.INCONCLUSIVE, confidence=confidence, explanation=explanation, **kwargs)

    @property
    def is_pass(self) -> bool:
        return self.result == VerdictResult.PASS

    @property
    def is_fail(self) -> bool:
        return self.result == VerdictResult.FAIL

    @property
    def is_inconclusive(self) -> bool:
        return self.result == VerdictResult.INCONCLUSIVE


def to_three_valued(passed: bool, confidence: float, reasoning: str) -> Verdict:
    """
    将传统 passed/failed + confidence 转换为三值判决

    规则:
    - passed=True, confidence >= 0.7 → PASS
    - passed=False, confidence >= 0.6 → FAIL
    - 其他 → INCONCLUSIVE
    """
    if passed and confidence >= 0.7:
        return Verdict.pass_(explanation=reasoning, confidence=confidence)
    elif not passed and confidence >= 0.6:
        return Verdict.fail(explanation=reasoning, confidence=confidence)
    else:
        return Verdict.inconclusive(explanation=reasoning, confidence=confidence)
