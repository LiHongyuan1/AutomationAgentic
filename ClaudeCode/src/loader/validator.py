"""
Pydantic models for test case schema validation.

Defines the canonical YAML test case format for the Agent testing framework.
All test cases must conform to these schemas.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class SetupAction(BaseModel):
    """A setup/teardown action — simple action with no expected result."""
    action: str = Field(..., description="Natural language description of the action")


class TestStep(BaseModel):
    """A single test step with action, observation, and judgment mode."""

    __test__ = False  # Not a pytest test class

    step_id: int = Field(..., ge=1, description="Step number (1-based)")
    do: str | None = Field(
        None,
        description="Natural language action to perform (e.g., '点击语音按钮')",
    )
    observe: str = Field(
        ...,
        description="Natural language description of expected state",
    )
    judge: Literal["visual", "ocr", "asr", "tts", "hybrid", "system"] = Field(
        "visual",
        description="How to judge this step",
    )
    timeout: str | None = Field(
        None,
        description="Timeout for this step (e.g., '15s', '30s')",
    )
    expect_keywords: list[str] | None = Field(
        None,
        description="Expected keywords for ASR/TTS judgment",
    )

    @field_validator("step_id", mode="before")
    @classmethod
    def coerce_step_id(cls, v: Any) -> int:
        return int(v)


class TestCase(BaseModel):
    """
    Canonical test case schema.

    Each YAML file in test_cases/ must conform to this schema.
    Users write these files — no Python code needed.
    """

    __test__ = False  # Not a pytest test class

    id: str = Field(
        ...,
        pattern=r"^TC_[A-Z0-9]+(?:_[A-Z0-9]+)*_\d{3}$",
        description="Unique test case ID, e.g. TC_VOICE_NAVI_001, TC_E2E_DAILY_001",
    )
    name: str = Field(
        ...,
        min_length=1, max_length=200,
        description="Human-readable test case name",
    )
    module: str = Field(
        ...,
        description="Module under test: voice_navigation, media, hvac, settings, etc.",
    )
    severity: Literal["critical", "high", "medium", "low"] = Field(
        "medium",
        description="Test case severity",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Tags for filtering (e.g., ['voice', 'navigation', 'smoke'])",
    )
    enabled: bool = Field(
        True,
        description="Set to false to skip this test case",
    )
    timeout: str = Field(
        "60s",
        description="Default timeout for the entire test case",
    )
    retry: int = Field(
        0,
        ge=0, le=3,
        description="Number of retries on failure",
    )
    stop_on_failure: bool = Field(
        False,
        description="If true, stop test case on first step failure",
    )

    setup: list[SetupAction] = Field(
        default_factory=list,
        description="Setup actions to run before test steps",
    )
    steps: list[TestStep] = Field(
        ...,
        min_length=1,
        description="Test steps to execute",
    )
    teardown: list[SetupAction] = Field(
        default_factory=list,
        description="Teardown actions to run after test steps",
    )

    @field_validator("steps")
    @classmethod
    def validate_steps_unique_ids(cls, steps: list[TestStep]) -> list[TestStep]:
        """Ensure step IDs are unique."""
        ids = [s.step_id for s in steps]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate step IDs found: {ids}")
        return steps

    def get_pytest_id(self) -> str:
        """Generate a pytest-compatible test ID."""
        return f"{self.id}-{self.name[:50]}"

    def get_markers(self) -> list[str]:
        """Get pytest markers from tags."""
        return self.tags


def validate_test_case(data: dict[str, Any]) -> TestCase:
    """
    Validate and parse a test case dictionary.

    Args:
        data: Raw dictionary from YAML/JSON.

    Returns:
        Validated TestCase object.

    Raises:
        ValidationError: If the data does not conform to the schema.
    """
    return TestCase.model_validate(data)
