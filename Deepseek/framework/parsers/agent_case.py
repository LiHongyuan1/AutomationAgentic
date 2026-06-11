"""
Agent Mode Test Case Model — Goal-based 格式

与 Script Mode TestCase 的本质差异:
  Script:  steps: [...每一步都预定义...]
  Agent:   goal + acceptance_criteria (Agent 自己决定怎么达成)
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class AgentTestCase(BaseModel):
    """
    Agent 模式测试用例 —— 只定义目标和标准

    示例:
    ```yaml
    mode: agent
    goal: "验证音乐播放功能是否正常"
    context: "用户在主屏幕，本地存储有音乐文件"
    acceptance_criteria:
      - "音乐应用被成功打开 (不管通过什么入口)"
      - "本地音乐列表可见"
      - "能成功播放至少一首歌"
    max_steps: 20
    llm_budget: medium
    ```
    """
    mode: str = "agent"
    id: str = ""
    name: str = Field(min_length=1, max_length=200)
    goal: str = Field(min_length=1, description="测试目标，自然语言")
    module: str = "general"
    severity: str = "P2"
    tags: list[str] = Field(default_factory=list)
    context: str = Field(default="", description="初始上下文")
    acceptance_criteria: list[str] = Field(
        min_length=1,
        description="验收标准列表，全部通过才算PASS"
    )
    max_steps: int = Field(default=20, ge=5, le=100)
    llm_budget: str = Field(default="medium", pattern="^(low|medium|high)$")
    expected_result: str = ""
    enabled: bool = True
    timeout: int = 120

    __test__ = False

    def to_dict(self) -> dict:
        return self.model_dump()
