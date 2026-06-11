"""
BaseAgent — ReAct (Reasoning + Acting) 模式基类

⚠️ DEPRECATED (v1.0): 当前框架使用组合式架构，各 Agent 独立实现。
BaseAgent 定义了理想的 ReAct 循环模式，作为参考设计保留。

框架演进路径:
- v0.x: BaseAgent 继承 (ReAct 循环)
- v1.0: 组合式 (PerceptionAgent / ActionAgent / AssertionAgent / ASRAgent / TTSAgent)
         + Orchestrator 负责任务编排
         → 更灵活、更易测试、更少继承链
- v2.0 (规划中): 恢复 ReAct 循环用于长时间探索任务 (如自由探索式测试)

当前各 Agent 使用模式:
    agent = PerceptionAgent(llm, adb, ocr)  # 直接实例化，不继承 BaseAgent
    obs = agent.observe(tag="...")
    result = agent.find_element(description="...")

核心理念:
- 每个 Agent 有自己的工具集和提示词
- Agent 通过 LLM 推理决定如何使用工具
- 工具调用结果反馈给 Agent 形成闭环
"""

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, field

from loguru import logger


@dataclass
class Observation:
    """Agent 观察到的状态"""
    screenshot_path: str = ""
    ocr_texts: list = field(default_factory=list)
    screen_description: str = ""       # Vision LLM 的语义描述
    raw_data: dict = field(default_factory=dict)
    timestamp: float = 0.0

    @property
    def summary(self) -> str:
        """生成可供 LLM 推理的摘要"""
        parts = []
        if self.screen_description:
            parts.append(f"屏幕描述: {self.screen_description}")
        if self.ocr_texts:
            texts = [t.text if hasattr(t, 'text') else str(t) for t in self.ocr_texts[:20]]
            parts.append(f"识别文字: {' | '.join(texts)}")
        if not parts:
            parts.append("[无屏幕信息]")
        return "\n".join(parts)


@dataclass
class ActionResult:
    """动作执行结果"""
    success: bool
    action: str = ""
    params: dict = field(default_factory=dict)
    error: str = ""
    screenshot_after: str = ""
    extra: dict = field(default_factory=dict)


class BaseAgent(ABC):
    """
    Agent 基类

    ReAct 循环:
        while not done:
            observation = self.observe()
            action = self.think(observation, goal)
            result = self.act(action)
            observation = self.observe()  # 反馈
    """

    def __init__(self, llm_client, name: str = "BaseAgent"):
        self.llm = llm_client
        self.name = name
        self.history: list[dict] = []  # 推理历史
        self._tools: dict[str, callable] = {}

    def register_tool(self, name: str, func: callable, description: str = ""):
        """注册工具"""
        self._tools[name] = func
        logger.debug(f"[{self.name}] Tool registered: {name}")

    @abstractmethod
    def observe(self) -> Observation:
        """观察当前状态"""
        ...

    def think(self, observation: Observation, goal: str) -> dict:
        """
        LLM 推理 —— 根据观察和目标准备动作描述
        子类可以覆盖此方法以实现特定推理逻辑
        """
        available = ", ".join(self._tools.keys()) if self._tools else "无可用工具"
        return self.llm.reason(
            goal=goal,
            observation=observation.summary,
            available_actions=available,
        )

    @abstractmethod
    def act(self, action_plan: dict) -> ActionResult:
        """执行动作"""
        ...

    def run(self, goal: str, max_steps: int = 10) -> ActionResult:
        """
        执行完整的 ReAct 循环

        Args:
            goal: 目标描述 (自然语言)
            max_steps: 最大步骤数

        Returns:
            最终 ActionResult
        """
        self.history = []
        last_result = ActionResult(success=True)

        for step in range(max_steps):
            logger.info(f"[{self.name}] Step {step + 1}/{max_steps}: goal='{goal[:80]}...'")

            # 1. 观察
            obs = self.observe()
            obs.timestamp = time.time()

            # 2. 推理
            action_plan = self.think(obs, goal)
            logger.debug(f"[{self.name}] Plan: {json.dumps(action_plan, ensure_ascii=False)[:200]}")

            # 3. 执行
            result = self.act(action_plan)
            last_result = result

            # 4. 记录
            self.history.append({
                "step": step + 1,
                "observation": obs.summary,
                "action_plan": action_plan,
                "result": {
                    "success": result.success,
                    "error": result.error,
                },
            })

            # 5. 判断是否结束
            if not result.success:
                logger.warning(f"[{self.name}] Step failed: {result.error}")
                if step >= max_steps - 1:
                    break

            # 如果动作是 "done" 或 "complete"，结束
            if action_plan.get("action") in ("done", "complete", "finished"):
                break

        return last_result
