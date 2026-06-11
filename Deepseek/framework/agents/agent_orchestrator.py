"""
Agent Mode Orchestrator — Goal-based 自主探索执行器

与 Script Mode (Orchestrator) 的区别:
  Script:  steps = [step1, step2, step3, ...]  ← 预设
  Agent:  goal + acceptance_criteria            ← 自主

共用底层: Perceiver + Actor + Judge + LLM + ADB
"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field

from loguru import logger

from src.agent.planner import Planner, AgentReport
from src.loader.validator import Verdict, VerdictStatus


@dataclass
class AgentStepResult:
    step: int
    thought: str
    action: str
    target: str
    observation: str
    goal_progress: float
    screenshot: str
    error: str


@dataclass
class AgentTestCaseResult:
    goal: str
    passed: bool
    verdict: Verdict
    acceptance_results: list[dict]
    steps: list[AgentStepResult]
    total_steps: int
    path_taken: str
    dead_ends: list[str]
    discovered_issues: list[str]
    evidence_dir: str
    elapsed_s: float

    @property
    def failure_reason(self) -> str:
        failed = [a for a in self.acceptance_results
                  if a.get("status") == "failed"]
        if failed:
            return f"Criteria not met: {failed[0]['criterion']}"
        if self.dead_ends:
            return f"Dead ends: {self.dead_ends}"
        return ""


class AgentOrchestrator:
    """
    Agent Mode 编排器

    流程:
      1. 解析 goal + acceptance_criteria
      2. 交给 Planner 自主探索
      3. 汇总结果 → AgentTestCaseResult
    """

    def __init__(self, planner: Planner, config: dict = None):
        self.planner = planner
        self.config = config or {}

    def run(self, test_case: dict) -> AgentTestCaseResult:
        """执行 Agent 模式测试"""

        goal = test_case.get("goal", test_case.get("name", "Unnamed"))
        acceptance = test_case.get("acceptance_criteria", [])
        context = test_case.get("context", "")
        max_steps = test_case.get("max_steps", 20)
        llm_budget = test_case.get("llm_budget", "medium")

        if not acceptance:
            # 自动从 goal + expected_result 生成验收标准
            expected = test_case.get("expected_result", "")
            if expected:
                acceptance = [expected]
            else:
                acceptance = [f"达成目标: {goal}"]

        # 创建证据目录
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = self._safe_name(goal)
        evidence_dir = Path("evidence") / f"{ts}_agent_{safe_name}"
        evidence_dir.mkdir(parents=True, exist_ok=True)

        # 更新 planner 里 actor 的证据目录
        self.planner.actor.evidence_dir = evidence_dir
        if self.planner.perceiver.camera:
            self.planner.perceiver.camera.save_dir = evidence_dir

        logger.info(f"{'='*60}")
        logger.info(f"[AGENT MODE] Goal: {goal}")
        logger.info(f"  Context: {context}")
        logger.info(f"  Acceptance Criteria: {acceptance}")
        logger.info(f"  Budget: max_steps={max_steps}, llm={llm_budget}")
        logger.info(f"{'='*60}")

        # ★ 核心: 自主探索
        report = self.planner.explore(
            goal=goal,
            acceptance_criteria=acceptance,
            context=context,
            max_steps=max_steps,
            llm_budget=llm_budget,
        )

        # 转换为统一的结果格式
        step_results = []
        for t in report.exploration_trace:
            step_results.append(AgentStepResult(
                step=t.step,
                thought=t.thought.reasoning,
                action=t.action_taken,
                target=t.thought.target,
                observation=t.observation[:200],
                goal_progress=t.goal_progress,
                screenshot=t.screenshot,
                error=t.error,
            ))

        verdict = Verdict(
            status=VerdictStatus.PASS if report.passed else VerdictStatus.FAIL,
            confidence=0.8 if report.passed else 0.7,
            reasoning=report.path_taken,
            evidence=f"Explored {report.total_steps} steps, "
                     f"{len(report.dead_ends)} dead ends",
        )

        result = AgentTestCaseResult(
            goal=goal,
            passed=report.passed,
            verdict=verdict,
            acceptance_results=report.acceptance_results,
            steps=step_results,
            total_steps=report.total_steps,
            path_taken=report.path_taken,
            dead_ends=report.dead_ends,
            discovered_issues=report.discovered_issues,
            evidence_dir=str(evidence_dir),
            elapsed_s=report.elapsed_s,
        )

        # 保存完整轨迹
        trace_path = evidence_dir / "agent_trace.json"
        trace_path.write_text(json.dumps({
            "goal": goal,
            "passed": report.passed,
            "acceptance_results": report.acceptance_results,
            "total_steps": report.total_steps,
            "path_taken": report.path_taken,
            "dead_ends": report.dead_ends,
            "steps": [
                {
                    "step": s.step,
                    "thought": s.thought,
                    "action": s.action_taken,
                    "observation": s.observation,
                    "goal_progress": s.goal_progress,
                }
                for s in step_results
            ],
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        logger.info(f"[AGENT MODE] {'PASS' if report.passed else 'FAIL'} "
                     f"— {result.elapsed_s:.1f}s")
        return result

    @staticmethod
    def _safe_name(text: str) -> str:
        import re
        return re.sub(r'[^\w一-鿿]', '_', text)[:50]
