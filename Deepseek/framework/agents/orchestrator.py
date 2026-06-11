"""
Orchestrator Agent — 主编排器

整个测试框架的核心调度器:
1. 接收 pytest 传入的 TestCase
2. 按步骤调度各子 Agent
3. 处理异常、超时、重试
4. 生成可追溯的执行日志

pytest 只需要:
    result = orchestrator.execute(test_case)
    assert result.passed
"""

import time
import json
import traceback
from pathlib import Path
from datetime import datetime
from typing import Optional
from dataclasses import dataclass, field

from loguru import logger

from framework.agents.action import ActionAgent
from framework.agents.assertion import AssertionAgent
from framework.agents.perception import PerceptionAgent
from framework.agents.asr_agent import ASRAgent
from framework.agents.tts_agent import TTSAgent


@dataclass
class StepResult:
    """单个步骤的执行结果"""
    step_id: int
    action: str
    description: str
    success: bool
    error: str = ""
    screenshot: str = ""
    extra: dict = field(default_factory=dict)
    elapsed: float = 0.0


@dataclass
class TestResult:
    """完整测试用例的执行结果 (支持三值判决)"""
    name: str
    module: str
    passed: bool
    verdict: str = "INCONCLUSIVE"    # PASS / FAIL / INCONCLUSIVE
    verdict_confidence: float = 0.0   # 全局置信度
    total_steps: int = 0
    passed_steps: int = 0
    failed_steps: int = 0
    inconclusive_steps: int = 0       # 不确定步骤数
    step_results: list[StepResult] = field(default_factory=list)
    failure_reason: str = ""
    artifacts_dir: str = ""
    elapsed: float = 0.0
    agent_trace: list[dict] = field(default_factory=list)


class Orchestrator:
    """
    主编排器 —— 测试流程的"指挥家"

    职责:
    - 解析 TestCase → 按序执行步骤
    - 根据 action 类型路由到正确的 Agent
    - 管理超时、重试、异常
    - 收集所有中间产物 (截图、日志、Agent轨迹)
    """

    # 动作 → Agent 映射
    ACTION_ROUTER = {
        # ActionAgent
        "tap": "action",
        "swipe": "action",
        "input": "action",
        "long_press": "action",
        "key": "action",
        "wait": "action",
        "sleep": "action",
        "screenshot": "action",
        "adb": "action",

        # AssertionAgent
        "assert": "assertion",

        # ASRAgent
        "speak": "asr",
        "listen": "asr",

        # TTSAgent
        "verify_tts": "tts",
    }

    def __init__(
        self,
        perception: PerceptionAgent,
        action: ActionAgent,
        assertion: AssertionAgent,
        asr: ASRAgent,
        tts: TTSAgent,
        config: dict = None,
    ):
        self.perception = perception
        self.action = action
        self.assertion = assertion
        self.asr = asr
        self.tts = tts
        self.config = config or {}

        self.step_delay = self.config.get("execution", {}).get("step_delay", 0.5)
        self.default_timeout = self.config.get("execution", {}).get("default_timeout", 30)
        self.max_retry = self.config.get("execution", {}).get("max_retry", 2)
        self.save_trace = self.config.get("execution", {}).get("save_agent_trace", True)

        self._current_result: Optional[TestResult] = None

    def execute(self, test_case: dict) -> TestResult:
        """
        执行一个测试用例

        Args:
            test_case: 从 YAML/Gherkin/NL 解析出的测试用例
                {
                    "name": "...",
                    "module": "...",
                    "severity": "P0",
                    "tags": [...],
                    "steps": [{"action": "tap", "target": "..."}, ...],
                    "expected_result": "..."
                }

        Returns:
            TestResult (含三值判决)
        """
        # ── 0. Pydantic Schema 校验 ──────────────────────────
        try:
            from framework.schema import TestCaseSchema
            validated = TestCaseSchema.model_validate(test_case)
        except Exception as e:
            logger.warning(f"Schema validation: {e} (continuing anyway)")

        name = test_case.get("name", "Unnamed Test")
        module = test_case.get("module", "unknown")
        case_id = test_case.get("id", name)
        steps = test_case.get("steps", [])
        tags = test_case.get("tags", [])
        expected = test_case.get("expected_result", "")

        start_time = time.time()

        # ── 创建 artifacts 目录 (按用例ID隔离) ────────────────
        safe_id = self._safe_name(str(case_id))
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 每个用例独立目录: artifacts/{case_id}_{timestamp}/
        artifacts_dir = Path("artifacts") / f"{safe_id}_{ts}"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        # 子目录: 截图、音频、日志分开
        (artifacts_dir / "screenshots").mkdir(exist_ok=True)
        (artifacts_dir / "audio").mkdir(exist_ok=True)
        (artifacts_dir / "traces").mkdir(exist_ok=True)

        # 更新所有 agent 的 artifact 目录
        self.perception.artifact_dir = artifacts_dir / "screenshots"

        self._current_result = TestResult(
            name=name,
            module=module,
            passed=True,
            total_steps=len(steps),
            passed_steps=0,
            failed_steps=0,
            inconclusive_steps=0,
            artifacts_dir=str(artifacts_dir),
        )

        logger.info(f"{'='*60}")
        logger.info(f"🚀 Test: {name}")
        logger.info(f"   Module: {module} | Severity: {test_case.get('severity', 'N/A')}")
        logger.info(f"   Tags: {tags} | Steps: {len(steps)}")
        logger.info(f"   Expected: {expected}")
        logger.info(f"   Artifacts: {artifacts_dir}")
        logger.info(f"{'='*60}")

        # ---- 逐步骤执行 ----
        for i, step in enumerate(steps):
            step_id = step.get("id", i + 1)
            action_type = step.get("action", "unknown")
            description = step.get("description", f"Step {step_id}: {action_type}")

            logger.info(f"  [{i+1}/{len(steps)}] {description}")

            step_start = time.time()

            # 重试逻辑
            step_result = self._execute_step_with_retry(step, step_id)

            step_result.elapsed = time.time() - step_start

            # 记录到结果
            self._current_result.step_results.append(step_result)

            if step_result.success:
                self._current_result.passed_steps += 1
                logger.info(f"    ✅ PASS ({step_result.elapsed:.1f}s)")
            else:
                self._current_result.failed_steps += 1
                self._current_result.passed = False
                logger.error(f"    ❌ FAIL: {step_result.error}")

                # 失败时是否继续? (默认失败停止)
                if not step.get("continue_on_failure", False):
                    logger.error(f"    Aborting test due to step failure")
                    break

            # 检查是否 Inconclusive (从 assertion extra 中读取)
            verdict = step_result.extra.get("verdict", "")
            if verdict == "INCONCLUSIVE":
                self._current_result.inconclusive_steps += 1

            # 步骤间延迟
            if i < len(steps) - 1:
                time.sleep(self.step_delay)

        # ---- 汇总 (三值判决) ----
        self._current_result.elapsed = time.time() - start_time
        total = self._current_result.total_steps
        passed = self._current_result.passed_steps
        failed = self._current_result.failed_steps
        inconclusive = self._current_result.inconclusive_steps

        # 计算三值判决
        if failed == 0 and inconclusive == 0:
            self._current_result.verdict = "PASS"
            self._current_result.verdict_confidence = 0.9
        elif failed > 0:
            self._current_result.verdict = "FAIL"
            self._current_result.verdict_confidence = 0.8
        else:
            self._current_result.verdict = "INCONCLUSIVE"
            self._current_result.verdict_confidence = 0.5

        if self._current_result.verdict == "PASS":
            logger.info(f"🎉 TEST PASSED: {name} ({passed}/{total} steps, {self._current_result.elapsed:.1f}s)")
        elif self._current_result.verdict == "FAIL":
            reason = self._current_result.failure_reason or f"{failed}/{total} steps failed"
            self._current_result.failure_reason = reason
            logger.error(f"💀 TEST FAILED: {name} — {reason}")
        else:
            logger.warning(f"⚠️  TEST INCONCLUSIVE: {name} ({inconclusive}/{total} steps uncertain)")

        # 保存 Agent 轨迹 (含三值判决)
        if self.save_trace:
            self._save_trace(artifacts_dir)

        return self._current_result

    def _execute_step_with_retry(self, step: dict, step_id: int) -> StepResult:
        """带重试的步骤执行"""
        last_error = ""

        for attempt in range(self.max_retry + 1):
            try:
                result = self._execute_step(step)

                if result.success:
                    return result

                last_error = result.error

                if attempt < self.max_retry:
                    logger.warning(f"    Retry {attempt + 1}/{self.max_retry}: {last_error}")
                    time.sleep(1)  # 重试前等待

            except Exception as e:
                last_error = str(e)
                logger.error(f"    Exception: {traceback.format_exc()}")
                if attempt < self.max_retry:
                    time.sleep(1)

        # 所有重试都失败
        return StepResult(
            step_id=step_id,
            action=step.get("action", ""),
            description=step.get("description", ""),
            success=False,
            error=f"[After {self.max_retry} retries] {last_error}",
        )

    def _execute_step(self, step: dict) -> StepResult:
        """执行单个步骤 (不含重试)"""
        action_type = step.get("action", "").lower().strip()

        # 路由到对应 Agent
        agent_name = self.ACTION_ROUTER.get(action_type)

        if not agent_name:
            return StepResult(
                step_id=step.get("id", 0),
                action=action_type,
                description=step.get("description", ""),
                success=False,
                error=f"Unknown action: '{action_type}'. Known: {list(self.ACTION_ROUTER.keys())}",
            )

        # 调用对应 Agent
        if agent_name == "action":
            action_result = self.action.execute(step)

        elif agent_name == "assertion":
            action_result = self.assertion.assert_that(step)

        elif agent_name == "asr":
            action_result = self.asr.test_speech_command(step)

        elif agent_name == "tts":
            action_result = self.tts.test_tts_output(step)

        else:
            return StepResult(
                step_id=step.get("id", 0),
                action=action_type,
                description=step.get("description", ""),
                success=False,
                error=f"No executor for agent: {agent_name}",
            )

        return StepResult(
            step_id=step.get("id", 0),
            action=action_type,
            description=step.get("description", ""),
            success=action_result.success,
            error=action_result.error,
            screenshot=action_result.screenshot_after,
            extra=action_result.extra,
        )

    def _save_trace(self, artifacts_dir: Path):
        """保存 Agent 决策轨迹"""
        trace_path = artifacts_dir / "agent_trace.jsonl"
        with open(trace_path, "w", encoding="utf-8") as f:
            for step_result in self._current_result.step_results:
                trace_entry = {
                    "step_id": step_result.step_id,
                    "action": step_result.action,
                    "description": step_result.description,
                    "success": step_result.success,
                    "error": step_result.error,
                    "screenshot": step_result.screenshot,
                    "elapsed": step_result.elapsed,
                    "extra": step_result.extra,
                }
                f.write(json.dumps(trace_entry, ensure_ascii=False) + "\n")
        logger.info(f"Agent trace saved: {trace_path}")

    @staticmethod
    def _safe_name(text: str) -> str:
        import re
        return re.sub(r'[^\w一-鿿]', '_', text)[:50]
