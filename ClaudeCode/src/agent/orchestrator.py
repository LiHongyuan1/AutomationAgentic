"""
Orchestrator — the central Test Agent that coordinates Perceiver, Actor, and Judge.

Reads a TestCase (from YAML), executes each step sequentially, collects evidence,
and produces a final verdict. This is the main entry point called by pytest.

Execution flow per step:
1. IF step has "do": Actor.execute(action) → perform the action
2. Perceiver.observe(mode, expected) → capture the state
3. Judge.evaluate(observation, expected) → produce verdict
4. Collect evidence (screenshot, audio, OCR text)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from loguru import logger
from rich.console import Console
from rich.table import Table

from src.agent.actor import Actor, ActionResult
from src.agent.judge import Judge, Verdict, VerdictResult
from src.agent.perceiver import Observation, Perceiver
from src.devices.adb_client import ADBClient
from src.devices.audio import AudioPlayer, AudioRecorder
from src.devices.camera import Camera
from src.perception.asr_engine import ASREngine
from src.perception.ocr_engine import OCREngine
from src.perception.vision import VLMAnalyzer


@dataclass
class StepResult:
    """Result of executing a single test step."""
    step_id: int
    action_result: ActionResult | None = None
    observation: Observation | None = None
    verdict: Verdict | None = None
    elapsed_ms: float = 0


@dataclass
class TestCaseResult:
    """Complete result of a test case execution."""
    case_id: str
    case_name: str
    verdict: VerdictResult
    confidence: float
    step_results: list[StepResult] = field(default_factory=list)
    total_elapsed_ms: float = 0
    evidence_dir: str = ""

    @property
    def passed_steps(self) -> int:
        return sum(1 for s in self.step_results if s.verdict and s.verdict.is_pass)

    @property
    def failed_steps(self) -> int:
        return sum(1 for s in self.step_results if s.verdict and s.verdict.is_fail)

    @property
    def total_steps(self) -> int:
        return len(self.step_results)


class TestAgent:
    """
    The central AI Test Agent for smart cockpit testing.

    Orchestrates the full test lifecycle:
    1. Setup: prepare device state
    2. Execute: run each step (do → observe → judge)
    3. Teardown: clean up device state
    4. Report: produce structured results

    Usage:
        agent = TestAgent(device_id="192.168.1.100:5555")
        await agent.connect()
        result = await agent.run(test_case)
        print(result.verdict)  # PASS / FAIL / INCONCLUSIVE
    """

    def __init__(
        self,
        device_id: str | None = None,
        judge_model: str | None = None,
        fallback_level: int = 1,
    ) -> None:
        import os as _os

        self.device_id = device_id or _os.getenv("DEVICE_ID", "")
        self.judge_model = judge_model or _os.getenv("JUDGE_MODEL", "claude-sonnet-4-6")

        # Initialize device layer
        self.adb = ADBClient(device_id=self.device_id)
        self.camera = Camera(self.adb)
        self.audio_player = AudioPlayer()
        self.audio_recorder = AudioRecorder()

        # Initialize perception
        self.ocr = OCREngine()
        self.asr = ASREngine()
        self.vlm = VLMAnalyzer(model=self.judge_model)

        # Initialize agent components
        self.perceiver = Perceiver(
            adb_client=self.adb,
            camera=self.camera,
            ocr_engine=self.ocr,
            asr_engine=self.asr,
            vlm_analyzer=self.vlm,
            audio_player=self.audio_player,
            audio_recorder=self.audio_recorder,
            fallback_level=fallback_level,
        )
        self.actor = Actor(
            adb_client=self.adb,
            camera=self.camera,
            ocr_engine=self.ocr,
            audio_player=self.audio_player,
            audio_recorder=self.audio_recorder,
        )
        self.judge = Judge(
            judge_model=self.judge_model,
        )

        self.console = Console()
        self._connected = False
        self._evidence_dir: Path | None = None

    async def connect(self) -> bool:
        """Connect to the target device."""
        if not self.device_id:
            logger.warning("No DEVICE_ID configured — running in mock/offline mode")
            self._connected = True
            return True

        self._connected = self.adb.connect()
        return self._connected

    async def disconnect(self) -> None:
        """Disconnect from device."""
        if self._connected:
            self.adb.disconnect()
            self._connected = False

    async def run(self, test_case: Any) -> TestCaseResult:
        """
        Execute a complete test case.

        Args:
            test_case: A TestCase object (from YAML loader) with:
                - id, name, module, severity, tags
                - setup: list of setup actions
                - steps: list of test steps
                - teardown: list of teardown actions

        Returns:
            TestCaseResult with verdict and step-by-step details.
        """
        start = time.perf_counter()

        # Create evidence directory for this test case
        self._evidence_dir = Path(f"evidence/{test_case.id}")
        self._evidence_dir.mkdir(parents=True, exist_ok=True)
        self.camera.save_dir = self._evidence_dir

        logger.info(f"===== START: [{test_case.id}] {test_case.name} =====")
        self.console.print(f"\n[bold blue]▶ [{test_case.id}] {test_case.name}[/bold blue]")

        step_results: list[StepResult] = []

        try:
            # ── Setup ──────────────────────────────────────────
            if hasattr(test_case, "setup") and test_case.setup:
                logger.debug(f"Setup: {len(test_case.setup)} actions")
                for setup_action in test_case.setup:
                    await self.actor.execute(setup_action.action)

            # ── Execute Steps ───────────────────────────────────
            for step in test_case.steps:
                step_start = time.perf_counter()
                step_result = StepResult(step_id=step.step_id)

                # 1. DO: execute action if specified
                if step.do:
                    logger.info(f"  Step {step.step_id}: DO '{step.do}'")
                    step_result.action_result = await self.actor.execute(step.do)

                    if not step_result.action_result.success:
                        logger.warning(
                            f"  Action may have failed: {step_result.action_result.detail}"
                        )

                # 2. OBSERVE: capture state
                observe_mode = getattr(step, "judge", "visual") or "visual"
                expected = step.observe or ""
                logger.info(f"  Step {step.step_id}: OBSERVE [{observe_mode}] '{expected[:80]}...'")

                step_result.observation = await self.perceiver.observe(
                    mode=observe_mode,
                    expected=expected,
                )

                # 3. JUDGE: evaluate against expected
                verdict = await self._judge_step(step, step_result.observation)
                step_result.verdict = verdict
                step_result.elapsed_ms = (time.perf_counter() - step_start) * 1000

                # Display step result
                self._display_step_result(step_result)
                step_results.append(step_result)

                # Stop on failure if configured
                if verdict.is_fail and getattr(test_case, "stop_on_failure", False):
                    logger.warning("Stopping execution due to failure")
                    break

            # ── Teardown ────────────────────────────────────────
            if hasattr(test_case, "teardown") and test_case.teardown:
                logger.debug(f"Teardown: {len(test_case.teardown)} actions")
                for teardown_action in test_case.teardown:
                    try:
                        await self.actor.execute(teardown_action.action)
                    except Exception as e:
                        logger.warning(f"Teardown action failed: {e}")

        except Exception as e:
            logger.error(f"Test case execution failed: {e}")
            import traceback
            traceback.print_exc()

        # ── Final Verdict ──────────────────────────────────────
        total_elapsed = (time.perf_counter() - start) * 1000
        final_verdict = self._compute_final_verdict(step_results)

        result = TestCaseResult(
            case_id=test_case.id,
            case_name=test_case.name,
            verdict=final_verdict,
            confidence=self._compute_confidence(step_results),
            step_results=step_results,
            total_elapsed_ms=total_elapsed,
            evidence_dir=str(self._evidence_dir) if self._evidence_dir else "",
        )

        # Summary
        self._display_summary(result)
        return result

    async def _judge_step(self, step: Any, observation: Observation) -> Verdict:
        """
        Route step judgment to appropriate judge method based on mode.
        """
        mode = getattr(step, "judge", "visual") or "visual"
        expected = step.observe or ""

        if mode == "visual":
            if observation.screenshot:
                return await self.judge.judge_visual(
                    screenshot=observation.screenshot,
                    expected_description=expected,
                    screenshot_path=observation.screenshot_path,
                )
            else:
                return Verdict.inconclusive("No screenshot captured for visual judgment")

        elif mode == "ocr":
            if observation.screenshot:
                return self.judge.judge_ocr(
                    screenshot=observation.screenshot,
                    expected_text=expected,
                    screenshot_path=observation.screenshot_path,
                )
            else:
                return Verdict.inconclusive("No screenshot captured for OCR judgment")

        elif mode == "asr":
            if observation.audio_path:
                keywords = getattr(step, "expect_keywords", [expected]) if expected else []
                return self.judge.judge_asr(
                    audio_path=observation.audio_path,
                    expected_keywords=keywords,
                )
            else:
                return Verdict.inconclusive("No audio captured for ASR judgment")

        elif mode == "tts":
            if observation.audio_path:
                keywords = getattr(step, "expect_keywords", [expected]) if expected else []
                return self.judge.judge_tts(
                    audio_path=observation.audio_path,
                    expected_keywords=keywords,
                )
            else:
                return Verdict.inconclusive("No audio captured for TTS judgment")

        elif mode == "hybrid":
            return await self.judge.judge_hybrid(
                screenshot=observation.screenshot,
                audio_path=observation.audio_path,
                expected_visual=expected,
                expected_keywords=getattr(step, "expect_keywords", None),
                screenshot_path=observation.screenshot_path,
            )

        else:
            return Verdict.inconclusive(f"Unknown judge mode: {mode}")

    @staticmethod
    def _compute_final_verdict(step_results: list[StepResult]) -> VerdictResult:
        """Compute overall verdict from step results."""
        if not step_results:
            return VerdictResult.INCONCLUSIVE

        results = [s.verdict.result for s in step_results if s.verdict]

        if any(r == VerdictResult.FAIL for r in results):
            return VerdictResult.FAIL
        elif all(r == VerdictResult.PASS for r in results):
            return VerdictResult.PASS
        else:
            return VerdictResult.INCONCLUSIVE

    @staticmethod
    def _compute_confidence(step_results: list[StepResult]) -> float:
        """Compute average confidence across all steps."""
        confidences = [s.verdict.confidence for s in step_results if s.verdict]
        return sum(confidences) / len(confidences) if confidences else 0.0

    def _display_step_result(self, step_result: StepResult) -> None:
        """Pretty-print a step result."""
        verdict = step_result.verdict
        if not verdict:
            return

        color = {
            VerdictResult.PASS: "green",
            VerdictResult.FAIL: "red",
            VerdictResult.INCONCLUSIVE: "yellow",
        }.get(verdict.result, "white")

        icon = {
            VerdictResult.PASS: "✅",
            VerdictResult.FAIL: "❌",
            VerdictResult.INCONCLUSIVE: "⚠️",
        }.get(verdict.result, "?")

        self.console.print(
            f"  {icon} Step {step_result.step_id}: [{color}]{verdict.result.value}[/{color}] "
            f"(conf={verdict.confidence:.2f}) - {verdict.explanation[:100]}"
        )

    def _display_summary(self, result: TestCaseResult) -> None:
        """Pretty-print the test case summary."""
        color = {
            VerdictResult.PASS: "green",
            VerdictResult.FAIL: "red",
            VerdictResult.INCONCLUSIVE: "yellow",
        }.get(result.verdict, "white")

        icon = {
            VerdictResult.PASS: "✅ PASS",
            VerdictResult.FAIL: "❌ FAIL",
            VerdictResult.INCONCLUSIVE: "⚠️ INCONCLUSIVE",
        }.get(result.verdict, "?")

        self.console.print(
            f"\n[bold {color}]{icon}[/bold {color}] "
            f"[{color}][{result.case_id}] {result.case_name}[/{color}] "
            f"({result.passed_steps}/{result.total_steps} steps, "
            f"{result.total_elapsed_ms:.0f}ms, "
            f"conf={result.confidence:.2f})"
        )

        if result.evidence_dir:
            self.console.print(f"  Evidence: {result.evidence_dir}")

    async def cleanup(self) -> None:
        """Clean up resources."""
        await self.disconnect()
        logger.debug("TestAgent cleaned up")
