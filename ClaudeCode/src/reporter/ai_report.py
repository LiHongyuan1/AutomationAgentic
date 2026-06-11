"""
AI-Enhanced Test Reporter.

Generates detailed Markdown test reports with step-by-step execution traces,
AI analysis, and embedded evidence (screenshots, audio transcripts).

Integrates with pytest-html for HTML reports and generates standalone
Markdown reports suitable for CI/CD artifacts.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from src.agent.judge import VerdictResult
from src.agent.orchestrator import StepResult, TestCaseResult


class AIReportGenerator:
    """
    Generate AI-enhanced test reports in Markdown and HTML formats.

    Reports include:
    - Test case metadata
    - Step-by-step execution trace
    - AI judge analysis and explanations
    - Evidence references (screenshots, audio)
    - Overall statistics and trends
    """

    def __init__(self, output_dir: str = "reports") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_markdown(
        self,
        result: TestCaseResult,
        include_evidence_links: bool = True,
    ) -> str:
        """
        Generate a detailed Markdown report for a single test case.

        Args:
            result: The completed test case result.
            include_evidence_links: If True, embed links to screenshots/audio.

        Returns:
            Markdown string.
        """
        icon = {"PASS": "✅", "FAIL": "❌", "INCONCLUSIVE": "⚠️"}

        lines = [
            f"## {icon.get(result.verdict.value, '?')} [{result.case_id}] {result.case_name}",
            "",
            f"**Result:** {result.verdict.value}  ",
            f"**Confidence:** {result.confidence:.2%}  ",
            f"**Duration:** {result.total_elapsed_ms:.0f}ms  ",
            f"**Steps:** {result.passed_steps}/{result.total_steps} passed  ",
            "",
            "---",
            "",
            "### Execution Trace",
            "",
            "| Step | Action | Observation | Verdict | Confidence | Duration |",
            "|------|--------|-------------|---------|------------|----------|",
        ]

        for sr in result.step_results:
            verdict = sr.verdict
            if not verdict:
                continue

            action_text = (
                sr.action_result.action[:60] if sr.action_result else "-"
            )
            obs_text = (
                sr.observation.text_content[:60] if sr.observation else "-"
            )

            v_icon = icon.get(verdict.result.value, "?")
            lines.append(
                f"| {sr.step_id} | {action_text} | {obs_text} | "
                f"{v_icon} {verdict.result.value} | {verdict.confidence:.2f} | "
                f"{sr.elapsed_ms:.0f}ms |"
            )

        lines.extend(["", "### AI Analysis", ""])

        for sr in result.step_results:
            if sr.verdict:
                lines.append(f"**Step {sr.step_id}:** {sr.verdict.explanation}")
                if sr.verdict.suggestions:
                    for sug in sr.verdict.suggestions:
                        lines.append(f"  - 💡 {sug}")
                lines.append("")

        if include_evidence_links and result.evidence_dir:
            lines.extend([
                "### Evidence",
                "",
                f"📁 Evidence directory: `{result.evidence_dir}`",
                "",
            ])

            # List evidence files
            evidence_path = Path(result.evidence_dir)
            if evidence_path.exists():
                for f in sorted(evidence_path.iterdir()):
                    lines.append(f"- {f.name}")

        lines.extend([
            "---",
            f"_Report generated at {datetime.now(timezone.utc).isoformat()}_",
        ])

        return "\n".join(lines)

    def generate_summary_markdown(
        self,
        results: list[TestCaseResult],
        title: str = "Smart Cockpit Test Report",
    ) -> str:
        """
        Generate a summary Markdown report for a test run.

        Args:
            results: All test case results from the run.
            title: Report title.

        Returns:
            Markdown string.
        """
        total = len(results)
        passed = sum(1 for r in results if r.verdict == VerdictResult.PASS)
        failed = sum(1 for r in results if r.verdict == VerdictResult.FAIL)
        inconclusive = sum(1 for r in results if r.verdict == VerdictResult.INCONCLUSIVE)
        pass_rate = passed / total * 100 if total > 0 else 0

        lines = [
            f"# {title}",
            "",
            f"**Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ",
            f"**Framework:** AI Agent Testing Framework v0.1  ",
            "",
            "---",
            "",
            "## Summary",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Total Cases | {total} |",
            f"| ✅ Passed | {passed} |",
            f"| ❌ Failed | {failed} |",
            f"| ⚠️ Inconclusive | {inconclusive} |",
            f"| Pass Rate | {pass_rate:.1f}% |",
            f"| Avg Confidence | {sum(r.confidence for r in results) / total:.2%}" if total > 0 else "| Avg Confidence | N/A |",
            "",
            "---",
            "",
            "## Test Cases",
            "",
            "| ID | Name | Result | Confidence | Duration |",
            "|----|------|--------|------------|----------|",
        ]

        icon = {"PASS": "✅", "FAIL": "❌", "INCONCLUSIVE": "⚠️"}
        for r in results:
            lines.append(
                f"| {r.case_id} | {r.case_name[:40]} | "
                f"{icon.get(r.verdict.value, '?')} {r.verdict.value} | "
                f"{r.confidence:.2%} | {r.total_elapsed_ms:.0f}ms |"
            )

        lines.extend([
            "",
            "---",
            "",
            "## Failed Cases",
            "",
        ])

        failed_cases = [r for r in results if r.verdict == VerdictResult.FAIL]
        if failed_cases:
            for r in failed_cases:
                lines.append(f"### [{r.case_id}] {r.case_name}")
                lines.append("")
                for sr in r.step_results:
                    if sr.verdict and sr.verdict.is_fail:
                        lines.append(f"- **Step {sr.step_id}:** {sr.verdict.explanation}")
                lines.append("")
        else:
            lines.append("No failures! 🎉")
            lines.append("")

        return "\n".join(lines)

    def save_report(
        self,
        result: TestCaseResult,
        filename: str | None = None,
    ) -> Path:
        """Save a single-case Markdown report to disk."""
        if filename is None:
            filename = f"{result.case_id}_report.md"
        filepath = self.output_dir / filename
        md = self.generate_markdown(result)
        filepath.write_text(md, encoding="utf-8")
        logger.info(f"Report saved: {filepath}")
        return filepath

    def save_summary(
        self,
        results: list[TestCaseResult],
        filename: str = "test_summary.md",
    ) -> Path:
        """Save the summary report to disk."""
        filepath = self.output_dir / filename
        md = self.generate_summary_markdown(results)
        filepath.write_text(md, encoding="utf-8")
        logger.info(f"Summary saved: {filepath}")
        return filepath

    def save_json(self, result: TestCaseResult) -> Path:
        """Save test result as structured JSON (for CI integration)."""
        filepath = self.output_dir / f"{result.case_id}_result.json"
        data = {
            "case_id": result.case_id,
            "case_name": result.case_name,
            "verdict": result.verdict.value,
            "confidence": result.confidence,
            "total_elapsed_ms": result.total_elapsed_ms,
            "passed_steps": result.passed_steps,
            "failed_steps": result.failed_steps,
            "total_steps": result.total_steps,
            "steps": [
                {
                    "step_id": sr.step_id,
                    "verdict": sr.verdict.result.value if sr.verdict else "UNKNOWN",
                    "confidence": sr.verdict.confidence if sr.verdict else 0,
                    "explanation": sr.verdict.explanation if sr.verdict else "",
                    "action": sr.action_result.action if sr.action_result else "",
                    "elapsed_ms": sr.elapsed_ms,
                }
                for sr in result.step_results
            ],
        }
        filepath.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return filepath
