"""
AI Judge — multimodal assertion engine for smart cockpit testing.

Implements three-valued verdicts (PASS / FAIL / INCONCLUSIVE) following
2026 best practices for AI agent evaluation. Uses VLM and LLM to compare
actual observations against expected behavior descriptions.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

from loguru import logger
from PIL import Image


class VerdictResult(str, Enum):
    """Three-valued verdict as recommended by AgentAssay (2026)."""

    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass
class Verdict:
    """Complete verdict after evaluating a test step."""

    result: VerdictResult
    confidence: float  # 0.0 - 1.0
    explanation: str
    evidence: str = ""  # Path to screenshot/audio or extracted text
    suggestions: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0

    @property
    def is_pass(self) -> bool:
        return self.result == VerdictResult.PASS

    @property
    def is_fail(self) -> bool:
        return self.result == VerdictResult.FAIL

    @property
    def is_inconclusive(self) -> bool:
        return self.result == VerdictResult.INCONCLUSIVE

    def to_dict(self) -> dict[str, Any]:
        return {
            "result": self.result.value,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "evidence": self.evidence,
            "suggestions": self.suggestions,
            "metadata": self.metadata,
            "elapsed_ms": self.elapsed_ms,
        }

    @classmethod
    def pass_(cls, explanation: str, confidence: float = 0.9, **kwargs) -> "Verdict":
        """Shorthand for creating a PASS verdict."""
        return cls(
            result=VerdictResult.PASS,
            confidence=confidence,
            explanation=explanation,
            **kwargs,
        )

    @classmethod
    def fail(cls, explanation: str, confidence: float = 0.9, **kwargs) -> "Verdict":
        """Shorthand for creating a FAIL verdict."""
        return cls(
            result=VerdictResult.FAIL,
            confidence=confidence,
            explanation=explanation,
            **kwargs,
        )

    @classmethod
    def inconclusive(cls, explanation: str, confidence: float = 0.4, **kwargs) -> "Verdict":
        """Shorthand for creating an INCONCLUSIVE verdict."""
        return cls(
            result=VerdictResult.INCONCLUSIVE,
            confidence=confidence,
            explanation=explanation,
            **kwargs,
        )


class Judge:
    """
    AI Judge that evaluates test step results against expected behavior.

    Supports multiple judgment modes:
    - visual: Screenshot -> VLM analysis -> verdict
    - ocr: Screenshot -> PaddleOCR -> text comparison -> verdict
    - asr: Audio -> ASR transcription -> keyword match -> verdict
    - tts: Audio -> ASR transcription -> keyword match -> verdict
    - hybrid: Multi-modal comprehensive analysis

    Applies confidence thresholding:
    - confidence < 0.6 and FAIL -> INCONCLUSIVE (uncertain)
    - confidence >= 0.8 and PASS -> PASS (high confidence)
    """

    # Default confidence thresholds
    FAIL_THRESHOLD = 0.6  # Below this, FAIL degrades to INCONCLUSIVE
    PASS_THRESHOLD = 0.7  # Above this, PASS is confident

    def __init__(
        self,
        judge_model: str | None = None,
        fallback_model: str | None = None,
        enable_consensus: bool = False,
    ) -> None:
        import os as _os

        self.judge_model = judge_model or _os.getenv("JUDGE_MODEL", "claude-sonnet-4-6")
        self.fallback_model = fallback_model or _os.getenv("FALLBACK_JUDGE_MODEL", "")
        self.enable_consensus = enable_consensus
        self._vlm = None
        self._ocr = None
        self._asr = None

    @property
    def vlm(self):
        """Lazy-load VLM analyzer."""
        if self._vlm is None:
            from src.perception.vision import VLMAnalyzer
            self._vlm = VLMAnalyzer(model=self.judge_model)
        return self._vlm

    @property
    def ocr_engine(self):
        """Lazy-load OCR engine."""
        if self._ocr is None:
            from src.perception.ocr_engine import OCREngine
            self._ocr = OCREngine()
        return self._ocr

    @property
    def asr_engine(self):
        """Lazy-load ASR engine."""
        if self._asr is None:
            from src.perception.asr_engine import ASREngine
            self._asr = ASREngine()
        return self._asr

    # ── Visual Judgment ──────────────────────────────────────────

    async def judge_visual(
        self,
        screenshot: Image.Image,
        expected_description: str,
        screenshot_path: str = "",
    ) -> Verdict:
        """
        Use VLM to compare screenshot against expected visual state.

        Args:
            screenshot: The captured screenshot.
            expected_description: Natural language description of expected UI state.
            screenshot_path: File path for evidence reference.

        Returns:
            Verdict with result and explanation.
        """
        start = time.perf_counter()

        try:
            match, explanation, confidence = await self.vlm.check_condition(
                screenshot, expected_description
            )
        except Exception as e:
            logger.error(f"VLM judge failed: {e}")
            return Verdict.inconclusive(
                f"VLM judgment failed: {e}",
                evidence=screenshot_path,
            )

        result = self._determine_result(match, confidence, explanation)
        elapsed = (time.perf_counter() - start) * 1000

        return Verdict(
            result=result,
            confidence=confidence,
            explanation=explanation,
            evidence=screenshot_path,
            elapsed_ms=elapsed,
        )

    # ── OCR Judgment ─────────────────────────────────────────────

    def judge_ocr(
        self,
        screenshot: Image.Image,
        expected_text: str,
        screenshot_path: str = "",
        fuzzy: bool = True,
    ) -> Verdict:
        """
        Use PaddleOCR to extract text and compare against expected text.

        Args:
            screenshot: The captured screenshot.
            expected_text: Text expected to be visible on screen.
            screenshot_path: File path for evidence reference.
            fuzzy: If True, do substring/fuzzy matching.

        Returns:
            Verdict with result and explanation.
        """
        start = time.perf_counter()

        try:
            page = self.ocr_engine.recognize(screenshot)
        except Exception as e:
            logger.error(f"OCR failed: {e}")
            return Verdict.inconclusive(f"OCR engine failed: {e}", evidence=screenshot_path)

        elapsed = (time.perf_counter() - start) * 1000

        if not page.results:
            return Verdict.inconclusive(
                "No text detected on screen",
                confidence=0.0,
                evidence=screenshot_path,
                elapsed_ms=elapsed,
            )

        # Try exact match first, then fuzzy
        matched_results = page.find_text(expected_text, fuzzy=fuzzy)

        if matched_results:
            best = max(matched_results, key=lambda r: r.confidence)
            return Verdict.pass_(
                f"Found '{best.text}' on screen (confidence: {best.confidence:.2f})",
                confidence=best.confidence,
                evidence=screenshot_path,
                metadata={"ocr_text": page.all_text, "matched": best.text},
                elapsed_ms=elapsed,
            )
        else:
            return Verdict.fail(
                f"Expected text '{expected_text}' not found on screen. "
                f"Detected texts: {page.all_text[:300]}",
                confidence=page.avg_confidence,
                evidence=screenshot_path,
                suggestions=[f"Check if '{expected_text}' should be visible on screen"],
                metadata={"ocr_text": page.all_text},
                elapsed_ms=elapsed,
            )

    # ── ASR Judgment ─────────────────────────────────────────────

    def judge_asr(
        self,
        audio_path: str | Path,
        expected_keywords: list[str],
        require_all: bool = False,
    ) -> Verdict:
        """
        Transcribe audio and check for expected keywords (voice input verification).

        Args:
            audio_path: Path to the recorded audio file.
            expected_keywords: Keywords expected in the transcription.
            require_all: If True, ALL keywords must be present.

        Returns:
            Verdict with result and explanation.
        """
        start = time.perf_counter()

        try:
            transcription = self.asr_engine.transcribe(audio_path)
        except Exception as e:
            logger.error(f"ASR failed: {e}")
            return Verdict.inconclusive(f"ASR engine failed: {e}", evidence=str(audio_path))

        elapsed = (time.perf_counter() - start) * 1000

        if not transcription.text:
            return Verdict.inconclusive(
                "No speech detected in audio",
                evidence=str(audio_path),
                elapsed_ms=elapsed,
            )

        if require_all:
            matched = transcription.has_all_keywords(expected_keywords)
            missing = [k for k in expected_keywords if not transcription.has_keyword(k)]
            if matched:
                return Verdict.pass_(
                    f"All keywords found: {expected_keywords} in '{transcription.text}'",
                    confidence=transcription.confidence,
                    evidence=str(audio_path),
                    metadata={"transcription": transcription.text},
                    elapsed_ms=elapsed,
                )
            else:
                return Verdict.fail(
                    f"Missing keywords: {missing}. "
                    f"Transcription: '{transcription.text}'",
                    confidence=transcription.confidence,
                    evidence=str(audio_path),
                    suggestions=[f"Check if system spoke: {missing}"],
                    metadata={"transcription": transcription.text},
                    elapsed_ms=elapsed,
                )
        else:
            matched_keywords = [
                k for k in expected_keywords if transcription.has_keyword(k)
            ]
            if matched_keywords:
                return Verdict.pass_(
                    f"Found keywords {matched_keywords} in '{transcription.text}'",
                    confidence=transcription.confidence,
                    evidence=str(audio_path),
                    metadata={"transcription": transcription.text},
                    elapsed_ms=elapsed,
                )
            else:
                return Verdict.fail(
                    f"None of {expected_keywords} found in '{transcription.text}'",
                    confidence=transcription.confidence,
                    evidence=str(audio_path),
                    metadata={"transcription": transcription.text},
                    elapsed_ms=elapsed,
                )

    # ── TTS Judgment ──────────────────────────────────────────────

    def judge_tts(
        self,
        audio_path: str | Path,
        expected_keywords: list[str],
        require_all: bool = False,
    ) -> Verdict:
        """
        Verify system TTS output contains expected keywords.

        This is an alias for judge_asr — the same pipeline:
        system audio -> ASR -> keyword match.

        Args:
            audio_path: Path to recorded system TTS output.
            expected_keywords: Keywords the system should have spoken.
            require_all: If True, ALL keywords must be present.

        Returns:
            Verdict with result and explanation.
        """
        return self.judge_asr(audio_path, expected_keywords, require_all=require_all)

    # ── Hybrid Judgment ──────────────────────────────────────────

    async def judge_hybrid(
        self,
        screenshot: Image.Image | None = None,
        audio_path: str | None = None,
        expected_visual: str = "",
        expected_keywords: list[str] | None = None,
        screenshot_path: str = "",
    ) -> Verdict:
        """
        Multi-modal judgment: combines visual + audio for comprehensive evaluation.

        Used for complex voice interaction steps where both the UI and the
        system audio response need to be verified simultaneously.
        """
        verdicts: list[Verdict] = []

        if screenshot and expected_visual:
            v = await self.judge_visual(screenshot, expected_visual, screenshot_path)
            verdicts.append(v)

        if audio_path and expected_keywords:
            v = self.judge_asr(audio_path, expected_keywords)
            verdicts.append(v)

        if not verdicts:
            return Verdict.inconclusive("No evidence provided for hybrid judgment")

        # All must pass
        all_pass = all(v.is_pass for v in verdicts)
        avg_confidence = sum(v.confidence for v in verdicts) / len(verdicts)
        combined_explanation = " | ".join(v.explanation for v in verdicts)
        combined_evidence = " | ".join(v.evidence for v in verdicts)

        result = VerdictResult.PASS if all_pass else VerdictResult.FAIL
        return Verdict(
            result=result,
            confidence=avg_confidence,
            explanation=combined_explanation,
            evidence=combined_evidence,
            elapsed_ms=sum(v.elapsed_ms for v in verdicts),
        )

    # ── Internal ──────────────────────────────────────────────────

    def _determine_result(
        self,
        match: bool,
        confidence: float,
        explanation: str,
    ) -> VerdictResult:
        """
        Apply confidence thresholding to produce three-valued result.

        - High confidence PASS -> PASS
        - High confidence FAIL -> FAIL
        - Low confidence FAIL -> INCONCLUSIVE
        - Mid confidence -> depends on match value
        """
        if match and confidence >= self.PASS_THRESHOLD:
            return VerdictResult.PASS
        elif not match and confidence >= self.FAIL_THRESHOLD:
            return VerdictResult.FAIL
        elif match and confidence < self.PASS_THRESHOLD:
            return VerdictResult.INCONCLUSIVE
        else:
            return VerdictResult.INCONCLUSIVE

    def to_pytest_assertion(self, verdict: Verdict) -> tuple[bool, str]:
        """
        Convert verdict to pytest-compatible assertion.

        Returns:
            (pass_fail, message) tuple for use in `assert pass_fail, message`.
        """
        if verdict.is_pass:
            return True, f"PASS (confidence={verdict.confidence:.2f}): {verdict.explanation}"
        elif verdict.is_fail:
            msg = f"FAIL (confidence={verdict.confidence:.2f}): {verdict.explanation}"
            if verdict.suggestions:
                msg += f"\nSuggestions: {verdict.suggestions}"
            return False, msg
        else:
            return False, (
                f"INCONCLUSIVE (confidence={verdict.confidence:.2f}): {verdict.explanation}\n"
                f"Evidence: {verdict.evidence}"
            )
