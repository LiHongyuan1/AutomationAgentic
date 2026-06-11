"""
Perceiver — the "eyes and ears" of the Test Agent.

Observes the smart cockpit state through multiple modalities:
- Camera (screenshots)
- OCR (text extraction from screen)
- ASR (speech recognition)
- System state (current activity, logs)

Implements the 3-tier fallback perception strategy:
Level 1: PaddleOCR (local, zero-cost, millisecond-level)
Level 2: Lightweight VLM (Qwen-VL / Gemini Flash, low-cost)
Level 3: Flagship VLM (Claude Sonnet Vision, high-precision)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from loguru import logger
from PIL import Image

from src.devices.adb_client import ADBClient
from src.devices.audio import AudioPlayer, AudioRecorder, TTSConfig
from src.devices.camera import Camera
from src.perception.asr_engine import ASREngine, ASRResult
from src.perception.ocr_engine import OCREngine, OCRPageResult
from src.perception.vision import VLMAnalyzer, VisionResult


@dataclass
class Observation:
    """
    Multi-modal observation collected by the Perceiver.

    A single observation can contain multiple modality results
    depending on what the test step requested.
    """

    modality: str  # visual | ocr | asr | tts | system
    screenshot: Image.Image | None = None
    screenshot_path: str = ""
    ocr_result: OCRPageResult | None = None
    asr_result: ASRResult | None = None
    vision_result: VisionResult | None = None
    audio_path: str = ""
    system_state: str = ""  # e.g., current activity name
    timestamp: float = field(default_factory=time.time)

    @property
    def text_content(self) -> str:
        """Best available text representation of the observation."""
        if self.ocr_result:
            return self.ocr_result.all_text
        if self.asr_result:
            return self.asr_result.text
        if self.vision_result:
            return self.vision_result.description
        return ""

    @property
    def has_screenshot(self) -> bool:
        return self.screenshot is not None or bool(self.screenshot_path)


class Perceiver:
    """
    Multi-modal perception engine for smart cockpit testing.

    Observes the cockpit state through the most appropriate modality
    based on the test step's judge mode.

    Usage:
        perceiver = Perceiver(adb_client)
        obs = await perceiver.observe(mode="visual", expected="语音助手界面弹出")
        # obs now contains a screenshot + vision analysis
    """

    # Fallback levels
    LEVEL_LOCAL = 1    # PaddleOCR / local ASR
    LEVEL_LIGHT = 2    # Lightweight VLM
    LEVEL_PREMIUM = 3  # Flagship VLM

    def __init__(
        self,
        adb_client: ADBClient,
        camera: Camera | None = None,
        ocr_engine: OCREngine | None = None,
        asr_engine: ASREngine | None = None,
        vlm_analyzer: VLMAnalyzer | None = None,
        audio_player: AudioPlayer | None = None,
        audio_recorder: AudioRecorder | None = None,
        fallback_level: int = LEVEL_LOCAL,
    ) -> None:
        self.adb = adb_client
        self.camera = camera or Camera(adb_client)
        self.ocr_engine = ocr_engine or OCREngine()
        self.asr_engine = asr_engine or ASREngine()
        self.vlm = vlm_analyzer or VLMAnalyzer()
        self.audio_player = audio_player or AudioPlayer()
        self.audio_recorder = audio_recorder or AudioRecorder()
        self.fallback_level = fallback_level

    async def observe(
        self,
        mode: str,
        expected: str = "",
        wait_seconds: float = 0.5,
    ) -> Observation:
        """
        Main entry point: observe the cockpit in a specific mode.

        Args:
            mode: How to observe — 'visual', 'ocr', 'asr', 'tts', 'system', 'hybrid'.
            expected: Natural language description of what to look/listen for.
            wait_seconds: Wait before observing (UI transition time).

        Returns:
            Observation with collected data.
        """
        if wait_seconds > 0:
            time.sleep(wait_seconds)

        if mode == "visual":
            return await self._observe_visual(expected)
        elif mode == "ocr":
            return self._observe_ocr(expected)
        elif mode == "asr":
            return self._observe_asr(expected)
        elif mode == "tts":
            return self._observe_tts(expected)
        elif mode == "system":
            return self._observe_system()
        elif mode == "hybrid":
            return await self._observe_hybrid(expected)
        else:
            raise ValueError(f"Unknown observe mode: {mode}")

    async def _observe_visual(self, expected: str) -> Observation:
        """Capture screenshot and analyze with VLM or OCR."""
        screenshot = self.camera.capture()
        path = str(
            self.camera.save_dir / f"observe_{int(time.time() * 1000)}.png"
        )
        screenshot.save(path)

        obs = Observation(
            modality="visual",
            screenshot=screenshot,
            screenshot_path=path,
        )

        # Level 1: Try OCR first (cost-free)
        if self.fallback_level >= self.LEVEL_LOCAL and expected:
            try:
                obs.ocr_result = self.ocr_engine.recognize(screenshot)
                if obs.ocr_result.has_text(expected) and obs.ocr_result.avg_confidence > 0.8:
                    logger.debug("Level 1 (OCR) sufficient — skipping VLM")
                    return obs
            except Exception as e:
                logger.debug(f"Level 1 OCR skipped: {e}")

        # Level 2/3: Use VLM
        if self.fallback_level >= self.LEVEL_LIGHT and expected:
            try:
                obs.vision_result = await self.vlm.analyze(
                    screenshot,
                    f"Describe what you see on this smart cockpit screen. Focus on: {expected}",
                )
            except Exception as e:
                logger.warning(f"VLM analysis failed: {e}")

        return obs

    def _observe_ocr(self, expected: str = "") -> Observation:
        """Capture screenshot and run OCR."""
        screenshot = self.camera.capture()
        path = str(
            self.camera.save_dir / f"ocr_{int(time.time() * 1000)}.png"
        )
        screenshot.save(path)

        ocr_result = self.ocr_engine.recognize(screenshot)

        return Observation(
            modality="ocr",
            screenshot=screenshot,
            screenshot_path=path,
            ocr_result=ocr_result,
        )

    def _observe_asr(self, expected: str = "") -> Observation:
        """Record audio and run ASR transcription."""
        recording = self.audio_recorder.record(
            duration_sec=5.0,
            label=f"asr_{int(time.time())}",
        )
        asr_result = self.asr_engine.transcribe(recording.filepath)

        return Observation(
            modality="asr",
            asr_result=asr_result,
            audio_path=str(recording.filepath),
        )

    def _observe_tts(self, expected: str = "") -> Observation:
        """Record system TTS output and run ASR."""
        return self._observe_asr(expected)

    def _observe_system(self) -> Observation:
        """Get current system state (focused activity, etc.)."""
        state = self.adb.current_activity()
        return Observation(
            modality="system",
            system_state=state,
        )

    async def _observe_hybrid(self, expected: str) -> Observation:
        """Capture both visual and audio."""
        screenshot = self.camera.capture()
        path = str(
            self.camera.save_dir / f"hybrid_{int(time.time() * 1000)}.png"
        )
        screenshot.save(path)

        obs = Observation(
            modality="hybrid",
            screenshot=screenshot,
            screenshot_path=path,
        )

        if expected:
            try:
                obs.vision_result = await self.vlm.analyze(screenshot, expected)
            except Exception as e:
                logger.warning(f"Hybrid VLM failed: {e}")

        return obs

    def locate_element(
        self,
        screenshot: Image.Image,
        description: str,
    ) -> tuple[int, int] | None:
        """
        Find a UI element by natural language description using OCR.

        Returns (x, y) center coordinates of the matching element, or None.
        """
        page = self.ocr_engine.recognize(screenshot)
        matches = page.find_text(description)
        if matches:
            best = max(matches, key=lambda r: r.confidence)
            return best.center
        return None
