"""
Actor — the "hands and voice" of the Test Agent.

Executes actions on the smart cockpit based on natural language descriptions.
Translates high-level intent ("点击语音按钮") into concrete device operations
(ADB tap at specific coordinates, TTS playback, swipe gestures).

Uses OCR and AI to bridge the semantic gap between NL descriptions
and precise device interactions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from loguru import logger
from PIL import Image

from src.devices.adb_client import ADBClient
from src.devices.audio import AudioPlayer, AudioRecorder, TTSConfig
from src.devices.camera import Camera
from loguru import logger
from src.perception.ocr_engine import OCREngine


@dataclass
class ActionResult:
    """Result of an action execution."""
    action: str
    success: bool
    detail: str = ""
    evidence_path: str = ""
    elapsed_ms: float = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class Actor:
    """
    Action executor for smart cockpit interaction.

    Translates natural language action descriptions into concrete
    device operations using ADB, TTS, and touch control.

    Supports compound actions through a simple intent parser.

    Usage:
        actor = Actor(adb_client, ocr_engine, audio_player)
        result = await actor.execute("点击屏幕上的语音助手按钮")
        result = await actor.execute("通过TTS播放：导航到天安门广场")
    """

    # Common action keywords for intent parsing
    TAP_KEYWORDS = ["点击", "触摸", "按下", "选择", "tap", "click", "press"]
    SWIPE_KEYWORDS = ["滑动", "上滑", "下滑", "左滑", "右滑", "swipe", "scroll"]
    TEXT_KEYWORDS = ["输入", "键入", "type", "input", "enter"]
    TTS_KEYWORDS = ["tts", "播放", "说出", "语音播报", "speak", "say"]
    BACK_KEYWORDS = ["返回", "后退", "back", "go back"]
    HOME_KEYWORDS = ["主页", "主屏幕", "home", "go home"]
    WAIT_KEYWORDS = ["等待", "暂停", "wait", "sleep", "pause"]

    def __init__(
        self,
        adb_client: ADBClient,
        camera: Camera | None = None,
        ocr_engine: OCREngine | None = None,
        audio_player: AudioPlayer | None = None,
        audio_recorder: AudioRecorder | None = None,
    ) -> None:
        self.adb = adb_client
        self.camera = camera or Camera(adb_client)
        self.ocr = ocr_engine or OCREngine()
        self.audio_player = audio_player or AudioPlayer()
        self.audio_recorder = audio_recorder or AudioRecorder()

    async def execute(self, action: str) -> ActionResult:
        """
        Parse a natural language action and execute it on the device.

        Args:
            action: NL description, e.g. "点击语音按钮", "TTS播放：导航到天安门".

        Returns:
            ActionResult with success status and details.
        """
        action_lower = action.lower().strip()
        start = time.perf_counter()

        try:
            result = await self._dispatch(action, action_lower)
        except Exception as e:
            logger.error(f"Action failed: {action} | {e}")
            result = ActionResult(
                action=action,
                success=False,
                detail=str(e),
            )

        result.elapsed_ms = (time.perf_counter() - start) * 1000
        return result

    async def _dispatch(self, action: str, action_lower: str) -> ActionResult:
        """Route action to the appropriate handler based on intent."""

        # TTS playback
        if any(kw in action_lower for kw in self.TTS_KEYWORDS):
            return await self._handle_tts(action)

        # Swipe/scroll
        if any(kw in action_lower for kw in self.SWIPE_KEYWORDS):
            return await self._handle_swipe(action)

        # Text input
        if any(kw in action_lower for kw in self.TEXT_KEYWORDS):
            return await self._handle_text_input(action)

        # Back navigation
        if any(kw in action_lower for kw in self.BACK_KEYWORDS):
            return self._handle_back()

        # Home navigation
        if any(kw in action_lower for kw in self.HOME_KEYWORDS):
            return self._handle_home()

        # Wait
        if any(kw in action_lower for kw in self.WAIT_KEYWORDS):
            return self._handle_wait(action)

        # Default: tap
        if any(kw in action_lower for kw in self.TAP_KEYWORDS):
            return await self._handle_tap(action)
        else:
            # Try tap as default for implicit tap actions
            return await self._handle_tap(action)

    async def _handle_tap(self, action: str) -> ActionResult:
        """
        Find an element by text and tap it.

        Takes a screenshot, runs OCR to find the target text,
        and taps at the matched coordinates.
        """
        # Extract target text from the action description
        target = self._extract_target(action, self.TAP_KEYWORDS)
        if not target:
            return ActionResult(action=action, success=False, detail="No tap target found in action")

        logger.info(f"Looking for '{target}' to tap...")
        screenshot = self.camera.capture()
        matched = self.ocr.find_and_tap(screenshot, target, adb_client=self.adb)

        if matched:
            screenshot_path = str(
                self.camera.save_dir / f"tap_{int(time.time() * 1000)}.png"
            )
            screenshot.save(screenshot_path)
            return ActionResult(
                action=action,
                success=True,
                detail=f"Tapped '{matched.text}' at {matched.center} (conf={matched.confidence:.2f})",
                evidence_path=screenshot_path,
                metadata={"target": target, "matched_text": matched.text, "center": matched.center},
            )
        else:
            screenshot_path = str(
                self.camera.save_dir / f"tap_fail_{int(time.time() * 1000)}.png"
            )
            screenshot.save(screenshot_path)
            return ActionResult(
                action=action,
                success=False,
                detail=f"Could not find '{target}' on screen",
                evidence_path=screenshot_path,
                metadata={"target": target},
            )

    async def _handle_tts(self, action: str) -> ActionResult:
        """Extract TTS text and play it."""
        text = self._extract_target(action, self.TTS_KEYWORDS)
        if not text:
            return ActionResult(action=action, success=False, detail="No TTS text found in action")

        filepath = await self.audio_player.speak(text, play_immediately=True)

        return ActionResult(
            action=action,
            success=True,
            detail=f"TTS played: '{text}'",
            evidence_path=str(filepath),
            metadata={"tts_text": text, "engine": self.audio_player.config.engine},
        )

    async def _handle_swipe(self, action: str) -> ActionResult:
        """Parse swipe direction and execute."""
        action_lower = action.lower()

        # Smart cockpit screen is landscape (1920x720) — common swipe patterns
        if any(k in action_lower for k in ["左滑", "左", "left"]):
            self.adb.swipe(1500, 360, 300, 360)
        elif any(k in action_lower for k in ["右滑", "右", "right"]):
            self.adb.swipe(300, 360, 1500, 360)
        elif any(k in action_lower for k in ["上滑", "上", "up"]):
            self.adb.swipe(960, 600, 960, 100)
        elif any(k in action_lower for k in ["下滑", "下", "down"]):
            self.adb.swipe(960, 100, 960, 600)
        else:
            # Default: horizontal swipe
            self.adb.swipe(1500, 360, 300, 360)

        time.sleep(0.5)

        return ActionResult(
            action=action,
            success=True,
            detail=f"Swiped: {action}",
        )

    async def _handle_text_input(self, action: str) -> ActionResult:
        """Type text into a focused input field."""
        text = self._extract_target(action, self.TEXT_KEYWORDS)
        if not text:
            return ActionResult(action=action, success=False, detail="No text to input")

        self.adb.input_text(text)

        return ActionResult(
            action=action,
            success=True,
            detail=f"Input text: '{text}'",
            metadata={"text": text},
        )

    def _handle_back(self) -> ActionResult:
        """Press back button."""
        self.adb.press_back()
        return ActionResult(action="back", success=True, detail="Pressed BACK")

    def _handle_home(self) -> ActionResult:
        """Press home button."""
        self.adb.press_home()
        return ActionResult(action="home", success=True, detail="Pressed HOME")

    def _handle_wait(self, action: str) -> ActionResult:
        """Parse and execute a wait."""
        import re
        # Try to extract seconds: "等待3秒", "wait 5s"
        match = re.search(r"(\d+)\s*(秒|s|sec)", action.lower())
        seconds = float(match.group(1)) if match else 2.0
        time.sleep(seconds)
        return ActionResult(
            action=action,
            success=True,
            detail=f"Waited {seconds}s",
            metadata={"seconds": seconds},
        )

    @staticmethod
    def _extract_target(action: str, keywords: list[str]) -> str:
        """
        Extract the target from an action description.

        E.g. "点击屏幕上的语音助手按钮" -> "语音助手"
             "TTS播放：导航到天安门广场" -> "导航到天安门广场"
        """
        import re

        # Pattern: keyword followed by target text
        # Handle "TTS播放：XXX" pattern
        colon_match = re.search(r"[：:]\s*(.+)", action)
        if colon_match:
            return colon_match.group(1).strip()

        # Handle "点击XXX" pattern
        for kw in keywords:
            if kw in action:
                _, _, after = action.partition(kw)
                # Clean up common suffixes
                target = after.strip("的按钮的图标").strip("'\" ").strip("。")
                if target:
                    return target

        return action

    # ── Direct device operations (for fine-grained control) ──────

    def tap_coordinates(self, x: int, y: int) -> ActionResult:
        """Tap at exact coordinates."""
        self.adb.tap(x, y)
        return ActionResult(
            action=f"tap({x},{y})",
            success=True,
            detail=f"Tapped at ({x},{y})",
        )

    def swipe_coordinates(
        self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300
    ) -> ActionResult:
        """Swipe from one coordinate to another."""
        gesture = SwipeGesture(TouchPoint(x1, y1), TouchPoint(x2, y2), duration_ms)
        self.adb.swipe(gesture)
        return ActionResult(
            action=f"swipe({x1},{y1}->{x2},{y2})",
            success=True,
            detail=f"Swiped ({x1},{y1}) -> ({x2},{y2})",
        )

    def press_key(self, keycode: int) -> ActionResult:
        """Send a key event."""
        self.adb.input_keyevent(keycode)
        return ActionResult(
            action=f"keyevent({keycode})",
            success=True,
            detail=f"Sent keycode {keycode}",
        )
