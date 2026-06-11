"""
ADB Client - Android Debug Bridge abstraction for smart cockpit testing.

Provides screenshot capture, touch/swipe/key input, app management,
and system command execution against the target device.
"""

from __future__ import annotations

import io
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from loguru import logger
from PIL import Image


class ADBClient:
    """
    High-level ADB client for smart cockpit (Android Automotive) interaction.

    Usage:
        client = ADBClient(device_id="192.168.1.100:5555")
        client.connect()
        screenshot = client.screenshot()
        client.tap(500, 800)
    """

    def __init__(
        self,
        device_id: str | None = None,
        adb_path: str = "adb",
    ) -> None:
        self.device_id = device_id or os.getenv("DEVICE_ID", "")
        self.adb_path = adb_path
        self._connected = False

    # ── connection ──────────────────────────────────────────────

    @property
    def _target(self) -> list[str]:
        """Build the ADB target argument list."""
        if self.device_id:
            return ["-s", self.device_id]
        return []

    def connect(self) -> bool:
        """Connect to the target device via TCP/IP."""
        if not self.device_id:
            logger.warning("No DEVICE_ID set; assuming USB-connected device")
            self._connected = True
            return True

        result = self._run(["connect", self.device_id], timeout=10)
        if "connected" in result.lower() or "already connected" in result.lower():
            self._connected = True
            logger.info(f"Connected to {self.device_id}")
            return True

        logger.error(f"Failed to connect: {result}")
        return False

    def disconnect(self) -> None:
        """Disconnect from the target device."""
        if self.device_id:
            self._run(["disconnect", self.device_id])
        self._connected = False

    # ── screenshot ──────────────────────────────────────────────

    def screenshot(self, save_path: str | None = None) -> Image.Image:
        """
        Capture a screenshot from the device.

        Uses `adb exec-out screencap -p` for fast PNG pipe.
        In mock mode (no real device), returns a blank placeholder image.
        """
        if not self._connected and self.device_id:
            # Try to connect if not already
            if not self.connect():
                raise RuntimeError(f"Cannot connect to device: {self.device_id}")

        # Mock mode fallback
        if not self.device_id:
            logger.debug("No device — returning placeholder image")
            img = Image.new("RGB", (1920, 720), color=(50, 50, 50))
            if save_path:
                img.save(save_path)
            return img

        cmd = self._target + ["exec-out", "screencap", "-p"]
        try:
            proc = subprocess.run(
                [self.adb_path] + cmd,
                capture_output=True,
                timeout=15,
            )
        except FileNotFoundError:
            logger.warning("ADB not found — returning placeholder image")
            img = Image.new("RGB", (1920, 720), color=(50, 50, 50))
            if save_path:
                img.save(save_path)
            return img

        if proc.returncode != 0:
            raise RuntimeError(f"Screenshot failed: {proc.stderr.decode()}")

        raw = proc.stdout
        png_start = raw.find(b"\x89PNG")
        if png_start == -1:
            raise RuntimeError("No PNG data found in screencap output")

        image = Image.open(io.BytesIO(raw[png_start:]))

        if save_path:
            image.save(save_path)
            logger.debug(f"Screenshot saved to {save_path}")

        return image

    def screenshot_to_file(self, filepath: str) -> Path:
        """Capture screenshot and save to file. Returns the file path."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.screenshot(save_path=str(path))
        return path

    # ── touch / input ──────────────────────────────────────────

    def tap(self, x: int, y: int) -> None:
        """Tap at screen coordinates."""
        self._shell(f"input tap {x} {y}")
        logger.debug(f"Tap: ({x}, {y})")

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        """Perform a swipe gesture."""
        self._shell(f"input swipe {x1} {y1} {x2} {y2} {duration_ms}")
        logger.debug(f"Swipe: ({x1},{y1}) -> ({x2},{y2})")

    def input_text(self, text: str) -> None:
        """Type text (ASCII-safe)."""
        escaped = text.replace(" ", "%s").replace("'", "\\'")
        self._shell(f"input text '{escaped}'")

    def input_keyevent(self, keycode: int | str) -> None:
        """Send a key event (e.g., KEYCODE_HOME=3, KEYCODE_BACK=4)."""
        self._shell(f"input keyevent {keycode}")

    def press_home(self) -> None:
        self.input_keyevent(3)

    def press_back(self) -> None:
        self.input_keyevent(4)

    # ── app management ─────────────────────────────────────────

    def start_app(self, package: str, activity: str | None = None) -> None:
        """Launch an app by package name."""
        if activity:
            self._shell(f"am start -n {package}/{activity}")
        else:
            self._shell(f"monkey -p {package} -c android.intent.category.LAUNCHER 1")

    def stop_app(self, package: str) -> None:
        """Force-stop an app."""
        self._shell(f"am force-stop {package}")

    def current_activity(self) -> str:
        """Get the currently focused package/activity."""
        if not self.device_id:
            return "mock.package/.MockActivity"
        result = self._shell("dumpsys window | grep mCurrentFocus")
        return result.strip()

    # ── audio helpers ──────────────────────────────────────────

    def record_audio(self, output_path: str, duration_sec: int = 5) -> Path:
        """Record audio from device microphone."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        remote_path = f"/sdcard/test_audio_{int(time.time())}.wav"
        self._shell(f"screenrecord --time-limit {duration_sec} --output-format=h264 {remote_path}")
        # In practice you'd pull the file; simplified for now
        logger.debug(f"Recording {duration_sec}s audio to {remote_path}")
        return path

    def play_audio(self, local_path: str) -> None:
        """Push and play an audio file on the device."""
        remote_path = f"/sdcard/tts_input_{int(time.time())}.wav"
        self._run(["push", local_path, remote_path])
        self._shell(f"am start -a android.intent.action.VIEW -d file://{remote_path} -t audio/wav")

    # ── shell / low-level ──────────────────────────────────────

    def shell(self, command: str) -> str:
        """Public wrapper for adb shell."""
        return self._shell(command)

    def _shell(self, command: str, timeout: int = 15) -> str:
        """Run a command inside the device shell."""
        if not self.device_id:
            logger.debug(f"[mock shell] {command}")
            return ""

        cmd = self._target + ["shell", command]
        try:
            proc = subprocess.run(
                [self.adb_path] + cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except FileNotFoundError:
            logger.warning(f"ADB not found — skipping: {command}")
            return ""

        if proc.returncode != 0 and proc.stderr:
            logger.warning(f"Shell command warning: {proc.stderr.strip()}")
        return proc.stdout

    def _run(self, args: list[str], timeout: int = 15) -> str:
        """Run an adb subcommand (not shell)."""
        if not self.device_id:
            logger.debug(f"[mock adb] {' '.join(args)}")
            return "mock output"

        try:
            proc = subprocess.run(
                [self.adb_path] + args,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return proc.stdout + proc.stderr
        except FileNotFoundError:
            logger.warning(f"ADB not found — skipping: {' '.join(args)}")
            return "mock output"

    # ── cleanup ────────────────────────────────────────────────

    def cleanup(self) -> None:
        """Clean up device resources."""
        self.disconnect()
