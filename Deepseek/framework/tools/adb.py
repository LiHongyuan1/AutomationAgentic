"""
ADB Tool — Android Debug Bridge 封装

核心能力:
- 截图 (screencap)
- 触控 (tap, swipe, long_press)
- 文字输入 (input text)
- Shell 命令
- 设备管理 (连接、分辨率)
"""

import subprocess
import time
import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

from loguru import logger


@dataclass
class ScreenSize:
    width: int
    height: int


class ADBTool:
    """ADB 操作封装 —— 车机大屏专用"""

    def __init__(self, config: dict):
        self.serial = config.get("adb_serial", "auto")
        self.mode = config.get("adb_mode", "usb")
        self.tcp_host = config.get("tcp_host", "")
        self.tcp_port = config.get("tcp_port", 5555)
        self._screen_size = None

    @property
    def _adb_prefix(self) -> list:
        """构建 ADB 命令前缀"""
        if self.serial and self.serial != "auto":
            return ["adb", "-s", self.serial]
        return ["adb"]

    # ---- 连接管理 ----

    def connect(self) -> bool:
        """连接设备"""
        if self.mode == "tcp":
            result = self._run(["adb", "connect", f"{self.tcp_host}:{self.tcp_port}"])
            logger.info(f"ADB TCP connect: {result}")
            return "connected" in result.lower()
        else:
            result = self._run(self._adb_prefix + ["devices"])
            devices = [l for l in result.split("\n") if "\tdevice" in l]
            if devices:
                if self.serial == "auto":
                    self.serial = devices[0].split("\t")[0]
                logger.info(f"ADB device found: {self.serial}")
                return True
            logger.error("No ADB device found")
            return False

    def disconnect(self):
        """断开 TCP 连接"""
        if self.mode == "tcp":
            self._run(["adb", "disconnect", f"{self.tcp_host}:{self.tcp_port}"])

    # ---- 屏幕截图 ★核心★ ----

    def screenshot(self, output_path: str) -> str:
        """
        截取车机屏幕

        流程: screencap → pull → 本地文件
        返回: output_path
        """
        remote_path = "/sdcard/agent_screenshot.png"
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        # 1. 在设备上截图
        self._run(self._adb_prefix + ["shell", "screencap", "-p", remote_path])

        # 2. 拉到本地
        self._run(self._adb_prefix + ["pull", remote_path, str(output)])

        # 3. 清理设备文件
        self._run(self._adb_prefix + ["shell", "rm", remote_path])

        logger.debug(f"Screenshot saved: {output_path}")
        return str(output)

    # ---- 触控操作 ----

    def tap(self, x: int, y: int) -> bool:
        """点击指定坐标"""
        self._run(self._adb_prefix + ["shell", "input", "tap", str(x), str(y)])
        logger.debug(f"Tap: ({x}, {y})")
        return True

    def swipe(
        self,
        x1: int, y1: int,
        x2: int, y2: int,
        duration_ms: int = 300,
    ) -> bool:
        """滑动操作"""
        self._run(self._adb_prefix + [
            "shell", "input", "swipe",
            str(x1), str(y1), str(x2), str(y2), str(duration_ms),
        ])
        logger.debug(f"Swipe: ({x1},{y1}) → ({x2},{y2}), {duration_ms}ms")
        return True

    def long_press(self, x: int, y: int, duration_ms: int = 1000) -> bool:
        """长按"""
        self.swipe(x, y, x, y, duration_ms)
        return True

    def input_text(self, text: str) -> bool:
        """输入文字 (ASCII 英文)"""
        # 转义特殊字符
        text = text.replace(" ", "%s").replace("&", "\\&")
        self._run(self._adb_prefix + ["shell", "input", "text", text])
        logger.debug(f"Input text: {text}")
        return True

    def input_text_unicode(self, text: str) -> bool:
        """输入文字 (Unicode 中文，需要 adb keyboard)"""
        # 使用 adb shell am broadcast 发送中文
        # 前提：设备安装了 ADBKeyboard
        encoded = text.encode("unicode_escape").decode("ascii")
        self._run(self._adb_prefix + [
            "shell", "am", "broadcast",
            "-a", "ADB_INPUT_TEXT",
            "--es", "msg", text,
        ])
        logger.debug(f"Input unicode: {text}")
        return True

    # ---- 按键 ----

    def press_key(self, keycode: str) -> bool:
        """
        按物理/虚拟键
        常用: KEYCODE_HOME, KEYCODE_BACK, KEYCODE_ENTER, KEYCODE_VOLUME_UP
        """
        self._run(self._adb_prefix + ["shell", "input", "keyevent", keycode])
        logger.debug(f"Key: {keycode}")
        return True

    def press_home(self) -> bool:
        return self.press_key("KEYCODE_HOME")

    def press_back(self) -> bool:
        return self.press_key("KEYCODE_BACK")

    def press_enter(self) -> bool:
        return self.press_key("KEYCODE_ENTER")

    # ---- 应用管理 ----

    def start_app(self, package: str, activity: str = None) -> bool:
        """启动应用"""
        if activity:
            cmd = f"am start -n {package}/{activity}"
        else:
            cmd = f"monkey -p {package} -c android.intent.category.LAUNCHER 1"
        self._run(self._adb_prefix + ["shell"] + cmd.split())
        logger.debug(f"Start app: {package}")
        return True

    def stop_app(self, package: str) -> bool:
        """强制停止应用"""
        self._run(self._adb_prefix + ["shell", "am", "force-stop", package])
        return True

    def get_current_activity(self) -> str:
        """获取当前栈顶 Activity"""
        result = self._run(self._adb_prefix + [
            "shell", "dumpsys", "activity", "activities",
        ])
        # 解析: mResumedActivity
        match = re.search(r"mResumedActivity.*?(\S+/\S+)", result)
        return match.group(1) if match else ""

    # ---- 音频控制 (ASR/TTS 测试用) ----

    def play_audio(self, audio_path: str) -> bool:
        """在设备上播放音频文件 (通过设备扬声器输出 → 车机麦克风接收)"""
        remote = "/sdcard/agent_audio.wav"
        self._run(self._adb_prefix + ["push", audio_path, remote])
        self._run(self._adb_prefix + [
            "shell", "am", "start",
            "-a", "android.intent.action.VIEW",
            "-d", f"file://{remote}",
            "-t", "audio/wav",
        ])
        return True

    def record_audio(self, output_path: str, duration_sec: int = 5) -> str:
        """
        录制车机音频输出 (扬声器 → 录音)

        策略 (按优先级):
        1. tinycap (ALSA 直接录音, 最可靠)
        2. screenrecord (备用, 同时录视频+音频)
        3. 本地麦克风录音 (最终降级, 通过 PC 麦克风录制车机扬声器)

        Returns:
            录音文件本地路径
        """
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        remote = "/sdcard/agent_record.wav"
        remote_mp4 = "/sdcard/agent_record.mp4"

        # Level 1: 尝试 tinycap (纯音频, 需要 ALSA 支持)
        try:
            self._run(self._adb_prefix + [
                "shell", "tinycap", remote,
                "-r", "16000", "-c", "1",
                "-t", str(duration_sec),
            ])
            time.sleep(duration_sec + 0.5)
            self._run(self._adb_prefix + ["pull", remote, str(output)])
            self._run(self._adb_prefix + ["shell", "rm", remote])

            # 检查是否真的是有效音频文件
            if output.exists() and output.stat().st_size > 1000:
                logger.debug(f"Audio recorded via tinycap: {output_path}")
                return str(output)
        except Exception as e:
            logger.debug(f"tinycap failed (trying screenrecord): {e}")

        # Level 2: 降级到 screenrecord (视频+音轨)
        try:
            self._run(self._adb_prefix + [
                "shell", "screenrecord",
                "--time-limit", str(duration_sec),
                remote_mp4,
            ])
            time.sleep(duration_sec + 1)
            self._run(self._adb_prefix + ["pull", remote_mp4, str(output)])
            self._run(self._adb_prefix + ["shell", "rm", remote_mp4])
            logger.debug(f"Audio+video recorded via screenrecord: {output_path}")
            logger.warning("⚠️  Recorded as MP4 (video+audio). Use ASR tool that supports MP4 input, or install ffmpeg to extract audio.")
            return str(output)
        except Exception as e:
            logger.warning(f"screenrecord also failed: {e}")

        # Level 3: 最终降级 — 返回空路径，由 AssertionAgent._assert_audio 处理
        logger.error(
            "Cannot record audio on device. Options:\n"
            "  1. Check ADB audio permissions\n"
            "  2. Use --mock mode for CI\n"
            "  3. Use pre-recorded audio file via audio_path in step"
        )
        return ""

    # ---- 设备信息 ----

    @property
    def screen_size(self) -> ScreenSize:
        """获取屏幕分辨率"""
        if not self._screen_size:
            result = self._run(self._adb_prefix + ["shell", "wm", "size"])
            match = re.search(r"(\d+)x(\d+)", result)
            if match:
                self._screen_size = ScreenSize(
                    width=int(match.group(1)),
                    height=int(match.group(2)),
                )
            else:
                # 默认分辨率
                self._screen_size = ScreenSize(1920, 720)
        return self._screen_size

    def get_device_info(self) -> dict:
        """获取设备信息"""
        brand = self._run(self._adb_prefix + ["shell", "getprop", "ro.product.brand"]).strip()
        model = self._run(self._adb_prefix + ["shell", "getprop", "ro.product.model"]).strip()
        sdk = self._run(self._adb_prefix + ["shell", "getprop", "ro.build.version.sdk"]).strip()
        return {
            "brand": brand,
            "model": model,
            "sdk": sdk,
            "screen": f"{self.screen_size.width}x{self.screen_size.height}",
        }

    # ---- 内部方法 ----

    def _run(self, cmd: list, timeout: int = 30) -> str:
        """执行 ADB 命令"""
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="replace",
            )
            if result.returncode != 0 and result.stderr:
                logger.warning(f"ADB warning: {result.stderr.strip()}")
            return result.stdout.strip()
        except subprocess.TimeoutExpired:
            logger.error(f"ADB command timed out: {' '.join(cmd)}")
            return ""
        except FileNotFoundError:
            logger.error("ADB not found. Please install Android SDK Platform Tools.")
            raise
