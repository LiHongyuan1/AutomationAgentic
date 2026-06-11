"""
TTS Agent — 语音播报测试代理

测试车机的文字转语音 (TTS) 功能:
1. 触发车机 TTS (如模拟导航指令、消息播报)
2. 录制车机扬声器输出
3. ASR 转写录音
4. 语义匹配: 转写内容 ≈ 期望内容

测试场景:
- 导航播报: "前方500米左转"
- 消息朗读: "您有一条新消息"
- 语音助手回复: "好的，正在为您打开导航"
"""

import time
import json
from pathlib import Path

from loguru import logger

from framework.agents.base import ActionResult
from framework.agents.perception import PerceptionAgent
from framework.tools.llm import LLMClient
from framework.tools.adb import ADBTool
from framework.tools.asr import ASRTool


class TTSAgent:
    """
    语音播报测试 Agent

    验证车机的 TTS 播报:
    - 内容是否正确 (语义匹配)
    - 播报是否完整 (没有截断)
    - 响应是否及时
    """

    def __init__(
        self,
        llm: LLMClient,
        adb: ADBTool,
        asr: ASRTool,
        perception: PerceptionAgent,
        artifact_dir: str = "artifacts",
    ):
        self.llm = llm
        self.adb = adb
        self.asr = asr
        self.perception = perception
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def test_tts_output(self, step: dict) -> ActionResult:
        """
        测试车机 TTS 播报

        Args:
            step: {
                "action": "verify_tts",
                "trigger": "触发导航播报'前方500米左转'",  # 如何触发 TTS
                "expected_text": "前方500米左转",          # 期望的播报内容
                "trigger_action": "tap",                   # 触发方式 (可选)
                "trigger_target": "开始导航按钮",           # 触发目标 (可选)
                "record_duration": 5,                      # 录制时长(秒)
            }

        流程:
        1. 执行触发操作 (如点击开始导航)
        2. 同时开始录音
        3. 等待播报完成
        4. ASR 转写录音
        5. 语义匹配
        """
        trigger = step.get("trigger", step.get("description", ""))
        expected_text = step.get("expected_text", "")
        trigger_action = step.get("trigger_action", "tap")
        trigger_target = step.get("trigger_target", "")
        record_duration = step.get("record_duration", 5)

        if not expected_text:
            return ActionResult(
                success=False, action="verify_tts",
                error="No expected_text provided",
            )

        logger.info(f"TTS TEST: trigger='{trigger}', expected='{expected_text}'")

        # Step 1: 触发 TTS (如点击按钮)
        if trigger_target:
            from framework.agents.action import ActionAgent
            # 需要 ActionAgent，通过 orchestrator 传入 (这里做个简化版)
            obs = self.perception.observe(tag="before_tts_trigger")
            # 简单的 ADB 坐标查找
            element = self.perception.find_element(trigger_target)
            if element:
                self.adb.tap(element.center[0], element.center[1])
                logger.info(f"TTS trigger: tap '{trigger_target}' @ {element.center}")

        # Step 2: 录制车机音频输出
        audio_path = str(self.artifact_dir / f"tts_output_{self._safe_name(expected_text)}.wav")
        self.adb.record_audio(audio_path, record_duration)
        time.sleep(record_duration + 0.5)
        logger.debug(f"TTS recording: {audio_path}")

        # Step 3: ASR 转写
        asr_result = self.asr.transcribe(audio_path)
        transcribed = asr_result.get("text", "")
        logger.info(f"TTS transcribed: '{transcribed}'")

        # Step 4: 语义匹配
        match_result = self.asr.compare_semantic(
            actual_text=transcribed,
            expected_text=expected_text,
            llm_client=self.llm,
        )

        return ActionResult(
            success=match_result.get("match", False),
            action="verify_tts",
            params={
                "expected_text": expected_text,
                "transcribed": transcribed,
                "audio_path": audio_path,
            },
            extra={
                "match_method": match_result.get("method", "none"),
                "confidence": match_result.get("confidence", 0),
                "reasoning": match_result.get("reasoning", ""),
                "asr_confidence": asr_result.get("confidence", 0),
            },
        )

    @staticmethod
    def _safe_name(text: str) -> str:
        import re
        return re.sub(r'[^\w一-鿿]', '_', text)[:30]
