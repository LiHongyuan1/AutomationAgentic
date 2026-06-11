"""
ASR Agent — 语音识别测试代理

测试车机的语音识别能力:
1. 用 TTS 生成模拟用户语音
2. 播放给车机麦克风
3. 观察车机响应 (截图/录音/系统状态)
4. 判断车机是否正确理解了语音指令
"""

import time
import json
from pathlib import Path

from loguru import logger

from framework.agents.base import ActionResult
from framework.agents.perception import PerceptionAgent
from framework.tools.llm import LLMClient
from framework.tools.adb import ADBTool
from framework.tools.tts import TTSTool
from framework.tools.asr import ASRTool


class ASRAgent:
    """
    语音识别测试 Agent

    测试场景示例:
    - 用户说"打开导航" → 验证车机打开了导航
    - 用户说"播放音乐" → 验证车机开始播放音乐
    - 用户说"打电话给张三" → 验证车机拨打了电话
    """

    def __init__(
        self,
        llm: LLMClient,
        adb: ADBTool,
        tts: TTSTool,
        asr: ASRTool,
        perception: PerceptionAgent,
        artifact_dir: str = "artifacts",
    ):
        self.llm = llm
        self.adb = adb
        self.tts = tts
        self.asr = asr
        self.perception = perception
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def test_speech_command(self, step: dict) -> ActionResult:
        """
        测试语音指令识别

        Args:
            step: {
                "action": "speak",
                "text": "打开导航",         # 用户说的话
                "expected_response": "导航已打开",  # 期望车机响应 (可选)
                "expected_action": "导航应用被打开"  # 期望屏幕变化 (可选)
            }

        流程:
        1. TTS 生成语音 "打开导航"
        2. 通过 ADB 播放给车机麦克风
        3. 等待车机响应
        4. 截图 + OCR 分析响应
        5. 判断是否正确响应
        """
        speech_text = step.get("text", step.get("value", ""))
        expected_response = step.get("expected_response", "")
        expected_action = step.get("expected_action", "")
        description = step.get("description", f"语音测试: {speech_text}")

        if not speech_text:
            return ActionResult(
                success=False, action="speak",
                error="No speech text provided",
            )

        logger.info(f"ASR TEST: say '{speech_text}'")

        # Step 1: TTS 合成语音
        audio_path = str(self.artifact_dir / f"asr_input_{self._safe_name(speech_text)}.wav")
        self.tts.synthesize(speech_text, audio_path)
        logger.debug(f"TTS audio: {audio_path}")

        # Step 2: 截图 "说话前" 的状态
        before = self.perception.observe(tag="before_speech")

        # Step 3: 播放音频给车机 (通过设备扬声器 → 车机麦克风)
        self.adb.play_audio(audio_path)
        logger.info(f"Playing speech audio: '{speech_text}'")

        # Step 4: 等待车机处理语音
        wait_time = max(len(speech_text) * 0.3, 2)  # 至少等2秒
        time.sleep(wait_time)

        # Step 5: 截图 "说话后" 的状态
        after = self.perception.observe(tag="after_speech")

        # Step 6: 用 LLM 判断车机是否正确响应
        passed, reasoning = self._evaluate_response(
            speech_text=speech_text,
            expected_response=expected_response,
            expected_action=expected_action,
            before_description=before.screen_description,
            after_description=after.screen_description,
            after_screenshot=after.screenshot_path,
        )

        return ActionResult(
            success=passed,
            action="speak",
            params={"speech_text": speech_text, "audio_path": audio_path},
            screenshot_after=after.screenshot_path,
            extra={
                "passed": passed,
                "reasoning": reasoning,
                "before": before.screen_description,
                "after": after.screen_description,
            },
        )

    def _evaluate_response(
        self,
        speech_text: str,
        expected_response: str,
        expected_action: str,
        before_description: str,
        after_description: str,
        after_screenshot: str,
    ) -> tuple[bool, str]:
        """
        使用 LLM 评估车机是否正确响应了语音指令
        """
        prompt = f"""你是一个车载语音助手测试专家。

用户语音指令: "{speech_text}"

执行前屏幕状态: {before_description}
执行后屏幕状态: {after_description}

期望响应: {expected_response or '根据语音指令合理响应'}
期望动作: {expected_action or '根据语音指令执行对应操作'}

请判断车机是否正确理解了语音指令并做出了合理响应。

返回 JSON:
{{
    "passed": true/false,
    "reasoning": "判断理由",
    "car_understanding": "车机理解成了什么",
    "car_action": "车机执行了什么操作"
}}

注意:
- 即使不是精确匹配，语义等价也应判定为通过
- 如果屏幕有明显变化 (如进入新应用、弹出结果)，说明响应成功
- 如果屏幕完全没变化，可能语音识别失败"""

        try:
            response = self.llm.see(after_screenshot, prompt, task="assertion")
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            result = json.loads(content)
            return result.get("passed", False), result.get("reasoning", "")
        except Exception as e:
            logger.error(f"ASR evaluation failed: {e}")
            return False, f"Evaluation error: {e}"

    @staticmethod
    def _safe_name(text: str) -> str:
        import re
        return re.sub(r'[^\w一-鿿]', '_', text)[:30]
