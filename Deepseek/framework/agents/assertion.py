"""
Assertion Agent — 断言代理

负责验证车机屏幕状态是否满足预期。

核心创新:
传统: assert element.text == "我的音乐"  → 文本变了就失败
Agent: "页面显示了音乐播放界面" → LLM 语义理解 → 智能判断

支持断言类型:
- visual: 视觉判断 (截图 + LLM vision)
- text: 文字匹配 (OCR + 语义比较)
- audio: 音频验证 (ASR 转写) — 现已完整实现
- element: 元素存在性 (某个 UI 元素是否存在)

三值判决 (2026 AgentAssay 最佳实践):
- PASS: 置信度 ≥ 0.7 且匹配
- FAIL: 置信度 ≥ 0.6 且不匹配
- INCONCLUSIVE: 不确定 (模型信心不足、证据模糊)
"""

import json
import time
from pathlib import Path
from typing import Optional

from loguru import logger

from framework.agents.base import ActionResult
from framework.agents.perception import PerceptionAgent
from framework.tools.llm import LLMClient
from framework.schema import Verdict, VerdictResult, to_three_valued


class AssertionAgent:
    """
    断言 Agent —— 测试的"判官"

    用 LLM 做语义级别的判断，而非机械的字符串/坐标匹配。
    """

    def __init__(
        self,
        llm: LLMClient,
        perception: PerceptionAgent,
        artifact_dir: str = "artifacts",
        asr_tool=None,  # ASR 工具引用 (用于音频断言)
    ):
        self.llm = llm
        self.perception = perception
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.results: list[dict] = []
        self.asr_tool = asr_tool  # 可选: 用于 _assert_audio

    def assert_that(self, step: dict) -> ActionResult:
        """
        执行断言步骤

        Args:
            step: {
                "action": "assert",
                "condition": "页面显示了音乐播放界面，包含歌曲列表",
                "type": "visual",          # visual | text | audio | element
                "negative": false,          # 反断言 (验证 NOT)
                "description": "验证进入音乐界面"
            }

        Returns:
            ActionResult (success=True 表示断言通过)
        """
        condition = step.get("condition", "")
        assert_type = step.get("type", "visual")
        negative = step.get("negative", False)
        description = step.get("description", condition)

        logger.info(f"ASSERT [{assert_type}]: '{condition}'")

        if assert_type == "visual":
            result = self._assert_visual(condition)
        elif assert_type == "text":
            result = self._assert_text(condition)
        elif assert_type == "element":
            result = self._assert_element(condition)
        elif assert_type == "audio":
            result = self._assert_audio(condition, step)
        else:
            return ActionResult(
                success=False, action="assert",
                error=f"Unknown assert type: {assert_type}",
            )

        # 处理反断言
        if negative:
            result["passed"] = not result.get("passed", False)
            result["reasoning"] = f"[反断言] {result.get('reasoning', '')}"

        # 记录结果 (含三值判决)
        verdict = to_three_valued(
            passed=result.get("passed", False),
            confidence=result.get("confidence", 0),
            reasoning=result.get("reasoning", ""),
        )
        record = {
            "condition": condition,
            "type": assert_type,
            "passed": result.get("passed", False),
            "verdict": verdict.result.value,       # PASS / FAIL / INCONCLUSIVE
            "confidence": result.get("confidence", 0),
            "reasoning": result.get("reasoning", ""),
            "evidence": result.get("evidence", ""),
            "suggestions": result.get("suggestions", []),
            "timestamp": time.time(),
        }
        self.results.append(record)

        return ActionResult(
            success=result.get("passed", False),
            action="assert",
            params={"condition": condition, "type": assert_type},
            extra=record,
            error="" if result.get("passed") else f"Assertion failed: {condition}",
        )

    def _assert_visual(self, condition: str) -> dict:
        """
        视觉断言 —— 截图 + LLM 判断

        这是最强大的断言方式，LLM 直接"看"屏幕。
        """
        # 1. 截图
        obs = self.perception.observe(tag="assert_visual")

        # 2. LLM 视觉判断
        prompt = f"""请判断以下断言是否成立:

断言: {condition}

请仔细查看截图，返回 JSON:
{{
    "passed": true/false,
    "confidence": 0.0~1.0,
    "reasoning": "判断理由 (中文)",
    "evidence": "截图中的具体证据 (中文)"
}}

注意:
- 对 UI 元素做语义级判断 (文字相似即为匹配)
- 考虑车机 UI 的特殊性 (大按钮、简化界面)
- confidence < 0.7 应判为 false
- 只基于截图内容判断，不要推测"""

        try:
            response = self.llm.see(obs.screenshot_path, prompt, task="assertion")
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            return json.loads(content)
        except Exception as e:
            logger.error(f"Visual assertion failed: {e}")
            # 降级: 用 OCR 文字 + LLM judge
            return self.llm.judge(condition, obs.summary)

    def _assert_text(self, condition: str) -> dict:
        """
        文字断言 —— OCR 文字匹配

        适用于纯文字验证场景 (比 visual 更快更省 token)
        """
        obs = self.perception.observe(tag="assert_text")
        return self.llm.judge(condition, obs.summary)

    def _assert_element(self, condition: str) -> dict:
        """
        元素存在性断言

        验证某个 UI 元素是否存在于屏幕上。
        """
        element = self.perception.find_element(condition)
        if element:
            return {
                "passed": True,
                "confidence": element.confidence,
                "reasoning": f"找到元素: '{element.text}' @ ({element.center[0]}, {element.center[1]})",
                "evidence": f"OCR 匹配: '{element.text}', confidence={element.confidence:.2f}",
            }
        else:
            return {
                "passed": False,
                "confidence": 0.8,
                "reasoning": f"未找到元素: '{condition}'",
                "evidence": "OCR 和 LLM 均未匹配到该元素",
            }

    def _assert_audio(self, condition: str, step: dict) -> dict:
        """
        音频断言 — 验证车机语音输出 (TTS 测试)

        流程:
        1. 录制车机扬声器输出 → audio_path
        2. ASR 转写 → transcription
        3. 语义比较 (exact → fuzzy → LLM semantic)
        4. 返回三值判决结果

        Args:
            condition: 期望听到的语音内容
            step: 步骤 dict, 可包含:
                - audio_path: 预先录制的音频路径 (跳过录制)
                - expect_keywords: 期望关键词列表
                - record_duration: 录制时长 (默认5s)

        Returns:
            {"passed": bool, "confidence": float, "reasoning": str, "evidence": str}
        """
        audio_path = step.get("audio_path", "")
        record_duration = step.get("record_duration", 5)
        expect_keywords = step.get("expect_keywords", [])

        # 1. 获取音频: 使用预录制文件或调用 ASR 录制
        if not audio_path:
            if self.asr_tool is None:
                return {
                    "passed": False,
                    "confidence": 0.0,
                    "reasoning": "Audio assertion requires ASR tool. Pass asr_tool to AssertionAgent().",
                    "evidence": "",
                    "suggestions": ["Set up asr_tool fixture and inject into AssertionAgent"],
                }
            # 使用 ASR tool 录制车机输出
            try:
                audio_path = self.asr_tool.record(record_duration)
            except Exception as e:
                return {
                    "passed": False,
                    "confidence": 0.0,
                    "reasoning": f"Audio recording failed: {e}",
                    "evidence": "",
                    "suggestions": ["Check ADB audio recording capability on target device"],
                }

        # 2. ASR 转写
        if self.asr_tool is None:
            return {
                "passed": False,
                "confidence": 0.0,
                "reasoning": "Cannot transcribe audio without ASR tool",
                "evidence": "",
            }

        try:
            asr_result = self.asr_tool.transcribe(audio_path)
            transcription = asr_result.get("text", "")
            asr_confidence = asr_result.get("confidence", 0.5)
        except Exception as e:
            return {
                "passed": False,
                "confidence": 0.0,
                "reasoning": f"ASR transcription failed: {e}",
                "evidence": "",
            }

        if not transcription.strip():
            return {
                "passed": False,
                "confidence": 0.0,
                "reasoning": "No speech detected in recorded audio",
                "evidence": f"Audio file: {audio_path}",
            }

        # 3. 关键词检查 (快速路径)
        if expect_keywords:
            matched = [kw for kw in expect_keywords if kw in transcription]
            missing = [kw for kw in expect_keywords if kw not in transcription]
            if not missing:
                return {
                    "passed": True,
                    "confidence": asr_confidence,
                    "reasoning": f"All keywords found: {matched} in '{transcription}'",
                    "evidence": f"Transcription: '{transcription}'",
                }

        # 4. 语义比较 (使用 ASRTool 的 4-tier 对比)
        try:
            comparison = self.asr_tool.compare_semantic(transcription, condition)
            return {
                "passed": comparison.get("match", False),
                "confidence": comparison.get("confidence", asr_confidence),
                "reasoning": comparison.get("reasoning", f"Compared: '{transcription}' vs '{condition}'"),
                "evidence": f"Transcription: '{transcription}'",
                "suggestions": comparison.get("suggestions", []),
            }
        except Exception:
            # 降级: 直接用 LLM 做语义匹配
            return self.llm.judge(
                condition=f"Does the speech transcription match: '{condition}'?",
                context=f"Transcription: '{transcription}'\nExpected: '{condition}'",
            )

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r["passed"])

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if not r["passed"])

    @property
    def all_passed(self) -> bool:
        return self.failed_count == 0 and len(self.results) > 0
