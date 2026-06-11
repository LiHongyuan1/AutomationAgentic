"""
Perception Agent — 感知代理

负责理解车机屏幕内容:
1. ADB 截图
2. PaddleOCR 提取文字 + 位置
3. Vision LLM 语义理解 (页面类型、UI 元素、可交互元素)

输出结构化的 ScreenState，供其他 Agent 使用。
"""

import time
from pathlib import Path
from typing import Optional

from loguru import logger

from framework.agents.base import BaseAgent, Observation, ActionResult
from framework.tools.llm import LLMClient, LLMResponse
from framework.tools.adb import ADBTool
from framework.tools.ocr import OCRTool, OCRResult, OCRText


class PerceptionAgent:
    """
    感知 Agent —— 车机屏幕的"眼睛"

    不继承 BaseAgent，因为它是一个被动服务，
    被 Action/Assertion Agent 调用来获取屏幕状态。
    """

    def __init__(
        self,
        llm: LLMClient,
        adb: ADBTool,
        ocr: OCRTool,
        artifact_dir: str = "artifacts",
    ):
        self.llm = llm
        self.adb = adb
        self.ocr = ocr
        self.artifact_dir = Path(artifact_dir)
        self._last_screenshot: str = ""
        self._last_ocr: Optional[OCRResult] = None

    def observe(self, tag: str = "") -> Observation:
        """
        获取当前屏幕的完整状态

        Returns:
            Observation with screenshot, OCR texts, and LLM description
        """
        ts = time.strftime("%Y%m%d_%H%M%S")
        tag_suffix = f"_{tag}" if tag else ""
        screenshot_path = str(
            self.artifact_dir / f"screenshot_{ts}{tag_suffix}.png"
        )
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        # 1. 截图
        self.adb.screenshot(screenshot_path)
        self._last_screenshot = screenshot_path

        # 2. OCR 识别
        ocr_result = self.ocr.recognize(screenshot_path)
        self._last_ocr = ocr_result

        # 3. Vision LLM 语义理解
        description = self._describe_screen(screenshot_path, ocr_result)

        return Observation(
            screenshot_path=screenshot_path,
            ocr_texts=ocr_result.texts,
            screen_description=description,
            timestamp=time.time(),
            raw_data={
                "ocr_text_count": ocr_result.text_count,
                "ocr_all_text": ocr_result.all_text,
            },
        )

    def _describe_screen(self, screenshot_path: str, ocr_result: OCRResult) -> str:
        """
        使用 Vision LLM 理解屏幕内容

        返回结构化的屏幕描述:
        - 页面类型 (主屏幕/应用内/弹窗/设置页...)
        - UI 元素列表 (按钮、输入框、列表、标签...)
        - 可交互元素及其位置
        """
        prompt = f"""你是一个车载智能座舱屏幕分析器。请分析这张车机屏幕截图。

OCR 识别到以下文字 (格式: 文字(x,y)):
{self._layout_text(ocr_result)}

请返回结构化的屏幕描述，包含:
1. 页面类型: (主屏幕/应用内/设置/弹窗/列表/播放器/地图导航/其他)
2. 主要区域: (顶部状态栏、中部内容区、底部导航栏 分别有什么)
3. 可交互元素: (按钮名、图标名、输入框、列表项等)
4. 关键信息: (当前在哪个应用、显示的主要内容是什么)
5. 异常: (是否有弹窗、错误提示、加载中、黑屏等)

请用简洁的中文描述，200字以内。"""

        try:
            response = self.llm.see(screenshot_path, prompt, task="vision")
            return response.content.strip()
        except Exception as e:
            logger.error(f"Vision LLM failed: {e}")
            # 降级: 只用 OCR 文字拼描述
            if ocr_result.texts:
                texts = [t.text for t in ocr_result.texts[:15]]
                return f"[降级模式] 屏幕文字: {' | '.join(texts)}"
            return "[无法分析屏幕]"

    @staticmethod
    def _layout_text(ocr_result: OCRResult) -> str:
        """将 OCR 结果格式化为 (文字, x, y) 列表"""
        lines = []
        for t in ocr_result.texts[:30]:
            lines.append(f"  '{t.text}' ({t.center[0]}, {t.center[1]})")
        return "\n".join(lines) if lines else "(未识别到文字)"

    def find_element(self, description: str) -> Optional[OCRText]:
        """
        根据自然语言描述查找屏幕元素

        例如:
        - "音乐图标" → 找到最匹配的 OCRText
        - "搜索框" → 找到输入框
        - "底部导航中的'电话'" → 找到右下角的电话按钮
        """
        if not self._last_ocr or not self._last_screenshot:
            return None

        # 使用 LLM 匹配描述到具体元素
        prompt = f"""屏幕上有以下元素 (格式: 文字(x,y)):

{self._layout_text(self._last_ocr)}

用户想找: "{description}"

请返回最匹配元素的坐标。返回 JSON:
{{"found": true/false, "text": "元素文字", "x": 坐标x, "y": 坐标y, "confidence": 0.0~1.0}}"""

        try:
            import json
            response = self.llm.see(self._last_screenshot, prompt, task="reasoning")
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            result = json.loads(content)

            if result.get("found") and result.get("confidence", 0) > 0.5:
                # 返回匹配的 OCRText
                return OCRText(
                    text=result.get("text", ""),
                    confidence=result.get("confidence", 0.5),
                    bbox=[result["x"]-20, result["y"]-20, result["x"]+20, result["y"]+20],
                    center=(result["x"], result["y"]),
                )
        except Exception as e:
            logger.warning(f"Element find failed: {e}")

        # 降级: 用 OCR 做关键词模糊匹配
        matches = self._last_ocr.find_text(description)
        return matches[0] if matches else None

    @property
    def last_screenshot(self) -> str:
        return self._last_screenshot

    @property
    def last_ocr(self) -> Optional[OCRResult]:
        return self._last_ocr
