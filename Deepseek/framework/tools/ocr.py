"""
OCR Tool — 文字识别 (多引擎支持)

从车机截图中提取文字。自动选择可用引擎:
  1. PaddleOCR  (最强，但安装麻烦)
  2. EasyOCR    (推荐，一行 pip install 就行)
  3. LLM Vision (降级，直接用 GPT-4V/Claude 读图)
"""

from pathlib import Path
from dataclasses import dataclass, field

from loguru import logger


@dataclass
class OCRText:
    """OCR 识别到的单个文字块"""
    text: str
    confidence: float
    bbox: list  # [x1, y1, x2, y2]
    center: tuple  # (cx, cy)


@dataclass
class OCRResult:
    """OCR 完整结果"""
    texts: list[OCRText] = field(default_factory=list)
    raw_text: str = ""
    text_count: int = 0
    engine: str = "none"

    @property
    def all_text(self) -> str:
        return " | ".join([t.text for t in self.texts])

    def find_text(self, keyword: str, fuzzy: bool = True) -> list[OCRText]:
        if fuzzy:
            return [t for t in self.texts if keyword.lower() in t.text.lower()]
        return [t for t in self.texts if t.text.strip() == keyword]

    def get_text_near(self, target: str, radius: int = 100) -> list[OCRText]:
        targets = self.find_text(target)
        if not targets:
            return []
        tx, ty = targets[0].center
        return [
            t for t in self.texts
            if abs(t.center[0] - tx) < radius and abs(t.center[1] - ty) < radius
        ]


class OCRTool:
    """
    文字识别工具 —— 自动选择可用引擎

    引擎优先级: EasyOCR > PaddleOCR > LLM Vision
    (EasyOCR 优先因为安装最简单，Windows 一行搞定)
    """

    def __init__(self, config: dict):
        self.lang = config.get("lang", "ch")
        self.rec_thresh = config.get("rec_thresh", 0.5)
        self._ocr = None
        self._engine_name = "none"
        self._llm_client = None  # 可选的 LLM vision 降级

    def set_llm(self, llm_client):
        """注入 LLM 客户端用于 vision 降级"""
        self._llm_client = llm_client

    @property
    def engine_name(self) -> str:
        if self._ocr is not None:
            return self._engine_name
        return self._detect_engine()

    def _detect_engine(self) -> str:
        """检测可用的 OCR 引擎"""
        # 1. 尝试 EasyOCR
        try:
            import easyocr
            self._engine_name = "easyocr"
            return self._engine_name
        except ImportError:
            pass

        # 2. 尝试 PaddleOCR
        try:
            from paddleocr import PaddleOCR
            self._engine_name = "paddleocr"
            return self._engine_name
        except ImportError:
            pass

        # 3. LLM Vision 降级
        if self._llm_client:
            self._engine_name = "llm_vision"
            return self._engine_name

        # 4. 全不可用
        self._engine_name = "none"
        return self._engine_name

    def _init_ocr(self):
        """延迟初始化当前最优引擎"""
        if self._ocr is not None:
            return

        engine = self._detect_engine()

        if engine == "easyocr":
            import easyocr
            # EasyOCR: ['ch_sim', 'en'] 支持中英文
            langs = ['ch_sim', 'en'] if self.lang in ('ch', 'ch_en') else ['en']
            self._ocr = easyocr.Reader(langs, gpu=False)  # Windows 上用 CPU
            self._engine_name = "easyocr"
            logger.info("OCR engine: EasyOCR (CPU)")

        elif engine == "paddleocr":
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(
                lang=self.lang,
                use_gpu=False,  # Windows 上大概率没 GPU
            )
            self._engine_name = "paddleocr"
            logger.info(f"OCR engine: PaddleOCR (lang={self.lang})")

        elif engine == "llm_vision":
            self._engine_name = "llm_vision"
            logger.info("OCR engine: LLM Vision (降级模式)")

        else:
            logger.warning("No OCR engine available! Install: pip install easyocr")
            logger.warning("OCR will return empty results.")

    def recognize(self, image_path: str) -> OCRResult:
        """
        识别图片中的文字 (自动选择引擎)

        Args:
            image_path: 截图路径

        Returns:
            OCRResult
        """
        self._init_ocr()

        engine = self._engine_name

        if engine == "easyocr":
            return self._recognize_easyocr(image_path)
        elif engine == "paddleocr":
            return self._recognize_paddleocr(image_path)
        elif engine == "llm_vision":
            return self._recognize_llm_vision(image_path)
        else:
            return OCRResult(engine="none")

    def _recognize_easyocr(self, image_path: str) -> OCRResult:
        """EasyOCR 识别"""
        result = OCRResult(engine="easyocr")
        try:
            raw = self._ocr.readtext(image_path)

            for bbox_points, text, confidence in raw:
                if confidence < self.rec_thresh:
                    continue
                xs = [p[0] for p in bbox_points]
                ys = [p[1] for p in bbox_points]
                bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
                center = (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))

                result.texts.append(OCRText(
                    text=text, confidence=confidence,
                    bbox=bbox, center=center,
                ))

            result.texts.sort(key=lambda t: (t.center[1], t.center[0]))
            result.raw_text = "\n".join([t.text for t in result.texts])
            result.text_count = len(result.texts)
            logger.debug(f"EasyOCR: {result.text_count} texts")
        except Exception as e:
            logger.error(f"EasyOCR error: {e}")

        return result

    def _recognize_paddleocr(self, image_path: str) -> OCRResult:
        """PaddleOCR 识别"""
        result = OCRResult(engine="paddleocr")
        try:
            raw = self._ocr.ocr(image_path, cls=True)
            if not raw or not raw[0]:
                return result

            for line in raw[0]:
                bbox_points = line[0]
                text, confidence = line[1]
                if confidence < self.rec_thresh:
                    continue
                xs = [p[0] for p in bbox_points]
                ys = [p[1] for p in bbox_points]
                bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
                center = (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))

                result.texts.append(OCRText(
                    text=text, confidence=confidence,
                    bbox=bbox, center=center,
                ))

            result.texts.sort(key=lambda t: (t.center[1], t.center[0]))
            result.raw_text = "\n".join([t.text for t in result.texts])
            result.text_count = len(result.texts)
            logger.debug(f"PaddleOCR: {result.text_count} texts")
        except Exception as e:
            logger.error(f"PaddleOCR error: {e}")

        return result

    def _recognize_llm_vision(self, image_path: str) -> OCRResult:
        """
        LLM Vision 降级识别

        用 GPT-4V/Claude 直接"读"截图上的文字。
        优点: 不需要额外安装
        缺点: 消耗 token, 没有精确坐标
        """
        result = OCRResult(engine="llm_vision")
        if not self._llm_client:
            logger.warning("No LLM client for vision OCR fallback")
            return result

        try:
            prompt = """请列出这张车机屏幕截图上你能看到的所有文字。
对每一行文字，估算它在屏幕上的大概坐标 (x, y)，x范围0~1920, y范围0~720。

返回 JSON 数组:
[{"text": "文字内容", "x": 坐标x, "y": 坐标y, "confidence": 0.0~1.0}]

按从上到下、从左到右排列。只返回 JSON 数组，不要其他内容。"""

            response = self._llm_client.see(image_path, prompt, task="vision")
            content = response.content.strip()

            # 提取 JSON
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            import json
            items = json.loads(content)

            for item in items:
                x, y = item.get("x", 0), item.get("y", 0)
                result.texts.append(OCRText(
                    text=item.get("text", ""),
                    confidence=item.get("confidence", 0.7),
                    bbox=[x-20, y-10, x+20, y+10],
                    center=(x, y),
                ))

            result.texts.sort(key=lambda t: (t.center[1], t.center[0]))
            result.raw_text = "\n".join([t.text for t in result.texts])
            result.text_count = len(result.texts)
            logger.debug(f"LLM Vision OCR: {result.text_count} texts")

        except Exception as e:
            logger.error(f"LLM Vision OCR error: {e}")

        return result

    def ocr_with_layout(self, image_path: str) -> str:
        """识别文字并保留布局信息"""
        result = self.recognize(image_path)

        if not result.texts:
            return "[空白页面，未检测到任何文字]"

        lines = {}
        for t in result.texts:
            row_key = t.center[1] // 80
            lines.setdefault(row_key, []).append(t)

        output = []
        height = max(t.center[1] for t in result.texts) if result.texts else 720

        for row_key in sorted(lines.keys()):
            row_texts = sorted(lines[row_key], key=lambda t: t.center[0])
            line = " | ".join([f"{t.text}({t.center[0]},{t.center[1]})" for t in row_texts])
            if row_key * 80 < height * 0.2:
                zone = "[顶栏]"
            elif row_key * 80 > height * 0.8:
                zone = "[底栏]"
            else:
                zone = "[中部]"
            output.append(f"{zone} {line}")

        return "\n".join(output)
