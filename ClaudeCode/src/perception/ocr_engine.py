"""
OCR Engine - PaddleOCR wrapper optimized for smart cockpit screen text recognition.

Implements Level 1 of the 3-tier fallback perception strategy.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger
from PIL import Image


@dataclass
class OCRResult:
    """Single OCR detection result."""
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: tuple[int, int]          # (cx, cy)


@dataclass
class OCRPageResult:
    """Full page OCR results."""
    results: list[OCRResult] = field(default_factory=list)
    engine: str = "paddle"
    elapsed_ms: float = 0
    source_image: str = ""

    @property
    def all_text(self) -> str:
        """All recognized text joined with newlines."""
        return "\n".join(r.text for r in self.results)

    @property
    def avg_confidence(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.confidence for r in self.results) / len(self.results)

    def find_text(self, keyword: str, fuzzy: bool = True) -> list[OCRResult]:
        """Find results containing the keyword."""
        if fuzzy:
            return [r for r in self.results if keyword.lower() in r.text.lower()]
        return [r for r in self.results if keyword == r.text]

    def has_text(self, keyword: str, fuzzy: bool = True) -> bool:
        """Check if any result contains the keyword."""
        return len(self.find_text(keyword, fuzzy=fuzzy)) > 0


class OCREngine:
    """
    PaddleOCR wrapper for smart cockpit screen text recognition.

    Optimized for:
    - Large screen displays (1920x720 typical)
    - Chinese text (PaddleOCR excels at CJK)
    - Automotive UI elements (large fonts, buttons, labels)

    Usage:
        engine = OCREngine(lang="ch")
        result = engine.recognize(image)
        if result.has_text("导航"):
            print("Navigation text found!")
    """

    def __init__(
        self,
        lang: str = "ch",
        use_gpu: bool = False,
        confidence_threshold: float = 0.7,
        use_angle_cls: bool = True,
    ) -> None:
        self.lang = lang
        self.use_gpu = use_gpu
        self.confidence_threshold = confidence_threshold
        self.use_angle_cls = use_angle_cls
        self._ocr = None

    @property
    def ocr(self):
        """Lazy-load PaddleOCR to avoid import overhead when not used."""
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
                self._ocr = PaddleOCR(
                    lang=self.lang,
                    use_angle_cls=self.use_angle_cls,
                    use_gpu=self.use_gpu,
                    show_log=False,
                )
                logger.info(f"PaddleOCR initialized (lang={self.lang}, gpu={self.use_gpu})")
            except ImportError:
                logger.warning(
                    "PaddleOCR not installed. Install with: pip install paddleocr paddlepaddle"
                )
                self._ocr = False
        return self._ocr if self._ocr is not False else None

    def recognize(
        self,
        image: Image.Image | np.ndarray | str,
        cls: bool = True,
    ) -> OCRPageResult:
        """
        Run OCR on an image.

        Args:
            image: PIL Image, numpy array (BGR), or file path string.
            cls: Whether to run text angle classification.

        Returns:
            OCRPageResult with all detected text regions.
        """
        if self.ocr is None:
            logger.error("OCR engine not available")
            return OCRPageResult()

        # Convert to numpy if needed
        if isinstance(image, str):
            from PIL import Image as PILImage
            img_array = np.array(PILImage.open(image))
        elif isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image

        start = time.perf_counter()
        raw_results = self.ocr.ocr(img_array, cls=cls)
        elapsed = (time.perf_counter() - start) * 1000

        results: list[OCRResult] = []
        if raw_results and raw_results[0]:
            for line in raw_results[0]:
                bbox_points = line[0]  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
                text, confidence = line[1]

                if confidence < self.confidence_threshold:
                    continue

                # Convert 4-point bbox to (x1,y1,x2,y2)
                xs = [p[0] for p in bbox_points]
                ys = [p[1] for p in bbox_points]
                bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
                center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)

                results.append(OCRResult(
                    text=text,
                    confidence=confidence,
                    bbox=bbox,
                    center=center,
                ))

        page = OCRPageResult(
            results=results,
            engine="paddle",
            elapsed_ms=elapsed,
        )
        logger.debug(f"OCR: {len(results)} texts in {elapsed:.0f}ms, avg conf={page.avg_confidence:.2f}")
        return page

    def find_and_tap(
        self,
        image: Image.Image,
        keyword: str,
        adb_client=None,
    ) -> OCRResult | None:
        """
        Find text on screen and tap it. Combined OCR + tap operation.

        Args:
            image: Screenshot to analyze.
            keyword: Text to find.
            adb_client: ADBClient instance for tapping.

        Returns:
            The matched OCRResult, or None if not found.
        """
        page = self.recognize(image)
        matches = page.find_text(keyword)

        if not matches:
            logger.warning(f"Text '{keyword}' not found on screen")
            return None

        best = max(matches, key=lambda r: r.confidence)

        if adb_client:
            adb_client.tap(best.center[0], best.center[1])
            logger.info(f"Tapped '{best.text}' at {best.center} (conf={best.confidence:.2f})")

        return best

    def get_text_at_region(
        self,
        image: Image.Image,
        x: int, y: int, width: int, height: int,
    ) -> OCRPageResult:
        """Run OCR on a specific region of the screen."""
        region = image.crop((x, y, x + width, y + height))
        return self.recognize(region)
