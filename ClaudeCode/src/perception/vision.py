"""
VLM Vision Client - Multimodal LLM analysis for smart cockpit UI testing.

Implements Level 2 and Level 3 of the perception fallback strategy using
Claude Vision / GPT-4V / Qwen-VL for understanding screen content.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

from loguru import logger
from PIL import Image


@dataclass
class VisionResult:
    """Result from a VLM vision analysis."""

    description: str
    elements: list[dict[str, Any]] = field(default_factory=list)
    raw_response: str = ""
    model: str = ""
    tokens_used: int = 0
    elapsed_ms: float = 0


class VLMAnalyzer:
    """
    Vision-Language Model analyzer for smart cockpit UI.

    Sends screenshots to VLM (Claude/GPT-4V/Qwen-VL) for:
    - UI state understanding
    - Element detection and localization
    - Visual assertion (does the screen match expectations?)

    Usage:
        analyzer = VLMAnalyzer(provider="anthropic", model="claude-sonnet-4-6")
        result = await analyzer.analyze(image, "Is the navigation app showing a route?")
    """

    def __init__(
        self,
        provider: str = "anthropic",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> None:
        import os as _os

        self.provider = provider
        self.model = model or _os.getenv("JUDGE_MODEL", "claude-sonnet-4-6")
        self.api_key = api_key or _os.getenv("ANTHROPIC_API_KEY", "")
        self.base_url = base_url or _os.getenv("OPENAI_BASE_URL", "")
        self.max_tokens = max_tokens
        self.temperature = temperature

    @staticmethod
    def _image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
        """Convert PIL Image to base64 data URI."""
        buffer = BytesIO()
        image.save(buffer, format=fmt)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/{fmt.lower()};base64,{encoded}"

    @staticmethod
    def _image_file_to_base64(filepath: str | Path) -> str:
        """Load image file and convert to base64 data URI."""
        img = Image.open(filepath)
        return VLMAnalyzer._image_to_base64(img)

    async def analyze(
        self,
        image: Image.Image | str,
        question: str,
        system_prompt: str | None = None,
    ) -> VisionResult:
        """
        Send an image + question to the VLM and get a structured answer.

        Args:
            image: PIL Image or file path to analyze.
            question: What to ask about the image.
            system_prompt: Optional system-level instructions.

        Returns:
            VisionResult with description and detected elements.
        """
        if isinstance(image, str):
            image_b64 = self._image_file_to_base64(image)
        else:
            image_b64 = self._image_to_base64(image)

        start = time.perf_counter()

        if self.provider == "anthropic":
            result = await self._analyze_anthropic(image_b64, question, system_prompt)
        elif self.provider in ("openai", "openai_compatible"):
            result = await self._analyze_openai(image_b64, question, system_prompt)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

        result.elapsed_ms = (time.perf_counter() - start) * 1000
        logger.debug(
            f"VLM ({result.model}): {result.tokens_used} tokens, "
            f"{result.elapsed_ms:.0f}ms"
        )
        return result

    async def _analyze_anthropic(
        self,
        image_b64: str,
        question: str,
        system_prompt: str | None,
    ) -> VisionResult:
        """Call Anthropic Claude API with vision."""
        import anthropic

        client = anthropic.AsyncAnthropic(api_key=self.api_key)

        # Extract media_type and base64 data from data URI
        media_type = "image/png"
        data = image_b64
        if image_b64.startswith("data:"):
            header, data = image_b64.split(",", 1)
            media_type = header.split(":")[1].split(";")[0]

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": data,
                        },
                    },
                    {"type": "text", "text": question},
                ],
            }
        ]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = await client.messages.create(**kwargs)

        text = response.content[0].text if response.content else ""
        tokens = response.usage.input_tokens + response.usage.output_tokens

        return VisionResult(
            description=text,
            raw_response=text,
            model=self.model,
            tokens_used=tokens,
        )

    async def _analyze_openai(
        self,
        image_b64: str,
        question: str,
        system_prompt: str | None,
    ) -> VisionResult:
        """Call OpenAI-compatible API (GPT-4V, Qwen-VL, etc.)."""
        from openai import AsyncOpenAI

        client_kwargs: dict[str, Any] = {"api_key": self.api_key or "sk-placeholder"}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        client = AsyncOpenAI(**client_kwargs)

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_b64}},
                {"type": "text", "text": question},
            ],
        })

        response = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

        text = response.choices[0].message.content or ""
        tokens = response.usage.total_tokens if response.usage else 0

        return VisionResult(
            description=text,
            raw_response=text,
            model=self.model,
            tokens_used=tokens,
        )

    async def check_condition(
        self,
        image: Image.Image,
        expected_description: str,
    ) -> tuple[bool, str, float]:
        """
        Check if the screen matches an expected condition.

        This is the primary method for AI-powered visual assertions.

        Args:
            image: Screenshot to check.
            expected_description: Natural language description of expected state.

        Returns:
            (pass_fail, explanation, confidence)
        """
        system_prompt = (
            "You are a smart cockpit UI testing expert. Compare a screenshot "
            "against an expected state description and determine if it matches. "
            "Respond with JSON: "
            '{"match": bool, "confidence": 0.0-1.0, "explanation": "reasoning in Chinese", "issues": []}'
        )

        result = await self.analyze(
            image=image,
            question=f"Expected: {expected_description}\n\nDoes the screenshot match?",
            system_prompt=system_prompt,
        )

        # Try to parse JSON from response
        try:
            text = result.raw_response
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            data = json.loads(text.strip())
            return (
                data.get("match", False),
                data.get("explanation", "No explanation"),
                data.get("confidence", 0.5),
            )
        except (json.JSONDecodeError, IndexError):
            text_lower = result.raw_response.lower()
            match = "true" in text_lower or "match" in text_lower
            return (match, result.raw_response[:500], 0.5)
