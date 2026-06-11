"""
ASR Engine - Automatic Speech Recognition for smart cockpit voice testing.

Handles two scenarios:
1. Recognizing driver voice commands (for verification after TTS injection)
2. Transcribing cockpit TTS responses (what the system said back)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger


@dataclass
class ASRResult:
    """ASR transcription result."""
    text: str
    confidence: float
    language: str
    segments: list[dict] = field(default_factory=list)
    engine: str = "whisper"
    elapsed_ms: float = 0

    def has_keyword(self, keyword: str, fuzzy: bool = True) -> bool:
        """Check if transcription contains a keyword."""
        if fuzzy:
            return keyword.lower() in self.text.lower()
        return keyword == self.text

    def has_any_keyword(self, keywords: list[str], fuzzy: bool = True) -> bool:
        """Check if transcription contains any of the keywords."""
        return any(self.has_keyword(k, fuzzy=fuzzy) for k in keywords)

    def has_all_keywords(self, keywords: list[str], fuzzy: bool = True) -> bool:
        """Check if transcription contains ALL keywords."""
        return all(self.has_keyword(k, fuzzy=fuzzy) for k in keywords)


class ASREngine:
    """
    Speech recognition engine for cockpit voice testing.

    Uses OpenAI Whisper locally for offline, high-quality Chinese ASR.
    Supports fallback to other engines.

    Usage:
        engine = ASREngine(model_size="base", language="zh")
        result = engine.transcribe("evidence/audio/recording.wav")
        if result.has_keyword("导航"):
            print("Navigation command recognized!")
    """

    SUPPORTED_MODELS = ("tiny", "base", "small", "medium", "large", "turbo")

    def __init__(
        self,
        model_size: str = "base",
        language: str = "zh",
        device: str = "cpu",
    ) -> None:
        self.model_size = model_size
        self.language = language
        self.device = device
        self._model = None

    @property
    def model(self):
        """Lazy-load Whisper model."""
        if self._model is None:
            try:
                import whisper
                logger.info(f"Loading Whisper model: {self.model_size} on {self.device}")
                self._model = whisper.load_model(self.model_size, device=self.device)
            except ImportError:
                logger.warning("openai-whisper not installed")
                self._model = False
        return self._model if self._model is not False else None

    def transcribe(
        self,
        audio_path: str | Path,
        **kwargs,
    ) -> ASRResult:
        """
        Transcribe an audio file to text.

        Args:
            audio_path: Path to WAV/MP3 audio file.
            **kwargs: Passed to whisper.transcribe().

        Returns:
            ASRResult with transcription text and metadata.
        """
        if self.model is None:
            logger.error("ASR model not available")
            return ASRResult(text="", confidence=0.0, language=self.language)

        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        start = time.perf_counter()

        transcribe_kwargs = {
            "language": self.language,
            "verbose": False,
            **kwargs,
        }
        raw = self.model.transcribe(str(audio_path), **transcribe_kwargs)
        elapsed = (time.perf_counter() - start) * 1000

        # Whisper returns average confidence across segments
        segments = raw.get("segments", [])
        avg_confidence = (
            sum(s.get("confidence", 0) for s in segments) / len(segments)
            if segments else 0.5
        )

        result = ASRResult(
            text=raw["text"].strip(),
            confidence=avg_confidence,
            language=raw.get("language", self.language),
            segments=segments,
            engine="whisper",
            elapsed_ms=elapsed,
        )
        logger.debug(
            f"ASR: '{result.text[:80]}...' (conf={result.confidence:.2f}, {elapsed:.0f}ms)"
        )
        return result

    def transcribe_chunk(self, audio: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        """Transcribe from numpy array (in-memory)."""
        import tempfile
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            sf.write(f.name, audio, sample_rate)
            return self.transcribe(f.name)

    def transcribe_with_keywords(
        self,
        audio_path: str | Path,
        keywords: list[str],
        require_all: bool = False,
    ) -> tuple[ASRResult, bool]:
        """
        Transcribe and check for expected keywords in one call.

        Returns:
            (ASRResult, pass_fail) tuple.
        """
        result = self.transcribe(audio_path)
        if require_all:
            passed = result.has_all_keywords(keywords)
        else:
            passed = result.has_any_keyword(keywords)
        return result, passed
