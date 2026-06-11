"""
Audio module — TTS playback and ASR audio capture for smart cockpit
voice interaction testing.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger


@dataclass
class TTSConfig:
    """Configuration for TTS playback."""
    engine: str = "edge"        # edge | azure | xunfei
    voice: str = "zh-CN-XiaoxiaoNeural"
    rate: str = "+0%"           # speaking rate adjustment
    volume: str = "+0%"         # volume adjustment


@dataclass
class AudioRecording:
    """Result of an audio recording session."""
    filepath: Path
    duration_sec: float
    sample_rate: int
    channels: int


class AudioPlayer:
    """
    TTS (Text-to-Speech) engine for injecting voice commands into the cockpit.

    Generates synthetic speech and plays it toward the smart cockpit microphone,
    simulating a driver/passenger voice command.

    Usage:
        player = AudioPlayer()
        player.speak("导航到天安门广场")
    """

    def __init__(self, config: TTSConfig | None = None) -> None:
        self.config = config or TTSConfig()
        self._output_dir = Path("evidence/audio/tts_output")
        self._output_dir.mkdir(parents=True, exist_ok=True)

    async def speak(
        self,
        text: str,
        output_path: str | None = None,
        play_immediately: bool = True,
    ) -> Path:
        """
        Synthesize text to speech and optionally play it.

        Args:
            text: Chinese text to synthesize.
            output_path: Where to save the .wav file.
            play_immediately: If True, play the audio after generation.

        Returns:
            Path to the generated audio file.
        """
        logger.info(f"TTS: '{text}'")

        if output_path:
            filepath = Path(output_path)
        else:
            ts = int(time.time() * 1000)
            filepath = self._output_dir / f"tts_{ts}.mp3"

        filepath.parent.mkdir(parents=True, exist_ok=True)

        if self.config.engine == "edge":
            await self._speak_edge_tts(text, filepath)
        else:
            raise ValueError(f"Unsupported TTS engine: {self.config.engine}")

        if play_immediately:
            self._play_file(filepath)

        return filepath

    async def _speak_edge_tts(self, text: str, filepath: Path) -> None:
        """Use Microsoft Edge TTS (free, high-quality Chinese voices)."""
        import edge_tts

        communicate = edge_tts.Communicate(
            text=text,
            voice=self.config.voice,
            rate=self.config.rate,
            volume=self.config.volume,
        )
        await communicate.save(str(filepath))
        logger.debug(f"TTS audio saved: {filepath}")

    def _speak_pyttsx3(self, text: str, filepath: Path) -> None:
        """Fallback: local TTS via pyttsx3."""
        import pyttsx3

        engine = pyttsx3.init()
        engine.save_to_file(text, str(filepath))
        engine.runAndWait()

    def _play_file(self, filepath: Path) -> None:
        """Play audio file through system speakers."""
        try:
            import sounddevice as sd
            import soundfile as sf

            data, samplerate = sf.read(str(filepath))
            sd.play(data, samplerate)
            sd.wait()
            logger.debug(f"Played: {filepath}")
        except ImportError:
            logger.warning("sounddevice/soundfile not installed; skipping playback")
        except Exception as e:
            logger.warning(f"Audio playback failed: {e}")


class AudioRecorder:
    """
    ASR (Automatic Speech Recognition) audio capture.

    Records system audio output (TTS replies from the cockpit) or
    microphone input (driver voice commands for ASR verification).

    Usage:
        recorder = AudioRecorder()
        recording = recorder.record_system_output(duration_sec=5)
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        save_dir: str = "evidence/audio",
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        duration_sec: float = 5.0,
        label: str = "",
    ) -> AudioRecording:
        """
        Record audio from the default input device.

        Args:
            duration_sec: Recording duration in seconds.
            label: Optional label for the output filename.

        Returns:
            AudioRecording with filepath and metadata.
        """
        import sounddevice as sd
        import soundfile as sf

        ts = int(time.time() * 1000)
        filename = f"{label}_{ts}.wav" if label else f"recording_{ts}.wav"
        filepath = self.save_dir / filename

        logger.info(f"Recording {duration_sec}s of audio...")
        recording = sd.rec(
            int(duration_sec * self.sample_rate),
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=np.float32,
        )
        sd.wait()

        sf.write(str(filepath), recording, self.sample_rate)
        logger.debug(f"Recording saved: {filepath}")

        return AudioRecording(
            filepath=filepath,
            duration_sec=duration_sec,
            sample_rate=self.sample_rate,
            channels=self.channels,
        )

    def record_system_output(
        self,
        duration_sec: float = 5.0,
        label: str = "",
    ) -> AudioRecording:
        """
        Record system audio output (loopback).

        This captures what the smart cockpit is saying (TTS output).
        Requires stereo mix / loopback device to be configured.
        On the smart cockpit, this can use ADB audio forwarding.
        """
        return self.record(duration_sec=duration_sec, label=f"tts_output_{label}")

    def load_audio(self, filepath: str) -> np.ndarray:
        """Load an audio file as a numpy array."""
        import soundfile as sf

        data, _ = sf.read(filepath)
        return data

    @staticmethod
    def load_audio_raw(filepath: str) -> bytes:
        """Load raw audio bytes."""
        return Path(filepath).read_bytes()
