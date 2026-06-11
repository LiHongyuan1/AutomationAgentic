"""
TTS Tool — 文字转语音

用于生成测试音频 (模拟用户语音指令)
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from loguru import logger


class TTSTool:
    """TTS 引擎封装 —— 将文字转为语音文件"""

    def __init__(self, config: dict):
        self.engine = config.get("engine", "edge")
        self.voice = config.get("voice", "zh-CN-XiaoxiaoNeural")
        self.rate = config.get("rate", 1.0)

    def synthesize(self, text: str, output_path: str) -> str:
        """
        将文字合成语音

        Args:
            text: 要合成的文字 (如 "打开导航")
            output_path: 输出音频文件路径

        Returns:
            音频文件路径
        """
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        if self.engine == "edge":
            return self._synthesize_edge(text, str(output))
        elif self.engine == "azure":
            return self._synthesize_azure(text, str(output))
        else:
            logger.warning(f"Unknown TTS engine: {self.engine}, falling back to edge-tts")
            return self._synthesize_edge(text, str(output))

    def _synthesize_edge(self, text: str, output_path: str) -> str:
        """使用 edge-tts (免费)"""
        try:
            import edge_tts
            import asyncio

            async def _run():
                communicate = edge_tts.Communicate(text, self.voice, rate=f"{self.rate:+d}%")
                await communicate.save(output_path)

            asyncio.run(_run())
            logger.debug(f"TTS (edge): '{text[:30]}...' → {output_path}")
            return output_path

        except ImportError:
            logger.error("edge-tts not installed. Run: pip install edge-tts")
            raise

    def _synthesize_azure(self, text: str, output_path: str) -> str:
        """使用 Azure TTS"""
        import azure.cognitiveservices.speech as speechsdk

        speech_config = speechsdk.SpeechConfig(
            subscription=self.config.get("azure_key", ""),
            region=self.config.get("azure_region", "eastasia"),
        )
        speech_config.speech_synthesis_voice_name = self.voice

        audio_config = speechsdk.audio.AudioOutputConfig(filename=output_path)
        synthesizer = speechsdk.SpeechSynthesizer(
            speech_config=speech_config, audio_config=audio_config
        )

        result = synthesizer.speak_text_async(text).get()
        if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
            logger.debug(f"TTS (azure): '{text[:30]}...' → {output_path}")
            return output_path
        else:
            logger.error(f"TTS failed: {result.reason}")
            raise RuntimeError(f"Azure TTS error: {result.reason}")

    @property
    def available(self) -> bool:
        """检查 TTS 是否可用"""
        if self.engine == "edge":
            try:
                import edge_tts
                return True
            except ImportError:
                return False
        return True
