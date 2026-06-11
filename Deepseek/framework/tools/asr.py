"""
ASR Tool — 语音识别

将音频转为文字，用于:
1. 验证车机 TTS 播报内容是否正确
2. 验证车机语音识别是否正确响应
"""

import json
import tempfile
from pathlib import Path
from typing import Optional

from loguru import logger


class ASRTool:
    """ASR 引擎封装 — 支持语音录制 + 转写 + 语义比较"""

    def __init__(self, config: dict, adb_tool=None):
        self.engine = config.get("engine", "whisper")
        self.model_name = config.get("model", "base")
        self.language = config.get("language", "zh")
        self._model = None
        self._adb = adb_tool  # 可选: 用于录制车机音频输出

    def set_adb(self, adb_tool):
        """注入 ADB 工具以支持设备端录音"""
        self._adb = adb_tool

    def record(self, duration_sec: int = 5, output_path: str = "") -> str:
        """
        录制车机音频输出 (用于 TTS 测试)

        Args:
            duration_sec: 录制时长
            output_path: 可选输出路径

        Returns:
            录音文件路径 (wav)
        """
        if output_path:
            path = output_path
        else:
            import tempfile, time
            path = str(Path(tempfile.gettempdir()) / f"asr_record_{int(time.time())}.wav")

        if self._adb:
            return self._adb.record_audio(path, duration_sec)

        # 降级: 使用本地麦克风录音
        try:
            import sounddevice as sd
            import soundfile as sf
            import numpy as np

            sample_rate = 16000
            recording = sd.rec(
                int(duration_sec * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype=np.float32,
            )
            sd.wait()
            sf.write(path, recording, sample_rate)
            logger.info(f"Audio recorded locally: {path}")
            return path
        except ImportError:
            logger.error("No recording method available. Install: pip install sounddevice soundfile")
            return ""

    def transcribe(self, audio_path: str) -> dict:
        """
        语音转文字

        Args:
            audio_path: 音频文件路径

        Returns:
            {"text": str, "confidence": float, "segments": list}
        """
        if self.engine == "whisper":
            return self._transcribe_whisper(audio_path)
        elif self.engine == "azure":
            return self._transcribe_azure(audio_path)
        else:
            logger.warning(f"Unknown ASR engine: {self.engine}, falling back to whisper")
            return self._transcribe_whisper(audio_path)

    def _transcribe_whisper(self, audio_path: str) -> dict:
        """使用 OpenAI Whisper"""
        if self._model is None:
            try:
                import whisper
                self._model = whisper.load_model(self.model_name)
                logger.info(f"Whisper model '{self.model_name}' loaded")
            except ImportError:
                logger.error("openai-whisper not installed. Run: pip install openai-whisper")
                raise

        result = self._model.transcribe(
            audio_path,
            language=self.language,
            verbose=False,
        )

        segments = []
        for seg in result.get("segments", []):
            segments.append({
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip(),
            })

        return {
            "text": result["text"].strip(),
            "confidence": result.get("confidence", 0.0),  # may not exist for all models
            "segments": segments,
            "language": result.get("language", self.language),
        }

    def _transcribe_azure(self, audio_path: str) -> dict:
        """使用 Azure Speech-to-Text"""
        import azure.cognitiveservices.speech as speechsdk

        speech_config = speechsdk.SpeechConfig(
            subscription=self.config.get("azure_key", ""),
            region=self.config.get("azure_region", "eastasia"),
        )
        speech_config.speech_recognition_language = self.language

        audio_config = speechsdk.audio.AudioConfig(filename=audio_path)
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config, audio_config=audio_config
        )

        result = recognizer.recognize_once()
        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            return {
                "text": result.text,
                "confidence": 0.95,  # Azure doesn't expose confidence easily
                "segments": [],
                "language": self.language,
            }
        else:
            logger.warning(f"ASR no match: {result.reason}")
            return {"text": "", "confidence": 0.0, "segments": [], "language": self.language}

    def compare_semantic(
        self, actual_text: str, expected_text: str, llm_client=None,
    ) -> dict:
        """
        语义级别的文本比较 (支持 LLM 做模糊匹配)

        例如:
        - actual: "前方五百米左转"
        - expected: "前方500米左转"
        - → 语义相同，通过 ✓

        Args:
            actual_text: ASR 识别的实际文本
            expected_text: 期望文本
            llm_client: LLM 客户端 (可选，用于语义比较)

        Returns:
            {"match": bool, "method": "exact"|"semantic", "confidence": float, "reasoning": str}
        """
        # 1. 精确匹配
        if actual_text.strip() == expected_text.strip():
            return {
                "match": True,
                "method": "exact",
                "confidence": 1.0,
                "reasoning": "完全匹配",
            }

        # 2. 模糊匹配 (包含关系)
        if expected_text in actual_text or actual_text in expected_text:
            return {
                "match": True,
                "method": "fuzzy",
                "confidence": 0.85,
                "reasoning": f"文本包含关系: '{actual_text}' ↔ '{expected_text}'",
            }

        # 3. LLM 语义匹配
        if llm_client:
            response = llm_client.chat([
                {"role": "system", "content": """比较以下两段文本的语义是否相同。
返回 JSON: {"match": true/false, "confidence": 0.0~1.0, "reasoning": "判断理由"}

注意：
- 忽略数字格式差异 (五百米 = 500米)
- 忽略标点和语气词差异
- 语义等价即为匹配"""},
                {"role": "user", "content": f"文本1: {actual_text}\n文本2: {expected_text}"},
            ])
            try:
                import json
                result = json.loads(response.content.strip())
                result["method"] = "semantic"
                return result
            except json.JSONDecodeError:
                pass

        # 4. 都不行，不匹配
        return {
            "match": False,
            "method": "none",
            "confidence": 0.0,
            "reasoning": f"无法匹配: '{actual_text}' ≠ '{expected_text}'",
        }

    @property
    def available(self) -> bool:
        """检查 ASR 是否可用"""
        if self.engine == "whisper":
            try:
                import whisper
                return True
            except ImportError:
                return False
        return True
