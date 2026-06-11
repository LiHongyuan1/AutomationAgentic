"""
pytest 集成层 —— AI Agent 测试框架的发动机

核心机制:
1. pytest_generate_tests: 扫描 tests/ 目录下的 YAML/Gherkin/NL 文件
   动态生成参数化测试用例
2. 全局 fixture: 初始化所有 Agent 和工具
3. test_ai_agent: 唯一的测试函数，所有用例都通过它执行

使用方式:
    # 运行所有测试
    pytest

    # 运行特定模块
    pytest -k "music"

    # 运行冒烟测试
    pytest -m smoke

    # 并行执行
    pytest -n 4

    # 生成 Allure 报告
    pytest --alluredir=reports/allure
"""

import os
import sys
from pathlib import Path

import pytest
import yaml
from loguru import logger

# 确保 framework 可导入
sys.path.insert(0, str(Path(__file__).parent))

from framework.tools.llm import LLMClient
from framework.tools.adb import ADBTool
from framework.tools.ocr import OCRTool
from framework.tools.camera import CameraTool, CameraService, CameraConfig
from framework.tools.tts import TTSTool
from framework.tools.asr import ASRTool

from framework.agents.perception import PerceptionAgent
from framework.agents.action import ActionAgent
from framework.agents.assertion import AssertionAgent
from framework.agents.asr_agent import ASRAgent
from framework.agents.tts_agent import TTSAgent
from framework.agents.explorer import ExplorerAgent
from framework.agents.orchestrator import Orchestrator

from framework.parsers.yaml_parser import YAMLParser
from framework.parsers.gherkin_parser import GherkinParser
from framework.parsers.nl_parser import NLParser


# ═══════════════════════════════════════════════════════════════
# 全局配置加载
# ═══════════════════════════════════════════════════════════════

def _load_config() -> dict:
    """加载 config.yaml"""
    config_path = Path(__file__).parent / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    logger.warning("config.yaml not found, using defaults")
    return {}


CONFIG = _load_config()


# ═══════════════════════════════════════════════════════════════
# CLI 参数 ★新增 (从 ClaudeCode 合入)★
# ═══════════════════════════════════════════════════════════════

def pytest_addoption(parser):
    """自定义 CLI 选项"""
    parser.addoption(
        "--module", action="store", default=None,
        help="只运行指定模块的用例 (e.g., navigation, voice, camera)",
    )
    parser.addoption(
        "--tags", action="store", default=None,
        help="按标签过滤用例，逗号分隔 (e.g., smoke,voice,P0)",
    )
    parser.addoption(
        "--mock", action="store_true", default=False,
        help="Mock 模式 (不连接真实设备，用于调试)",
    )
    parser.addoption(
        "--device", action="store", default=None,
        help="指定设备序列号 (覆盖 config.yaml)",
    )
    parser.addoption(
        "--judge-model", action="store", default=None,
        help="指定 AI Judge 模型 (覆盖 config.yaml)",
    )


# ═══════════════════════════════════════════════════════════════
# 动态测试用例收集 ★核心★
# ═══════════════════════════════════════════════════════════════

def _load_llm_for_parsing():
    """为 NL 解析器创建 LLM 客户端"""
    try:
        llm_config = CONFIG.get("llm", {})
        return LLMClient(llm_config)
    except Exception:
        return None


def collect_all_test_cases() -> list[dict]:
    """
    扫描 tests/ 目录，收集所有测试用例

    支持格式:
    - *.yaml / *.yml  (YAML 格式，推荐)
    - *.feature       (Gherkin 格式)
    - *.nl.txt        (自然语言格式)

    Returns:
        TestCase 列表
    """
    tests_dir = Path(__file__).parent / "tests"
    if not tests_dir.exists():
        logger.warning(f"Tests directory not found: {tests_dir}")
        return []

    all_cases = []
    llm = _load_llm_for_parsing()

    # 1. YAML 用例
    for yaml_file in tests_dir.rglob("*.yaml"):
        try:
            cases = YAMLParser.parse(str(yaml_file))
            all_cases.extend(cases)
        except Exception as e:
            logger.error(f"Failed to parse {yaml_file}: {e}")

    for yml_file in tests_dir.rglob("*.yml"):
        try:
            cases = YAMLParser.parse(str(yml_file))
            all_cases.extend(cases)
        except Exception as e:
            logger.error(f"Failed to parse {yml_file}: {e}")

    # 2. Gherkin 用例
    for feature_file in tests_dir.rglob("*.feature"):
        try:
            cases = GherkinParser.parse(str(feature_file))
            all_cases.extend(cases)
        except Exception as e:
            logger.error(f"Failed to parse {feature_file}: {e}")

    # 3. 自然语言用例
    for nl_file in tests_dir.rglob("*.nl.txt"):
        try:
            cases = NLParser.parse(str(nl_file), llm_client=llm)
            all_cases.extend(cases)
        except Exception as e:
            logger.error(f"Failed to parse {nl_file}: {e}")

    logger.info(f"Collected {len(all_cases)} test case(s) from tests/")
    return all_cases


def pytest_generate_tests(metafunc):
    """
    pytest 钩子: 动态生成参数化测试

    当测试函数需要 test_case fixture 时，
    自动从 tests/ 目录收集所有测试用例并注入。
    """
    if "test_case" in metafunc.fixturenames:
        all_cases = collect_all_test_cases()

        # ── CLI 过滤 ─────────────────────────────────
        req = metafunc.config
        module_filter = req.getoption("--module", default=None)
        tags_filter = req.getoption("--tags", default=None)

        if module_filter:
            all_cases = [c for c in all_cases if c.get("module", "") == module_filter]
        if tags_filter:
            required_tags = [t.strip() for t in tags_filter.split(",")]
            all_cases = [
                c for c in all_cases
                if all(t in c.get("tags", []) for t in required_tags)
            ]
        # ──────────────────────────────────────────────

        if not all_cases:
            # 如果没有用例，生成一个占位用例避免 pytest 报错
            all_cases = [{
                "name": "NO_TEST_CASES_FOUND",
                "module": "placeholder",
                "severity": "P3",
                "tags": [],
                "steps": [{"action": "sleep", "seconds": 0, "description": "No test cases found"}],
                "source_file": "",
            }]

        # 生成唯一的用例 ID
        ids = []
        seen = set()
        for tc in all_cases:
            tc_id = tc.get("name", "unknown")
            if tc_id in seen:
                tc_id = f"{tc_id} [{tc.get('module', '')}]"
            seen.add(tc_id)
            ids.append(tc_id[:80])  # 限制长度

        metafunc.parametrize(
            "test_case",
            all_cases,
            ids=ids,
        )


# ═══════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def llm_client():
    """LLM 客户端 (session 级)"""
    llm_config = CONFIG.get("llm", {})
    client = LLMClient(llm_config)

    if not client.available:
        logger.warning("⚠️  LLM not configured. Set OPENAI_API_KEY env var or edit config.yaml")
        logger.warning("   export OPENAI_API_KEY=sk-xxx")
        # 不 skip，让用户看到明确的错误信息

    logger.info(f"LLM: {client.provider}/{client.model}  available={client.available}")
    return client


@pytest.fixture(scope="session")
def adb():
    """ADB 工具 (session 级)"""
    adb_config = CONFIG.get("device", {})
    tool = ADBTool(adb_config)

    connected = tool.connect()
    if connected:
        info = tool.get_device_info()
        logger.info(f"Device: {info['brand']} {info['model']} ({info['screen']})")
    else:
        logger.warning("⚠️  ADB device not connected. Please:")
        logger.warning("   1. Install ADB: https://developer.android.com/studio/releases/platform-tools")
        logger.warning("   2. Connect car via USB and enable USB debugging")
        logger.warning("   3. Or connect via TCP: adb connect <car_ip>:5555")

    return tool


@pytest.fixture(scope="session")
def ocr(llm_client):
    """OCR 工具 (session 级) —— LLM 注入用于 vision 降级"""
    ocr_config = CONFIG.get("ocr", {})
    tool = OCRTool(ocr_config)
    tool.set_llm(llm_client)  # 如果没有 EasyOCR/PaddleOCR，用 LLM Vision 降级
    logger.info(f"OCR engine: {tool.engine_name}")
    if tool.engine_name == "none":
        logger.warning("⚠️  No OCR engine! Install: pip install easyocr")
    return tool


@pytest.fixture(scope="session")
def camera():
    """Camera 工具 (向后兼容) — 内部已升级为 CameraService"""
    camera_config = CONFIG.get("camera", {})
    return CameraTool(camera_config)


@pytest.fixture(scope="session")
def camera_service():
    """
    CameraService — 工业级摄像头服务 (新 API)

    用法:
        camera = camera_service
        camera.start()
        camera.start_record("TC_001")
        frame = camera.get_latest_frame()  # → numpy.ndarray
        camera.save_snapshot("screen.png", (1280, 720))
        camera.stop_record()
        camera.stop()
    """
    camera_config = CONFIG.get("camera", {})
    cfg = CameraConfig(
        camera_id=camera_config.get("camera_id", 0),
        width=camera_config.get("capture_resolution", [1920, 1080])[0],
        height=camera_config.get("capture_resolution", [1920, 1080])[1],
    )
    svc = CameraService(cfg)
    if camera_config.get("enabled", False):
        svc.start()
        logger.info(f"CameraService ready: {svc.resolution[0]}x{svc.resolution[1]}")
    else:
        logger.info("CameraService created but not started (enabled=false in config)")
    return svc


@pytest.fixture(scope="session")
def tts_tool():
    """TTS 工具"""
    tts_config = CONFIG.get("tts", {})
    return TTSTool(tts_config)


@pytest.fixture(scope="session")
def asr_tool(adb):
    """ASR 工具 — 注入 ADB 以支持设备端录音"""
    asr_config = CONFIG.get("asr", {})
    tool = ASRTool(asr_config, adb_tool=adb)
    logger.info(f"ASR engine: {tool.engine} (language={tool.language})")
    return tool


@pytest.fixture(scope="session")
def perception_agent(llm_client, adb, ocr):
    """感知 Agent"""
    return PerceptionAgent(llm_client, adb, ocr)


@pytest.fixture(scope="session")
def explorer_agent(llm_client, adb, perception_agent):
    """自主探索 Agent — ReAct 循环在多层菜单中导航查找目标"""
    return ExplorerAgent(llm_client, adb, perception_agent)


@pytest.fixture(scope="session")
def action_agent(llm_client, adb, perception_agent, explorer_agent):
    """动作 Agent — 注入 ExplorerAgent 以支持 explore 模式"""
    return ActionAgent(llm_client, adb, perception_agent, explorer=explorer_agent)


@pytest.fixture(scope="session")
def assertion_agent(llm_client, perception_agent, asr_tool):
    """断言 Agent — 注入 ASR 工具以支持音频断言"""
    return AssertionAgent(llm_client, perception_agent, asr_tool=asr_tool)


@pytest.fixture(scope="session")
def asr_agent(llm_client, adb, tts_tool, asr_tool, perception_agent):
    """ASR 测试 Agent"""
    return ASRAgent(llm_client, adb, tts_tool, asr_tool, perception_agent)


@pytest.fixture(scope="session")
def tts_agent(llm_client, adb, asr_tool, perception_agent):
    """TTS 测试 Agent"""
    return TTSAgent(llm_client, adb, asr_tool, perception_agent)


@pytest.fixture(scope="session")
def orchestrator(
    perception_agent,
    action_agent,
    assertion_agent,
    asr_agent,
    tts_agent,
):
    """
    主编排器 —— 所有 Agent 的协调者

    这是整个框架的入口，pytest 测试函数只需调用:
        result = orchestrator.execute(test_case)
        assert result.passed
    """
    return Orchestrator(
        perception=perception_agent,
        action=action_agent,
        assertion=assertion_agent,
        asr=asr_agent,
        tts=tts_agent,
        config=CONFIG,
    )


# ═══════════════════════════════════════════════════════════════
# 测试函数已移至 test_runner.py (便于 pytest 发现)
# ═══════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════
# pytest 钩子 & 配置
# ═══════════════════════════════════════════════════════════════

def pytest_configure(config):
    """pytest 启动时的配置"""
    # ── 标记注册 ──────────────────────────────────
    config.addinivalue_line(
        "markers", "ai_agent: AI Agent 执行的测试"
    )
    config.addinivalue_line(
        "markers", "smoke: 冒烟测试"
    )
    config.addinivalue_line(
        "markers", "regression: 回归测试"
    )
    config.addinivalue_line(
        "markers", "voice: 语音相关测试"
    )
    config.addinivalue_line(
        "markers", "camera: 摄像头相关测试"
    )
    config.addinivalue_line(
        "markers", "P0: 最高优先级"
    )
    config.addinivalue_line(
        "markers", "P1: 高优先级"
    )
    config.addinivalue_line(
        "markers", "P2: 中优先级"
    )
    config.addinivalue_line(
        "markers", "P3: 低优先级"
    )
    config.addinivalue_line(
        "markers", "e2e: 端到端测试"
    )
    config.addinivalue_line(
        "markers", "navigation: 导航模块"
    )
    config.addinivalue_line(
        "markers", "media: 媒体模块"
    )


def pytest_collection_modifyitems(config, items):
    """为测试项添加默认标记"""
    for item in items:
        if "test_case" in item.fixturenames:
            # 给所有 AI agent 测试打上标记
            item.add_marker(pytest.mark.ai_agent)


def pytest_sessionfinish(session, exitstatus):
    """测试会话结束时的清理"""
    # 可以在这里生成 AI 摘要报告
    pass


# ═══════════════════════════════════════════════════════════════
# conftest 自身也可作为独立脚本运行 (调试用)
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    cases = collect_all_test_cases()
    print(f"\n[Collected {len(cases)} test case(s)]\n")
    for i, tc in enumerate(cases):
        print(f"  {i+1}. [{tc.get('severity', '?')}] {tc['name']}")
        print(f"     Module: {tc.get('module', '?')} | Steps: {len(tc.get('steps', []))}")
        print(f"     Tags: {tc.get('tags', [])}")
        print()
