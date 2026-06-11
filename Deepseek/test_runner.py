"""
Universal test runner — the ONLY test function needed in the entire framework.

所有 YAML/Gherkin/NL 测试用例通过这一个函数执行。
pytest 负责: 收集 → 参数化 → 执行 → 报告

Test file must be outside conftest.py so pytest can discover it.
"""

import time
import pytest
from loguru import logger


def test_ai_agent(test_case: dict, orchestrator, request):
    """
    AI Agent 统一测试入口

    所有 YAML/Gherkin/NL 测试用例都通过这个函数执行。
    """
    name = test_case.get("name", "Unknown")
    module = test_case.get("module", "")
    severity = test_case.get("severity", "")
    tags = test_case.get("tags", [])

    # 动态添加 pytest markers
    for tag in tags:
        request.node.add_marker(pytest.mark.__getattr__(tag))

    # 检查是否为占位用例
    if name == "NO_TEST_CASES_FOUND":
        pytest.skip("No test cases found in tests/ directory")

    logger.info(f"\n{'='*70}")
    logger.info(f"TEST: {name}")
    logger.info(f"   Module: {module} | Severity: {severity} | Tags: {tags}")
    logger.info(f"{'='*70}")

    # 执行 AI Agent 测试
    start = time.time()
    result = orchestrator.execute(test_case)
    elapsed = time.time() - start

    # 三值判决输出
    verdict = getattr(result, 'verdict', 'PASS' if result.passed else 'FAIL')

    if verdict == "PASS":
        logger.info(f"PASS: {name} ({result.passed_steps}/{result.total_steps} steps, {elapsed:.1f}s)")
    elif verdict == "FAIL":
        logger.error(f"FAIL: {name} — {result.failure_reason}")
    else:
        logger.warning(f"INCONCLUSIVE: {name} — {result.failure_reason or 'Some steps uncertain'}")

    assert result.passed, (
        f"\n{'='*60}\n"
        f"TEST FAILED: {name}\n"
        f"   Verdict: {verdict}\n"
        f"   Module: {module}\n"
        f"   Reason: {result.failure_reason}\n"
        f"   Steps: {result.passed_steps}/{result.total_steps} passed\n"
        f"   Inconclusive: {getattr(result, 'inconclusive_steps', 0)}\n"
        f"   Elapsed: {elapsed:.1f}s\n"
        f"   Artifacts: {result.artifacts_dir}\n"
        f"{'='*60}"
    )
