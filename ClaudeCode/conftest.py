"""
Pytest conftest — bridges YAML test cases to pytest execution.

This is the ONLY Python file needed to run tests. Test case authors
write YAML files in test_cases/ — they never touch this file.

Key features:
- Automatic YAML test case discovery via pytest_generate_tests
- Agent fixture with device connection lifecycle
- Evidence collection on failure
- AI-enhanced test reporting

Usage:
    # Run all test cases
    pytest

    # Run specific module
    pytest --module=voice_navigation

    # Run with tags
    pytest --tags=smoke,voice

    # Run specific case file
    pytest --case=test_cases/voice/navigation_voice.yaml

    # Run in mock mode (no device needed)
    pytest --mock
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Generator

import pytest
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent))


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add custom CLI options for the Agent testing framework."""
    parser.addoption(
        "--module",
        action="store",
        default=None,
        help="Run test cases for a specific module (e.g., voice_navigation)",
    )
    parser.addoption(
        "--tags",
        action="store",
        default=None,
        help="Comma-separated tags to filter test cases (e.g., smoke,voice)",
    )
    parser.addoption(
        "--case",
        action="store",
        default=None,
        help="Run a specific YAML test case file",
    )
    parser.addoption(
        "--mock",
        action="store_true",
        default=False,
        help="Run in mock mode (no real device required)",
    )
    parser.addoption(
        "--device",
        action="store",
        default=None,
        help="Device ID to connect to (overrides DEVICE_ID env var)",
    )
    parser.addoption(
        "--judge-model",
        action="store",
        default=None,
        help="AI judge model to use (overrides JUDGE_MODEL env var)",
    )


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """
    Dynamically parametrize test functions with YAML test cases.

    This is where "zero-code" happens — test cases are discovered from
    YAML files and injected as parameters.
    """
    if "test_case" not in metafunc.fixturenames:
        return

    from src.loader.yaml_loader import discover_test_cases, load_single_case

    # Check for specific case file
    case_file = metafunc.config.getoption("--case")
    if case_file:
        case = load_single_case(case_file)
        cases = [case] if case else []
    else:
        # Filter by module
        module = metafunc.config.getoption("--module")
        # Filter by tags
        tags_str = metafunc.config.getoption("--tags")
        tags = tags_str.split(",") if tags_str else None

        cases = discover_test_cases(
            base_dir="test_cases",
            tags=tags,
            enabled_only=True,
        )

        if module:
            cases = [c for c in cases if c.module == module]

    if not cases:
        # If no cases found, parametrize with a single placeholder to avoid errors
        pytest.skip("No test cases found matching the specified filters")

    # Parametrize: each case becomes a separate test
    metafunc.parametrize(
        "test_case",
        cases,
        ids=lambda case: f"{case.id}-{case.name[:30]}",
    )


@pytest.fixture
def agent_config(request: pytest.FixtureRequest) -> dict[str, Any]:
    """Extract agent configuration from CLI options and environment."""
    return {
        "device_id": request.config.getoption("--device") or os.getenv("DEVICE_ID", ""),
        "judge_model": request.config.getoption("--judge-model")
        or os.getenv("JUDGE_MODEL", "claude-sonnet-4-6"),
        "mock_mode": request.config.getoption("--mock", False),
    }


@pytest.fixture
async def agent(
    request: pytest.FixtureRequest,
    agent_config: dict[str, Any],
) -> Any:
    """
    Create a TestAgent instance for a test case.

    The agent lifecycle:
    1. Create agent with configuration
    2. Connect to device (or mock)
    3. Yield to the test function
    4. Clean up (disconnect, save evidence)
    """
    from src.agent.orchestrator import TestAgent

    if agent_config["mock_mode"]:
        # In mock mode, skip device connection
        agent_instance = TestAgent(
            device_id="",
            judge_model=agent_config["judge_model"],
        )
        agent_instance._connected = True  # Skip real connection
        logger.info("Running in MOCK mode — no real device connection")
    else:
        agent_instance = TestAgent(
            device_id=agent_config["device_id"],
            judge_model=agent_config["judge_model"],
        )
        connected = await agent_instance.connect()
        if not connected and agent_config["device_id"]:
            pytest.fail(f"Failed to connect to device: {agent_config['device_id']}")

    yield agent_instance

    # Teardown
    await agent_instance.cleanup()


@pytest.fixture
def test_context(test_case: Any) -> dict[str, Any]:
    """Extract test case metadata for reporting."""
    return {
        "case_id": test_case.id,
        "module": test_case.module,
        "severity": test_case.severity,
        "tags": test_case.tags,
        "name": test_case.name,
    }


# ── Session-level hooks ────────────────────────────────────────

def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "voice: Voice interaction test cases"
    )
    config.addinivalue_line(
        "markers", "ui: UI module test cases"
    )
    config.addinivalue_line(
        "markers", "e2e: End-to-end scenario test cases"
    )
    config.addinivalue_line(
        "markers", "smoke: Smoke tests (fast, critical path)"
    )
    config.addinivalue_line(
        "markers", "slow: Slow running test cases"
    )
    config.addinivalue_line(
        "markers", "critical: Critical severity test cases"
    )
    config.addinivalue_line(
        "markers", "high: High severity test cases"
    )
    config.addinivalue_line(
        "markers", "medium: Medium severity test cases"
    )
    config.addinivalue_line(
        "markers", "low: Low severity test cases"
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Apply markers based on tags and handle skipped tests."""
    for item in items:
        # Skip disabled test cases
        if hasattr(item, "callspec"):
            test_case = item.callspec.params.get("test_case")
            if test_case and hasattr(test_case, "enabled") and not test_case.enabled:
                item.add_marker(pytest.mark.skip(reason="Test case disabled"))

        # Add severity marker
        if hasattr(item, "callspec"):
            test_case = item.callspec.params.get("test_case")
            if test_case and hasattr(test_case, "severity"):
                item.add_marker(getattr(pytest.mark, test_case.severity))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo) -> Any:
    """Hook to capture test results for AI-enhanced reporting."""
    outcome = yield
    report = outcome.get_result()

    # Add test case metadata to the report
    if hasattr(item, "callspec"):
        test_case = item.callspec.params.get("test_case")
        if test_case:
            report.test_case_id = test_case.id
            report.test_case_name = test_case.name
            report.module = test_case.module


# ── Logger ─────────────────────────────────────────────────────

import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
