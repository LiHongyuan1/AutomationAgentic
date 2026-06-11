"""
Universal test runner — the ONLY test function needed in the entire framework.

All test logic is in YAML files. This file bridges pytest to the AI Agent.
Test case authors write YAML — they never touch this file.
"""

import pytest


async def test_smart_cockpit(
    agent,
    test_case,
    test_context,
    request: pytest.FixtureRequest,
) -> None:
    """
    Execute ANY YAML-defined test case through the AI Agent.

    This single test function is parametrized by conftest.py's
    pytest_generate_tests hook, which discovers YAML files from
    the test_cases/ directory.
    """
    from src.agent.judge import VerdictResult

    # Apply pytest markers from tags
    for tag in test_case.tags:
        request.node.add_marker(pytest.mark.__getattr__(tag))

    # Execute through the AI Agent
    result = await agent.run(test_case)

    # Store result for reporting
    if hasattr(request.node, "user_properties"):
        request.node.user_properties.append(("agent_result", result))

    # Assert based on verdict
    if result.verdict == VerdictResult.FAIL:
        failed_steps = [
            s for s in result.step_results
            if s.verdict and s.verdict.is_fail
        ]
        details = "\n".join(
            f"  Step {s.step_id}: {s.verdict.explanation}"
            for s in failed_steps
        )
        pytest.fail(
            f"\n[{test_case.id}] {test_case.name}\n"
            f"Failed steps: {len(failed_steps)}/{result.total_steps}\n"
            f"{details}\n"
            f"Evidence: {result.evidence_dir}"
        )

    elif result.verdict == VerdictResult.INCONCLUSIVE:
        inconclusive_steps = [
            s for s in result.step_results
            if s.verdict and s.verdict.is_inconclusive
        ]
        details = "\n".join(
            f"  Step {s.step_id}: {s.verdict.explanation}"
            for s in inconclusive_steps
        )
        pytest.fail(
            f"\n[{test_case.id}] {test_case.name}\n"
            f"INCONCLUSIVE - {len(inconclusive_steps)} step(s) uncertain\n"
            f"{details}\n"
            f"Evidence: {result.evidence_dir}"
        )

    # PASS - pytest counts it as passed
