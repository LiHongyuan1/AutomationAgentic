"""
Verification tests for the test case loader and schema validation.
"""

import pytest
from pathlib import Path

from src.loader.yaml_loader import discover_test_cases, load_single_case
from src.loader.validator import TestCase, TestStep, validate_test_case


class TestYAMLLoader:
    """Verify that YAML test cases load and validate correctly."""

    def test_discover_all_cases(self):
        """All 7 YAML test cases should be discovered and valid."""
        cases = discover_test_cases("test_cases")
        assert len(cases) == 7, f"Expected 7 cases, got {len(cases)}"

    def test_all_cases_have_valid_ids(self):
        """All cases should have valid ID format."""
        cases = discover_test_cases("test_cases")
        for case in cases:
            assert case.id.startswith("TC_"), f"Invalid ID: {case.id}"
            assert case.id.endswith(("001", "002")), f"Unexpected ID: {case.id}"

    def test_load_specific_case(self):
        """Should load a single case by file path."""
        case = load_single_case("test_cases/voice/navigation_voice.yaml")
        assert case is not None
        assert case.id == "TC_VOICE_NAVI_001"
        assert case.module == "voice_navigation"
        assert len(case.steps) == 4

    def test_all_cases_have_valid_steps(self):
        """Every step should have step_id, observe, and judge."""
        cases = discover_test_cases("test_cases")
        for case in cases:
            for step in case.steps:
                assert step.step_id >= 1
                assert step.observe, f"Step {step.step_id} in {case.id} has no observe"
                assert step.judge in ("visual", "ocr", "asr", "tts", "hybrid", "system")

    def test_voice_cases_have_asr_or_tts(self):
        """Voice test cases should use ASR/TTS judge modes."""
        voice_cases = [c for c in discover_test_cases("test_cases") if "voice" in c.module]
        assert len(voice_cases) == 3  # navigation_voice, media_voice, hvac_voice
        for case in voice_cases:
            modes = [s.judge for s in case.steps]
            assert "asr" in modes, f"{case.id} should have ASR steps"
            assert "tts" in modes, f"{case.id} should have TTS steps"

    def test_e2e_case_has_mixed_modes(self):
        """E2E case should mix multiple modalities."""
        case = load_single_case("test_cases/e2e/daily_drive_scenario.yaml")
        assert case is not None
        modes = [s.judge for s in case.steps]
        assert "asr" in modes
        assert "visual" in modes
        assert case.stop_on_failure is True  # E2E should stop on failure

    def test_disabled_cases_are_skipped(self):
        """Cases with enabled=False should be skipped."""
        cases = discover_test_cases("test_cases")
        disabled = [c for c in cases if not c.enabled]
        assert len(disabled) == 0  # All example cases are enabled

    def test_filter_by_tag(self):
        """Should filter cases by tag."""
        cases = discover_test_cases("test_cases", tags=["smoke"])
        smoke_ids = {c.id for c in cases}
        assert "TC_VOICE_NAVI_001" in smoke_ids
        assert "TC_UI_NAVI_001" in smoke_ids
        assert "TC_E2E_DAILY_001" in smoke_ids


class TestSchemaValidation:
    """Verify Pydantic schema validation works correctly."""

    def test_valid_minimal_case(self):
        """A minimal valid test case should pass validation."""
        data = {
            "id": "TC_TEST_001",
            "name": "Minimal test",
            "module": "test_module",
            "steps": [{"step_id": 1, "observe": "Something happened", "judge": "visual"}],
        }
        case = validate_test_case(data)
        assert case.id == "TC_TEST_001"
        assert case.severity == "medium"  # default
        assert case.retry == 0  # default

    def test_invalid_id_format(self):
        """Bad ID format should fail validation."""
        from pydantic import ValidationError

        data = {
            "id": "bad-id",
            "name": "Bad ID test",
            "module": "test",
            "steps": [{"step_id": 1, "observe": "x", "judge": "visual"}],
        }
        with pytest.raises(ValidationError):
            validate_test_case(data)

    def test_empty_steps_fails(self):
        """Empty steps list should fail validation."""
        from pydantic import ValidationError

        data = {
            "id": "TC_TEST_002",
            "name": "No steps",
            "module": "test",
            "steps": [],
        }
        with pytest.raises(ValidationError):
            validate_test_case(data)

    def test_invalid_judge_mode(self):
        """Invalid judge mode should fail."""
        from pydantic import ValidationError

        data = {
            "id": "TC_TEST_003",
            "name": "Bad judge mode",
            "module": "test",
            "steps": [{"step_id": 1, "observe": "x", "judge": "magic"}],
        }
        with pytest.raises(ValidationError):
            validate_test_case(data)

    def test_duplicate_step_ids(self):
        """Duplicate step IDs should fail."""
        from pydantic import ValidationError

        data = {
            "id": "TC_TEST_004",
            "name": "Duplicate steps",
            "module": "test",
            "steps": [
                {"step_id": 1, "observe": "first", "judge": "visual"},
                {"step_id": 1, "observe": "second", "judge": "visual"},
            ],
        }
        with pytest.raises(ValidationError):
            validate_test_case(data)
