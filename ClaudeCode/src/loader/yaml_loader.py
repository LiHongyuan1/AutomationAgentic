"""
Test case loader — discovers and loads YAML/JSON test cases from the test_cases/ directory.

Provides the bridge between human-written YAML files and pytest's parametrization system.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import yaml
from loguru import logger
from pydantic import ValidationError

from src.loader.validator import TestCase, validate_test_case


def discover_test_cases(
    base_dir: str = "test_cases",
    pattern: str = "**/*.yaml",
    tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
    enabled_only: bool = True,
) -> list[TestCase]:
    """
    Discover all test case YAML files in a directory tree.

    Args:
        base_dir: Root directory to search.
        pattern: Glob pattern for test case files.
        tags: Only include cases with ALL specified tags.
        exclude_tags: Exclude cases with ANY of these tags.
        enabled_only: If True, skip cases with enabled=false.

    Returns:
        List of validated TestCase objects.
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        logger.warning(f"Test case directory not found: {base_dir}")
        return []

    files = sorted(base_path.glob(pattern))
    logger.info(f"Discovered {len(files)} test case files in {base_dir}")

    cases: list[TestCase] = []
    errors: list[tuple[str, str]] = []

    for filepath in files:
        # Skip non-YAML files
        if filepath.suffix not in (".yaml", ".yml"):
            continue

        case = load_single_case(str(filepath))
        if case is None:
            errors.append((str(filepath), "Failed to load"))
            continue

        # Apply filters
        if enabled_only and not case.enabled:
            logger.debug(f"Skipping disabled case: {case.id}")
            continue

        if tags and not all(t in case.tags for t in tags):
            continue

        if exclude_tags and any(t in case.tags for t in exclude_tags):
            continue

        cases.append(case)

    if errors:
        logger.warning(f"Failed to load {len(errors)} test case(s):")
        for path, err in errors:
            logger.warning(f"  {path}: {err}")

    logger.info(f"Loaded {len(cases)} valid test cases")
    return cases


def load_single_case(filepath: str) -> TestCase | None:
    """
    Load and validate a single test case YAML file.

    Args:
        filepath: Path to the YAML file.

    Returns:
        Validated TestCase or None if loading failed.
    """
    path = Path(filepath)
    if not path.exists():
        logger.error(f"Test case file not found: {filepath}")
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        logger.error(f"YAML parse error in {filepath}: {e}")
        return None

    if data is None:
        logger.warning(f"Empty YAML file: {filepath}")
        return None

    try:
        case = validate_test_case(data)
        logger.debug(f"Loaded: [{case.id}] {case.name}")
        return case
    except ValidationError as e:
        logger.error(f"Schema validation failed for {filepath}:\n{e}")
        return None


def load_cases_by_module(
    module: str,
    base_dir: str = "test_cases",
) -> list[TestCase]:
    """Load all test cases for a specific module.

    Args:
        module: Module name (e.g., 'voice_navigation', 'media').
        base_dir: Root directory for test cases.

    Returns:
        List of matching TestCase objects.
    """
    all_cases = discover_test_cases(base_dir)
    return [c for c in all_cases if c.module == module]


def load_cases_by_tag(
    tag: str,
    base_dir: str = "test_cases",
) -> list[TestCase]:
    """Load all test cases with a specific tag.

    Args:
        tag: Tag to filter by (e.g., 'smoke', 'voice').
        base_dir: Root directory for test cases.

    Returns:
        List of matching TestCase objects.
    """
    return discover_test_cases(base_dir, tags=[tag])


def iter_test_cases(
    base_dir: str = "test_cases",
    **filters,
) -> Iterator[TestCase]:
    """Iterator over test cases for use in pytest parametrization.

    Args:
        base_dir: Root directory for test cases.
        **filters: Passed to discover_test_cases.

    Yields:
        TestCase objects one at a time.
    """
    for case in discover_test_cases(base_dir, **filters):
        yield case
