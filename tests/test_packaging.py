"""Packaging: pinned dependencies stay in sync with requirements.txt."""

from __future__ import annotations

import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pyproject_dependencies() -> set[str]:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {requirement.strip() for requirement in data["project"]["dependencies"]}


def _requirement_lines(name: str) -> set[str]:
    lines = (REPO_ROOT / name).read_text(encoding="utf-8").splitlines()
    return {
        line.strip()
        for line in lines
        if line.strip() and not line.strip().startswith("#") and not line.strip().startswith("-")
    }


def test_requirements_txt_matches_pyproject() -> None:
    assert _requirement_lines("requirements.txt") == _pyproject_dependencies()


def test_dev_requirements_cover_pytest_and_ruff() -> None:
    dev = _requirement_lines("requirements-dev.txt")
    assert any(requirement.startswith("pytest==") for requirement in dev)
    assert any(requirement.startswith("ruff==") for requirement in dev)


def test_every_runtime_dependency_is_pinned() -> None:
    for requirement in _pyproject_dependencies():
        assert "==" in requirement, f"{requirement} is not pinned"
