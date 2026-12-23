"""Regression checks for .github/workflows/publish.yml and AGENTS.md verification commands."""

from __future__ import annotations

import os
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLISH_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "publish.yml"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
AGENTS_PATH = REPO_ROOT / "AGENTS.md"

PINNED_SHA_RE = re.compile(r"^[^@]+@[0-9a-f]{40}$")
PYPI_PUBLISH_ACTION = (
    "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086"
)


def _load_publish_workflow() -> dict[str, Any]:
    data = yaml.safe_load(PUBLISH_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _get_triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    # PyYAML (YAML 1.1) parses an unquoted `on:` key as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    return triggers


def _get_step(job: dict[str, Any], name: str) -> tuple[int, dict[str, Any]]:
    for idx, step in enumerate(job["steps"]):
        if step.get("name") == name:
            return idx, step
    pytest.fail(f"Step {name!r} not found in job")


def test_publish_workflow_triggers_and_job_conditions() -> None:
    """workflow_dispatch targets only TestPyPI; publish-pypi runs only on release events."""
    workflow = _load_publish_workflow()
    triggers = _get_triggers(workflow)

    assert triggers["release"] == {"types": ["published"]}
    assert "workflow_dispatch" in triggers
    assert triggers["workflow_dispatch"] is None

    assert workflow["permissions"] == {"contents": "read"}

    jobs = workflow["jobs"]
    assert jobs["publish-testpypi"]["if"] == "github.event_name == 'workflow_dispatch'"
    assert jobs["publish-testpypi"]["permissions"] == {"id-token": "write"}
    assert jobs["publish-testpypi"]["environment"]["name"] == "testpypi"

    assert jobs["publish-pypi"]["if"] == "github.event_name == 'release'"
    assert jobs["publish-pypi"]["permissions"] == {"id-token": "write"}
    assert jobs["publish-pypi"]["environment"]["name"] == "pypi"


def test_publish_workflow_actions_pinned_and_oidc_preserved() -> None:
    """All actions in publish.yml are pinned to full commit SHAs and preserve OIDC publishing."""
    workflow = _load_publish_workflow()
    jobs = workflow["jobs"]

    for job_name, job in jobs.items():
        for step in job["steps"]:
            uses = step.get("uses")
            if uses is not None:
                assert PINNED_SHA_RE.match(uses), (
                    f"Action {uses!r} in job {job_name!r} is not pinned to a 40-char commit SHA"
                )

    testpypi_uses = [step.get("uses") for step in jobs["publish-testpypi"]["steps"]]
    pypi_uses = [step.get("uses") for step in jobs["publish-pypi"]["steps"]]
    assert PYPI_PUBLISH_ACTION in testpypi_uses
    assert PYPI_PUBLISH_ACTION in pypi_uses


def test_publish_build_job_runs_twine_and_wheel_smoke_test_before_upload() -> None:
    """build job runs ruff, pytest, build, twine check --strict, and wheel smoke test before upload."""
    workflow = _load_publish_workflow()
    build_job = workflow["jobs"]["build"]

    ruff_idx, ruff_step = _get_step(build_job, "Run Ruff lint check")
    pytest_idx, pytest_step = _get_step(build_job, "Run pytest")
    build_idx, build_step = _get_step(build_job, "Build sdist and wheel")
    twine_idx, twine_step = _get_step(build_job, "Validate distributions with twine")
    smoke_idx, smoke_step = _get_step(build_job, "Smoke-test installed wheel")
    upload_idx, _ = _get_step(build_job, "Upload build artifacts")

    assert ruff_idx < pytest_idx < build_idx < twine_idx < smoke_idx < upload_idx
    assert "ruff check src tests" in ruff_step["run"]
    assert "pytest -n auto" in pytest_step["run"]
    assert "uv build" in build_step["run"]
    assert "twine check --strict dist/*" in twine_step["run"]
    assert (
        "--isolated --no-project --python 3.12 --with dist/*.whl" in smoke_step["run"]
    )
    assert "vibewhl doctor" in smoke_step["run"]


def test_release_tag_verification_script_enforces_v_prefix_and_version_parity() -> None:
    """Release tag check accepts v<version> and rejects non-v* tags and version mismatches."""
    workflow = _load_publish_workflow()
    build_job = workflow["jobs"]["build"]
    _, verify_step = _get_step(build_job, "Verify release tag matches package version")

    assert verify_step["if"] == "github.event_name == 'release'"
    script = verify_step["run"]

    pkg_version = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))["project"][
        "version"
    ]

    def _run_verify(ref_name: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["GITHUB_REF_NAME"] = ref_name
        return subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    ok_result = _run_verify(f"v{pkg_version}")
    assert ok_result.returncode == 0, ok_result.stdout + ok_result.stderr

    for bad_tag in (pkg_version, f"release-{pkg_version}", "v999.0.0", "v", ""):
        bad_result = _run_verify(bad_tag)
        assert bad_result.returncode != 0, (
            f"Expected tag {bad_tag!r} to fail verification"
        )


def test_agents_md_documents_packaging_and_smoke_test_commands() -> None:
    """AGENTS.md Verification Matrix documents uv build, twine check --strict, and wheel smoke test."""
    agents_text = AGENTS_PATH.read_text(encoding="utf-8")
    assert "uv build" in agents_text
    assert "twine check --strict dist/*" in agents_text
    assert "--isolated --no-project --python 3.12 --with dist/*.whl" in agents_text
    assert "vibewhl doctor" in agents_text
