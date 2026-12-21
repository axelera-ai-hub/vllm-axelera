"""Tests for picking the artifact that serves a VllmConfig (no device needed)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from vllm_axelera.artifact import ARTIFACT_DIR_KEY, ROOT_ENV, resolve

MODEL = "LiquidAI/LFM2-1.2B"


def _write(root, name, **manifest):
    path = root / name
    path.mkdir()
    manifest = {"repo_id": MODEL, "context_len": 2048, "num_cores": 8, **manifest}
    (path / "pipeline.json").write_text(json.dumps(manifest))
    return path


def _config(**additional):
    return SimpleNamespace(model_config=SimpleNamespace(model=MODEL), additional_config=additional)


def test_an_explicit_artifact_that_needs_a_padded_remainder_floor_is_refused(tmp_path):
    metis = _write(tmp_path, "lfm-metis", min_padded_remainder=3)
    with pytest.raises(ValueError, match="needs 3 real tokens"):
        resolve(_config(**{ARTIFACT_DIR_KEY: str(metis)}))


def test_the_fallback_skips_an_artifact_that_needs_a_padded_remainder_floor(tmp_path, monkeypatch):
    monkeypatch.setenv(ROOT_ENV, str(tmp_path))
    # The Metis build has the longer context, so it would win if it were not skipped.
    _write(tmp_path, "lfm-metis", min_padded_remainder=3, context_len=4096)
    _write(tmp_path, "lfm-europa", min_padded_remainder=1)
    _write(tmp_path, "lfm-europa-old")  # records no floor
    assert resolve(_config()).path.name == "lfm-europa"


def test_the_fallback_says_why_when_every_artifact_needs_a_floor(tmp_path, monkeypatch):
    monkeypatch.setenv(ROOT_ENV, str(tmp_path))
    _write(tmp_path, "lfm-metis", min_padded_remainder=3)
    with pytest.raises(ValueError, match="lfm-metis needs 3 real tokens"):
        resolve(_config())
