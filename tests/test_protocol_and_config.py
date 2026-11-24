"""Protocol, config and adapter contracts (no GPU, no dataset needed)."""
from __future__ import annotations

import pytest

from vcirsaf.cfg import config, constants, settings


def test_every_shipped_config_validates():
    counts = config.check_all()
    assert counts["datasets"] >= 5
    assert counts["method"] >= 1
    assert counts["experiments"] >= 5


def test_method_config_matches_the_frozen_registry():
    spec = config.method("saf")
    for name, value in spec["constants"].items():
        assert constants.get(name).value == value


def test_registry_values_have_provenance():
    for record in constants.audit():
        assert record["source"] in constants.SOURCES
        assert record["note"]


def test_unknown_constant_fails_loudly():
    with pytest.raises(KeyError):
        constants.get("not_a_constant")


def test_paths_are_redirectable_through_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("VCIR_DATA_ROOT", str(tmp_path))
    import importlib

    reloaded = importlib.reload(settings)
    assert reloaded.DATA_ROOT == tmp_path
    monkeypatch.undo()
    importlib.reload(settings)
