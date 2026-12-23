"""Validation bounds for the AutoXGBoost configuration."""

import pytest
from pydantic import ValidationError

from autoxgb.utils.config import Config


def test_config_defaults_are_valid():
    config = Config()

    assert config.default_n_trials == 100
    assert config.default_test_size == 0.2
    assert config.early_stopping_rounds == 50


@pytest.mark.parametrize(
    "kwargs",
    [
        {"default_test_size": 0},
        {"default_test_size": 1},
        {"default_test_size": 1.5},
        {"default_n_trials": 0},
        {"default_n_trials": -3},
        {"early_stopping_rounds": 0},
    ],
)
def test_config_rejects_out_of_range_values(kwargs):
    with pytest.raises(ValidationError):
        Config(**kwargs)


def test_config_rejects_out_of_range_environment_value(monkeypatch):
    monkeypatch.setenv("AUTOXGB_DEFAULT_TEST_SIZE", "20")

    with pytest.raises(ValidationError):
        Config()


@pytest.mark.parametrize(
    ("suffix", "content", "data_type"),
    [
        ("json", "[]", "list"),
        ("yaml", "- 1", "list"),
        ("yml", "false", "bool"),
        ("json", '"settings"', "str"),
        ("yaml", "0", "int"),
    ],
)
def test_config_from_file_rejects_non_mapping(tmp_path, suffix, content, data_type):
    path = tmp_path / f"settings.{suffix}"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=rf"settings\.{suffix}.*mapping.*{data_type}"):
        Config.from_file(path)


@pytest.mark.parametrize(("suffix", "content"), [("json", "null"), ("yaml", "")])
def test_config_from_file_uses_defaults_for_empty_settings(tmp_path, suffix, content):
    path = tmp_path / f"settings.{suffix}"
    path.write_text(content, encoding="utf-8")

    assert Config.from_file(path) == Config()


@pytest.mark.parametrize("file_format", ["json", "yaml"])
def test_config_file_round_trip(tmp_path, file_format):
    config = Config(random_seed=14, default_n_trials=5, output_dir=tmp_path / "output")
    path = tmp_path / f"settings.{file_format}"

    config.save(path, file_format)

    assert Config.from_file(path) == config


def test_config_from_file_preserves_field_validation(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"default_n_trials": 0}', encoding="utf-8")

    with pytest.raises(ValidationError, match="default_n_trials"):
        Config.from_file(path)


def test_config_from_file_rejects_unsupported_suffix(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported config file format"):
        Config.from_file(path)


def test_config_from_file_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="settings.json"):
        Config.from_file(tmp_path / "settings.json")
