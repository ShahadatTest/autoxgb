import pytest
from pydantic import ValidationError

from autoxgb.utils.config import Config


def test_training_defaults():
    config = Config()

    assert config.default_n_trials == 100
    assert config.default_test_size == 0.2
    assert config.early_stopping_rounds == 50


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("default_n_trials", -3),
        ("default_n_trials", 0),
        ("default_test_size", 0),
        ("default_test_size", 1),
        ("default_test_size", 1.5),
        ("early_stopping_rounds", 0),
    ],
)
def test_rejects_out_of_range_training_defaults(field, value):
    with pytest.raises(ValidationError) as exc_info:
        Config(**{field: value})

    assert [error["loc"] for error in exc_info.value.errors()] == [(field,)]


def test_rejects_invalid_test_size_from_environment(monkeypatch):
    monkeypatch.setenv("AUTOXGB_DEFAULT_TEST_SIZE", "20")

    with pytest.raises(ValidationError, match="default_test_size"):
        Config()
