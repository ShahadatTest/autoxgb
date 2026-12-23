import numpy as np
import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


def preprocess(tmp_path, values, **config):
    context = {"df": pd.DataFrame({"value": values})}
    step = PipelineStep(id="p", name="Preprocess", step_type=StepType.PREPROCESS, config=config)
    PipelineEngine(output_dir=tmp_path)._handle_preprocess(step, context)
    return context["df"]["value"]


@pytest.mark.parametrize("values", [[1.0, 3.0], [1.0, np.nan, 3.0]])
def test_rejects_unknown_missing_strategy(tmp_path, values):
    with pytest.raises(ValueError, match="missing_strategy.*meen"):
        preprocess(tmp_path, values, missing_strategy="meen")


@pytest.mark.parametrize(("strategy", "expected"), [("mean", 5.0), ("median", 3.0), ("zero", 0.0)])
def test_existing_missing_strategies(tmp_path, strategy, expected):
    assert (
        preprocess(tmp_path, [1.0, 3.0, 11.0, np.nan], missing_strategy=strategy).iloc[-1]
        == expected
    )


def test_disabled_imputation_ignores_strategy(tmp_path):
    column = preprocess(tmp_path, [1.0, np.nan], missing_strategy="meen", handle_missing=False)
    assert pd.isna(column.iloc[-1])
