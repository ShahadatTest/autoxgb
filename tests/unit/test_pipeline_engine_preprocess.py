import numpy as np
import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


@pytest.mark.parametrize("dtype", ["float32", "Float64", "Int32", "Int64"])
@pytest.mark.parametrize(
    ("strategy", "expected"), [("mean", 26.75), ("median", 3.0), ("zero", 0.0)]
)
def test_numeric_dtypes_use_the_requested_missing_strategy(tmp_path, dtype, strategy, expected):
    context = {"df": pd.DataFrame({"value": pd.Series([1, 2, 4, 100, np.nan], dtype=dtype)})}
    step = PipelineStep(
        id="p",
        name="Preprocess",
        step_type=StepType.PREPROCESS,
        config={"missing_strategy": strategy},
    )

    PipelineEngine(output_dir=tmp_path)._handle_preprocess(step, context)

    assert context["df"]["value"].iloc[-1] == expected
    assert context["df"]["value"].iloc[:-1].tolist() == [1, 2, 4, 100]


def test_nullable_boolean_is_filled_with_mode(tmp_path):
    context = {
        "df": pd.DataFrame({"value": pd.Series([True, True, False, pd.NA], dtype="boolean")})
    }
    step = PipelineStep(id="p", name="Preprocess", step_type=StepType.PREPROCESS)

    PipelineEngine(output_dir=tmp_path)._handle_preprocess(step, context)

    assert context["df"]["value"].tolist() == [True, True, False, True]
