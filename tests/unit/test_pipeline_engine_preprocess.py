import numpy as np
import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


@pytest.mark.parametrize("handle_missing", [True, False])
def test_missing_ratio_is_measured_before_imputation(tmp_path, handle_missing):
    context = {
        "df": pd.DataFrame(
            {
                "sparse": [1.0, np.nan, np.nan, np.nan],
                "exactly_half": [1.0, np.nan, 3.0, np.nan],
                "complete": [1.0, 2.0, 3.0, 4.0],
            }
        )
    }
    step = PipelineStep(
        id="p",
        name="Preprocess",
        step_type=StepType.PREPROCESS,
        config={"max_missing_ratio": 0.5, "handle_missing": handle_missing},
    )

    result = PipelineEngine(output_dir=tmp_path)._handle_preprocess(step, context)

    assert list(context["df"].columns) == ["exactly_half", "complete"]
    assert context["df"]["exactly_half"].isna().sum() == (0 if handle_missing else 2)
    assert result["columns_removed"] == 1
