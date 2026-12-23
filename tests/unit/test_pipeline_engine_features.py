import numpy as np
import pandas as pd

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


def test_scale_features_skips_target_only_frame(tmp_path):
    frame = pd.DataFrame({"target": [1, 2, 3]})
    context = {"df": frame.copy()}
    step = PipelineStep(
        id="features",
        name="Scale features",
        step_type=StepType.FEATURE_ENGINEERING,
        config={"scale_features": True, "target_column": "target"},
    )

    PipelineEngine(output_dir=tmp_path)._handle_feature_engineering(step, context)

    pd.testing.assert_frame_equal(context["df"], frame)
    assert "scaler" not in context


def test_scale_features_scales_numeric_inputs_and_preserves_target(tmp_path):
    frame = pd.DataFrame({"value": [10.0, 20.0, 30.0], "target": [1, 2, 3]})
    context = {"df": frame.copy()}
    step = PipelineStep(
        id="features",
        name="Scale features",
        step_type=StepType.FEATURE_ENGINEERING,
        config={"scale_features": True, "target_column": "target"},
    )

    PipelineEngine(output_dir=tmp_path)._handle_feature_engineering(step, context)

    assert np.isclose(context["df"]["value"].mean(), 0.0)
    pd.testing.assert_series_equal(context["df"]["target"], frame["target"])
    assert "scaler" in context
