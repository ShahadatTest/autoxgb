import warnings

import numpy as np
import pandas as pd

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


def test_imputation_preserves_caller_frame_without_chained_assignment(tmp_path):
    source = pd.DataFrame({"value": [1.0, np.nan, 3.0], "category": ["a", None, "a"]})
    original = source.copy()
    context = {"data": source}
    load = PipelineStep(id="load", name="Load", step_type=StepType.LOAD_DATA)
    prep = PipelineStep(id="prep", name="Preprocess", step_type=StepType.PREPROCESS)
    engine = PipelineEngine(output_dir=tmp_path)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        engine._handle_load_data(load, context)
        engine._handle_preprocess(prep, context)

    pd.testing.assert_frame_equal(context["data"], original)
    assert context["df"]["value"].tolist() == [1.0, 2.0, 3.0]
    assert context["df"]["category"].tolist() == ["a", "a", "a"]
