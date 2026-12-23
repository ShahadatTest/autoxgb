import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


@pytest.mark.parametrize("days", [3, 20])
def test_extracts_text_dates_before_encoding_categories(tmp_path, days):
    dates = pd.date_range("2024-02-01", periods=days, freq="D")
    context = {
        "df": pd.DataFrame(
            {
                "date": [*dates.strftime("%Y-%m-%d"), "invalid"],
                "category": ["a", "b"] * (days // 2) + ["a"] * (1 + days % 2),
                "target": range(days + 1),
            }
        )
    }
    step = PipelineStep(
        id="f",
        name="Dates",
        step_type=StepType.FEATURE_ENGINEERING,
        config={"datetime_columns": ["date"], "target_column": "target"},
    )

    PipelineEngine(output_dir=tmp_path)._handle_feature_engineering(step, context)

    frame = context["df"]
    assert "date" not in frame and "category_b" in frame
    assert frame["date_year"].iloc[:-1].tolist() == [2024] * days
    assert frame["date_month"].iloc[:-1].tolist() == [2] * days
    assert frame["date_day"].iloc[:-1].tolist() == dates.day.tolist()
    assert frame["date_dayofweek"].iloc[:-1].tolist() == dates.dayofweek.tolist()
    assert pd.isna(frame["date_year"].iloc[-1])
