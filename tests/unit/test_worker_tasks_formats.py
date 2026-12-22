import pandas as pd
import pytest

from autoxgb.workers.tasks import _read_table, _write_table, analyze_dataset_task


def test_analyze_dataset_accepts_uppercase_csv(tmp_path):
    path = tmp_path / "DATA.CSV"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(path, index=False)

    result = analyze_dataset_task(1, str(path))

    assert result["analysis"]["n_rows"] == 2


def test_read_table_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "data.txt"

    with pytest.raises(ValueError, match="Unsupported file format: .*data[.]txt"):
        _read_table(str(path))


def test_write_table_accepts_uppercase_csv(tmp_path):
    path = tmp_path / "OUT.CSV"
    data = pd.DataFrame({"prediction": [1, 2]})

    _write_table(data, str(path))

    pd.testing.assert_frame_equal(pd.read_csv(path), data)


def test_read_and_write_table_accept_mixed_case_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "data.Parquet"
    data = pd.DataFrame({"prediction": [1, 2]})

    _write_table(data, str(path))

    pd.testing.assert_frame_equal(pd.read_parquet(path), data)
    pd.testing.assert_frame_equal(_read_table(str(path)), data)
