"""Run records and the number registry, written to a temporary folder."""
import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.runlog import RunRecord

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tmp_outputs(tmp_path, monkeypatch):
    for key in ("tables", "figures", "numbers", "runs"):
        d = tmp_path / key
        d.mkdir()
        monkeypatch.setitem(config.PATHS, key, d)
    monkeypatch.setenv("P3_QUICK", "0")
    return tmp_path


def test_record_and_numbers_written(tmp_outputs):
    with RunRecord("90_demo", "demo") as run:
        run.param(sigma=0.2)
        run.seed_used("test", fund="VTI", n=10)
        run.save_table(pd.DataFrame({"a": [1, 2]}), "demo_table")
        run.number("VTI.demo.Pstar", 3.4567, se=0.01, unit="USD", desc="demo")
    rec = json.loads((tmp_outputs / "runs" / "90_demo_run.json").read_text())
    assert rec["status"] == "ok"
    assert rec["params"] == {"sigma": 0.2}
    assert rec["seeds"][0]["seed"] == config.CFG["seeds"]["test"]
    nums = pd.read_csv(tmp_outputs / "numbers" / "90_demo.csv")
    assert nums.loc[0, "key"] == "VTI.demo.Pstar"
    assert math.isclose(nums.loc[0, "value"], 3.4567)


def test_failed_run_writes_no_numbers(tmp_outputs):
    with pytest.raises(ZeroDivisionError):
        with RunRecord("91_fail") as run:
            run.number("x", 1.0)
            1 / 0
    rec = json.loads((tmp_outputs / "runs" / "91_fail_run.json").read_text())
    assert rec["status"].startswith("failed")
    assert not (tmp_outputs / "numbers" / "91_fail.csv").exists()


def test_number_rejects_nan_and_duplicates(tmp_outputs):
    with RunRecord("92_bad") as run:
        with pytest.raises(ValueError):
            run.number("x", float("nan"))
        run.number("y", 1.0)
        with pytest.raises(ValueError):
            run.number("y", 2.0)


def _collector():
    spec = importlib.util.spec_from_file_location("collect", ROOT / "scripts" / "99_collect_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_collector_rejects_duplicate_keys(tmp_outputs):
    for name in ("93_a", "94_b"):
        with RunRecord(name) as run:
            run.number("same.key", 1.0)
    with pytest.raises(RuntimeError, match="more than one script"):
        _collector().load_registry(quick=False)


def test_collector_rejects_failed_runs(tmp_outputs):
    with RunRecord("95_ok") as run:
        run.number("k", 1.0)
    rec = tmp_outputs / "runs" / "95_ok_run.json"
    data = json.loads(rec.read_text())
    data["status"] = "failed: test"
    rec.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="did not finish"):
        _collector().load_registry(quick=False)
