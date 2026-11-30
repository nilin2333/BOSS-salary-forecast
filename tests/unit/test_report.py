"""B（M5 / X1）：评估报告生成 —— 三份文件齐全 + 连跑两次逐位一致。

确定性是 graded 硬指标：报告无时间戳、键排序、浮点定长 → 同配置重跑内容不变。
用合成的 report 字典，不读真实数据。口径为回归：预测月薪（元/月），
主指标 MAE，辅 RMSE + R²。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from boss.config import load_config
from boss.evaluation.report import _round_floats, write_reports


def _write(report: dict[str, object], tmp_path: Path) -> dict[str, Path]:
    return write_reports(report, tmp_path, load_config())


def _metrics(mae: float, rmse: float, r2: float) -> dict[str, float]:
    return {"mae": mae, "rmse": rmse, "r2": r2}


def _make_report() -> dict[str, object]:
    metrics_dummy = _metrics(3254.7, 5120.4, 0.0)
    metrics_model = _metrics(396.5, 612.8, 0.91)
    return {
        "config_fingerprint": "c" * 64,
        "data_fingerprint": "d" * 64,
        "primary_metric": "mae",
        "secondary_metrics": ["rmse", "r2"],
        "decision_rule": "point_estimate",
        "baseline_model": "dummy",
        "production_model": "ridge",
        "production_selection": "自动选择：验证集 mae 最小者（ridge = 380.1）",
        "dataset": {
            "label": "monthly_salary_max",
            "train": {"rows": 700, "target_mean": 18200.5, "target_median": 16500.0},
            "val": {"rows": 150, "target_mean": 18100.2, "target_median": 16400.0},
            "test": {"rows": 150, "target_mean": 18300.9, "target_median": 16600.0},
        },
        "models": {
            "dummy": {
                "val_metrics": metrics_dummy,
                "test_metrics": metrics_dummy,
                "decision": {"rule": "point_estimate"},
                "slices": {},
            },
            "ridge": {
                "val_metrics": _metrics(380.1, 590.0, 0.92),
                "test_metrics": metrics_model,
                "decision": {"rule": "point_estimate"},
                "is_production": True,
                "kind": "线性",
                "slices": {
                    "city_tier": {
                        "column": "city",
                        "groups": {
                            "一线": {"rows": 80, "target_mean": 24000.0, "mae": 410.2},
                            "二线": {"rows": 40, "target_mean": 15000.0, "mae": 350.8},
                        },
                    }
                },
            },
        },
    }


def test_write_reports_creates_three_files(tmp_path: Path) -> None:
    paths = _write(_make_report(), tmp_path)
    for key in ("eval_json", "eval_md", "compare_md"):
        assert paths[key].exists()
        assert paths[key].stat().st_size > 0


def test_eval_json_keys_sorted_and_parses(tmp_path: Path) -> None:
    paths = _write(_make_report(), tmp_path)
    data = json.loads(paths["eval_json"].read_text(encoding="utf-8"))
    assert list(data.keys()) == sorted(data.keys())
    assert data["baseline_model"] == "dummy"
    assert data["primary_metric"] == "mae"
    assert data["production_model"] == "ridge"
    assert set(data["models"]) == {"dummy", "ridge"}


def test_reports_are_deterministic(tmp_path: Path) -> None:
    """删掉报告再跑一次，三份文件逐位一致（无时间戳 / 浮点定长 / 键排序）。"""

    report = _make_report()
    paths = _write(report, tmp_path)
    before = {key: path.read_bytes() for key, path in paths.items()}

    paths = _write(report, tmp_path)
    after = {key: path.read_bytes() for key, path in paths.items()}

    assert before == after


def test_md_mentions_baseline_and_slices(tmp_path: Path) -> None:
    paths = _write(_make_report(), tmp_path)
    md = paths["eval_md"].read_text(encoding="utf-8")
    assert "dummy" in md and "ridge" in md
    assert "city_tier" in md and "一线" in md
    assert "生产模型" in md
    compare = paths["compare_md"].read_text(encoding="utf-8")
    assert "多模型对比" in compare
    assert "验证 MAE" in compare


def test_round_floats_nan_becomes_null_and_precision_locked() -> None:
    out = _round_floats({"a": math.nan, "b": 0.123456789, "c": [1.0, 2.5]}, 6)
    assert out["a"] is None
    assert out["b"] == 0.123457  # 固定 6 位 → 序列化后逐位一致
    assert out["c"] == [1.0, 2.5]
