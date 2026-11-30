"""A：切分规则单测（合成数据，不读真实 data/）。"""

import numpy as np
import pandas as pd
import pytest

from boss.data.schema import SchemaError
from boss.data.split import SplitError, split_dataset

ENTITY_KEYS = ["公司名称", "职位", "地区"]


def _frame(n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "公司名称": [f"公司{i}" for i in range(n)],
            "职位": ["后端工程师"] * n,
            "地区": ["北京"] * n,
            "monthly_salary_max": rng.integers(5000, 30000, n).astype("float64"),
        }
    )
    # 分位桶只用于分层切分，不进入模型
    frame["__salary_bin__"] = pd.qcut(
        frame["monthly_salary_max"], q=5, duplicates="drop", labels=False
    ).astype(int)
    return frame


def _split(frame: pd.DataFrame, **overrides: object) -> dict[str, pd.DataFrame]:
    params: dict[str, object] = {
        "train_ratio": 0.70,
        "val_ratio": 0.15,
        "test_ratio": 0.15,
        "seed": 42,
        "entity_keys": ENTITY_KEYS,
        "stratify_col": "__salary_bin__",
        "target_col": "monthly_salary_max",
        "min_rows_per_split": 50,
        "stratify_tolerance": 0.02,
        "max_attempts": 64,
    }
    params.update(overrides)
    return split_dataset(frame, **params)  # type: ignore[arg-type]


def test_split_sizes_and_target_mean_tolerance() -> None:
    frame = _frame()
    splits = _split(frame)

    assert sum(len(part) for part in splits.values()) == len(frame)
    overall = float(frame["monthly_salary_max"].mean())
    for part in splits.values():
        mean = float(part["monthly_salary_max"].mean())
        assert abs(mean - overall) / overall <= 0.02
    assert all(len(part) > 0 for part in splits.values())


def test_split_is_deterministic() -> None:
    frame = _frame()
    first = _split(frame)
    second = _split(frame)
    for name in ("train", "val", "test"):
        assert first[name].equals(second[name])


def test_split_entities_are_disjoint() -> None:
    splits = _split(_frame())
    entity_sets = {
        name: set(map(tuple, part[ENTITY_KEYS].astype(str).to_numpy()))
        for name, part in splits.items()
    }
    assert not (entity_sets["train"] & entity_sets["val"])
    assert not (entity_sets["train"] & entity_sets["test"])
    assert not (entity_sets["val"] & entity_sets["test"])


def test_split_ratios_must_sum_to_one() -> None:
    with pytest.raises(SplitError, match="之和必须为 1"):
        _split(_frame(), test_ratio=0.30)


def test_split_rejects_too_few_rows() -> None:
    with pytest.raises(SplitError, match="不足以"):
        _split(_frame(60), min_rows_per_split=50)


def test_split_rejects_unknown_stratify_column() -> None:
    frame = _frame().drop(columns=["__salary_bin__"])
    with pytest.raises(SchemaError, match="stratify_by"):
        _split(frame)


def test_split_rejects_unknown_target_column() -> None:
    frame = _frame().drop(columns=["monthly_salary_max"])
    with pytest.raises(SchemaError, match="target_col"):
        _split(frame)
