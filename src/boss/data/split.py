"""A：数据切分（任务 M4，口径见 docs/design.md 3.3 与 docs/adr/0001-split.md）。

数据没有时间字段，因此按标签分层随机切分 70/15/15；
切分后校验：每份行数下限、分层容差、实体不跨切分。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from boss.data.schema import SchemaError, assert_entities_disjoint

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


class SplitError(RuntimeError):
    """切分结果不满足约束（行数不足、分层偏差过大等）。"""


def split_dataset(
    df: pd.DataFrame,
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    entity_keys: Sequence[str],
    stratify_col: str | None = None,
    min_rows_per_split: int = 1,
    stratify_tolerance: float = 0.02,
) -> dict[str, pd.DataFrame]:
    """按比例切分；若给 stratify_col 则按该列分层。

    返回 {"train": df, "val": df, "test": df}，索引已重置。
    """
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    for name, ratio in ratios.items():
        if not 0 < ratio < 1:
            raise SplitError(f"split.{name}_ratio 必须在 (0, 1) 内，收到 {ratio}")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise SplitError(f"三个切分比例之和必须为 1，当前为 {total}")

    if stratify_col is not None and stratify_col not in df.columns:
        raise SchemaError(f"stratify_by 指定的列不存在：{stratify_col}")

    if len(df) < 3 * min_rows_per_split:
        raise SplitError(f"总行数 {len(df)} 不足以让每份至少 {min_rows_per_split} 行")

    strat = df[stratify_col].to_numpy() if stratify_col is not None else None
    indices = np.arange(len(df))

    heldout_ratio = val_ratio + test_ratio
    train_idx, held_idx = train_test_split(
        indices,
        test_size=heldout_ratio,
        random_state=seed,
        shuffle=True,
        stratify=strat,
    )
    held_strat = strat[held_idx] if strat is not None else None
    val_idx, test_idx = train_test_split(
        held_idx,
        test_size=test_ratio / heldout_ratio,
        random_state=seed,
        shuffle=True,
        stratify=held_strat,
    )

    splits = {
        "train": df.iloc[np.sort(train_idx)].reset_index(drop=True),
        "val": df.iloc[np.sort(val_idx)].reset_index(drop=True),
        "test": df.iloc[np.sort(test_idx)].reset_index(drop=True),
    }

    overall_rate = float(df[stratify_col].mean()) if stratify_col is not None else None
    for name, frame in splits.items():
        if len(frame) < min_rows_per_split:
            raise SplitError(
                f"{name} 只有 {len(frame)} 行，低于下限 {min_rows_per_split}"
            )
        if overall_rate is not None:
            rate = float(frame[stratify_col].mean())
            if abs(rate - overall_rate) > stratify_tolerance:
                raise SplitError(
                    f"{name} 正例率 {rate:.4f} 与整体 {overall_rate:.4f} 相差超过容差 {stratify_tolerance}"
                )

    assert_entities_disjoint(splits, entity_keys)
    return splits
