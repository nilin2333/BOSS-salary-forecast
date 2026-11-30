"""A：数据切分（任务 M4，口径见 docs/design.md 3.3 与 docs/adr/0001-split.md）。

数据没有时间字段，因此按「目标分位桶」分层随机切分 70/15/15；
分位桶只用于切分，不进入模型、不作为预测输出。
切分后校验：每份行数下限、目标均值容差、实体不跨切分。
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
    stratify_col: str,
    target_col: str,
    min_rows_per_split: int,
    stratify_tolerance: float,
    max_attempts: int,
) -> dict[str, pd.DataFrame]:
    """按比例切分；按 stratify_col 分层，用 target_col 的均值检查分布偏差。

    随机抽样可能偶发地让某份均值偏离整体超过容差；此时按 ``seed + offset``
    顺序重试（次数由 ``split.max_attempts`` 控制），选出第一组满足容差的切分。
    同一份数据 + 同一份配置仍得到逐位一致的切分。

    返回 {"train": df, "val": df, "test": df}，索引已重置。
    """
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    for name, ratio in ratios.items():
        if not 0 < ratio < 1:
            raise SplitError(f"split.{name}_ratio 必须在 (0, 1) 内，收到 {ratio}")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise SplitError(f"三个切分比例之和必须为 1，当前为 {total}")

    if stratify_col not in df.columns:
        raise SchemaError(f"stratify_by 指定的列不存在：{stratify_col}")

    if target_col not in df.columns:
        raise SchemaError(f"target_col 指定的列不存在：{target_col}")

    if len(df) < 3 * min_rows_per_split:
        raise SplitError(f"总行数 {len(df)} 不足以让每份至少 {min_rows_per_split} 行")

    strat = df[stratify_col].to_numpy()
    overall_mean = float(df[target_col].astype("float64").mean())

    last_error: str | None = None
    for offset in range(int(max_attempts)):
        candidate_seed = seed + offset
        splits = _split_once(
            df,
            strat,
            ratios=ratios,
            seed=candidate_seed,
            min_rows_per_split=min_rows_per_split,
        )
        gaps: dict[str, float] = {}
        for name, frame in splits.items():
            if len(frame) < min_rows_per_split:
                raise SplitError(f"{name} 只有 {len(frame)} 行，低于下限 {min_rows_per_split}")
            mean = float(frame[target_col].astype("float64").mean())
            gaps[name] = abs(mean - overall_mean) / overall_mean if overall_mean else 0.0
        if all(gap <= stratify_tolerance for gap in gaps.values()):
            assert_entities_disjoint(splits, entity_keys)
            return splits
        name, gap = max(gaps.items(), key=lambda item: item[1])
        mean = float(splits[name][target_col].astype("float64").mean())
        last_error = (
            f"{name} 平均月薪上限 {mean:.0f} 与整体 {overall_mean:.0f} "
            f"相差 {gap:.2%}，超过容差 {stratify_tolerance:.2%}"
        )

    raise SplitError(last_error or "无法生成满足容差的切分")


def _split_once(
    df: pd.DataFrame,
    strat: np.ndarray,
    *,
    ratios: dict[str, float],
    seed: int,
    min_rows_per_split: int,
) -> dict[str, pd.DataFrame]:
    """按给定种子做一次两层分层抽样（train / val+test → val / test）。"""

    indices = np.arange(len(df))
    heldout_ratio = ratios["val"] + ratios["test"]
    train_idx, held_idx = train_test_split(
        indices,
        test_size=heldout_ratio,
        random_state=seed,
        shuffle=True,
        stratify=strat,
    )
    val_idx, test_idx = train_test_split(
        held_idx,
        test_size=ratios["test"] / heldout_ratio,
        random_state=seed,
        shuffle=True,
        stratify=strat[held_idx],
    )
    return {
        "train": df.iloc[np.sort(train_idx)].reset_index(drop=True),
        "val": df.iloc[np.sort(val_idx)].reset_index(drop=True),
        "test": df.iloc[np.sort(test_idx)].reset_index(drop=True),
    }
