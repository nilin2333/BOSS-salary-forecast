"""B：SHAP 背景数据采样（任务 M6）。

背景数据只能来自训练集（不碰测试集），随机采样固定份数（base.yaml
explain.background_samples）、固定种子 → 解释结果可复现，份数写进报告。

默认按目标分位桶分层采样（桶数取自 base.yaml explain.background_stratify_bins，
不写死在函数里）：薪资分布是长尾的，纯随机采样容易让高薪样本缺席，
背景均值随之漂移，SHAP 的 expected_value 也会偏。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sample_background(
    x: pd.DataFrame,
    n_samples: int = 200,
    seed: int = 42,
    y: np.ndarray | pd.Series | list[float] | None = None,
    stratify_bins: int = 5,
) -> pd.DataFrame:
    """从训练集分层采样 n_samples 行作为 SHAP 背景；不足则全量返回。

    位置参数前三位保持 ``(x, n_samples, seed)``，与既有调用方（bundle / predict /
    cli）兼容；``y`` 以关键字传入时才启用按目标分位桶的分层采样。
    ``y`` 不给则退化为等间隔行采样（比纯随机更能覆盖全表）。
    """

    if n_samples <= 0:
        raise ValueError(f"background_samples 必须为正数，收到 {n_samples}")

    if len(x) <= n_samples:
        return x.copy().reset_index(drop=True)

    if y is None:
        positions = np.linspace(0, len(x) - 1, int(n_samples))
        return x.iloc[np.round(positions).astype(int)].reset_index(drop=True)

    target = np.asarray(y, dtype=float).ravel()
    if target.shape[0] != len(x):
        raise ValueError(f"背景采样：x 有 {len(x)} 行，y 有 {len(target)} 行，长度必须一致")

    bins = max(1, int(stratify_bins))
    try:
        quantile_labels = pd.qcut(target, q=bins, labels=False, duplicates="drop")
    except ValueError:
        quantile_labels = np.zeros(len(target), dtype=int)

    frame = x.reset_index(drop=True).copy()
    frame["__bg_bin__"] = quantile_labels
    n_bins = int(frame["__bg_bin__"].nunique())
    per_bin = max(1, int(n_samples) // max(1, n_bins))

    picks: list[int] = []
    for _bin_value, group in frame.groupby("__bg_bin__", sort=True):
        take = min(per_bin, len(group))
        picks.extend(group.sample(n=take, random_state=seed).index.tolist())

    sampled = frame.loc[picks].drop(columns="__bg_bin__")
    if len(sampled) > n_samples:
        sampled = sampled.sample(n=int(n_samples), random_state=seed)
    return sampled.reset_index(drop=True)
