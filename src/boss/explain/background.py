"""B：SHAP 背景数据采样（任务 M6）。

背景数据只能来自训练集（不碰测试集），随机采样固定份数（base.yaml
explain.background_samples）、固定种子 → 解释结果可复现，份数写进报告。
"""

from __future__ import annotations

import pandas as pd


def sample_background(
    x_train: pd.DataFrame,
    n_samples: int,
    seed: int,
) -> pd.DataFrame:
    """从训练集随机采样 n_samples 行作为 SHAP 背景；不足则全量返回。"""

    if len(x_train) <= n_samples:
        return x_train.copy().reset_index(drop=True)
    return x_train.sample(n=int(n_samples), random_state=seed).reset_index(drop=True)
