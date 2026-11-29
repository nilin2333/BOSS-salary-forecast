"""B：SHAP 背景数据采样（任务 M6）。

背景数据只能来自训练集（不碰测试集），按标签分层采样，份数固定（base.yaml
explain.background_samples）、种子固定 → 解释结果可复现，份数写进报告。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def sample_background(
    x_train: pd.DataFrame,
    y_train: np.ndarray | list[int],
    n_samples: int,
    seed: int,
) -> pd.DataFrame:
    """从训练集分层采样 n_samples 行作为 SHAP 背景；不足则全量返回。"""

    if len(x_train) <= n_samples:
        return x_train.copy().reset_index(drop=True)
    try:
        _, background = train_test_split(
            x_train,
            test_size=int(n_samples),
            stratify=np.asarray(y_train),
            random_state=seed,
        )
    except ValueError:
        # 某类样本太少无法分层时，退化为随机采样（仍固定种子）
        background = x_train.sample(n=int(n_samples), random_state=seed)
    return background.reset_index(drop=True)
