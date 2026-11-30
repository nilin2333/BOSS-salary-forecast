"""B：全局解释（任务 M6）。

- 按平均 |SHAP| 排序输出特征重要性（可读名）；
- 画 beeswarm 图存到 reports/shap/；
- 与置换重要性对照、差异原因由 train 写进 eval.md（这里只产出数据与图）。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无头环境（CI）出图，不弹窗
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from boss.features.names import readable_name  # noqa: E402

from .local import _raw_shap  # noqa: E402


def global_importance(
    model: Pipeline,
    background: pd.DataFrame,
    x: pd.DataFrame,
) -> pd.DataFrame:
    """平均 |SHAP| 排序，返回含 feature / readable / mean_abs_shap 的 DataFrame。"""

    _, values, names = _raw_shap(model, x, background)
    mean_abs = np.abs(values).mean(axis=0)
    frame = pd.DataFrame(
        {
            "feature": names,
            "readable": [readable_name(name) for name in names],
            "mean_abs_shap": mean_abs,
        }
    )
    return frame.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def permutation_importance_df(
    model: Pipeline,
    x: pd.DataFrame,
    y: np.ndarray | list[float],
    seed: int,
    n_repeats: int = 5,
) -> pd.DataFrame:
    """置换重要性（与 SHAP 对照用），按均值降序；scoring 为负 MAE，越大越好。

    ``n_repeats`` 由 base.yaml ``explain.permutation_repeats`` 传入，不在函数体里写死。
    """

    result = permutation_importance(
        model,
        x,
        np.asarray(y),
        n_repeats=int(n_repeats),
        random_state=seed,
        scoring="neg_mean_absolute_error",
    )
    names = list(x.columns)
    frame = pd.DataFrame(
        {
            "feature": names,
            "readable": [readable_name(name) for name in names],
            "permutation_mean": result.importances_mean,
        }
    )
    return frame.sort_values("permutation_mean", ascending=False).reset_index(drop=True)


def plot_beeswarm(
    model: Pipeline,
    background: pd.DataFrame,
    x: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """画 beeswarm 图；shap 原生接口失败时退化为平均|SHAP|条形图（仍产出图）。"""

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    _, values, names = _raw_shap(model, x, background)
    try:
        explanation = shap.Explanation(
            values=values,
            base_values=float(np.mean(model.predict(background))),
            data=x.to_numpy(),
            feature_names=names,
        )
        plt.figure(figsize=(8, 5))
        shap.plots.beeswarm(explanation, show=False)
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        plt.close()
        return out
    except Exception:
        plt.close("all")
        # 退化：平均 |SHAP| 横向条形图（用英文特征名，避免 CJK 字体依赖）
        mean_abs = np.abs(values).mean(axis=0)
        order = np.argsort(mean_abs)
        plt.figure(figsize=(8, 5))
        plt.barh(np.array(names)[order], mean_abs[order])
        plt.xlabel("mean |SHAP| (CNY/month)")
        plt.title("Global feature importance (mean |SHAP|)")
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        plt.close()
        return out
