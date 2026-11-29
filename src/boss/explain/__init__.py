"""B：模型解释（任务 M6）。"""

from __future__ import annotations

from .background import sample_background
from .global_ import global_importance, permutation_importance_df, plot_beeswarm
from .local import CONTRIBUTION_UNIT, explain_one, verify_additivity

__all__ = [
    "CONTRIBUTION_UNIT",
    "explain_one",
    "global_importance",
    "permutation_importance_df",
    "plot_beeswarm",
    "sample_background",
    "verify_additivity",
]
