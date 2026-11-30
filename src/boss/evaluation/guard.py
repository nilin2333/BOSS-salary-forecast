"""B：测试集一次性取用封条（任务 M5 / B6：测试集只评估一次）。

``run_train`` 在训练前用 ``seal_test_set`` 把测试集封起来，
``train_and_evaluate`` 通过 ``take_test_set_once`` 取用一次并复用到所有 active 模型；
任何第二次取用都会抛 ``GuardedTestSetError``，防止在测试集上反复挑模型或调参。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class GuardedTestSetError(RuntimeError):
    """测试集被重复取用；B6 要求测试集只参与最终评估一次。"""


@dataclass
class SealedTestSet:
    """封存的特征与标签；``take()`` 只成功一次。"""

    features: pd.DataFrame
    target: np.ndarray
    _taken: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.features, pd.DataFrame):
            raise TypeError(
                "SealedTestSet.features 必须是 pandas.DataFrame，"
                f"收到 {type(self.features).__name__}"
            )
        target = np.asarray(self.target)
        if target.ndim != 1:
            raise ValueError(f"SealedTestSet.target 必须是一维数组，实际 shape={target.shape}")
        if len(target) != len(self.features):
            raise ValueError(
                f"特征与标签行数不一致：features {len(self.features)} 行，target {len(target)} 行"
            )
        self.target = target

    @property
    def taken(self) -> bool:
        """是否已被取用；用于测试与日志，不提供「重置」。"""

        return self._taken

    def take(self) -> tuple[pd.DataFrame, np.ndarray]:
        """取用封存的测试集；第二次调用直接报错。"""

        if self._taken:
            raise GuardedTestSetError(
                "测试集已被取用一次；B6 要求测试集只评估一次，"
                "重复取用会让模型选择或调参污染最终评估"
            )
        self._taken = True
        return self.features, self.target


def seal_test_set(x: pd.DataFrame, y: np.ndarray) -> SealedTestSet:
    """把测试特征与标签封成一次性对象；训练结束前不允许重复消费。"""

    return SealedTestSet(x, np.asarray(y))


def take_test_set_once(
    x_test: pd.DataFrame | SealedTestSet,
    y_test: np.ndarray | None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """取用测试集：密封件只能取一次；普通 DataFrame 必须同时给标签。

    兼容两种调用：``take_test_set_once(sealed, None)``（生产路径）与
    ``take_test_set_once(x_test, y_test)``（单测里直接传普通 DataFrame）。
    """

    if isinstance(x_test, SealedTestSet):
        if y_test is not None:
            raise ValueError("x_test 已是密封测试集，不应再单独传 y_test")
        return x_test.take()

    if y_test is None:
        raise ValueError("传入普通 DataFrame 时必须同时提供 y_test，否则无法评估")
    target = np.asarray(y_test)
    if len(target) != len(x_test):
        raise ValueError(f"特征与标签行数不一致：x_test {len(x_test)} 行，y_test {len(target)} 行")
    return x_test, target
