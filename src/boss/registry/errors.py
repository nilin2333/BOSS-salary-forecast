"""D：注册表错误契约（registry.md「错误契约」）。

退出码由 ``exit_code`` 携带，CLI 只读取它，不在分支里写 0/1/2 的数字。
"""

from __future__ import annotations


class RegistryError(RuntimeError):
    """注册表相关错误的基类；默认退出码 2（配置/产物错误）。"""

    exit_code: int = 2


class VersionConflict(RegistryError):
    """版本已存在，或显式 ``--version`` 不大于当前最大版本。"""


class BundleIncomplete(RegistryError):
    """包缺文件、metadata 缺字段，或特征清单与 features.yaml 不一致。"""


class ReportMismatch(RegistryError):
    """reports/eval.json 缺失，或快照与包内指标不是同一次训练。"""


class GateInputError(RegistryError):
    """门禁输入缺失/损坏：缺基线行、缺主指标、指标方向未知或为 NaN。"""


class RegistryCorrupt(RegistryError):
    """aliases.json 非法，或别名指向不存在的版本。"""


class GateRejected(RegistryError):
    """三条门禁任一不过：别名不变，审计写 promote_rejected。"""

    exit_code = 1
