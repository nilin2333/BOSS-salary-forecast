"""B：模型包。导入本包即触发各模型文件的 ``@register`` 登记。

插件发现策略（B13「加模型只加一个文件」）：
- 允许文件在任意时机 ``import boss.models``，登记不会丢；
- 本包首次导入时扫描同目录下所有非下划线开头的 ``.py`` 并导入，
  于是新增 ``src/boss/models/my_model.py`` 会被自动登记，调用方无需改一行。
"""

from __future__ import annotations

import importlib
import pkgutil

from .registry import available_models, build_model, get_model, model_kind  # noqa: F401

_LOADED = False


def _discover() -> None:
    """导入同目录下所有模型模块，让它们的 ``@register`` 生效（幂等）。"""

    global _LOADED
    if _LOADED:
        return
    for module in pkgutil.iter_modules(__path__):
        if module.name.startswith("_") or module.name == "registry":
            continue
        importlib.import_module(f"{__name__}.{module.name}")
    _LOADED = True


_discover()

__all__ = [
    "available_models",
    "build_model",
    "get_model",
    "model_kind",
]
