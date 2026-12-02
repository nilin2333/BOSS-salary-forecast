"""推理服务。

对外：``create_app`` 应用工厂、启动装载 ``load_startup_bundle``、统一错误契约。
服务只消费模型包与 ``predict_one``，不 import 训练路径。
"""

from __future__ import annotations

from boss.service.deps import LoadedModel, load_startup_bundle
from boss.service.errors import (
    BundleStartupError,
    BundleUnavailableError,
    InvalidInputError,
    ServiceError,
)
from boss.service.main import create_app

__all__ = [
    "BundleStartupError",
    "BundleUnavailableError",
    "InvalidInputError",
    "LoadedModel",
    "ServiceError",
    "create_app",
    "load_startup_bundle",
]
