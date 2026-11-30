"""C：模型包（任务 M7）。

对外的三个东西：``save_bundle``（训练末尾写包）、``load_bundle``（B/D 读包并核对）、
``BundleError``（任何不符都抛它，信息里指明文件名/字段/列名）。

契约见 ``docs/specs/bundle.md``；本包只依赖 ``features`` 与 ``config``，不 import 训练路径。
"""

from __future__ import annotations

from boss.bundle.load import Bundle, assert_dependencies, assert_features, load_bundle
from boss.bundle.metadata import (
    BACKGROUND_FILENAME,
    BUNDLE_SCHEMA_VERSION,
    METADATA_FILENAME,
    MODEL_FILENAME,
    REQUIRED_DEPENDENCIES,
    BackgroundInfo,
    BundleError,
    BundleMetadata,
    collect_dependencies,
)
from boss.bundle.save import save_bundle

__all__ = [
    "BACKGROUND_FILENAME",
    "BUNDLE_SCHEMA_VERSION",
    "METADATA_FILENAME",
    "MODEL_FILENAME",
    "REQUIRED_DEPENDENCIES",
    "BackgroundInfo",
    "Bundle",
    "BundleError",
    "BundleMetadata",
    "assert_dependencies",
    "assert_features",
    "collect_dependencies",
    "load_bundle",
    "save_bundle",
]
