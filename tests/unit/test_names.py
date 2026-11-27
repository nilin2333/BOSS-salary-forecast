"""A：模型列可读名单测（与 build.MODEL_COLUMNS 对齐）。"""

import pytest

from boss.features.build import MODEL_COLUMNS
from boss.features.names import READABLE_NAMES, readable_name, readable_names


def test_readable_names_cover_all_model_columns() -> None:
    assert set(READABLE_NAMES) == set(MODEL_COLUMNS)


def test_readable_name_returns_chinese_label() -> None:
    assert readable_name("city") == "城市"
    assert readable_name("is_intern") == "是否实习岗"


def test_readable_name_rejects_unregistered_column() -> None:
    with pytest.raises(KeyError, match="未登记"):
        readable_name("salary")


def test_readable_names_keeps_input_order() -> None:
    assert readable_names(["city", "skill_count"]) == ["城市", "技能标签数量"]
