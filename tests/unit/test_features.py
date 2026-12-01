"""build_features 单测（合成数据，不读真实 data/）。"""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from boss.data.clean import COMPANY_TYPE_CATEGORIES
from boss.data.schema import SchemaError, assert_no_banned_features, load_features_config
from boss.features.build import MODEL_COLUMNS, build_features
from boss.features.names import readable_names

FEATURES_YAML = Path(__file__).resolve().parents[2] / "configs" / "features.yaml"


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "职位": ["高级后端架构师", "实习测试工程师", "Java开发", "急招后端"],
            "地区": ["北京", "成都", "杭州", "上海"],
            "公司类型": ["互联网", "企业服务", "计算机软件", "互联网"],
            "公司规模": ["1000-9999", "20-99", "500-999", "10000以上"],
            "工作经验": ["5-10年", "实习", "1-3年", "3-5年"],
            "学历要求": ["本科", "未知", "大专", "本科"],
            "技能要求": ["Java MySQL Redis", "功能测试", None, "Java"],
        }
    )


def test_build_features_columns_and_length() -> None:
    features = build_features(_frame())
    assert tuple(features.columns) == MODEL_COLUMNS
    assert len(features) == 4


def test_title_flags() -> None:
    features = build_features(_frame())
    assert features.loc[0, "is_senior"] == 1
    assert features.loc[0, "is_architect"] == 1
    assert features.loc[1, "is_intern"] == 1
    assert features.loc[2, "is_senior"] == 0
    assert features.loc[3, "is_urgent"] == 1


def test_counts_handle_missing_and_separators() -> None:
    features = build_features(_frame())
    assert features["skill_count"].tolist() == [3, 1, 0, 1]


def test_categorical_passthrough() -> None:
    features = build_features(_frame())
    assert features["city"].tolist() == ["北京", "成都", "杭州", "上海"]
    assert features["experience"].tolist() == ["5-10年", "实习", "1-3年", "3-5年"]


def test_build_features_is_deterministic() -> None:
    assert build_features(_frame()).equals(build_features(_frame()))


def test_features_yaml_is_single_source_of_model_columns() -> None:
    """features.yaml 的 model_features 必须与代码输出列、可读名逐列一致。"""
    raw = yaml.safe_load(FEATURES_YAML.read_text(encoding="utf-8"))
    config = load_features_config(raw)

    assert [spec.name for spec in config.model_features] == list(MODEL_COLUMNS)
    assert [spec.label for spec in config.model_features] == readable_names(MODEL_COLUMNS)


def test_input_value_constraints_match_cleaning_rules() -> None:
    """公司类型大类必须与清洗映射一致；技能词表必须已填充且剔除了纯数字。"""

    raw = yaml.safe_load(FEATURES_YAML.read_text(encoding="utf-8"))
    config = load_features_config(raw)
    fields = {field.name: field for field in config.input_fields}

    assert fields["公司类型"].allowed == list(COMPANY_TYPE_CATEGORIES)
    tokens = fields["技能要求"].allowed_tokens or []
    assert "Java" in tokens
    assert "Python" in tokens
    assert "Rust" in tokens
    assert "Kubernetes" in tokens
    assert "PyTorch" in tokens
    assert "211" not in tokens


def test_build_features_output_has_no_banned_columns() -> None:
    raw = yaml.safe_load(FEATURES_YAML.read_text(encoding="utf-8"))
    config = load_features_config(raw)
    features = build_features(_frame())

    assert_no_banned_features(
        [str(c) for c in features.columns],
        [spec.name for spec in config.banned_features],
    )


def test_build_features_reports_missing_source_column() -> None:
    frame = _frame().drop(columns=["技能要求"])
    with pytest.raises(SchemaError, match="缺少原始列"):
        build_features(frame)
