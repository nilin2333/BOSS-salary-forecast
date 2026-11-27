"""A：数据契约与防泄漏断言的正例/反例测试（合成数据）。"""

import pandas as pd
import pytest

from boss.data.schema import (
    LeakageError,
    SchemaError,
    assert_columns_present,
    assert_entities_disjoint,
    assert_label_consistency,
    assert_no_banned_features,
    load_features_config,
    validate_frame,
)

ENTITY_KEYS = ["公司名称", "职位", "地区"]


def _frame(company: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "公司名称": [company],
            "职位": ["后端"],
            "地区": ["北京"],
            "monthly_salary": [20000.0],
            "high_salary": [1],
        }
    )


def test_no_banned_features_passes_for_clean_input() -> None:
    assert_no_banned_features(
        ["job_title", "city", "company_size"], ["薪酬", "平均", "最低", "最高"]
    )


@pytest.mark.parametrize(
    "bad_name", ["average_salary", "最高", "monthly_income", "salary_text"]
)
def test_banned_feature_detected(bad_name: str) -> None:
    with pytest.raises(LeakageError, match="禁用列进输入"):
        assert_no_banned_features(
            ["job_title", bad_name], ["薪酬", "平均", "最低", "最高"]
        )


def test_entities_disjoint_passes() -> None:
    assert_entities_disjoint(
        {"train": _frame("A"), "val": _frame("B"), "test": _frame("C")}, ENTITY_KEYS
    )


def test_entity_cross_split_detected() -> None:
    with pytest.raises(LeakageError, match="实体跨切分") as excinfo:
        assert_entities_disjoint(
            {"train": _frame("A"), "val": _frame("A")}, ENTITY_KEYS
        )
    assert excinfo.value.rule == "实体跨切分"


def test_label_consistency_passes() -> None:
    frame = pd.DataFrame(
        {"monthly_salary": [14000.0, 15000.0, 20000.0], "high_salary": [0, 1, 1]}
    )
    assert_label_consistency(frame, 15000)


def test_label_consistency_detects_manual_edit() -> None:
    frame = pd.DataFrame({"monthly_salary": [14000.0, 16000.0], "high_salary": [0, 0]})
    with pytest.raises(LeakageError, match="标签口径") as excinfo:
        assert_label_consistency(frame, 15000)
    assert excinfo.value.rule == "标签口径"


def test_label_consistency_rejects_missing_salary() -> None:
    frame = pd.DataFrame({"monthly_salary": [None], "high_salary": [0]})
    with pytest.raises(LeakageError, match="缺失月薪"):
        assert_label_consistency(frame, 15000)


def test_columns_present_reports_missing_names() -> None:
    with pytest.raises(SchemaError, match="缺少列"):
        assert_columns_present(pd.DataFrame({"a": [1]}), ["a", "b"], what="测试")


# ---------------------------------------------------------------------------
# A9：features.yaml 的 pydantic schema 与 DataFrame 契约
# ---------------------------------------------------------------------------


def _features_config():
    return load_features_config(
        {
            "model_features": [
                {
                    "name": "city",
                    "source": "地区",
                    "dtype": "categorical",
                    "required": True,
                    "allowed": ["北京", "上海"],
                }
            ],
            "banned_features": [{"name": "薪酬", "reason": "标签来源"}],
            "slices": {"city_tier": {"source": "地区", "groups": {"一线": ["北京"]}}},
        }
    )


def test_features_config_rejects_typo_key() -> None:
    raw = {
        "model_features": [],
        "banned_features": [],
        "slices": {},
        "model_feature": [],
    }
    with pytest.raises(SchemaError, match="features.yaml"):
        load_features_config(raw)


def test_validate_frame_passes_for_allowed_values() -> None:
    frame = pd.DataFrame({"地区": pd.Series(["北京", "上海"], dtype="string")})
    validate_frame(frame, _features_config())


def test_validate_frame_rejects_value_outside_allowed() -> None:
    frame = pd.DataFrame({"地区": pd.Series(["北京", "广州"], dtype="string")})
    with pytest.raises(SchemaError, match="允许集合外"):
        validate_frame(frame, _features_config())


def test_validate_frame_rejects_wrong_type_without_coercion() -> None:
    frame = pd.DataFrame({"地区": ["北京", 123]})
    with pytest.raises(SchemaError, match="应为字符串"):
        validate_frame(frame, _features_config())


def test_validate_frame_rejects_missing_required_column() -> None:
    with pytest.raises(SchemaError, match="缺少特征列"):
        validate_frame(pd.DataFrame({"其它": ["x"]}), _features_config())
