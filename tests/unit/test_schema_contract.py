"""A：数据契约与防泄漏断言的正例/反例测试（合成数据）。"""

import pandas as pd
import pytest

from boss.data.schema import (
    FeaturesConfig,
    LeakageError,
    SchemaError,
    assert_columns_present,
    assert_entities_disjoint,
    assert_label_consistency,
    assert_no_banned_features,
    load_features_config,
    validate_frame,
    validate_model_features,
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


def _features_config() -> FeaturesConfig:
    return load_features_config(
        {
            "input_fields": [
                {
                    "name": "地区",
                    "dtype": "categorical",
                    "required": True,
                    "allowed": ["北京", "上海"],
                }
            ],
            "model_features": [
                {
                    "name": "city",
                    "source": "地区",
                    "dtype": "categorical",
                    "label": "城市",
                }
            ],
            "banned_features": [{"name": "薪酬", "reason": "标签来源"}],
            "slices": {"city_tier": {"source": "地区", "groups": {"一线": ["北京", "上海"]}}},
        }
    )


def test_no_banned_features_passes_for_clean_input() -> None:
    assert_no_banned_features(
        ["job_title", "city", "company_size"], ["薪酬", "平均", "最低", "最高"]
    )


@pytest.mark.parametrize("bad_name", ["average_salary", "最高", "monthly_income", "salary_text"])
def test_banned_feature_detected(bad_name: str) -> None:
    with pytest.raises(LeakageError, match="禁用列进输入") as excinfo:
        assert_no_banned_features(["job_title", bad_name], ["薪酬", "平均", "最低", "最高"])
    # 错误必须指出具体列名，方便定位
    assert excinfo.value.columns == [bad_name]
    assert excinfo.value.rule == "禁用列进输入"


def test_entities_disjoint_passes() -> None:
    assert_entities_disjoint(
        {"train": _frame("A"), "val": _frame("B"), "test": _frame("C")}, ENTITY_KEYS
    )


def test_entity_cross_split_detected() -> None:
    with pytest.raises(LeakageError, match="实体跨切分") as excinfo:
        assert_entities_disjoint({"train": _frame("A"), "val": _frame("A")}, ENTITY_KEYS)
    assert excinfo.value.rule == "实体跨切分"
    assert excinfo.value.columns == ENTITY_KEYS
    assert excinfo.value.rows == [("A", "后端", "北京")]


def test_label_consistency_passes() -> None:
    frame = pd.DataFrame({"monthly_salary": [14000.0, 15000.0, 20000.0], "high_salary": [0, 1, 1]})
    assert_label_consistency(frame, 15000)


def test_label_consistency_detects_manual_edit() -> None:
    frame = pd.DataFrame({"monthly_salary": [14000.0, 16000.0], "high_salary": [0, 0]})
    with pytest.raises(LeakageError, match="标签口径") as excinfo:
        assert_label_consistency(frame, 15000)
    assert excinfo.value.rule == "标签口径"
    assert excinfo.value.columns == ["high_salary", "monthly_salary"]
    assert excinfo.value.rows == [1]


@pytest.mark.parametrize("bad_label", [1.9, 0.9, -1, 2])
def test_label_consistency_rejects_non_binary_labels(bad_label: float) -> None:
    """1.9 不能被 astype("int8") 静默截断成 1 而放过去。"""
    frame = pd.DataFrame({"monthly_salary": [20000.0], "high_salary": [bad_label]})
    with pytest.raises(LeakageError, match="只能为 0/1"):
        assert_label_consistency(frame, 15000)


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


def test_features_config_rejects_typo_key() -> None:
    raw: dict[str, object] = {
        "input_fields": [],
        "model_features": [],
        "banned_features": [],
        "slices": {},
        "model_feature": [],
    }
    with pytest.raises(SchemaError, match="features.yaml"):
        load_features_config(raw)


def test_features_config_rejects_non_strict_bool() -> None:
    with pytest.raises(SchemaError, match="features.yaml"):
        load_features_config(
            {
                "input_fields": [{"name": "地区", "dtype": "string", "required": "yes"}],
                "model_features": [],
                "banned_features": [],
                "slices": {},
            }
        )


def test_features_config_rejects_unknown_model_source() -> None:
    with pytest.raises(SchemaError, match="source 必须来自 input_fields"):
        load_features_config(
            {
                "input_fields": [{"name": "地区", "dtype": "string"}],
                "model_features": [
                    {"name": "city", "source": "城市", "dtype": "string", "label": "城市"}
                ],
                "banned_features": [],
                "slices": {},
            }
        )


def test_features_config_rejects_slice_not_covering_allowed() -> None:
    with pytest.raises(SchemaError, match="未覆盖"):
        load_features_config(
            {
                "input_fields": [
                    {
                        "name": "地区",
                        "dtype": "categorical",
                        "allowed": ["北京", "上海"],
                    }
                ],
                "model_features": [],
                "banned_features": [],
                "slices": {"city_tier": {"source": "地区", "groups": {"一线": ["北京"]}}},
            }
        )


def test_validate_frame_passes_for_allowed_values() -> None:
    frame = pd.DataFrame({"地区": pd.Series(["北京", "上海"], dtype="string")})
    validate_frame(frame, _features_config())


def test_validate_frame_rejects_value_outside_allowed() -> None:
    frame = pd.DataFrame({"地区": pd.Series(["北京", "广州"], dtype="string")})
    with pytest.raises(SchemaError, match="允许集合外"):
        validate_frame(frame, _features_config())


def test_validate_frame_rejects_wrong_type_without_coercion() -> None:
    frame = pd.DataFrame({"地区": ["北京", 123]})
    before = frame.copy(deep=True)
    with pytest.raises(SchemaError, match="应为字符串"):
        validate_frame(frame, _features_config())
    # coerce=False：校验失败也不得修改原数据
    pd.testing.assert_frame_equal(frame, before)


def test_validate_frame_rejects_missing_required_column() -> None:
    with pytest.raises(SchemaError, match="缺少输入列"):
        validate_frame(pd.DataFrame({"其它": ["x"]}), _features_config())


def test_validate_model_features_requires_exact_names_and_order() -> None:
    config = _features_config()
    good = pd.DataFrame({"city": pd.Series(["北京"], dtype="string")})
    validate_model_features(good, config)

    with pytest.raises(SchemaError, match="与 features.yaml 不一致"):
        validate_model_features(pd.DataFrame({"city_name": ["北京"]}), config)
