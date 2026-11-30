"""A：数据契约与防泄漏断言的正例/反例测试（合成数据）。"""

import pandas as pd
import pytest

from boss.data.schema import (
    FeaturesConfig,
    LeakageError,
    SchemaError,
    assert_columns_present,
    assert_entities_disjoint,
    assert_no_banned_features,
    assert_target_consistency,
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
            "monthly_salary_max": [20000.0],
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


def test_target_consistency_passes_for_valid_salary() -> None:
    frame = pd.DataFrame({"monthly_salary_max": [1000.0, 8000.0, 20000.0, 200000.0]})
    assert_target_consistency(frame, "monthly_salary_max", min_cny=1000, max_cny=200000)


def test_target_consistency_detects_missing_column() -> None:
    with pytest.raises(SchemaError, match="缺少列"):
        assert_target_consistency(
            pd.DataFrame({"salary": [1.0]}), "monthly_salary_max", min_cny=1000, max_cny=200000
        )


def test_target_consistency_detects_string_column() -> None:
    frame = pd.DataFrame({"monthly_salary_max": ["20000", "9000"]})
    with pytest.raises(LeakageError, match="数值列") as excinfo:
        assert_target_consistency(frame, "monthly_salary_max", min_cny=1000, max_cny=200000)
    assert excinfo.value.rule == "目标口径"


@pytest.mark.parametrize(
    "values",
    [
        [15000.0, None],
        [15000.0, float("nan")],
        [15000.0, 999.0],
        [15000.0, 200001.0],
    ],
)
def test_target_consistency_rejects_invalid_values(values: list[float | None]) -> None:
    frame = pd.DataFrame({"monthly_salary_max": values})
    with pytest.raises(LeakageError, match="目标口径") as excinfo:
        assert_target_consistency(frame, "monthly_salary_max", min_cny=1000, max_cny=200000)
    assert excinfo.value.rule == "目标口径"
    assert excinfo.value.columns == ["monthly_salary_max"]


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
