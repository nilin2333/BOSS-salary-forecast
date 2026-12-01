"""推理入口 predict 的输入校验与解释拼装。

用合成小数据造一个真实模型包（含背景数据），不读 ``data/``。覆盖三类：
1. 正常路径：预测值、决策、解释结构，且 ``expected_value + Σ贡献 == prediction``；
2. 不合规输入：缺列、未知列、禁用列、类型错、越界、空批量——每一条都指出字段名；
3. 边界：自由文本列可为空、没有背景数据的包不给解释（但预测照常）。
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import yaml

from boss.bundle import Bundle, load_bundle, save_bundle
from boss.config import (
    DEFAULT_BASE_CONFIG,
    DEFAULT_FEATURES_CONFIG,
    config_fingerprint,
    load_config,
    resolve_path,
)
from boss.data.schema import load_features_config
from boss.explain import sample_background
from boss.features.build import build_features
from boss.features.contract import load_features_contract
from boss.models import build_model
from boss.models.preprocess import FEATURE_ORDER
from boss.predict import PredictError, predict_many, predict_one

_CITIES = ["北京", "上海", "杭州", "成都", "昆明"]
_SIZES = ["0-20", "20-99", "100-499", "1000-9999"]
_EXPS = ["实习", "应届/1年内", "1-3年", "3-5年", "经验不限"]
_EDUS = ["大专", "本科", "硕士", "学历不限"]


def _raw_frame(n: int = 80, seed: int = 5) -> pd.DataFrame:
    """合成原始字段（中文列名，取值都在 features.yaml 的 allowed 里）。"""

    g = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "职位": g.choice(["Python开发", "高级算法工程师", "数据实习生", "架构师"], n),
            "地区": g.choice(_CITIES, n),
            "公司类型": g.choice(["互联网/软件", "金融"], n),
            "公司规模": g.choice(_SIZES, n),
            "工作经验": g.choice(_EXPS, n),
            "学历要求": g.choice(_EDUS, n),
            "技能要求": g.choice(["Python SQL", "Java", ""], n),
        }
    )


def _metadata() -> dict[str, Any]:
    return {
        "model_name": "ridge",
        "features": list(FEATURE_ORDER),
        "decision": {"rule": "point_estimate"},
        "contribution_unit": "cny_per_month",
        "primary_metric": "mae",
        "metrics": {
            "val_metrics": {"mae": 100.0, "rmse": 200.0, "r2": 0.4},
            "test_metrics": {"mae": 110.0, "rmse": 210.0, "r2": 0.3},
            "slices": {"city_tier": {"column": "city", "groups": {}}},
        },
        "config_fingerprint": config_fingerprint([DEFAULT_BASE_CONFIG, DEFAULT_FEATURES_CONFIG]),
        "data_fingerprint": "",
    }


def _fit(raw: pd.DataFrame) -> Any:
    features = build_features(raw)
    y = (
        13000.0
        + features["is_senior"].to_numpy() * 7000.0
        + features["skill_count"].to_numpy() * 350.0
        + np.random.default_rng(9).normal(0, 400, len(raw))
    )
    pipe = build_model("ridge", seed=42, params={"alpha": 1.0})
    return pipe.fit(features, y)


def _record() -> dict[str, Any]:
    return {
        "职位": "高级算法工程师",
        "地区": "北京",
        "公司类型": "互联网/软件",
        "公司规模": "100-499",
        "工作经验": "3-5年",
        "学历要求": "硕士",
        "技能要求": "Python SQL",
    }


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Bundle:
    raw = _raw_frame()
    pipe = _fit(raw)
    out = tmp_path_factory.mktemp("bundle") / "bundle-ridge"
    save_bundle(pipe, _metadata(), out, background=sample_background(build_features(raw), 20, 42))
    return load_bundle(out)


@pytest.fixture(scope="module")
def bare_bundle(tmp_path_factory: pytest.TempPathFactory) -> Bundle:
    """没有背景数据的包：预测照常，解释必须明确拒绝。"""

    out = tmp_path_factory.mktemp("bare") / "bundle-ridge"
    save_bundle(_fit(_raw_frame()), _metadata(), out)
    return load_bundle(out)


def test_predict_one_returns_prediction_decision_and_explanation(bundle: Bundle) -> None:
    result = predict_one(bundle, _record())

    assert set(result) == {"prediction", "decision", "explanation"}
    assert isinstance(result["prediction"], float)
    assert result["decision"]["rule"] == "point_estimate"
    explanation = result["explanation"]
    assert explanation["unit"] == "cny_per_month"
    assert [item["feature"] for item in explanation["contributions"]] == list(FEATURE_ORDER)
    assert all(item["readable"] for item in explanation["contributions"])


def test_explanation_adds_up_to_prediction(bundle: Bundle) -> None:
    cfg = load_config()
    result = predict_one(bundle, _record())
    explanation = result["explanation"]
    total = explanation["expected_value"] + sum(
        item["value"] for item in explanation["contributions"]
    )

    assert total == pytest.approx(result["prediction"], abs=cfg.explain.additivity_tolerance)


def test_explain_false_skips_explanation(bundle: Bundle) -> None:
    result = predict_one(bundle, _record(), explain=False)

    assert result["explanation"] is None
    assert isinstance(result["prediction"], float)


def test_missing_field_names_the_column(bundle: Bundle) -> None:
    record = _record()
    del record["地区"]

    with pytest.raises(PredictError) as excinfo:
        predict_one(bundle, record)

    error = excinfo.value
    assert error.code == "missing_field"
    assert error.field == "地区"
    assert "地区" in error.message


def test_unknown_field_is_rejected(bundle: Bundle) -> None:
    record = _record()
    record["备注"] = "内推"

    with pytest.raises(PredictError) as excinfo:
        predict_one(bundle, record)

    assert excinfo.value.code == "unknown_field"
    assert "备注" in excinfo.value.message


def test_banned_field_is_rejected_with_reason(bundle: Bundle) -> None:
    record = _record()
    record["最高"] = "20K"

    with pytest.raises(PredictError) as excinfo:
        predict_one(bundle, record)

    error = excinfo.value
    assert error.code == "banned_feature"
    assert error.field == "最高"
    assert "禁用" in error.message


def test_wrong_type_names_the_column(bundle: Bundle) -> None:
    record = _record()
    record["地区"] = 123  # 故意给错类型

    with pytest.raises(PredictError) as excinfo:
        predict_one(bundle, record)

    error = excinfo.value
    assert error.code == "type_error"
    assert error.field == "地区"


def test_out_of_range_value_is_rejected(bundle: Bundle) -> None:
    record = _record()
    record["地区"] = "火星"

    with pytest.raises(PredictError) as excinfo:
        predict_one(bundle, record)

    error = excinfo.value
    assert error.code == "out_of_range"
    assert "火星" in error.message


def test_company_type_out_of_allowed_is_rejected(bundle: Bundle) -> None:
    record = _record()
    record["公司类型"] = "1"

    with pytest.raises(PredictError) as excinfo:
        predict_one(bundle, record)

    error = excinfo.value
    assert error.code == "out_of_range"
    assert error.field == "公司类型"
    assert "互联网/软件" in error.message


def test_unknown_skill_token_is_rejected(bundle: Bundle) -> None:
    record = _record()
    record["技能要求"] = "Python 1"

    with pytest.raises(PredictError) as excinfo:
        predict_one(bundle, record)

    error = excinfo.value
    assert error.code == "out_of_range"
    assert error.field == "技能要求"
    assert "1" in error.message


def test_skill_token_matching_is_case_insensitive(bundle: Bundle) -> None:
    record = _record()
    record["技能要求"] = "python sql"

    assert isinstance(predict_one(bundle, record, explain=False)["prediction"], float)


def test_empty_value_for_categorical_field_is_rejected(bundle: Bundle) -> None:
    record = _record()
    record["地区"] = ""

    with pytest.raises(PredictError) as excinfo:
        predict_one(bundle, record)

    assert excinfo.value.code == "out_of_range"


def test_free_text_field_may_be_empty(bundle: Bundle) -> None:
    record = _record()
    record["技能要求"] = ""

    assert isinstance(predict_one(bundle, record, explain=False)["prediction"], float)


def test_predict_many_returns_one_result_per_record(bundle: Bundle) -> None:
    results = predict_many(bundle, [_record(), _record()])

    assert len(results) == 2
    assert all(item["explanation"] is None for item in results)
    assert all(isinstance(item["prediction"], float) for item in results)


def test_predict_many_rejects_empty_batch(bundle: Bundle) -> None:
    with pytest.raises(PredictError) as excinfo:
        predict_many(bundle, [])

    assert excinfo.value.code == "empty_batch"


def test_bundle_without_background_refuses_to_explain(bare_bundle: Bundle) -> None:
    with pytest.raises(PredictError) as excinfo:
        predict_one(bare_bundle, _record())

    assert excinfo.value.code == "explain_unavailable"
    # 不给解释时，同一个包仍然能预测
    assert isinstance(predict_one(bare_bundle, _record(), explain=False)["prediction"], float)


def test_input_contract_matches_training_schema() -> None:
    """推理侧的只读契约与 data/schema 加载器、FEATURE_ORDER 必须一致。"""

    contract = load_features_contract()
    raw = yaml.safe_load(resolve_path(str(DEFAULT_FEATURES_CONFIG)).read_text(encoding="utf-8"))
    schema = load_features_config(raw)

    assert contract.model_names == [feature.name for feature in schema.model_features]
    assert contract.model_names == list(FEATURE_ORDER)
    assert contract.input_names == [field.name for field in schema.input_fields]
    assert contract.banned_reasons == {
        banned.name: banned.reason for banned in schema.banned_features
    }


def test_record_must_be_a_mapping(bundle: Bundle) -> None:
    with pytest.raises(PredictError) as excinfo:
        predict_one(bundle, cast(Any, ["北京"]))  # 故意传错类型

    assert excinfo.value.code == "invalid_input"
