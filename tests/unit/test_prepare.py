"""A：prepare 端到端集成测试（合成小数据，不读真实 data/）。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

import boss.data.prepare as prepare_module
from boss.data.prepare import prepare
from boss.data.schema import LeakageError

ENTITY_KEYS = ["公司名称", "职位", "地区"]
LABEL_FEATURES = [
    ("title_type", "职位", "categorical", "职位类型"),
    ("is_senior", "职位", "int", "是否高级/资深岗"),
    ("is_architect", "职位", "int", "是否架构岗"),
    ("is_intern", "职位", "int", "是否实习岗"),
    ("is_urgent", "职位", "int", "是否急招"),
    ("city", "地区", "categorical", "城市"),
    ("company_type", "公司类型", "categorical", "公司类型"),
    ("company_size", "公司规模", "categorical", "公司规模"),
    ("experience", "工作经验", "categorical", "工作经验"),
    ("education", "学历要求", "categorical", "学历要求"),
    ("skill_count", "技能要求", "int", "技能标签数量"),
    ("benefit_count", "福利", "int", "福利项数量"),
]


_SALARIES = (8000, 12000, 20000, 30000)


def _raw_frame(rows: int = 300) -> pd.DataFrame:
    records = []
    for i in range(rows):
        salary = _SALARIES[i % len(_SALARIES)]
        k = salary // 1000
        records.append(
            {
                "公司名称": f"公司{i}",
                "职位": "高级后端工程师" if salary >= 20000 else "后端工程师",
                "地区": "北京" if i % 2 == 0 else "上海",
                "公司类型": "互联网",
                "公司规模": "100-499",
                "福利": "五险一金，年终奖",
                "工作经验": "3-5年",
                "学历要求": "本科",
                "技能要求": "Java MySQL",
                "薪酬": f"{k}-{k}K",
                "最低": k,
                "最高": k,
                "source_sheet": "后端开发",
            }
        )
    return pd.DataFrame(records)


def _base_config(tmp_path: Path) -> dict[str, object]:
    return {
        "paths": {
            "raw_data": str(tmp_path / "raw.xlsx"),
            "processed_dir": str(tmp_path / "processed"),
            "manifest": str(tmp_path / "manifest.json"),
            "cleaning_log": str(tmp_path / "processed" / "cleaning_log.json"),
        },
        "label": {
            "name": "monthly_salary_max",
            "parse": "range_max",
            "valid_min_cny": 1000,
            "valid_max_cny": 200000,
            "annual_months": 12,
            "workdays_per_month": 21.75,
            "hours_per_day": 8,
        },
        "split": {
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "seed": 42,
            "entity_keys": ENTITY_KEYS,
            "stratify_bins": 5,
            "stratify_tolerance": 0.05,
            "max_attempts": 64,
            "min_rows_per_split": 5,
        },
        "clean": {"dedup_keep": "first"},
    }


def _features_config(*, leaky: bool = False) -> dict[str, object]:
    input_fields = [
        {"name": "职位", "dtype": "string", "required": True, "label": "职位名称"},
        {
            "name": "地区",
            "dtype": "categorical",
            "required": True,
            "label": "城市",
            "allowed": ["北京", "上海"],
        },
        {"name": "公司类型", "dtype": "categorical", "required": True},
        {
            "name": "公司规模",
            "dtype": "categorical",
            "required": True,
            "allowed": ["100-499"],
        },
        {
            "name": "工作经验",
            "dtype": "categorical",
            "required": True,
            "allowed": ["3-5年"],
        },
        {"name": "学历要求", "dtype": "categorical", "required": True, "allowed": ["本科"]},
        {"name": "技能要求", "dtype": "string", "required": True},
        {"name": "福利", "dtype": "string", "required": True},
    ]
    model_features = [
        {"name": name, "source": source, "dtype": dtype, "label": label}
        for name, source, dtype, label in LABEL_FEATURES
    ]
    if leaky:
        input_fields.append({"name": "平均", "dtype": "string", "required": False})
        model_features.append(
            {"name": "avg_keep", "source": "平均", "dtype": "string", "label": "平均"}
        )

    return {
        "input_fields": input_fields,
        "model_features": model_features,
        "banned_features": [
            {"name": "薪酬", "reason": "标签来源"},
            {"name": "平均", "reason": "标签派生"},
            {"name": "monthly_salary_max", "reason": "回归目标"},
        ],
        "slices": {
            "city_tier": {
                "source": "地区",
                "groups": {"一线": ["北京", "上海"]},
            },
            "experience_segment": {
                "source": "工作经验",
                "groups": {"3-5年": ["3-5年"]},
            },
        },
    }


def _write_configs(tmp_path: Path, *, leaky: bool = False) -> tuple[Path, Path]:
    base_path = tmp_path / "base.yaml"
    features_path = tmp_path / "features.yaml"
    base_path.write_text(
        yaml.safe_dump(_base_config(tmp_path), allow_unicode=True), encoding="utf-8"
    )
    features_path.write_text(
        yaml.safe_dump(_features_config(leaky=leaky), allow_unicode=True),
        encoding="utf-8",
    )
    return base_path, features_path


def _run_prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, leaky: bool = False
) -> dict[str, object]:
    raw = _raw_frame()
    monkeypatch.setattr(prepare_module, "read_raw_data", lambda _: raw)
    monkeypatch.setattr(prepare_module, "verify_raw_data", lambda _: "0" * 64)
    base_path, features_path = _write_configs(tmp_path, leaky=leaky)
    base_cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    features_cfg = yaml.safe_load(features_path.read_text(encoding="utf-8"))
    return prepare(
        base_cfg,
        features_cfg,
        base_config_path=base_path,
        features_config_path=features_path,
    )


def test_prepare_writes_splits_manifest_and_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _run_prepare(tmp_path, monkeypatch)

    for name in ("train", "val", "test"):
        assert (tmp_path / "processed" / f"{name}.parquet").exists()
        assert manifest["splits"][name]["rows"] > 0  # type: ignore[index]
        assert manifest["splits"][name]["target_mean"] > 0  # type: ignore[index]
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "processed" / "cleaning_log.json").exists()

    assert manifest["model_features"] == [name for name, *_ in LABEL_FEATURES]
    assert manifest["label"]["name"] == "monthly_salary_max"  # type: ignore[index]
    assert manifest["provenance"]["sha256"]  # type: ignore[index]
    assert [r["rule_id"] for r in manifest["cleaning"]["rules"]][-1] == "R10"  # type: ignore[index]

    # 切分文件里只有回归目标，没有二分类标签
    for name in ("train", "val", "test"):
        frame = pd.read_parquet(tmp_path / "processed" / f"{name}.parquet")
        assert "monthly_salary_max" in frame.columns
        assert "high_salary" not in frame.columns
        assert "__salary_bin__" not in frame.columns


def test_prepare_is_byte_identical_on_second_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_manifest = _run_prepare(tmp_path, monkeypatch)
    manifest_path = tmp_path / "manifest.json"
    first = manifest_path.read_bytes()

    second_manifest = _run_prepare(tmp_path, monkeypatch)
    assert manifest_path.read_bytes() == first
    for name in ("train", "val", "test"):
        assert (
            first_manifest["splits"][name]["target_mean"]  # type: ignore[index]
            == second_manifest["splits"][name]["target_mean"]  # type: ignore[index]
        )


def test_prepare_stops_before_writing_when_leakage_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(LeakageError, match="禁用列进输入"):
        _run_prepare(tmp_path, monkeypatch, leaky=True)

    assert not (tmp_path / "processed" / "train.parquet").exists()
    assert not (tmp_path / "manifest.json").exists()
