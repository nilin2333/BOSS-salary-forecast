"""A：prepare 子命令编排（任务 M4 / A8）。

一条命令：校验原始 xlsx → 清洗（R1–R9）→ 防泄漏/字段契约断言 → 分层切分 → 写 parquet + manifest。
口径数字全部来自 configs/，本模块不写死阈值、比例、种子。

命令行只允许覆盖配置文件路径（结构.md 第 5 节约定）。
configs/base.yaml 由 B 维护；缺键时明确报出键名，不静默用默认值。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from boss.data.clean import clean_jobs
from boss.data.fetch import FetchError, provenance, verify_raw_data
from boss.data.manifest import (
    build_manifest,
    config_fingerprint,
    sha256_file,
    write_manifest,
)
from boss.data.schema import (
    LeakageError,
    SchemaError,
    assert_no_banned_features,
    assert_target_consistency,
    load_features_config,
    validate_frame,
    validate_model_features,
)
from boss.data.split import SplitError, split_dataset
from boss.features.build import build_features

REPO_ROOT = Path(__file__).resolve().parents[3]

REQUIRED_BASE_KEYS: tuple[str, ...] = (
    "paths.raw_data",
    "paths.processed_dir",
    "paths.manifest",
    "paths.cleaning_log",
    "label.name",
    "label.valid_min_cny",
    "label.valid_max_cny",
    "label.annual_months",
    "label.workdays_per_month",
    "label.hours_per_day",
    "split.train_ratio",
    "split.val_ratio",
    "split.test_ratio",
    "split.seed",
    "split.entity_keys",
    "split.stratify_bins",
    "split.stratify_tolerance",
    "split.max_attempts",
    "split.min_rows_per_split",
    "clean.dedup_keep",
)


class ConfigError(RuntimeError):
    """配置文件缺键或形态不对；错误信息必须指出键名，不静默用默认值。"""


def _get(cfg: Mapping[str, Any], dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise ConfigError(f"configs/base.yaml 缺少键 {dotted}（负责人：B）")
        node = node[part]
    return node


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"配置文件不存在：{path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须是映射：{path}")
    return data


def read_raw_data(path: Path) -> pd.DataFrame:
    """读取 xlsx 的所有 sheet，合并并加 source_sheet 标记（R1）。"""
    try:
        sheets: dict[str, pd.DataFrame] = pd.read_excel(path, sheet_name=None)
    except ImportError as exc:  # openpyxl 未安装
        raise ConfigError(
            "读取 xlsx 需要 openpyxl；请 C 在 pyproject.toml 增加 openpyxl 依赖"
        ) from exc
    frames: list[pd.DataFrame] = []
    for sheet_name, frame in sheets.items():
        current = frame.copy()
        current["source_sheet"] = sheet_name
        frames.append(current)
    if not frames:
        raise ConfigError(f"原始文件没有任何 sheet：{path}")
    return pd.concat(frames, ignore_index=True, sort=False)


def prepare(
    base_cfg: Mapping[str, Any],
    features_cfg: Mapping[str, Any],
    *,
    base_config_path: Path,
    features_config_path: Path,
) -> dict[str, Any]:
    for key in REQUIRED_BASE_KEYS:
        _get(base_cfg, key)

    raw_path = _resolve(_get(base_cfg, "paths.raw_data"))
    processed_dir = _resolve(_get(base_cfg, "paths.processed_dir"))
    manifest_path = _resolve(_get(base_cfg, "paths.manifest"))
    cleaning_log_path = _resolve(_get(base_cfg, "paths.cleaning_log"))

    # A3：先校验原始文件指纹，杜绝「版本换了却继续用旧口径」。
    raw_sha256 = verify_raw_data(raw_path)

    threshold_min = float(_get(base_cfg, "label.valid_min_cny"))
    threshold_max = float(_get(base_cfg, "label.valid_max_cny"))
    label_name = str(_get(base_cfg, "label.name"))
    entity_keys = list(_get(base_cfg, "split.entity_keys"))

    features_schema = load_features_config(features_cfg)
    banned_names = [spec.name for spec in features_schema.banned_features]
    assert_no_banned_features(
        [spec.source for spec in features_schema.model_features],
        banned_names,
    )

    raw_frame = read_raw_data(raw_path)
    sheet_rows = raw_frame["source_sheet"].value_counts().sort_index().to_dict()

    cleaned, report = clean_jobs(
        raw_frame,
        target_col=label_name,
        entity_keys=entity_keys,
        dedup_keep=str(_get(base_cfg, "clean.dedup_keep")),
        annual_months=int(_get(base_cfg, "label.annual_months")),
        workdays_per_month=float(_get(base_cfg, "label.workdays_per_month")),
        hours_per_day=float(_get(base_cfg, "label.hours_per_day")),
        valid_min_cny=threshold_min,
        valid_max_cny=threshold_max,
    )
    assert_target_consistency(
        cleaned,
        label_name,
        min_cny=threshold_min,
        max_cny=threshold_max,
    )
    validate_frame(cleaned, features_schema)

    # 最终模型输入也要过禁用列断言：防止 build_features 自己造出泄漏列。
    model_input = build_features(cleaned)
    assert_no_banned_features(
        [str(c) for c in model_input.columns],
        banned_names,
    )
    validate_model_features(model_input, features_schema)

    # 分位桶只用于分层切分：不进入模型、不写进最终数据、更不是预测输出。
    n_bins = int(_get(base_cfg, "split.stratify_bins"))
    strat_col = "__salary_bin__"
    cleaned[strat_col] = pd.qcut(
        cleaned[label_name].astype("float64"),
        q=n_bins,
        duplicates="drop",
    ).astype("string")
    if cleaned[strat_col].isna().any():
        raise SchemaError("目标分位桶出现缺失，无法按目标分层切分")

    splits = split_dataset(
        cleaned,
        train_ratio=float(_get(base_cfg, "split.train_ratio")),
        val_ratio=float(_get(base_cfg, "split.val_ratio")),
        test_ratio=float(_get(base_cfg, "split.test_ratio")),
        seed=int(_get(base_cfg, "split.seed")),
        entity_keys=entity_keys,
        stratify_col=strat_col,
        target_col=label_name,
        min_rows_per_split=int(_get(base_cfg, "split.min_rows_per_split")),
        stratify_tolerance=float(_get(base_cfg, "split.stratify_tolerance")),
        max_attempts=int(_get(base_cfg, "split.max_attempts")),
    )
    splits = {
        name: frame.drop(columns=[strat_col]).reset_index(drop=True)
        for name, frame in splits.items()
    }

    # R10 必须在所有断言（含实体不跨切分）执行完后才记「通过」。
    report.add(
        "R10",
        "防泄漏与字段契约断言",
        "通过",
        len(cleaned),
        "禁用列/实体不跨切分/目标口径/输入字段/模型列五条断言",
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    split_hashes: dict[str, str] = {}
    for name, frame in splits.items():
        parquet_path = processed_dir / f"{name}.parquet"
        frame.to_parquet(parquet_path, index=False)
        split_hashes[name] = sha256_file(parquet_path)

    manifest = build_manifest(
        dataset="boss-monthly-salary",
        raw={
            "path": raw_path.relative_to(REPO_ROOT).as_posix()
            if raw_path.is_relative_to(REPO_ROOT)
            else str(raw_path),
            "sha256": raw_sha256,
            "rows": len(raw_frame),
            "sheets": {str(k): int(v) for k, v in sheet_rows.items()},
        },
        provenance=provenance(raw_path),
        splits=splits,
        split_hashes=split_hashes,
        label={
            "name": label_name,
            "unit": "cny_per_month",
            "transform": str(_get(base_cfg, "label.parse")),
            "bound": "max",
            "valid_min_cny": threshold_min,
            "valid_max_cny": threshold_max,
            "annual_months": int(_get(base_cfg, "label.annual_months")),
            "workdays_per_month": float(_get(base_cfg, "label.workdays_per_month")),
            "hours_per_day": float(_get(base_cfg, "label.hours_per_day")),
            "include_bonus": False,
        },
        entity_keys=entity_keys,
        model_features=[spec.name for spec in features_schema.model_features],
        input_fields=[spec.name for spec in features_schema.input_fields],
        config_fp=config_fingerprint([base_config_path, features_config_path]),
        features_fp=sha256_file(features_config_path),
        cleaning=report,
    )
    write_manifest(manifest_path, manifest)

    cleaning_log_path.parent.mkdir(parents=True, exist_ok=True)
    cleaning_log_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="boss prepare", description="清洗、切分并生成 manifest")
    parser.add_argument(
        "--config",
        default="configs/base.yaml",
        help="配置文件路径（只覆盖路径，不改口径）",
    )
    parser.add_argument("--features", default="configs/features.yaml", help="特征清单路径")
    args = parser.parse_args(argv)

    base_config_path = _resolve(args.config)
    features_config_path = _resolve(args.features)
    try:
        base_cfg = _load_yaml(base_config_path)
        features_cfg = _load_yaml(features_config_path)
        manifest = prepare(
            base_cfg,
            features_cfg,
            base_config_path=base_config_path,
            features_config_path=features_config_path,
        )
    except (ConfigError, SchemaError, LeakageError, SplitError, FetchError) as exc:
        print(f"[prepare] 失败：{exc}", file=sys.stderr)
        return 2

    for line in manifest["cleaning"]["rules"]:
        print(line["log_line"])
    for name in ("train", "val", "test"):
        profile = manifest["splits"][name]
        print(
            f"[{name}] {profile['rows']} 行，平均月薪上限 {profile['target_mean']:.0f} 元/月，"
            f"内容指纹 {profile['content_sha256'][:12]}…"
        )
    print(f"[prepare] manifest -> {_get(base_cfg, 'paths.manifest')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
