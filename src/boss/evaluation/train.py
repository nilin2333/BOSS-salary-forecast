"""B：训练编排（任务 M3 + M5 + X1）。

流程：读切分数据 → build_features（复用 A）→ 同口径训练全部 active 模型
→ 验证集上记录点预测口径 → 测试集评估一次 → 写 eval.json / eval.md / compare.md
→ 调 bundle.save 打生产模型包。

可复现：所有随机操作从 base.yaml 的 seed 取；配置指纹写进报告与包；
报告无时间戳、键排序、浮点定长 → 连跑两次逐位一致。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from boss.config import (
    DEFAULT_BASE_CONFIG,
    DEFAULT_FEATURES_CONFIG,
    AppConfig,
    ConfigError,
    config_fingerprint,
    load_config,
    resolve_path,
)
from boss.data.schema import load_features_config
from boss.evaluation.decision import decide
from boss.evaluation.metrics import compute_metrics, compute_slice_metrics
from boss.evaluation.report import write_reports
from boss.explain.background import sample_background
from boss.explain.global_ import global_importance, permutation_importance_df
from boss.features.build import build_features
from boss.models import build_model, model_kind
from boss.models.preprocess import FEATURE_ORDER


def load_features_configuration(
    features_path: str | Path = DEFAULT_FEATURES_CONFIG,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """读 features.yaml，返回 (source→built列映射, slices 字典)。"""

    path = resolve_path(str(features_path))
    if not path.exists():
        raise ConfigError(f"特征配置不存在：{path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    fc = load_features_config(raw)
    source_to_built: dict[str, str] = {}
    for spec in fc.model_features:
        if spec.source:
            source_to_built[spec.source] = spec.name
    slices: dict[str, dict[str, Any]] = {
        name: spec.model_dump() for name, spec in fc.slices.items()
    }
    return source_to_built, slices


def train_and_evaluate(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    cfg: AppConfig,
    source_to_built: dict[str, str],
    slices: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], Any]:
    """训练全部 active 模型并评估；返回 (结果字典, 生产模型 Pipeline)。

    回归任务直接比较点预测：预测值即月薪（元/月），无阈值、无概率。
    纯函数（无 IO），便于在无真实数据时用合成数据单测可复现性。
    """

    primary = cfg.metrics.primary
    decision: dict[str, str] = {"rule": cfg.decision.rule}
    results: dict[str, Any] = {}
    production_pipe: Any = None
    for name in cfg.models.active:
        pipe = build_model(name, seed=cfg.seed, params=cfg.models.params.get(name, {}))
        pipe.fit(x_train, y_train)

        val_pred = decide(pipe.predict(x_val))
        val_metrics = compute_metrics(y_val, val_pred)

        test_pred = decide(pipe.predict(x_test))
        test_metrics = compute_metrics(y_test, test_pred)
        test_slices = compute_slice_metrics(
            x_test, y_test, test_pred, slices, source_to_built, primary
        )

        results[name] = {
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "decision": decision,
            "slices": test_slices,
        }
        kind = model_kind(name)
        if kind:
            results[name]["kind"] = kind
        if name == cfg.models.production:
            production_pipe = pipe

    if production_pipe is None:
        raise ConfigError(
            f"production 模型 {cfg.models.production!r} 不在 active 列表 {cfg.models.active} 中"
        )
    return results, production_pipe


def build_report(
    results: dict[str, Any],
    cfg: AppConfig,
    config_fp: str,
    data_fp: str,
    dataset: dict[str, Any],
    explain_compare: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """组装 eval.json 内容（不含时间戳，键排序由写出端处理）。"""

    report: dict[str, Any] = {
        "config_fingerprint": config_fp,
        "data_fingerprint": data_fp,
        "primary_metric": cfg.metrics.primary,
        "secondary_metrics": list(cfg.metrics.secondary),
        "decision_rule": cfg.decision.rule,
        "baseline_model": "dummy",
        "dataset": dataset,
        "models": results,
    }
    if explain_compare is not None:
        report["explain_compare"] = explain_compare
    return report


def compare_global_importance(
    model: Any,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    cfg: AppConfig,
    sample_rows: int = 300,
) -> dict[str, Any]:
    """B8：SHAP 平均|贡献| 与 置换重要性 对照，产出可写进报告的表格数据。

    背景数据只从训练集随机采样（不碰测试集）；对照表按 SHAP 排名排列，
    额外记录置换排名，供 eval.md 说明两者差异的原因。纯函数（无 IO）。
    """

    background = sample_background(
        x_train, cfg.explain.background_samples, cfg.explain.background_seed
    )
    sample = x_train.head(sample_rows) if len(x_train) > sample_rows else x_train
    y_sample = np.asarray(y_train)[: len(sample)]

    shap_imp = global_importance(model, background, sample)
    perm_imp = permutation_importance_df(model, sample, y_sample, seed=cfg.seed)

    perm_rank = {str(feature): i + 1 for i, feature in enumerate(perm_imp["feature"].tolist())}
    perm_mean = {
        str(feature): float(value)
        for feature, value in zip(
            perm_imp["feature"].tolist(), perm_imp["permutation_mean"].tolist(), strict=False
        )
    }

    rows: list[dict[str, Any]] = []
    for i, record in enumerate(shap_imp.itertuples(index=False), start=1):
        rows.append(
            {
                "feature": str(record.feature),
                "readable": str(record.readable),
                "shap_rank": i,
                "mean_abs_shap": float(record.mean_abs_shap),
                "permutation_rank": perm_rank.get(str(record.feature), len(perm_rank) + 1),
                "permutation_mean": perm_mean.get(str(record.feature), 0.0),
            }
        )

    top_shap = [row["feature"] for row in rows[:5]]
    top_perm = [str(f) for f in perm_imp["feature"].tolist()[:5]]
    overlap = sorted(set(top_shap) & set(top_perm))

    return {
        "background_samples": int(len(background)),
        "background_seed": cfg.explain.background_seed,
        "sample_rows": int(len(sample)),
        "shap_top5": top_shap,
        "permutation_top5": top_perm,
        "top5_overlap": overlap,
        "rows": rows,
    }


def _read_data_fingerprint(manifest_path: Path) -> str:
    """从 manifest 读 train/val/test 的 content_sha256 拼成数据指纹；缺失返回空串。"""

    if not manifest_path.exists():
        return ""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return ""
    parts: list[str] = []
    for split in ("train", "val", "test"):
        sha = manifest.get("splits", {}).get(split, {}).get("content_sha256", "")
        if sha:
            parts.append(sha)
    return "|".join(parts)


def _read_split(path: Path, label: str) -> tuple[pd.DataFrame, np.ndarray]:
    if not path.exists():
        raise ConfigError(f"切分数据不存在：{path}。请先运行 `boss prepare` 生成 data/processed/。")
    df = pd.read_parquet(path)
    if label not in df.columns:
        raise ConfigError(f"切分数据缺少标签列 {label!r}：{path}")
    return build_features(df), df[label].to_numpy()


def _target_stats(target: np.ndarray) -> dict[str, Any]:
    """切分的目标分布统计（元/月）；写进报告供对照。"""

    values = np.asarray(target, dtype=float)
    return {
        "rows": int(len(values)),
        "target_mean": float(values.mean()),
        "target_median": float(np.median(values)),
        "target_std": float(np.std(values, ddof=0)),
    }


def _save_bundle_best_effort(
    cfg: AppConfig,
    pipe: Any,
    report: dict[str, Any],
    config_fp: str,
    data_fp: str,
    background: pd.DataFrame | None = None,
) -> None:
    """train 末尾调 bundle.save（C 负责）：模型 + 训练快照 + SHAP 背景数据一起打包。

    ``background`` 传训练集采样（``sample_background``），推理侧解释才不会去现采或碰测试集。
    """

    from boss.bundle.save import save_bundle

    out_dir = resolve_path(cfg.paths.models_dir) / f"bundle-{cfg.models.production}"
    metadata = {
        "model_name": cfg.models.production,
        "features": list(FEATURE_ORDER),
        "decision": report["models"][cfg.models.production]["decision"],
        "contribution_unit": "cny_per_month",
        "primary_metric": cfg.metrics.primary,
        "metrics": report["models"][cfg.models.production],
        "config_fingerprint": config_fp,
        "data_fingerprint": data_fp,
    }
    save_bundle(pipe, metadata, str(out_dir), background=background)
    print(f"[bundle] 已保存生产模型包到 {out_dir}")


def run_train(
    config_path: str | Path = DEFAULT_BASE_CONFIG,
    features_path: str | Path = DEFAULT_FEATURES_CONFIG,
) -> dict[str, Any]:
    """一条命令跑完整训练评估；返回报告字典（已落盘到 reports/）。"""

    cfg = load_config(config_path)
    config_fp = config_fingerprint([config_path, features_path])
    source_to_built, slices = load_features_configuration(features_path)

    x_train, y_train = _read_split(resolve_path(cfg.paths.train_parquet), cfg.label.name)
    x_val, y_val = _read_split(resolve_path(cfg.paths.val_parquet), cfg.label.name)
    x_test, y_test = _read_split(resolve_path(cfg.paths.test_parquet), cfg.label.name)

    dataset = {
        "label": cfg.label.name,
        "train": _target_stats(y_train),
        "val": _target_stats(y_val),
        "test": _target_stats(y_test),
    }

    results, production_pipe = train_and_evaluate(
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
        cfg,
        source_to_built,
        slices,
    )
    data_fp = _read_data_fingerprint(resolve_path(cfg.paths.manifest))
    explain_compare = compare_global_importance(production_pipe, x_train, y_train, cfg)
    report = build_report(results, cfg, config_fp, data_fp, dataset, explain_compare)

    reports_dir = resolve_path(cfg.paths.reports_dir)
    paths = write_reports(report, reports_dir)
    print(f"[train] 评估报告已生成：{paths['eval_json']}")

    _save_bundle_best_effort(
        cfg,
        production_pipe,
        report,
        config_fp,
        data_fp,
        background=sample_background(
            x_train, cfg.explain.background_samples, cfg.explain.background_seed
        ),
    )
    return report
