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
from typing import Any, cast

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
from boss.evaluation.guard import SealedTestSet, seal_test_set, take_test_set_once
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


_SELECTION_RULES: frozenset[str] = frozenset({"min_val_primary"})


def select_production(
    results: dict[str, Any],
    cfg: AppConfig,
) -> tuple[str, str]:
    """按**验证集**主指标选出生产模型；绝不看 test_metrics。

    - ``cfg.models.production is None`` → 自动选验证集主指标最小者（同分按 active 顺序）；
    - 人工钉死一个名字 → 必须确实是最优，否则报错（避免报告自相矛盾）；
    - 主指标为 NaN 视为最差（NaN 参与比较会污染结果，故显式排除）。

    返回值 ``(模型名, 选择依据说明)``，说明会写进报告，让读者知道这个模型是怎么来的。
    """

    rule = cfg.models.selection_rule
    if rule not in _SELECTION_RULES:
        raise ConfigError(
            f"models.selection_rule={rule!r} 未知；目前只支持 {sorted(_SELECTION_RULES)}。"
            " 配了不生效比不配更危险，所以这里直接拒绝。"
        )
    if not results:
        raise ConfigError("没有任何模型结果，无法选择生产模型。请检查 models.active 是否为空。")

    primary = cfg.metrics.primary
    order = {name: i for i, name in enumerate(cfg.models.active)}

    def val_score(name: str) -> float:
        value = float(results[name]["val_metrics"][primary])
        return float("inf") if value != value else value

    scored = sorted(results, key=lambda n: (val_score(n), order.get(n, len(order))))
    best = scored[0]
    best_score = val_score(best)

    declared = cfg.models.production
    if declared is None:
        reason = (
            f"自动选择：验证集 {primary} 最小者（{best} = {best_score:.4f}）；"
            "测试集不参与选择（B6 测试集只用一次）。"
        )
        return best, reason

    if declared not in results:
        raise ConfigError(
            f"models.production={declared!r} 不在 models.active={cfg.models.active} 中，"
            "没有任何训练结果；请改成已训练的模型名，或设为 null 让验证集自动选。"
        )
    if declared != best:
        raise ConfigError(
            f"models.production 指定为 {declared!r}（验证集 {primary}="
            f"{val_score(declared):.4f}），但验证集最优是 {best!r}"
            f"（{primary}={best_score:.4f}）。钉死一个更差的模型会让报告自相矛盾："
            "请把 models.production 设为 null 让验证集自动选，或改选最优模型。"
        )
    reason = (
        f"人工指定：{declared} 确实是验证集 {primary} 最优（{best_score:.4f}），与自动选择一致。"
    )
    return declared, reason


def train_production_model(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    cfg: AppConfig,
) -> tuple[Any, str, str]:
    """只在训练集拟合 active 模型、用验证集主指标选出生产模型并重训。

    供 ``boss explain`` 在 ``models.production is null`` 且没有现成模型包时使用：
    与 ``run_train`` 同一套选择规则（``select_production``），但**不碰测试集、不写报告**，
    避免在训练之外重复消费测试集（B6）。返回 ``(模型, 生产名, 选择依据)``。
    """

    scored: dict[str, Any] = {}
    for name in cfg.models.active:
        pipe = build_model(name, seed=cfg.seed, params=cfg.models.params.get(name, {}))
        pipe.fit(x_train, y_train)
        scored[name] = {"val_metrics": compute_metrics(y_val, decide(pipe.predict(x_val)))}

    production_name, reason = select_production(scored, cfg)
    production_pipe = build_model(
        production_name,
        seed=cfg.seed,
        params=cfg.models.params.get(production_name, {}),
    )
    production_pipe.fit(x_train, y_train)
    return production_pipe, production_name, reason


def train_and_evaluate(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    x_test: pd.DataFrame | SealedTestSet,
    y_test: np.ndarray | None,
    cfg: AppConfig,
    source_to_built: dict[str, str],
    slices: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], Any, str, str]:
    """训练全部 active 模型并评估；返回 (结果字典, 生产模型 Pipeline, 生产名, 选择依据)。

    回归任务直接比较点预测：预测值即月薪（元/月），无阈值、无概率。
    纯函数（无 IO），便于在无真实数据时用合成数据单测可复现性。

    B6「测试集只用一次」：``x_test`` 可传 ``SealedTestSet``（推荐，生产路径即如此），
    也可传普通 DataFrame + ``y_test``。密封件在这里被取用**一次**，之后复用到每个模型，
    重复读取直接抛 ``GuardedTestSetError``。
    """

    primary = cfg.metrics.primary
    decision: dict[str, str] = {"rule": cfg.decision.rule}
    results: dict[str, Any] = {}

    x_test_df, y_test_arr = take_test_set_once(x_test, y_test)

    for name in cfg.models.active:
        pipe = build_model(name, seed=cfg.seed, params=cfg.models.params.get(name, {}))
        pipe.fit(x_train, y_train)

        val_pred = decide(pipe.predict(x_val))
        val_metrics = compute_metrics(y_val, val_pred)

        test_pred = decide(pipe.predict(x_test_df))
        test_metrics = compute_metrics(y_test_arr, test_pred)
        test_slices = compute_slice_metrics(
            x_test_df,
            y_test_arr,
            test_pred,
            slices,
            source_to_built,
            primary,
            min_rows=cfg.metrics.slice_min_rows,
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

    production_name, reason = select_production(results, cfg)
    results[production_name]["is_production"] = True
    production_pipe = build_model(
        production_name,
        seed=cfg.seed,
        params=cfg.models.params.get(production_name, {}),
    )
    production_pipe.fit(x_train, y_train)
    return results, production_pipe, production_name, reason


def build_report(
    results: dict[str, Any],
    cfg: AppConfig,
    config_fp: str,
    data_fp: str,
    dataset: dict[str, Any],
    explain_compare: dict[str, Any] | None = None,
    production_name: str | None = None,
    production_reason: str | None = None,
) -> dict[str, Any]:
    """组装 eval.json 内容（不含时间戳，键排序由写出端处理）。"""

    if production_name is None:
        production_name = next(
            (name for name, entry in results.items() if entry.get("is_production")),
            cfg.models.production,
        )
    if cfg.models.baseline not in results:
        raise ConfigError(
            f"基线模型 {cfg.models.baseline!r} 未出现在 models.active={cfg.models.active}，"
            f"请检查 base.yaml 的 models.baseline / models.active"
        )
    report: dict[str, Any] = {
        "config_fingerprint": config_fp,
        "data_fingerprint": data_fp,
        "primary_metric": cfg.metrics.primary,
        "secondary_metrics": list(cfg.metrics.secondary),
        "decision_rule": cfg.decision.rule,
        "baseline_model": cfg.models.baseline,
        "production_model": production_name,
        "production_selection": production_reason or "",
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
    sample_rows: int | None = None,
) -> dict[str, Any]:
    """B8：SHAP 平均|贡献| 与 置换重要性 对照，产出可写进报告的表格数据。

    背景数据只从训练集随机采样（不碰测试集）；对照表按 SHAP 排名排列，
    额外记录置换排名，供 eval.md 说明两者差异的原因。纯函数（无 IO）。

    采样行数与置换重复次数都从 ``cfg.explain`` 取，不写死字面量（M3 单一真相）。
    """

    if sample_rows is None:
        sample_rows = cfg.explain.global_sample_rows
    background = sample_background(
        x_train,
        cfg.explain.background_samples,
        cfg.explain.background_seed,
        y=y_train,
        stratify_bins=cfg.explain.background_stratify_bins,
    )
    sample = x_train.head(sample_rows) if len(x_train) > sample_rows else x_train
    y_sample = np.asarray(y_train)[: len(sample)]

    shap_imp = global_importance(model, background, sample)
    perm_imp = permutation_importance_df(
        model,
        sample,
        y_sample,
        seed=cfg.seed,
        n_repeats=cfg.explain.permutation_repeats,
    )

    perm_rank = {str(feature): i + 1 for i, feature in enumerate(perm_imp["feature"].tolist())}
    perm_features = [str(f) for f in perm_imp["feature"].tolist()]
    perm_values = perm_imp["permutation_mean"].astype(float).tolist()
    perm_mean = dict(zip(perm_features, perm_values, strict=False))

    rows: list[dict[str, Any]] = []
    for i, record in enumerate(shap_imp.itertuples(index=False), start=1):
        rows.append(
            {
                "feature": str(record.feature),
                "readable": str(record.readable),
                "shap_rank": i,
                "mean_abs_shap": float(cast(Any, record.mean_abs_shap)),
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
    """从 manifest 读 train/val/test 的 content_sha256 拼成数据指纹。

    manifest 缺失、损坏或缺字段都直接报错，不生成没有指纹的模型包。
    """

    manifest = load_manifest(manifest_path)
    parts: list[str] = []
    for split in ("train", "val", "test"):
        sha = manifest.get("splits", {}).get(split, {}).get("content_sha256")
        if not isinstance(sha, str) or not sha:
            raise ConfigError(
                f"manifest 缺少 splits.{split}.content_sha256：{manifest_path}；"
                f"请重新运行 uv run boss prepare"
            )
        parts.append(sha)
    return "|".join(parts)


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """读取数据 manifest；缺失 / 损坏 / 结构不符一律报错，不静默降级。"""

    path = resolve_path(str(manifest_path))
    if not path.exists():
        raise ConfigError(f"缺少数据 manifest：{path}；请先运行 uv run boss prepare")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ConfigError(
            f"数据 manifest 无法解析：{path}（{exc}）；请重新运行 uv run boss prepare"
        ) from exc
    if not isinstance(raw, dict):
        raise ConfigError(
            f"数据 manifest 结构错误：{path} 顶层应为对象；请重新运行 uv run boss prepare"
        )
    return raw


def assert_split_matches_manifest(
    split: str,
    rows: int,
    manifest: dict[str, Any],
    path: str | Path,
) -> None:
    """切分文件行数与 manifest 记录不一致时报错 —— 防止拿旧数据配新 manifest 训练。

    manifest 没记 ``rows`` 时容忍（兼容旧 manifest），记了就必须一致。
    """

    recorded = manifest.get("splits", {}).get(split, {}).get("rows")
    if recorded is None:
        return
    if int(recorded) != int(rows):
        raise ConfigError(
            f"{split} 切分行数与 manifest 不一致：文件 {path} 有 {rows} 行，"
            f"manifest 记录 {recorded} 行。说明数据与 manifest 不同源，"
            "请重新运行 `boss prepare` 让两者同步，不要用错口径的数据训练。"
        )


def _read_split(
    path: Path,
    label: str,
    split: str | None = None,
    manifest_path: str | Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    if not path.exists():
        raise ConfigError(f"切分数据不存在：{path}。请先运行 `boss prepare` 生成 data/processed/。")
    df = pd.read_parquet(path)
    if label not in df.columns:
        raise ConfigError(f"切分数据缺少标签列 {label!r}：{path}")
    if split is not None and manifest_path is not None:
        manifest = load_manifest(manifest_path)
        assert_split_matches_manifest(split, len(df), manifest, path)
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

    production_name = report.get("production_model")
    out_dir = resolve_path(cfg.paths.models_dir) / f"bundle-{production_name}"
    data_token = data_fp.split("|", 1)[0][:8] or "unknown"
    version = f"{production_name}-{config_fp[:8]}-{data_token}"
    metadata = {
        "model_name": production_name,
        "features": list(FEATURE_ORDER),
        "decision": report["models"][production_name]["decision"],
        "contribution_unit": cfg.label.unit,
        "primary_metric": cfg.metrics.primary,
        "metrics": report["models"][production_name],
        "config_fingerprint": config_fp,
        "data_fingerprint": data_fp,
    }
    save_bundle(pipe, metadata, str(out_dir), version=version, background=background)
    print(f"[bundle] 已保存生产模型包到 {out_dir}")


def run_train(
    config_path: str | Path = DEFAULT_BASE_CONFIG,
    features_path: str | Path = DEFAULT_FEATURES_CONFIG,
) -> dict[str, Any]:
    """一条命令跑完整训练评估；返回报告字典（已落盘到 reports/）。"""

    cfg = load_config(config_path)
    config_fp = config_fingerprint([config_path, features_path])
    source_to_built, slices = load_features_configuration(features_path)

    manifest_path = cfg.paths.manifest
    x_train, y_train = _read_split(
        resolve_path(cfg.paths.train_parquet), cfg.label.name, "train", manifest_path
    )
    x_val, y_val = _read_split(
        resolve_path(cfg.paths.val_parquet), cfg.label.name, "val", manifest_path
    )
    x_test, y_test = _read_split(
        resolve_path(cfg.paths.test_parquet), cfg.label.name, "test", manifest_path
    )

    dataset = {
        "label": cfg.label.name,
        "train": _target_stats(y_train),
        "val": _target_stats(y_val),
        "test": _target_stats(y_test),
    }

    results, production_pipe, production_name, production_reason = train_and_evaluate(
        x_train,
        y_train,
        x_val,
        y_val,
        seal_test_set(x_test, y_test),
        None,
        cfg,
        source_to_built,
        slices,
    )
    data_fp = _read_data_fingerprint(resolve_path(cfg.paths.manifest))
    explain_compare = compare_global_importance(production_pipe, x_train, y_train, cfg)
    report = build_report(
        results,
        cfg,
        config_fp,
        data_fp,
        dataset,
        explain_compare,
        production_name=production_name,
        production_reason=production_reason,
    )

    reports_dir = resolve_path(cfg.paths.reports_dir)
    paths = write_reports(report, reports_dir, cfg, precision=cfg.metrics.report_float_precision)
    print(f"[train] 评估报告已生成：{paths['eval_json']}")
    print(f"[train] 生产模型：{production_name}（{production_reason}）")

    _save_bundle_best_effort(
        cfg,
        production_pipe,
        report,
        config_fp,
        data_fp,
        background=sample_background(
            x_train,
            cfg.explain.background_samples,
            cfg.explain.background_seed,
            y=y_train,
            stratify_bins=cfg.explain.background_stratify_bins,
        ),
    )
    return report
