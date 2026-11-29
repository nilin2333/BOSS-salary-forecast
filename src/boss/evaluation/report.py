"""B：评估报告生成（任务 M5 / X1）。

产出三份文件，全部由代码生成、数字可重算：
- ``reports/eval.json`` 机器读（含基线行、主/辅指标、阈值、切片、指纹）；
- ``reports/eval.md``   人读一页摘要；
- ``reports/compare.md`` 多模型对比表（X1 第一档）。

确定性：无时间戳、键排序、浮点统一保留 6 位 → 同配置连跑两次文件逐位一致。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EVAL_JSON = "eval.json"
EVAL_MD = "eval.md"
COMPARE_MD = "compare.md"

_FLOAT_PRECISION = 6

_LEGACY_KIND_MAP = {"dummy": "基线", "logistic": "线性", "histgb": "树模型"}


def _model_kind(name: str, model_entry: dict[str, Any]) -> str:
    """模型类型标签：优先读模型结果里的 kind（来自插件），缺失再退回已知名，最后原样显示。

    这样新增模型只需在工厂里带 kind，调用方不用改 report 代码（遵守 X1 插件原则）。
    """

    kind = model_entry.get("kind")
    if isinstance(kind, str) and kind:
        return kind
    return _LEGACY_KIND_MAP.get(name, name)


def _round_floats(obj: Any) -> Any:
    """递归把 float 四舍五入到固定精度，保证序列化后逐位一致。"""

    if isinstance(obj, float):
        if obj != obj:  # NaN
            return None
        return round(obj, _FLOAT_PRECISION)
    if isinstance(obj, dict):
        return {k: _round_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v) for v in obj]
    return obj


def write_eval_json(report: dict[str, Any], reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / EVAL_JSON
    path.write_text(
        json.dumps(_round_floats(report), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return path


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_eval_md(report: dict[str, Any]) -> str:
    primary = report["primary_metric"]
    baseline = report["baseline_model"]
    lines: list[str] = []
    lines.append("# 评估报告")
    lines.append("")
    lines.append(f"- 主指标：`{primary}`；决策规则：`{report['decision_rule']}`")
    lines.append(f"- 配置指纹：`{report['config_fingerprint'][:16]}…`")
    if report.get("data_fingerprint"):
        lines.append(f"- 数据指纹：`{report['data_fingerprint'][:16]}…`")
    lines.append("")
    lines.append("## 数据集")
    lines.append("")
    lines.append("| 切分 | 样本数 | 正例率 |")
    lines.append("|---|---:|---:|")
    for split in ("train", "val", "test"):
        info = report["dataset"][split]
        lines.append(f"| {split} | {info['rows']} | {info['positive_rate']:.4f} |")
    lines.append("")
    lines.append("## 模型结果（测试集，阈值取自验证集 F1 最大）")
    lines.append("")
    lines.append(f"| 模型 | {primary} | ROC-AUC | Brier | 阈值 | 验证集F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name in sorted(report["models"]):
        m = report["models"][name]
        tag = "（基线）" if name == baseline else ""
        lines.append(
            f"| {name}{tag} | {m['test_metrics'][primary]:.4f} | "
            f"{m['test_metrics']['roc_auc']:.4f} | {m['test_metrics']['brier']:.4f} | "
            f"{m['decision']['threshold']:.3f} | {m['val_metrics']['f1']:.4f} |"
        )
    lines.append("")
    lines.append(f"> 基线 `{baseline}` 的 {primary} 期望值 ≈ 训练集正例率，是模型必须越过的门槛。")
    lines.append("")
    lines.append("## 切片指标（供门禁 slice_gap_max）")
    lines.append("")
    lines.append("按 `features.yaml` 的 slices 段分组，样本数过少的组已跳过。")
    lines.append("")
    for name in sorted(report["models"]):
        if name == baseline:
            continue
        lines.append(f"### {name}")
        for slice_name, slice_info in report["models"][name].get("slices", {}).items():
            lines.append(f"- **{slice_name}**（列 `{slice_info['column']}`）：")
            for group, g in sorted(slice_info["groups"].items()):
                lines.append(
                    f"  - {group}: 样本 {g['rows']}，正例率 {g['positive_rate']:.4f}，"
                    f"{primary} {g[primary]:.4f}"
                )
    lines.append("")
    lines.append("## 全局解释：SHAP 与置换重要性对照（B8）")
    lines.append("")
    compare = report.get("explain_compare")
    if not compare:
        lines.append("本次训练未产出解释对照数据。")
    else:
        lines.append(
            f"背景数据取自**训练集**分层采样 {compare['background_samples']} 条"
            f"（种子 {compare['background_seed']}，不碰测试集）；"
            f"对照样本 {compare['sample_rows']} 条。单位 log-odds。"
        )
        lines.append("")
        lines.append("| 排名 | 特征 | 平均\\|SHAP\\| | SHAP 排名 | 置换重要性均值 | 置换排名 |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        for row in compare["rows"]:
            lines.append(
                f"| {row['shap_rank']} | {row['readable']} | {row['mean_abs_shap']:.4f} | "
                f"{row['shap_rank']} | {row['permutation_mean']:.4f} | {row['permutation_rank']} |"
            )
        lines.append("")
        overlap = compare["top5_overlap"]
        lines.append(
            f"- Top-5 重合特征：{('、'.join(overlap) if overlap else '无')}"
            f"（SHAP {compare['shap_top5']} / 置换 {compare['permutation_top5']}）"
        )
        lines.append(
            "- **差异原因**：SHAP 给每条样本单独归因，衡量「相对背景数据平均输出的偏移」，"
            "对高基数分类特征（城市、公司类型）会因 one-hot 稀疏而分摊贡献；"
            "置换重要性衡量「打乱该列后主指标的掉分」，依赖特征被模型使用的强度与列间冗余。"
            "故两者排名在高度相关/低方差的派生特征（如 `title_len`、`is_urgent`）上常不一致，"
            "属方法论差异而非错误；判断特征是否重要以两者共识为准。"
        )
    lines.append("")
    lines.append("## 解释与模型解释（见 reports/shap/ 与 eval 报告中的 SHAP 段）")
    lines.append("")
    lines.append("本报告所有数字由 `boss train` 代码生成，可一条命令重算。")
    return "\n".join(lines) + "\n"


def render_compare_md(report: dict[str, Any]) -> str:
    primary = report["primary_metric"]
    lines: list[str] = []
    lines.append("# 多模型对比（X1）")
    lines.append("")
    lines.append("同口径、同切分（70/15/15，seed=42）下训练；阈值在验证集上按 F1 最大选取，"
                 "指标在测试集上只评估一次。")
    lines.append("")
    lines.append("| 模型 | 类型 | 测试 PR-AUC | 测试 ROC-AUC | 测试 Brier | 验证 F1 | 阈值 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for name in sorted(report["models"]):
        m = report["models"][name]
        lines.append(
            f"| {name} | {_model_kind(name, m)} | {m['test_metrics'][primary]:.4f} | "
            f"{m['test_metrics']['roc_auc']:.4f} | {m['test_metrics']['brier']:.4f} | "
            f"{m['val_metrics']['f1']:.4f} | {m['decision']['threshold']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def write_reports(report: dict[str, Any], reports_dir: Path) -> dict[str, Path]:
    """写 eval.json / eval.md / compare.md，返回路径字典。"""

    reports_dir = Path(reports_dir)
    paths = {
        "eval_json": write_eval_json(report, reports_dir),
        "eval_md": reports_dir / EVAL_MD,
        "compare_md": reports_dir / COMPARE_MD,
    }
    paths["eval_md"].write_text(render_eval_md(report), encoding="utf-8")
    paths["compare_md"].write_text(render_compare_md(report), encoding="utf-8")
    return paths