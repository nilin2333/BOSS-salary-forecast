# 规格卡：train（B 负责，任务 M3 + M5 + X1）

> 先写卡再写码（X20 三段八步）；卡定义「怎样算完成」，由实现反推等于没有规格。

## 目标

一条 `boss train` 命令：读切分好的数据 → 特征工程（复用 A 的 `build_features`）→
同口径训练基线 + 至少两个 ML 模型 → 验证集定决策阈值 → 测试集评估一次 →
生成评估报告（含基线行与切片指标）→ 调 `bundle.save` 打模型包。
配置拼错当场报错；同一份配置连跑两次，主指标逐位一致。

## 只做

- 训练与评估：`dummy`（基线）、`logistic`、`histgb` 三个模型，同切分同口径。
- 指标：主 `pr_auc`，辅 `roc_auc`、`brier`，阈值下 `precision/recall/f1`；基线同表。
- 切片指标：`city_tier`、`experience_segment`（来自 `features.yaml` 的 `slices`），
  每片报样本数与主指标 —— 供 D 的门禁 `slice_gap_max` 使用。
- 决策阈值在 **验证集** 上按 F1 最大选取，随模型包保存；测试集只用一次。
- 预处理（OneHotEncoder）与模型装进同一个 `Pipeline`，训练推理共用，随包保存。
- 可复现：全部随机操作从 `base.yaml` 的 `seed` 取；配置指纹写进报告与包。
- 模型以 `@register` 插件登记，`base.yaml` 的 `models.active` 切名；加模型只加一个文件。

## 不做

- 不在测试集上挑模型、调阈值或调超参。
- 不把阈值 0.5 写死在代码里。
- 不在 `train` 里重抄特征工程（必须调 `features.build_features`）。
- 不手抄报告数字（`eval.json` 由代码生成，文档只引用它）。
- 不 `import` 推理侧（`predict` / `service`）。

## 完成标准 / 验收命令

| 验收点 | 命令 | 预期 |
|---|---|---|
| 配置错键报错 | 把 `base.yaml` 的 `seed` 改成 `sead` 再 `boss train` | 当场报错，指出键名 |
| 连跑两次一致 | 连续两次 `boss train` 后 `git diff reports/eval.json` | 无 diff（主指标逐位一致） |
| 报告含基线与切片 | `boss train` 后看 `reports/eval.json` | 有 `baseline` 行与 `slices` 段 |
| 多模型对比 | `boss train` 后看 `reports/compare.md` | ≥3 模型（含基线）对比表 |
| 单测 | `uv run pytest tests/unit/test_metrics.py tests/unit/test_decision.py -q` | 全绿 |
