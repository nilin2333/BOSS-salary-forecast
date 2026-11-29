# 规格卡：explain（B 负责，任务 M6 + X4 第一档）

> 解释不是贴一张图，而是一个能被测试检验的输出：基准值 + 各特征贡献，且「加得回去」。

## 目标

对任意一条预测给出可解释的归因，并能被测试检验：
- 全局：按平均 |SHAP| 排序 + beeswarm 图，与置换重要性对照，差异原因进报告。
- 单条：`explain.one(model, row)` 返回 `expected_value` 与每个特征的贡献
  （用 `features/names.py` 的可读名），列推高 / 拉低风险的主要因素；推理入口可复用。
- 加和：`expected_value + Σ贡献 = 模型原始输出`（分类在 **log-odds** 空间），容差内。

## 只做

- 背景数据**只从训练集**分层采样（份数 = `explain.background_samples`，写进报告），不碰测试集。
- 树模型用 `TreeSHAP`（精确、无采样），线性模型用 `LinearExplainer`；
  在编码空间算贡献后，把 one-hot 列聚合回原始特征 —— 加和严格保持。
- 贡献单位写明为 **log-odds**（对数几率），不把对数几率当概率加减。
- `explain` 模块只依赖 `features`、`config`（C 的 import-linter 守），接收已加载的模型对象，
  不自己训练、不 `import boss.models`。
- 一致性：从模型包加载后解释同一输入，与训练时原始输出一致（证明解释的模型 = 导出的模型）。

## 不做

- 不用 `KernelSHAP` 跑全量又不说明采样。
- 背景数据不取测试集。
- 不解释与导出包不同的模型。
- 不只贴一张 summary plot 而无解读。
- `explain` 不 `import boss.models` / `boss.evaluation`（违反分层契约）。

## 完成标准 / 验收命令

| 验收点 | 命令 | 预期 |
|---|---|---|
| 加和成立 | `uv run pytest tests/unit/test_explain_additivity.py -q` | 全绿：`expected_value + Σ贡献 == decision_function` |
| 单条解释可读 | `boss explain --index 0` | 输出基准值 + 推高/拉低的可读特征名 + 单位 log-odds |
| 全局图 | `boss explain` 后 `reports/shap/` | 有 beeswarm 图；`eval.md` 有与重要性对照的解读 |
| 一致性 | 加和测试内含 | 加载后的模型对同一输入解释与原始输出一致 |
