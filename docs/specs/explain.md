# 规格卡：explain（B 负责，M6 + X4 第一档）

> 解释不是贴一张图，而是能被测试检验的输出：基准值 + 各特征贡献，且「加得回去」。

## 目标

对任意一条回归预测给出可解释的归因：

- 全局：按平均 |SHAP| 排序 + beeswarm 图，与置换重要性对照，差异原因进报告。
- 单条：`explain.one(model, row)` 返回 `expected_value` 与每个特征的贡献（用 `features/names.py` 的可读名），列出推高/拉低月薪上限的主要因素；推理入口可复用。
- 加和：`expected_value + Σ贡献 = pipeline.predict(row)`，单位 **元/月**，容差内。

## 只做

- 背景数据**只从训练集**按目标分位桶分层随机采样（份数 `explain.background_samples`，种子 `explain.background_seed`），不碰测试集。
- 树模型用 `TreeSHAP`（精确、无采样），线性模型用 `LinearExplainer`；在编码空间算贡献后把 one-hot 列聚合回原始特征，加和严格保持。
- 贡献单位写明 **元/月**，与预测同一空间，不出现 log-odds / 概率。
- `explain` 只依赖 `features`、`config`（import-linter 守），接收已加载的模型对象，不训练、不 `import boss.models`。
- 一致性：从模型包加载后解释同一输入，与训练时原始输出一致（解释的模型 = 导出的模型）。

## 不做

- 不用 `KernelSHAP` 跑全量又不说明采样。
- 背景数据不取测试集。
- 不解释与导出包不同的模型。
- 不只贴一张 summary plot 而无解读。
- 不做二分类概率归因。

## 解读与局限（B11）

- **背景数据**：只从训练集分层采样 `explain.background_samples` 条（种子 `explain.background_seed`），份数与种子写进 `eval.md` 与模型包；从不使用验证/测试集，避免解释泄露评估分布。
- **相关特征会分摊贡献**：SHAP 把多个相关特征共同带来的偏移在它们之间分摊；one-hot 聚合后同一原始特征的不同取值仍共享这一份贡献。`city` 与 `company_size`、`experience` 高度相关，单条解释里的大小应理解为「共同作用的分摊」，不是独立因果效应。
- **SHAP 不是因果**：贡献只描述「该特征取值相对背景平均，让模型输出偏移了多少元/月」，不能推出「提高学历就会涨薪」。报告与页面都不得写成因果结论。
- **解释的是哪一层**：输出是模型预测的月薪上限（元/月），贡献是该输出空间的偏移；当前**不做概率校准**，解释的是校准前输出。若未来加校准/后处理，必须写明对应哪一层。
- **解释的模型 = 导出的模型**：`background.parquet` 随包保存，`predict --explain` 用同一个模型对象与同一份背景；B12 测试断言加载前后原始输出与逐特征贡献一致。

## 完成标准 / 验收命令

| 验收点 | 命令 | 预期 |
|---|---|---|
| 加和成立 | `uv run pytest tests/unit/test_explain_additivity.py -q` | 全绿：`expected_value + Σ贡献 == pipeline.predict` |
| 单条解释可读 | `boss explain --index 0` | 输出基准值 + 推高/拉低的可读特征名 + 单位元/月 |
| 全局图 | `boss explain` 后 `reports/shap/` | 有 beeswarm 图；`eval.md` 有与置换重要性对照的解读 |
| 一致性 | 加和测试内含 | 加载后的模型对同一输入解释与原始输出一致 |
