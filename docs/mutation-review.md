# 变异测试审查（C10）

本文件记录**存活的变异体**及其处理：补测试，或说明为什么不补。
机器可读的完整结果在 [`reports/mutation/report.json`](../reports/mutation/report.json)，
一页摘要见 [`reports/mutation/report.md`](../reports/mutation/report.md)。

复跑：`uv run python scripts/mutate.py`（会临时改源码、跑对应单测、再还原）。

## 结论

- 两个步骤：`src/boss/data/clean.py`（清洗与目标解析，14 个变异体）、
  `src/boss/evaluation/decision.py`（点预测决策，4 个变异体），合计 18 个。
- 补了 3 处测试后，17 个被单测抓到；1 个是**等价变异**，理由见下。

## 等价变异（不补测试）

### `clean-keep-salary-columns`

- **变异**：把 `work = work.drop(columns=dropped_cols)` 改成 `work = work`（R9 不显式删除薪资原始列）。
- **为什么不补**：R9 之后紧接着就是列选择 `keep_cols = [c for c in KEPT_COLUMNS if c in work.columns] + [target_col]`，
  而 `KEPT_COLUMNS` 里没有薪资列，所以最终输出里无论如何都不会出现 `薪酬 / 最高 / 平均`。
  这个 drop 是**防御性的一层**，改掉它不改变数据；`test_clean_jobs_rules_and_label` 已经把
  「输出不含薪资列」钉死。
- **为什么还留着这层**：它让清洗日志的 R9 能准确写出「删了哪些列」（`删除列=[...]`），
  验收时能指着日志说明「标签已生成、原始薪资列被删」，这是可追溯性，不是行为。
- **后续**：如果哪天 `KEPT_COLUMNS` 扩到含薪资列（例如为了排查问题保留），这条变异就会变成
  「真变异」并被抓到——届时删掉本条说明即可。

## 本轮补掉的测试（原先是漏的）

| 变异体 | 原来为什么漏 | 补的测试 |
|---|---|---|
| `clean-annual-months`（年薪 ÷12 → ×12） | 用例里没有「年」单位的薪资文本 | `test_parse_monthly_salary` 增加 `18-25万/年 → 250000/12` |
| `clean-split-13`（不剥离「·13薪」） | 原用例 `15-25K·13薪` 剥离与否结果相同（13 < 25），`8-10K·16薪` 也落在「前两个数字」之外 | 增加 `1.5万·13薪 → 15000`：不剥离时「13」会按「万」放大成 130000 被当成月薪 |
| `decision-sort`（返回前排序） | 原用例传入的都是升序列表，排序后不变 | `test_decide_preserves_row_order`：降序输入要原样返回 |

> 说明：这三个变异体说明「测试存在 ≠ 测试有效」——它们都是靠变异测试才暴露出来的空档，
> 补的用例都写清了「为什么这条测试能抓到变异」。