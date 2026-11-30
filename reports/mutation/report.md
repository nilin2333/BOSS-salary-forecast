# 变异测试报告（C10）

- 覆盖步骤：`clean`, `decision`
- 变异体合计：18；抓到：17；存活：0；写明理由：1
- 用时：77.4s（每个变异体只跑本步骤的单测）

| 变异体 | 步骤 | 改了什么 | 结果 | 证据 |
|---|---|---|---|---|
| `clean-range-max-to-min` | clean | 区间取最高值 → 取最低值 | killed | FAILED tests/unit/test_clean.py::test_parse_monthly_salary[15-25K-25000.0] - ... |
| `clean-wan-unit` | clean | 「万」的单位倍数 10000 → 1000 | killed | FAILED tests/unit/test_clean.py::test_parse_monthly_salary[1.5\u4e07\xb713\u85aa-15000.0] |
| `clean-k-unit` | clean | 「K/千」的单位倍数 1000 → 100 | killed | FAILED tests/unit/test_clean.py::test_parse_monthly_salary[15-25K-25000.0] - ... |
| `clean-annual-months` | clean | 年薪折算：除以月数 → 乘以月数 | killed | FAILED tests/unit/test_clean.py::test_parse_monthly_salary[18-25\u4e07/\u5e74-20833.333333333332] |
| `clean-daily-rate` | clean | 日薪折算：乘工作日 → 除工作日 | killed | FAILED tests/unit/test_clean.py::test_parse_monthly_salary[100-200\u5143/\u5929-4350.0] |
| `clean-hourly-rate` | clean | 时薪折算：漏乘每日小时数 | killed | FAILED tests/unit/test_clean.py::test_parse_monthly_salary[10-20\u5143/\u65f6-3480.0] |
| `clean-exp-intern` | clean | 「N天/周」→ 实习 改成 → 未知 | killed | FAILED tests/unit/test_clean.py::test_normalize_experience - AssertionError: ... |
| `clean-exp-fresh` | clean | 应届归并 → 变成未知 | killed | FAILED tests/unit/test_clean.py::test_normalize_experience - AssertionError: ... |
| `clean-edu-months` | clean | 「N个月」的学历 → 未知 改成 → 本科 | killed | FAILED tests/unit/test_clean.py::test_normalize_education - AssertionError: a... |
| `clean-dedupe-keep` | clean | 去重只允许 first，拒绝 last（把合法配置判成非法） | killed | FAILED tests/unit/test_clean.py::test_clean_jobs_logs_last_kept_when_configured |
| `clean-range-contradiction` | clean | R3 区间矛盾判断反向 | killed | FAILED tests/unit/test_clean.py::test_clean_jobs_rules_and_label - assert 1 == 4 |
| `clean-drop-upper-bound` | clean | R4 去掉目标上限检查 | killed | FAILED tests/unit/test_clean.py::test_clean_jobs_drops_targets_outside_valid_range |
| `clean-keep-salary-columns` | clean | R9 不删除薪资原始列（泄漏风险） | documented | 等价变异：R9 的 drop 是防御层，最终列选择只保留 KEPT_COLUMNS + 目标列，输出里本来就没有薪资列；日志里的删除记录仍需要这层（见 docs/mutation-review.md） |
| `clean-split-13` | clean | 不剥离「·13薪」后缀 | killed | FAILED tests/unit/test_clean.py::test_parse_monthly_salary[1.5\u4e07\xb713\u85aa-15000.0] |
| `decision-cast-int` | decision | 点预测被截断成整数 | killed | FAILED tests/unit/test_decision.py::test_decide_returns_prediction_unchanged |
| `decision-round` | decision | 点预测被四舍五入 | killed | FAILED tests/unit/test_decision.py::test_decide_returns_prediction_unchanged |
| `decision-clip` | decision | 点预测被压到 0–1（把回归当成概率） | killed | FAILED tests/unit/test_decision.py::test_decide_returns_prediction_unchanged |
| `decision-sort` | decision | 返回前排序，破坏行顺序 | killed | FAILED tests/unit/test_decision.py::test_decide_preserves_row_order - assert ... |
