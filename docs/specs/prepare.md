# 规格卡：`boss prepare`（数据准备）

> 负责人：A　阶段：P1–P2　实现：[prepare.py](../../src/boss/data/prepare.py)、[clean.py](../../src/boss/data/clean.py)、[split.py](../../src/boss/data/split.py)、[manifest.py](../../src/boss/data/manifest.py)、[schema.py](../../src/boss/data/schema.py)
> 口径依据：[design.md](../design.md) 3.1–3.3、[ADR 0001](../adr/0001-split.md)

## 目标

一条命令把原始 xlsx 变成「可训练、可追溯、可复现」的三份数据与一份 manifest；口径数字全部来自配置，代码里没有魔法数字。

## 输入

| 输入 | 归属 | 用途 |
|---|---|---|
| `configs/base.yaml` | B | `paths.*`、`label.*`、`split.*`、`clean.dedup_keep` |
| `configs/features.yaml` | A | `input_fields` / `model_features` / `banned_features` / `slices`；由 pydantic `extra="forbid", strict=True` 校验 |
| `data/raw/boss直聘数据.xlsx` | 不入 Git | 3 个 sheet；sha256 记录进 manifest |

## 输出

| 产物 | 说明 |
|---|---|
| `data/processed/{train,val,test}.parquet` | 清洗后数据，含 `monthly_salary`、`high_salary`；不含任何薪资原始列 |
| `data/manifest.json` | 原始 sha256、行数、sheet 分布、各切分行数/标签分布/列清单/内容指纹、配置与特征指纹、清洗规则计数 |
| `data/processed/cleaning_log.json` | R1–R10 每条规则的影响行数与说明 |

## 只做

1. 合并 3 个 sheet（R1），按 `(公司名称,职位,地区)` 去重（R2），删「最高 < 最低」（R3）；
2. 从 `薪酬` 文本解析月薪中位数并构造标签（R4/R8），删除薪资原始列（R9）；
3. 修复两处采集串列：学历「N个月」→未知（R5），经验「N天/周」→实习（R6）；
4. 防泄漏断言 + 字段契约校验（R10，全部在切分与实体断言之后执行）：
   - 禁用列 / 薪资关键词不得出现在输入字段与 `build_features` 的输出；
   - 三个切分实体键两两不相交；
   - `high_salary` 必须严格等于 `monthly_salary >= label.salary_threshold_cny`，且原始取值只能是 0/1；
   - 清洗后数据符合 `input_fields` 的 dtype 与 allowed 取值（只校验，不转换）；
   - `build_features` 的输出列与 `model_features` 的名称、顺序、类型完全一致；
5. 按标签分层 70/15/15（`split.*`），校验每份行数下限与分层容差；
6. 写 parquet + manifest + 清洗日志；同一配置重复执行，manifest 逐字节一致。

## 不做

- 不做特征编码、不训练、不评估、不写 `reports/`（B 的 `boss train`）；
- 不下载原始数据（`fetch` 步骤单独做，README 给下载方式与 sha256）；
- 不改 `configs/base.yaml`（B 的文件）；缺键时明确报错，不静默用默认值；
- 不在切分后重新拟合任何预处理（预处理属于 Pipeline，只在训练集 fit）。

## 完成标准与验收命令

| 检查 | 命令 | 预期 |
|---|---|---|
| 单测 | `uv run pytest tests/unit/test_clean.py tests/unit/test_split.py tests/unit/test_schema_contract.py tests/unit/test_features.py tests/unit/test_prepare.py -q` | 全绿（A 的 8 个测试文件共 73 passed） |
| 端到端 | `uv run boss prepare` | 三份 parquet + manifest + cleaning_log；日志出现 R1–R10 |
| 可复现 | 连跑两次 `boss prepare` | `data/manifest.json` 的 SHA256 一致 |
| 防泄漏反例 | `features.yaml` 的 `model_features` 临时加 `average_salary` | 抛 `LeakageError`，指出列名 |
| 实体反例 | 把同一 `(公司,职位,地区)` 复制到两个切分再校验 | 抛 `LeakageError`（实体跨切分） |
| 标签反例 | 手工改一条 `high_salary` 与月薪不符 | 抛 `LeakageError`（标签口径） |
| 配置缺键 | 删掉 `base.yaml` 的 `split.seed` | 报错指出 `split.seed`，不继续执行 |
| 口径一致 | 随机抽 `split.seed` / `label.salary_threshold_cny` / `split.entity_keys` | 文档、配置、代码三处同一个值 |

## 错误契约

- 配置缺键：`ConfigError`，消息含完整键名与「负责人：B」；
- 数据/特征不合约：`SchemaError`，消息含列名、实际类型或越界取值样例；
- 泄漏：`LeakageError`，消息含规则名、列名、行号或实体样例；
- 缺 `openpyxl`：提示「请 C 在 pyproject.toml 增加 openpyxl 依赖」，不静默失败。

## 已知依赖

- `base.yaml` 已由 A 补齐 `paths/label/split/clean` 最小可用配置，B 负责后续超参、门禁与质量门槛；缺键时明确报错，不静默用默认值；
- `boss` 命令行入口由 C 在 `cli.py` / `pyproject.toml` 挂载，`prepare` 已接通；`train / explain / predict / registry / serve` 仍未实现。
