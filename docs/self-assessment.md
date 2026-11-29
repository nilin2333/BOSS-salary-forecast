# 自评表

> 每人只填自己认领的模块与扩展项；每行必须有「文件路径 + 一条验证命令 + 预期输出」，不接受手抄数字。
> 报告类数字一律引用 `reports/eval.json`，本表不重复抄写。

## A｜数据与口径

### 1. 基础模块

| 模块 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| M1 问题定义与设计文档 | `docs/design.md`、`docs/adr/0001-split.md`、`docs/adr/0002-metric.md` | `uv run python -c "import pathlib; print(pathlib.Path('docs/design.md').read_text(encoding='utf-8').count('不做什么'))"` | 输出 > 1；四口径、主指标、朴素基线、≥3 条「不做什么」齐全 |
| M4 数据获取与校验 | `src/boss/data/fetch.py`、`tests/unit/test_fetch.py` | `uv run pytest tests/unit/test_fetch.py -q` | 4 passed；指纹不符/文件缺失均抛 `FetchError` |
| M4 清洗规则与日志 | `src/boss/data/clean.py`、`data/processed/cleaning_log.json` | `uv run boss prepare` | 打印 R1–R10；R2 删 6,734、R3 删 17、R5 改 117、R6 改 480 |
| M4 切分与 manifest | `src/boss/data/split.py`、`src/boss/data/manifest.py`、`data/manifest.json` | `uv run pytest tests/unit/test_split.py -q` | 6 passed；切分和=全量、分层偏差 ≤ 容差、实体交集为空 |
| M4 特征清单 | `configs/features.yaml`、`src/boss/features/build.py` | `uv run pytest tests/unit/test_features.py tests/unit/test_names.py -q` | 全绿；YAML 的 12 个 `model_features` 与 `MODEL_COLUMNS`、可读名逐列一致 |
| M4 prepare 子命令 | `src/boss/data/prepare.py`、`src/boss/cli.py` | `uv run boss prepare` | 退出码 0；三份 parquet + `data/manifest.json` + 清洗日志 |
| M4 可复现 | `data/manifest.json` | 连跑两次 `uv run boss prepare` 后比较 SHA256 | 两次 `manifest.json` 哈希完全一致（实测 `EC29CD37…62AD0F`） |

### 2. 扩展项：数据契约与防泄漏断言

| 扩展项 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| 数据 schema（pydantic，`strict=True`、`extra="forbid"`、不转换） | `src/boss/data/schema.py`、`configs/features.yaml` | `uv run pytest tests/unit/test_schema_contract.py -q` | 全绿；拼错键、非严格类型、越界取值、缺列均抛 `SchemaError` |
| 防泄漏断言：禁用列不进输入 | `schema.assert_no_banned_features`、`prepare.prepare` | `uv run pytest tests/unit/test_prepare.py::test_prepare_stops_before_writing_when_leakage_detected -q` | 1 passed；抛 `LeakageError` 且未写出任何 parquet/manifest |
| 防泄漏断言：同一实体不跨切分 | `schema.assert_entities_disjoint`、`split.split_dataset` | `uv run pytest tests/unit/test_schema_contract.py::test_entity_cross_split_detected -q` | 1 passed；`LeakageError` 的 `columns` 为实体键、`rows` 给出实体样例 |
| 标签口径严格性 | `schema.assert_label_consistency` | `uv run pytest tests/unit/test_schema_contract.py::test_label_consistency_rejects_non_binary_labels -q` | 1.9 / 0.9 / -1 / 2 全部被拒，不被 `astype` 静默截断 |
| 时间断言说明 | `docs/adr/0001-split.md`、`docs/design.md` 3.3 | 人工核对原始 20 列 | 数据无时间字段，按任务书「或」条款采用实体断言；不伪造时间列 |

### 3. 破坏实验（改坏一处 → 变红）

| # | 改坏了什么 | 怎么发现 | 结果 |
|---|---|---|---|
| 1 | 在 `features.yaml` 的 `model_features` 增加一个 source 指向薪资列的特征 | `test_prepare_stops_before_writing_when_leakage_detected` | 抛 `LeakageError`，且 `processed/train.parquet` 与 `manifest.json` 均未生成 |
| 2 | 把一条 `high_salary` 改成 1.9（期望 1） | `test_label_consistency_rejects_non_binary_labels` | 旧实现会 `astype("int8")` 成 1 放行；现抛 `LeakageError` |
| 3 | 删除 `base.yaml` 的 `split.seed` | `prepare._get` | 抛 `ConfigError` 并指出 `split.seed`，不静默用默认值 |
| 4 | 从 `features.yaml` 的 `地区.allowed` 删掉「昆明」 | 加载 features 配置 | 抛 `SchemaError`：`slices.city_tier 未覆盖/越界 source=地区 的 allowed：越界 ['昆明']` |

### 4. 复用声明

- 使用开源库：pandas、scikit-learn（`train_test_split`）、pydantic、PyYAML、openpyxl、pyarrow；未复制第三方项目代码。
- 原始数据来源与许可见 `src/boss/data/fetch.py` 与 `data/manifest.json` 的 `provenance`；原始文件不进 Git。
- 文档中的指标数字以 `reports/eval.json`（B 生成）为准，本表不复写。
