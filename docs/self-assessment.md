# 自评表

> 每人只填自己认领的模块与扩展项；每行必须有「文件路径 + 一条验证命令 + 预期输出」，不接受手抄数字。
> 报告类数字一律引用 `reports/eval.json`，本表不重复抄写。

## A｜数据与口径

### 1. 基础模块

| 模块 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| M1 问题定义与设计文档 | `docs/design.md`、`docs/adr/0001-split.md`、`docs/adr/0002-metric.md`、`docs/adr/0003-salary-regression.md`、`docs/adr/0004-target-salary-max.md` | `uv run python -c "import pathlib; print(pathlib.Path('docs/design.md').read_text(encoding='utf-8').count('不做什么'))"` | 输出 > 1；四口径、回归主指标、基线、≥3 条「不做什么」齐全 |
| M4 数据获取与校验 | `src/boss/data/fetch.py`、`tests/unit/test_fetch.py` | `uv run pytest tests/unit/test_fetch.py -q` | 全绿；指纹不符/文件缺失均抛 `FetchError` |
| M4 清洗规则与日志 | `src/boss/data/clean.py`、`data/processed/cleaning_log.json` | `uv run boss prepare` | 打印 R1–R10；R2 删 6,734、R3 删 17、R5 改 117、R6 改 480 |
| M4 切分与 manifest | `src/boss/data/split.py`、`src/boss/data/manifest.py`、`data/manifest.json` | `uv run pytest tests/unit/test_split.py -q` | 全绿；切分和=全量、目标均值偏差 ≤ 容差、实体交集为空 |
| M4 特征清单 | `configs/features.yaml`、`src/boss/features/build.py` | `uv run pytest tests/unit/test_features.py tests/unit/test_names.py -q` | 全绿；YAML 的 12 个 `model_features` 与 `MODEL_COLUMNS`、可读名逐列一致 |
| M4 prepare 子命令 | `src/boss/data/prepare.py`、`src/boss/cli.py` | `uv run boss prepare` | 退出码 0；三份 parquet + `data/manifest.json` + 清洗日志 |
| M4 可复现 | `data/manifest.json` | 连跑两次 `uv run boss prepare` 后比较 SHA256 | 两次 `manifest.json` 哈希完全一致 |

### 2. 扩展项：数据契约与防泄漏断言

| 扩展项 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| 数据 schema（pydantic，`strict=True`、`extra="forbid"`、不转换） | `src/boss/data/schema.py`、`configs/features.yaml` | `uv run pytest tests/unit/test_schema_contract.py -q` | 全绿；拼错键、非严格类型、越界取值、缺列均抛 `SchemaError` |
| 防泄漏断言：禁用列不进输入 | `schema.assert_no_banned_features`、`prepare.prepare` | `uv run pytest tests/unit/test_prepare.py::test_prepare_stops_before_writing_when_leakage_detected -q` | 全绿；抛 `LeakageError` 且未写出任何 parquet/manifest |
| 防泄漏断言：同一实体不跨切分 | `schema.assert_entities_disjoint`、`split.split_dataset` | `uv run pytest tests/unit/test_schema_contract.py::test_entity_cross_split_detected -q` | 全绿；`LeakageError` 的 `columns` 为实体键、`rows` 给出实体样例 |
| 目标契约 | `schema.assert_target_consistency` | `uv run pytest tests/unit/test_schema_contract.py -q` | 0 / 500000 / 字符串 / NaN 全部被拒 || 时间断言说明 | `docs/adr/0001-split.md`、`docs/design.md` 3.3 | 人工核对原始 20 列 | 数据无时间字段，按任务书「或」条款采用实体断言；不伪造时间列 |

### 3. 破坏实验（改坏一处 → 变红）

| # | 改坏了什么 | 怎么发现 | 结果 |
|---|---|---|---|
| 1 | 在 `features.yaml` 的 `model_features` 增加一个 source 指向薪资列的特征 | `test_prepare_stops_before_writing_when_leakage_detected` | 抛 `LeakageError`，且 `processed/train.parquet` 与 `manifest.json` 均未生成 |
| 2 | 把一条 `monthly_salary_max` 改成 0 或 500000 | `test_schema_contract` 的目标契约反例 | 抛 `LeakageError`，指出目标列与违规行 |
| 3 | 删除 `base.yaml` 的 `split.seed` | `prepare._get` | 抛 `ConfigError` 并指出 `split.seed`，不静默用默认值 |
| 4 | 从 `features.yaml` 的 `地区.allowed` 删掉「昆明」 | 加载 features 配置 | 抛 `SchemaError`：`slices.city_tier 未覆盖/越界 source=地区 的 allowed：越界 ['昆明']` |

### 4. 复用声明

- 使用开源库：pandas、scikit-learn（`train_test_split`、`Ridge`、`HistGradientBoostingRegressor`、`DummyRegressor`）、pydantic、PyYAML、openpyxl、pyarrow；未复制第三方项目代码。
- 原始数据来源与许可见 `src/boss/data/fetch.py` 与 `data/manifest.json` 的 `provenance`；原始文件不进 Git。
- 文档中的指标数字以 `reports/eval.json`（B 生成）为准，本表不复写。

## C｜工程、模型包与质量

### 1. 基础模块

| 模块 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| M2 仓库骨架 | `pyproject.toml`、`uv.lock`、`.python-version`、`.gitignore`、`src/boss/cli.py` | `uv run boss --help` | 退出码 0；列出 prepare/train/explain/predict/registry/serve 六条子命令 |
| M7 模型包（最小版，Day2 交 D） | `src/boss/bundle/{metadata,save,load}.py`、`docs/specs/bundle.md` | `uv run pytest tests/unit/test_bundle_roundtrip.py -q` | 14 passed；产物是 `model.joblib` + `metadata.json` 两件套，`bundle_id` 为内容指纹 |
| M7 加载核对 | `bundle.load.load_bundle` | 删 `metadata.json` 里 `features` 的一列后 `load_bundle` | 抛 `BundleError` 且信息里出现缺失列名；依赖主次版本不符时列出「包内 / 当前」 |
| M7 推理入口（predict） | `src/boss/predict.py`、`src/boss/features/contract.py` | `uv run pytest tests/unit/test_predict_validation.py -q` | 15 passed；缺列/类型/越界/禁用列/空批量各自抛 `PredictError` 且带字段名；`expected_value + Σ贡献 == prediction` |
| M7 CLI `predict` | `src/boss/cli.py` 的 `predict` 子命令 | `uv run boss predict --input samples.csv` | 退出码 0；逐行输出 `prediction/decision/explanation` 的 JSON；删一列 → 退出码 2 且 stderr 指名字段 |
| M8 一条命令质量门 | `scripts/ci.py`、`configs/base.yaml` 的 `quality` 段 | `uv run python scripts/ci.py` | 最后一行「全部 5 项检查通过（覆盖率门槛 60%、契约下限 3 条）」；ruff/mypy --strict/import-linter/pytest 全绿 |
| M8 端到端冒烟 | `tests/e2e/test_pipeline.py` | `uv run pytest tests/e2e/test_pipeline.py -q` | 5 passed；合成 1500 行 xlsx 跑通 prepare→train→predict，不读真实 `data/` |
| C8 严格门 | `scripts/ci.py`、`configs/base.yaml` 的 `quality` 段、`pyproject.toml` | `uv run python scripts/ci.py` | 门槛只有一处：覆盖率下限、契约条数、道数、`mypy_strict` 全部从 `quality` 读；`pyproject` 不再写 `fail_under` |
| C9 守门测试 | `tests/architecture/test_guards.py` | `uv run pytest tests/architecture/test_guards.py -q` | 7 passed；调低门槛、删契约、放宽 strict、增减质量门道数、`sys.path` 花招各自变红 |
| C10 变异测试 | `scripts/mutate.py`、`reports/mutation/report.json`、`docs/mutation-review.md` | `uv run python scripts/mutate.py` | 两个步骤（`clean.py` 14 个 + `decision.py` 4 个）合计 18 个变异体：17 被抓、1 个等价变异写明理由，退出码 0 |

### 2. 断言反例（每条都有对应测试）

| # | 改坏了什么 | 测试 | 预期 |
|---|---|---|---|
| 1 | 删掉 `metadata.json` 里 `features` 的一列 | `test_feature_list_mismatch_lists_missing_columns` | `BundleError` 指出缺少的列名 |
| 2 | 调换 `features` 里两列的顺序 | `test_feature_order_mismatch_is_rejected` | `BundleError`：列顺序不同 |
| 3 | 把 `dependencies["scikit-learn"]` 改成 `0.1` | `test_dependency_mismatch_is_rejected` | `BundleError` 列出包内 0.1 与当前版本 |
| 4 | 往 `model.joblib` 追加字节 | `test_tampered_model_bytes_are_rejected` | `BundleError`：内容指纹不符 |
| 5 | 元数据里拼错键（`modle_name`） | `test_metadata_with_unknown_key_is_rejected` | `BundleError` 指出 `modle_name`（`extra="forbid"`） |
| 6 | 输入里删掉「地区」 | `test_missing_field_names_the_column` | `PredictError`：`missing_field`，`field="地区"` |
| 7 | 把「地区」改成「火星」 | `test_out_of_range_value_is_rejected` | `PredictError`：`out_of_range`，信息含越界值 |
| 8 | 输入里塞一列「最高」 | `test_banned_field_is_rejected_with_reason` | `PredictError`：`banned_feature`，信息带禁用原因 |

### 3. 破坏实验（改坏一处 → 变红，做完立即还原）

| # | 改坏了什么 | 怎么发现 | 结果 |
|---|---|---|---|
| 1 | 把 `quality.coverage_min` 从 60 改成 40 | `test_coverage_threshold_cannot_be_lowered` | 1 failed：`覆盖率门槛被调低到 40%，历史基线是 60%`；还原后 7 passed |
| 2 | 给 `src/boss/cli.py` 加一个没用的 `import platform` | `uv run python scripts/ci.py` 第 1 道（ruff F401） | 质量门在第一步退出码 1（`F401 platform imported but unused`）；删掉后全绿 |

### 4. 待补（未完成前不认领）

- README 的「干净环境复现」仍需在一台没有 `.venv` 的机器上按步骤实测一次（本机已有缓存环境）。

### 5. 复用声明

- 使用开源库：joblib（模型序列化）、pydantic（元数据契约）、scikit-learn（Pipeline）。未复制第三方项目代码。

## B｜模型、评估与解释

### 1. 基础模块

| 模块 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| M3 配置与可复现 | `configs/base.yaml`、`src/boss/config.py`、`src/boss/evaluation/train.py` | `uv run pytest tests/unit/test_config.py tests/unit/test_train_repro.py -q` | 全绿；拼错键/错类型抛 `ConfigError` 并指出键名；连跑两次 `boss train` 后 `reports/eval.json` 哈希一致 |
| M5 训练、基线与评估 | `src/boss/evaluation/{train,metrics,decision,report,guard}.py`、`reports/eval.json`、`reports/compare.md` | `uv run boss train` | `dummy`/`ridge`/`histgb` 同表；MAE/RMSE/R² 三项；生产模型按验证集主指标选；测试集由 `SealedTestSet` 只取一次 |
| M6 模型解释 | `src/boss/explain/*`、`tests/unit/test_explain_additivity.py`、`reports/shap/`（运行后生成） | `uv run boss explain --index 0` | 打印 `加和校验：OK`，`diff ≤ explain.additivity_tolerance`；`reports/eval.md` 有 SHAP 与置换重要性对照及差异原因 |

### 2. 扩展项：多模型对比与插件注册表（X1）

| 扩展项 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| X1 第一档：≥3 个模型同口径对比 | `configs/base.yaml` 的 `models.active`、`reports/compare.md` | `uv run boss train` | 对比表含 `dummy`（基线）、`ridge`、`histgb`，同一验证/测试口径 |
| X1 第二档：加模型只加一个文件 | `src/boss/models/__init__.py`、`src/boss/models/registry.py`、`tests/unit/test_registry.py` | `uv run pytest tests/unit/test_registry.py -q` | 全绿；临时目录新增插件文件后自动登记，调用方一行不改 |

### 3. 复用声明

- 使用开源库：scikit-learn（`Pipeline`/`Ridge`/`HistGradientBoostingRegressor`/`DummyRegressor`）、shap、matplotlib；未复制第三方项目代码。
- 模型包字段与报告口径来自 `docs/specs/bundle.md`，由本项目自行实现。

## D｜上线、服务与协作

### 1. 基础模块

| 模块 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| M9 与编程智能体协作 | `AGENTS.md`、`docs/ai-log.md` | 人工核对 | `AGENTS.md` 写清项目目标/完成标准/禁区/约定；`ai-log.md` 有 12 段四要素提示词、13 个「AI 写错了、我发现了」实例 |

### 2. 扩展项：推理服务（X8）

| 扩展项 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| X8 第一档：单条预测 + 健康检查 + TestClient | `src/boss/service/main.py`、`tests/acceptance/test_service.py`、`docs/specs/serve.md` | `uv run pytest tests/acceptance/test_service.py -q` | 全绿；`/health`、`/predict` 可用，返回预测 + 决策 + 解释 |
| X8 第二档：批量上限、请求模型由特征清单生成、错误码、启动核对、服务不依赖训练代码 | `src/boss/service/{schemas,deps,errors}.py`、`configs/base.yaml` 的 `service.max_batch_size`、`pyproject.toml` 的分层契约 | `uv run pytest tests/acceptance/test_service.py -q` 与 `uv run lint-imports` | 缺字段 422 带字段名；批量 >1000 → 413；无包 → 503；包不符启动失败；3 条分层契约 KEPT |

### 3. 扩展项：注册、门禁与回退（X9）

| 扩展项 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| X9 第一档：注册表 + challenger/champion 别名 | `src/boss/registry/{store,audit}.py`、`models/registry/aliases.json`、`docs/specs/registry.md` | `uv run boss registry add --bundle models/bundle-histgb --actor test --reason 验收` | 退出码 0；生成 `histgb/vN`，challenger 指向它 |
| X9 第二档：三条门禁、晋升/回退、审计先行 | `src/boss/registry/{gate,store}.py`、`tests/acceptance/test_registry_gate.py` | `uv run pytest tests/acceptance/test_registry_gate.py -q` | 全绿；基线/现任/切片任一不过即拒绝晋升；回退一条命令；每次状态变化先写 `audit.jsonl` |

### 4. 扩展项：页面（X10）

| 扩展项 | 证据 | 验证命令 | 预期 |
|---|---|---|---|
| X10：单条评估页面 + 四态 + schema 驱动 | `services/web/{index.html,app.js,styles.css}`、`tests/acceptance/test_web.py`、`docs/specs/web.md` | `uv run pytest tests/acceptance/test_web.py -q` | 全绿；页面与静态资源 200；`/schema` 生成 8 个控件；加载/空/出错/离线四态入口存在 |

### 5. 暂不认领

- 漂移检测（X12）、可观测性（X14）：未实现，不认领。
