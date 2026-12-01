# 规格卡：推理服务 `boss serve`（D｜M10 服务）

> 负责人：D　阶段：P0 定稿（先写卡再写码）
> 实现：[service/main.py](../../src/boss/service/main.py)、[schemas.py](../../src/boss/service/schemas.py)、[errors.py](../../src/boss/service/errors.py)、[deps.py](../../src/boss/service/deps.py)、[cli.py](../../src/boss/cli.py) 的 `serve` 分支、[tests/acceptance/test_service.py](../../tests/acceptance/test_service.py)
> 上位口径：[design.md](../design.md) §3.4（回归点预测）、§4（MAE）；[features.yaml](../../configs/features.yaml)（字段唯一真相）；[base.yaml](../../configs/base.yaml)（路径、单位、批量上限）

## 目标

一条 `boss serve` 起 HTTP 服务，加载**已打包**的模型（不训练、不重算特征），把一条岗位表单变成「预测月薪上限 + 决策 + 逐特征贡献」；请求不合规被拦住并指出字段名；包与当前特征清单/依赖不符时**拒绝启动**。

三个可验收效果：

1. 缺字段返回 422，响应体 `field` 直接指出缺哪一列；
2. 批量超上限返回 413，`message` 写明实际条数与上限；
3. 改坏 `metadata.features` 后启动失败，打印差异并以非 0 退出码结束，不监听端口。

## 输入与接口契约

### 配置与数据（只读）

| 输入 | 归属 | 本卡用到的键 |
|---|---|---|
| `configs/base.yaml` | B | `paths.models_dir`、`label.name`、`label.unit`、`metrics.primary`、`decision.rule`、`service.max_batch_size` |
| `configs/features.yaml` | A | `input_fields`（`/schema` 与请求模型的唯一来源）、`model_features`（启动核对的唯一来源） |
| 模型包目录 | C | `models/registry/<name>/<version>/`（champion）或 `models/bundle-<production>/` |

`service.max_batch_size` 是本模块唯一的运行参数数字，必须进 `base.yaml` 并由 `AppConfig` 校验（`extra="forbid"`）；缺失时启动抛 `ConfigError` 指出键名，**不默认 1000**。

### C 提供的模型包契约（D 只消费）

```python
from boss.bundle.load import load_bundle

loaded = load_bundle(path)  # 校验失败抛 BundleError
loaded.model  # 已拟合 Pipeline
loaded.metadata  # 下列字段必须齐全
```

| 字段 | 用途 |
|---|---|
| `model_name` | 选择生产模型、审计里的模型名 |
| `features` | 有序模型列；与 `model_features` 逐列比对 |
| `decision` | `{"rule": "point_estimate"}`，与 `decision.rule` 比对 |
| `contribution_unit` | 必须等于 `label.unit`（当前 `cny_per_month`） |
| `primary_metric` | 与 `metrics.primary` 比对 |
| `metrics` | 评估快照 `test_metrics` / `val_metrics` / `slices`；登记时与 `reports/eval.json` 逐键核对 |
| `config_fingerprint` / `data_fingerprint` | `/health` 展示与排障；**不作为启动拦截条件** |
| `dependencies` | `python`、`scikit-learn`、`pandas`、`numpy`、`shap` 版本字符串 |

### C 提供的推理函数契约

```python
from boss.predict import predict_one, predict_many

predict_one(loaded, record: dict, *, explain: bool = True) -> dict
predict_many(loaded, records: list[dict], *, explain: bool = False) -> list[dict]
```

返回结构（服务只做重命名与包装，不改数值、不四舍五入）：

```json
{
  "prediction": 23456.78,
  "decision": {"rule": "point_estimate"},
  "explanation": {
    "expected_value": 16225.84,
    "unit": "cny_per_month",
    "contributions": [
      {"feature": "city", "readable": "城市", "value": 1832.5},
      {"feature": "experience", "readable": "工作经验", "value": -640.2}
    ]
  }
}
```

`contributions` 顺序 = `model_features` 顺序，长度等于模型列数；`explain=False` 时 `explanation` 为 `null`。服务不得直接 `import boss.explain`。

## 启动与版本选择

`boss serve [--host 127.0.0.1] [--port 8000] [--bundle PATH]`

模型来源优先级：

1. `--bundle PATH`（显式目录，排障/验收用）；
2. `models/registry/aliases.json` 的 `champion` 指向的版本目录；
3. `models/bundle-<models.production>`（尚未注册 champion 时的回退）。

启动核对（任一不符 → stderr 打印差异表、退出码 2、不监听端口，**不降级运行**）：

| 核对项 | 规则 |
|---|---|
| 特征清单 | `metadata.features` 与 `model_features` **名称、顺序、数量**完全一致 |
| 决策规则 | `metadata.decision.rule` == `decision.rule` |
| 贡献单位 | `metadata.contribution_unit` == `label.unit` |
| 主指标 | `metadata.primary_metric` == `metrics.primary` |
| 依赖版本 | python 为 `3.12`；`scikit-learn`/`pandas`/`numpy`/`shap` 的**主次版本**一致（patch 不比对） |
| 包可加载 | `load_bundle` 成功，`loaded.model` 具备 `predict` |

不核对 `config_fingerprint`：`base.yaml` 还有门禁、质量门槛等与推理无关的键，指纹变化不应让旧模型失效；指纹只在 `/health` 展示。

启动成功打印一行（验收用 `grep`）：

```text
[serve] loaded bundle=histgb/v1 source=registry config_fp=<64位> data_fp=<64位> champion=histgb/v1
```

`--bundle` 直载时 `bundle=histgb/histgb-<配置指纹8位>-<数据指纹8位> source=explicit champion=null`；走第 3 条时 `source=bundle`。`/health` 的 `model.source` 取同一枚举：`registry` / `explicit` / `bundle`。

## 接口规格（4 个）

通用约定：`Content-Type: application/json; charset=utf-8`；字段名就是中文原始列名（UTF-8，不转义）；失败响应统一 `{"code","message","field"?}`。

### GET `/health`

```json
{
  "status": "ok",
  "champion": "histgb/v1",
  "model": {
    "name": "histgb", "version": "v1", "source": "registry",
    "config_fingerprint": "...", "data_fingerprint": "...",
    "contribution_unit": "cny_per_month",
    "dependencies": {"python": "3.12", "scikit-learn": "1.9.1", "pandas": "3.1.1", "numpy": "2.2.0", "shap": "0.54.1"}
  }
}
```

503：模型包运行期不可用（`code=bundle_unavailable`）。生产启动已拦掉不符的包，503 只出现在测试注入 `create_app(bundle=None)` 的场景。

### GET `/schema`

由 `input_fields` **运行时推导**，页面控件与请求模型都从这里来，服务与前端不得再抄字段表。

```json
{
  "target": {"name": "monthly_salary_max", "unit": "cny_per_month"},
  "model_version": "v1",
  "batch_limit": 1000,
  "fields": [
    {
      "name": "职位", "label": "职位名称", "dtype": "string", "required": true,
      "widget": "text", "allowed": null,
      "help": "自由文本；派生 title_type / is_senior / is_architect / is_intern / is_urgent"
    }
  ]
}
```

| `input_fields` 形态 | `widget` | 页面表现 |
|---|---|---|
| `dtype: string` | `text` | 单行文本框 |
| `dtype: categorical` 且给出 `allowed` | `select` | 下拉框，选项按 `allowed` 原顺序，首项为「请选择」空值 |
| `dtype: categorical` 且无 `allowed`（当前仅「公司类型」） | `text` | 文本框；开放集合交给 `OneHotEncoder(handle_unknown="ignore")` |

`required: true` 只表示**键必须出现**，不表示值不可为空；空串是合法值（`技能要求` 缺失即空串，派生计数为 0）。`help` 原样取 `note`。`batch_limit` 取 `service.max_batch_size`。

### POST `/predict`（单条，带解释）

请求体的键集合必须**恰好等于** `input_fields`（`extra="forbid"`，多一个键也报 422）：

```json
{
  "职位": "高级后端开发工程师",
  "地区": "杭州",
  "公司类型": "互联网",
  "公司规模": "1000-9999",
  "工作经验": "3-5年",
  "学历要求": "本科",
  "技能要求": "Python Go MySQL Redis"
}
```

200：

```json
{
  "model": {"name": "histgb", "version": "v1", "config_fingerprint": "..."},
  "prediction": {"target": "monthly_salary_max", "value": 23456.78, "unit": "cny_per_month"},
  "decision": {"rule": "point_estimate"},
  "explanation": {
    "expected_value": 16225.84,
    "unit": "cny_per_month",
    "contributions": [
      {"feature": "city", "readable": "城市", "value": 1832.5},
      {"feature": "experience", "readable": "工作经验", "value": -640.2}
    ]
  }
}
```

- `prediction.value` 是浮点元/月，不裁剪到合法区间、不取整（展示层自己格式化）。
- `expected_value + Σ contributions.value == prediction.value`（容差 `explain.additivity_tolerance`，服务侧可测的不变量）。
- `model.version`：champion 来源时为注册表版本；直载或自动找包时为包内 `metadata.version`（旧包无版本时 `unversioned`）。

### POST `/predict/batch`（批量，不含解释）

```json
{"items": [ { ...单条请求对象... }, { ... } ]}
```

- `items` 长度 `1 .. service.max_batch_size`；超限 413，空数组 422。
- 全部通过校验才执行（全有或全无）：任一条不合法 → 422，`field` 用 JSON 路径，如 `items[3].地区`。
- 批量不返回逐条 SHAP 解释（1000 条不可接受）；需要解释走单条。

200：

```json
{
  "model": {"name": "histgb", "version": "v1", "config_fingerprint": "..."},
  "count": 2,
  "items": [
    {"index": 0, "prediction": {"target": "monthly_salary_max", "value": 23456.78, "unit": "cny_per_month"}, "decision": {"rule": "point_estimate"}},
    {"index": 1, "prediction": {"target": "monthly_salary_max", "value": 12800.0, "unit": "cny_per_month"}, "decision": {"rule": "point_estimate"}}
  ]
}
```

## 错误码表

| HTTP | `code` | 触发条件 | `field` | `message` 要求 |
|---|---|---|---|---|
| 400 | `invalid_input` | 请求体不是合法 JSON，或顶层不是对象 | 无 | 说明解析失败位置，不回显整段请求体 |
| 413 | `batch_too_large` | `len(items) > service.max_batch_size` | `items` | 含实际条数与上限 |
| 422 | `validation_error` | 缺字段、未知字段、类型错、枚举越界、批量空数组 | JSON 路径：`地区`、`items[3].地区` | 保留 pydantic 原始错误文案，附字段名 |
| 503 | `bundle_unavailable` | 运行期无可用模型包 | 无 | 说明原因与启动日志位置 |

实现约束：必须自定义 `RequestValidationError` handler，把默认 `detail: [...]` 压平成上表结构；测试断言**顶层 `code` 与 `field`**。取值域、字段类型全部来自 `features.yaml`。

## 只做

1. `create_app(bundle=None)` 工厂 + `deps` 启动装载（版本选择、六项核对、启动日志、退出码 2）；
2. 四个接口：`/predict`、`/predict/batch`、`/health`、`/schema`；
3. 请求模型由 `input_fields` 用 pydantic `create_model` 生成（`extra="forbid"`、枚举取 `allowed`）；
4. 统一错误体与四个错误码；
5. FastAPI 把 `services/web` 挂在 `/`（见 [web.md](web.md)）；
6. `tests/acceptance/test_service.py` 覆盖：正常预测、缺字段 422、未知字段 422、枚举越界 422、批量 1001 条 413、无包 503、`/schema` 与 `input_fields` 一致；
7. `cli.py` 只增加 `serve` 参数与分发，不改 `COMMANDS` 与其他分支。

## 不做

- 不在服务里重算特征、不做 `df.apply` 拼列；只调 `predict_one/predict_many`（红线）；
- 不 `import boss.data` / `boss.models` / `boss.evaluation`；
- 不返回概率、阈值、档位；
- 不裁剪、不四舍五入预测值，不在服务层做业务阈值；
- 不做鉴权、限流、异步任务、数据库、监控上报；
- 不把 `metadata.json` 的特征清单再拷一份到服务代码或前端；
- 不在缺 `service.max_batch_size` 时静默用默认值。

## 完成标准与验收命令

| 验收点 | 命令 / 操作 | 预期 |
|---|---|---|
| 启动 | `uv run boss serve --port 8000` | 打印 `[serve] loaded bundle=<name>/<version> source=registry ...`；`curl.exe http://127.0.0.1:8000/health` → 200 且 `status=ok` |
| 接口清单 | `curl.exe http://127.0.0.1:8000/openapi.json` | 只暴露 4 个业务路径 |
| schema 来源 | `uv run pytest tests/acceptance/test_service.py::test_schema_matches_features_yaml -q` | `/schema.fields` 与 `input_fields` 的名称集合、`allowed`、`required`、`label` 一致；`batch_limit == service.max_batch_size` |
| 缺字段 | POST `/predict` 去掉 `地区` | 422，`code=validation_error`，`field="地区"` |
| 未知字段 | POST `/predict` 加 `"foo": 1` | 422，`field="foo"` |
| 枚举越界 | `"地区": "火星"` | 422，`field="地区"` |
| 批量上限 | POST `/predict/batch` 传 1001 条 | 413，`code=batch_too_large`，`message` 含 1001 与上限 |
| 批量空数组 | `{"items": []}` | 422，`field="items"` |
| 加和不变量 | 单条请求响应 | `abs(expected_value + Σvalue − prediction.value) <= explain.additivity_tolerance` |
| 包不符拒绝启动 | 把 `metadata.features` 删一列后 `boss serve` | stderr 打印缺失列，退出码 2，端口未监听 |
| 依赖不符拒绝启动 | 把 `dependencies["scikit-learn"]` 改成 `0.1` | 退出码 2，差异表指出 `scikit-learn` |
| 分层契约 | `uv run lint-imports` | 三条契约 KEPT，service 未 import 训练代码 |
| 服务测试 | `uv run pytest tests/acceptance/test_service.py -q` | 11 passed；用 `tests/conftest.py` 的合成小数据与临时 bundle，不读真实 `data/` |

## 错误契约（内部异常 → HTTP）

| 内部异常 | 位置 | 映射 |
|---|---|---|
| `ServiceError(code, status, message, field=None)` | `service/errors.py` | 由 handler 渲染统一错误体 |
| `InvalidInputError` | 手工解析请求/兜底 | 400 |
| `BatchTooLarge` | 批量入口 | 413 |
| `BundleUnavailableError` | deps | 503 |
| `BundleStartupError` | deps 核对 | 启动失败，退出码 2 |
| `ConfigError`（缺 `service.max_batch_size`） | `boss.config` | 启动失败，退出码 2，消息含键名 |

## 已知依赖与握手

| 依赖 | 内容 | 谁先谁后 |
|---|---|---|
| C：模型包 | `bundle.save/load` + 上表 metadata 字段 | C → D |
| C：推理函数 | `predict_one/predict_many` 返回上表结构 | C → D |
| C：依赖 | `fastapi`、`uvicorn` 已锁定；TestClient 需 `httpx`（dev 组） | C |
| B：配置 | `base.yaml` 的 `service.max_batch_size` 与 `AppConfig` 校验，同一次提交 | B → D |
| A：字段 | `input_fields` / `model_features` 保持唯一真相；增删字段后服务与页面自动跟随 | 长期 |
| 本组 | 门禁与注册表见 [registry.md](registry.md)；页面四态见 [web.md](web.md) | D 内部 |
