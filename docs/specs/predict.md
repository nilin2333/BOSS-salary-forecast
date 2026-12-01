# 规格卡：推理入口 `predict`（C｜M7 / C4）

> 状态：**已实现**（`src/boss/predict.py` + `tests/unit/test_predict_validation.py`）。
> `boss predict --input <csv>` 已接进 CLI；`explain=True` 需要模型包里有背景数据。
> 消费者：D 的服务（`docs/specs/serve.md`「C 提供的推理函数契约」）。
> 上游依赖：A 的 `features.build.build_features`、B 的 `explain.one`、C 的 `bundle.load_bundle`。

## 1. 目标

模型包能加载只是前提；本卡解决「拿一条新岗位数据问它值多少钱」这条路径：

- 输入是**原始字段**（中文列名），不是模型列；特征工程调 A 的 `build_features`，**不重抄**；
- 缺列、类型错、取值越界**不静默填充**，抛出能定位到字段的错误；
- 一次调用同时返回预测、决策和逐特征贡献，服务不需要自己拼解释。

## 2. 接口

```python
from boss.predict import predict_one, predict_many, PredictError

predict_one(bundle: Bundle, record: Mapping[str, Any], *, explain: bool = True) -> dict[str, Any]
predict_many(bundle: Bundle, records: Sequence[Mapping[str, Any]], *,
             explain: bool = False) -> list[dict[str, Any]]
```

- `bundle` 是 `boss.bundle.Bundle`（`load_bundle` 的返回值），函数不自己训练、不自己加载目录；
- `record` 的键是 `configs/features.yaml` 的 `input_fields`（原始中文列名），缺一个就报错；
- `explain=False` 时不跑 SHAP，返回里 `explanation` 为 `None`（批量走这条，避免 N 条解释拖慢接口）。

## 3. 输入校验（顺序固定，错误信息必须可用）

校验规则来自 `features.yaml`，读取走 `boss.features.contract.load_features_contract()`
（推理侧只读契约：predict 与 D 的服务都不许 import `data`）。

| # | 情况 | 报错信息要求 |
|---|---|---|
| 1 | `record` 不是映射 / 缺 `input_fields` 里的列 | 列出**缺少的列名**（原文，不翻译、不缩写） |
| 2 | 多出未知列 | 列出多出的列名；不静默丢弃（防止把薪资列塞进来） |
| 3 | 类型不对（数值列给了字符串、文本列给了数字） | 指出列名、期望类型、实际类型 |
| 4 | 取值越界（`input_fields` 里声明了 `allowed`/范围） | 指出列名、越界值、允许范围 |
| 5 | `records` 为空 | 抛 `PredictError`（不是返回空列表），信息说明「至少 1 条」 |
| 6 | 禁用列（`features.yaml` 的 `banned_features`）出现在输入里 | 抛错并指出列名与「禁用原因」，绝不进模型 |

> 空值口径：`input_fields` 的 `required` 只表示「列必须存在」，不表示值不可为空。
> 但声明了 `allowed` 的分类列，空串/`None` 按「越界」处理并指出列名；
> `技能要求`、`福利` 这类自由文本列允许为空（缺失记 0 项，见 features.yaml 的 note）。

- 一律抛 `PredictError`（`RuntimeError` 子类），带三个属性：`field`（列名或 `None`）、`code`
  （`missing_field` / `type_error` / `out_of_range` / `banned_feature` / `empty_batch`）、`message`；
- 服务据此映射 HTTP：缺列/类型/越界 → **422**（`detail` 带字段名），其余非法输入 → **400**；
- **不做**：不填默认值、不把 `None` 当 0、不把未知类别当合法值（`OneHotEncoder` 已配 `handle_unknown="ignore"`，
  但那是训练侧类别的兜底，不等于输入校验可以放过拼错的字段）。

## 4. 输出结构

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

- `contributions` 顺序 = `metadata.features` 顺序，长度必须等于模型列数；
- 单位固定取 `metadata.contribution_unit`（当前 `cny_per_month`），不把对数几率当概率加减；
- 解释由 `explain.one` 产出（B 的实现），`predict` 只做「拼装 + 校验 + 复用特征」，不自己算 SHAP；
- 背景数据取自模型包里的 `background.parquet`（训练集采样）；包内没有背景数据时
  `explain=True` 抛 `PredictError(code="explain_unavailable")`，`explain=False` 仍可预测。

## 5. 分层

```text
predict → bundle, features, explain, config
```

- 不 import `data` / `models` / `evaluation`（`pyproject.toml` 的 import-linter 契约守）；
- 训练与推理共用 `build_features`：推理侧出现第二份特征构造即视为违约。

## 6. 验收

```powershell
uv run pytest tests/unit/test_predict_validation.py -q
# 期望：全绿；缺列 → PredictError 指明列名；类型错、越界、禁用列、空批量各自报错；
#       explain=True 时 expected_value + Σ贡献 == prediction（容差取 base.yaml 的 explain.additivity_tolerance）
```

手工：

```powershell
uv run boss predict --input samples.csv        # 每行一条预测，JSON 打到 stdout
uv run boss predict --input samples.csv --explain   # 同时给逐特征贡献（较慢）
# 不传 --bundle 时的默认包：models.production 有值用它；为 null（验证集自动选模）时
# 读 reports/eval.json 的 production_model，定位 models/bundle-<name>/（须先 boss train）
# 删掉 samples.csv 的一列再跑：stderr 出现「missing_field（字段 地区）」这类信息，退出码 2
# samples.csv 的列名 = features.yaml 的 input_fields（8 个中文列名），没有现成文件时从 data/raw 导出
```

## 7. 不做什么

- **不做 UI、不做 CSV 解析的容错**：页面与批量上限归 D（`service.max_batch_size` → 413）；
- **不实现注册表版本选择**：用哪个包由调用方（D 的 `serve` 或 CLI 参数）决定；
- **不缓存模型包**：一次调用一个 `Bundle`，缓存是服务的职责。