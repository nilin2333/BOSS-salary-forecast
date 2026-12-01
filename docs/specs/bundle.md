# 规格卡：模型包（C｜M7）

> 状态：**最小版已实现（Day2 交付 D）**，`predict` 的输入校验（C4）在 Day3 补齐。
> 消费者：B（`train` 末尾调用 `save_bundle`）、D（`serve` 启动加载 `load_bundle`）。
> 契约来源：[结构.md](../../结构.md) §2 分层契约、[serve.md](serve.md)「C 提供的模型包契约」。

## 1. 目标

训练的终点不是 `model.pkl`，而是一个**别人拿去就能用、用错了会被拦住**的目录。本规格卡把
「一个模型包长什么样」「`save` 写什么」「`load` 核对什么、不符时报什么错」定死，B 和 D 只按这张卡编程。

## 2. 产物结构

```text
models/bundle-<production>/          # 例：models/bundle-histgb/
├── model.joblib                     # 已拟合的 sklearn Pipeline（preprocess + model），非裸 pkl
├── metadata.json                    # 训练时口径快照，UTF-8、键排序、缩进 2、结尾换行
└── background.parquet               # 可选：SHAP 背景数据（训练集采样），解释的基准
```

- 前两个文件**缺一不可**：只有一个 `pkl` 的目录不是模型包，`load_bundle` 直接拒绝。
- `background.parquet` 有则必须与 `metadata.background` 对得上（行数、列顺序），
  否则拒绝加载：解释必须可复现，不能推理时现采、更不能碰测试集。
- `save_bundle` 先写 `model.joblib`，最后写 `metadata.json`（后者是「包已完整」的标记）；
  中途失败留下的是残缺目录，加载必被拒，不会出现「看起来能用」的半成品。
- 目录里不放时间戳，同样的模型 + 同样的元数据两次保存得到同一个 `bundle_id`（内容指纹，
  覆盖模型字节、背景数据与元数据）。

## 3. `metadata.json` 字段（`extra="forbid"`）

| 字段 | 类型 | 来源 | 用途 / 核对方式 |
|---|---|---|---|
| `schema_version` | str | 常量 `"1.0"` | 包格式版本；主版本不是 1 拒绝加载 |
| `bundle_id` | str(64 hex) | `save` 计算 | 模型字节 + 元数据的 sha256；加载时重算，不符即视为被改写 |
| `version` | str | `train` 写 `<模型名>-<配置指纹前8位>-<数据指纹前8位>` | 通用 `save_bundle` 默认 `unversioned`；注册表另有 `v1` 等版本号 |
| `model_name` | str | `base.yaml` 的 `models.production` | `/health`、审计里的模型名 |
| `model_kind` | str \| null | 报告里的 `kind` | 展示用（「树模型」等），不参与核对 |
| `features` | list[str] | `features.build.MODEL_COLUMNS` | 有序模型列清单；与 `features.yaml` 的 `model_features` **名称/顺序/数量**逐列比对 |
| `feature_readable` | dict[str,str] | `features/names.py` | 列 → 可读名（解释与 `/schema` 用），必须覆盖 `features` 的每一列（多余的键容忍，见 §5 核对顺序） |
| `decision` | `{rule, unit}` | `base.yaml` 的 `decision.rule` | `rule` 与 `base.yaml` 比对；`unit` 固定 `cny_per_month` |
| `contribution_unit` | str | `label.unit` | 贡献单位；必须等于 `label.unit` |
| `primary_metric` | str | `metrics.primary` | 与 `base.yaml` 比对（门禁只读 eval.json 快照） |
| `metrics` | `{val_metrics, test_metrics, slices}` | `reports/eval.json` 的生产模型条目 | 训练快照；`slices` 供门禁算最差切片，允许 B 追加 `kind` 等键 |
| `config_fingerprint` | str(64 hex) | `config_fingerprint([base, features])` | 排障与 `/health` 展示；**不作为启动拦截条件** |
| `data_fingerprint` | str（`sha\|sha\|sha` 或空串） | `manifest.json` 三个切分的 `content_sha256` | 同上，仅供排障 |
| `dependencies` | dict[str,str] | `collect_dependencies()` | `python/scikit-learn/pandas/numpy/shap`；比对**主次版本**，patch 不比对 |
| `background` | `{filename, rows, columns, source}` \| null | `save_bundle(..., background=...)` | 背景数据的说明；`columns` 必须与 `features` 逐列一致，`rows` 与文件行数一致 |

约束（`BundleMetadata` 校验）：

- `features` 非空、无重复；`feature_readable` 必须覆盖 `features` 的每一列（多余的键容忍，
  否则手删一列 `features` 会被可读名集合先卡住，看不到「缺少列」的差异表）；
- `config_fingerprint` 必须是 64 位小写十六进制；`bundle_id` 为空串（保存前）或 64 位十六进制；
- `dependencies` 必须含上表五个键且值非空，缺一个就报错并列出缺的键。

## 4. 接口

```python
from boss.bundle import save_bundle, load_bundle, Bundle, BundleError

save_bundle(model, metadata: Mapping[str, Any] | BundleMetadata,
            out_dir: str | Path, *, version: str = "unversioned",
            background: pd.DataFrame | None = None) -> Path

load_bundle(path: str | Path, *,
            expected_features: Sequence[str] | None = None,
            check_dependencies: bool = True) -> Bundle

@dataclass(frozen=True)
class Bundle:
    model: Any                    # 已拟合的 Pipeline，具备 predict
    metadata: BundleMetadata      # 见 §3
    path: Path                    # 包目录
    background: Any = None        # 背景数据（pandas DataFrame）或 None
```

- `save_bundle` 的 `metadata` 就是 B 在 `train` 里拼的字典（`model_name / features / decision /
  contribution_unit / primary_metric / metrics / config_fingerprint / data_fingerprint`），
  `schema_version / bundle_id / version / feature_readable / dependencies / model_kind` 由本模块补齐，
  **B 的调用点一行不用改**。
- `expected_features` 缺省取 `features.build.MODEL_COLUMNS`；D 的服务把 `features.yaml` 的
  `model_features` 传进来做启动核对。
- 模型对象没有 `predict`、或目录/文件缺失、或元数据被改坏，一律抛 `BundleError`。

## 5. 加载核对顺序（决定错误信息，不要调换）

1. 目录存在且是目录，`model.joblib` 与 `metadata.json` 都在（缺哪个说哪个）；
2. `metadata.json` 能解析、能被 `BundleMetadata` 校验（拼错键 → 指出键名）；
   `schema_version` 主版本必须是 1；
3. **特征清单**：`metadata.features` 与预期清单逐列比对，列出缺少的列、多出的列，或顺序差异；
4. **依赖版本**：逐个包比对主次版本，列出「包内 x.y / 当前 a.b」；
5. **完整性**：重算 `bundle_id`，不符报「模型文件与 metadata 指纹不一致」；
6. 反序列化模型，确认有 `predict`。

口径核对放在指纹之前：手改 `features` 是为了看「缺哪一列」的差异表（D 的验收场景），
若先报指纹不一致，差异表就永远看不到。

## 6. 验收

```powershell
uv run pytest tests/unit/test_bundle_roundtrip.py -q
# 期望：全绿；覆盖 存→载→预测一致、字段齐全、缺文件/改列/改依赖/改模型字节 各自被拒
```

手工核对：

```powershell
uv run boss train                     # 末尾打印 [bundle] 已保存生产模型包到 ...\models\bundle-histgb
python -c "from boss.bundle import load_bundle; b=load_bundle('models/bundle-histgb'); print(b.metadata.model_name, b.metadata.features, b.metadata.dependencies)"
# 删掉 metadata.json 的任一列后再加载 → BundleError 指出缺失列
```

## 7. 不做什么

- **不把训练代码或 `data`/`models`/`evaluation` 塞进 `bundle`**：分层契约只允许 `bundle → features, config`，
  加载只读元数据，不 import 训练路径（`lint-imports` 守）。
- **不做模型注册与版本别名**：那是 D 的 `registry`（`models/registry/<name>/<version>/`），
  `bundle` 只保证「一个目录 = 一个可核对的包」，`version` 字段留给注册表填。
- **不在包内重抄特征工程**：`metadata.features` 只是清单，推理时仍调 A 的 `build_features`。
- **输入校验与解释拼装归 `predict`**：见 [predict.md](predict.md)；本卡只保证包加载得起来、
  背景数据与模型列对得上。