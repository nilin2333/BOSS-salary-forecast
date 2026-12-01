# BOSS 直聘薪资预测

从岗位描述（职位、城市、经验、学历、技能标签、公司规模等）预测**岗位薪资区间内的最高月薪（元/月）**，
并给出可解释的判断依据：每个特征把预测值推高或拉低了多少元。

- 数据来源：<https://github.com/poboll/bosszhipin_spider.git>
- 样本单位：一条去重后的在招职位；目标：连续值 `monthly_salary_max`（薪资区间最高值，元/月）
- 切分方式：按岗位实体去重后，按目标 5 个分位桶分层随机切分 70/15/15（数据无时间字段，理由见 `docs/adr/0001-split.md`）
- 任务类型：回归；**不输出高薪概率、不做档位分类**（口径变更见 `docs/adr/0003-salary-regression.md`、`docs/adr/0004-target-salary-max.md`）

当前进度：`prepare`、`train`、`explain`、`predict`、`registry`（add/promote/rollback）、`serve`
与页面均已接通；`train` 末尾写出模型包 `models/bundle-<production>/`
（`model.joblib` + `metadata.json` + `background.parquet`，加载时核对特征清单/依赖/指纹）。
`predict` 不传 `--bundle` 时，按 `models.production` 或 `reports/eval.json` 的 `production_model`
定位 `models/bundle-<name>/`（须先运行 `boss train`）。

## 环境要求

- Python 3.12（`.python-version` 已固定为 3.12，uv 会自动使用）
- [uv](https://docs.astral.sh/uv/) 0.13 及以上

## 数据获取

原始数据不进 Git，从零复现前先把文件放回 `data/raw/`：

1. 从数据来源仓库 <https://github.com/poboll/bosszhipin_spider.git> 获取 `boss直聘数据.xlsx`
   （3 个 sheet：Java / 后端开发 / 测试工程师，共 15,897 行）；按该仓库说明导出，或运行其爬虫生成。
2. 文件放到 `data/raw/boss直聘数据.xlsx`。
3. 校验来源与指纹：

   ```bash
   uv run python -m boss.data.fetch
   ```

   预期：打印来源、许可，并输出
   `sha256=26387d280015f88509464a8fe2d9c00b66c36089bd87f88b9013c11ee387230d（校验通过）`。

> 许可：仅课程学习使用，不对外分发；来源与指纹同时记录在
> `data/manifest.json` 的 `provenance`，指纹不符时 `prepare` 前的 `fetch` 会直接报错。

## 部署步骤

以下命令都在仓库根目录执行。本项目是纯 Python 进程，不需要 GPU、数据库或 Docker；
Windows 用 PowerShell，Linux/macOS 换成同义命令即可。

### 1. 安装依赖

```bash
uv sync        # 按 uv.lock 建 .venv（含 dev 组），并把本项目以可编辑模式装进去
uv run boss --help
```

预期：退出码 0，列出 `prepare`、`train`、`explain`、`predict`、`registry`、`serve` 六条子命令。

### 2. 放置原始数据

按「数据获取」把 `boss直聘数据.xlsx` 放到 `data/raw/`，然后校验来源与指纹：

```bash
uv run python -m boss.data.fetch
```

预期：打印来源、许可与 `sha256=26387d28…（校验通过）`；文件缺失或指纹不符时退出码非 0，
并给出实际指纹。

### 3. 质量门（建议先跑）

```bash
uv run python scripts/ci.py
```

预期：最后一行 `全部 5 项检查通过（覆盖率门槛 60%、契约下限 3 条）`。
任何一项失败会立即停止并打印退出码。

### 4. 数据准备

```bash
uv run boss prepare
```

预期：打印 R1–R10 清洗日志，train/val/test = **6401/1372/1372**；产出
`data/processed/{train,val,test}.parquet`、`data/manifest.json`、`data/processed/cleaning_log.json`。
同一配置连跑两次，`data/manifest.json` 的 SHA256 不变。

### 5. 训练与评估

```bash
uv run boss train
```

预期：生成 `reports/eval.json`、`reports/eval.md`、`reports/compare.md`；生产模型按**验证集** MAE
选出（当前为 `histgb`），测试集只评估一次；`models/bundle-histgb/` 下出现
`model.joblib`、`metadata.json`、`background.parquet`。连跑两次 `reports/eval.json` 逐字节一致。

### 6. 解释与离线推理

```bash
uv run boss explain --index 0
uv run boss predict --input samples.csv
uv run boss predict --input samples.csv --explain
```

预期：`explain` 打印 `加和校验：OK (diff ≤ 1e-6)` 与 Top-5 影响因素；`predict` 逐行输出
`prediction / decision / explanation` 的 JSON。`samples.csv` 的列名就是
`configs/features.yaml` 的 7 个 `input_fields`；删掉任意一列再跑，退出码 2 并指出字段名。
取值也有约束：`公司类型` 只能填 13 个大类（如 `互联网/软件`），`技能要求` 的每个标签必须在
`allowed_tokens` 词表内；填 `1`、`2` 这类无意义值会报错并指出字段/标签。

## 启动推理服务

启动时会核对模型包的特征清单、决策规则、贡献单位、主指标、依赖版本与内容指纹；
任何一项不符直接退出码 2，不监听端口、不降级运行。

### 方式一：直接指定模型包（最快）

```bash
uv run boss serve --bundle models/bundle-histgb --port 8000
```

预期：日志出现 `[serve] loaded bundle=histgb/... source=explicit ...`。
默认只监听 `127.0.0.1`；需要局域网访问时加 `--host 0.0.0.0`。

### 方式二：经注册表加载 champion（推荐上线用法）

```bash
uv run boss registry add --bundle models/bundle-histgb --actor <你的名字> --reason "首次登记"
uv run boss registry promote --to histgb/v1 --actor <你的名字> --reason "门禁通过"
uv run boss serve --port 8000
```

- `add` 分配版本号并挂 `challenger`；首次登记通常是 `histgb/v1`，实际版本以命令输出为准
  （重复登记会递增为 v2、v3…）。
- `promote` 依次检查「不差于基线」「不差于现任 champion」「切片差距 ≤ `gate.slice_gap_max`」，
  任一不过即拒绝；通过后 `champion` 指向新版本。
- 回退：`uv run boss registry rollback --to histgb/v1 --actor <你的名字> --reason "回退演练"`。
- 审计：`models/registry/audit.jsonl`，每次状态变化先写审计再改别名，失败路径也留痕。

预期：日志出现 `[serve] loaded bundle=histgb/v1 source=registry champion=histgb/v1`。

### 服务接口与页面

服务默认监听 `http://127.0.0.1:8000`，页面挂在 `/`：

| 接口 | 方法 | 说明 |
|---|---|---|
| `/health` | GET | 服务与模型包状态 |
| `/schema` | GET | 由 `features.yaml` 推导的字段、取值范围、批量上限 |
| `/predict` | POST | 单条预测 + 决策 + 逐特征贡献 |
| `/predict/batch` | POST | 批量预测，请求体 `{"items": [...]}`，上限 `service.max_batch_size`（1000） |
| `/` | GET | 单条评估页面 |

PowerShell 验收（另开一个终端）：

```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe http://127.0.0.1:8000/schema

$body = @'
{"职位":"Python后端工程师","地区":"北京","公司类型":"互联网/软件","公司规模":"100-499","工作经验":"3-5年","学历要求":"本科","技能要求":"Python,MySQL"}
'@
$r = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
  -ContentType 'application/json; charset=utf-8' `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
$r | ConvertTo-Json -Depth 6
```

预期：
- `/health` 返回 `status=ok` 与模型名、版本、配置/数据指纹；
- `/predict` 返回 `prediction.value`（元/月）、`decision`、`explanation`（基准值 + 11 个特征贡献）；
- 缺字段 → **422**，响应体 `field` 指名字段；未知字段同样 422；
- 批量超过 1000 条 → **413**；没有可用模型包 → **503**；
- 浏览器打开 `http://127.0.0.1:8000/` 可看到表单页，控件由 `/schema` 生成。

停止：前台运行的 `Ctrl+C` 即可；服务无状态，不写数据库。

## 部署验收清单

| # | 命令 / 操作 | 通过标准 |
|---|---|---|
| 1 | `uv run boss --help` | 退出码 0，六条子命令齐全 |
| 2 | `uv run python -m boss.data.fetch` | sha256 校验通过 |
| 3 | `uv run python scripts/ci.py` | 最后一行全绿 |
| 4 | `uv run boss prepare` | 三份 parquet + manifest + 清洗日志；重跑 manifest 逐字节一致 |
| 5 | `uv run boss train` | 评估报告与模型包生成；重跑 `eval.json` 逐字节一致 |
| 6 | `uv run boss explain --index 0` | 加和校验 OK，`diff ≤ explain.additivity_tolerance` |
| 7 | `uv run boss predict --input samples.csv` | 输出预测；删一列退出码 2 并指名字段 |
| 8 | `uv run boss serve --bundle models/bundle-histgb` | `/health` 200；缺字段 422；批量超限 413 |
| 9 | 门禁不过时 `boss registry promote` | 拒绝晋升，并在 `models/registry/audit.jsonl` 留痕 |

## 模型包与推理

`bundle` 的契约（目录结构、`metadata.json` 字段表、核对顺序、错误信息）见
[`docs/specs/bundle.md`](docs/specs/bundle.md)；`predict` 的输入校验与返回结构见
[`docs/specs/predict.md`](docs/specs/predict.md)。

- 包内 `background.parquet` 是 SHAP 背景数据（训练集采样），解释的基准来自它，
  推理时不现采、不碰测试集；包里没有它时 `explain=True` 会明确报 `explain_unavailable`。
- 推理复用 A 的 `build_features`，缺列/类型错/越界/禁用列一律报错并指名字段，不填默认值。

手工加载模型包（会比对特征清单、依赖主次版本与内容指纹）：

```bash
uv run python -c "from boss.bundle import load_bundle; b = load_bundle('models/bundle-histgb'); print(b.name, b.version, b.metadata.dependencies)"
```

```bash
uv run pytest tests/unit/test_bundle_roundtrip.py tests/unit/test_predict_validation.py -q
```

`uv sync` 会把本项目以可编辑模式装进 `.venv`，因此 `.venv\Scripts\boss.exe`
（Linux/macOS 下是 `.venv/bin/boss`）可以直接用。

如果访问 PyPI 超时，可以临时换镜像，但**必须加 `--frozen`**：

```powershell
$env:UV_DEFAULT_INDEX = "https://mirrors.aliyun.com/pypi/simple"
uv sync --frozen          # 只下载补齐环境，不改写 uv.lock
Remove-Item Env:UV_DEFAULT_INDEX
```

不加 `--frozen` 时，uv 会把镜像地址当成新的解析源写进 `uv.lock`，
之后锁文件就指向镜像站了；所以日常的 `uv sync` / `uv run` 请在取消该环境变量后执行。

## 目录结构

```text
configs/            base.yaml（目标、切分、种子、超参）、features.yaml（进模型列 / 禁用列 / 切片列）
src/boss/
  data/             取数、清洗、切分、manifest（A）
  features/         训练与推理共用的特征构造（A）
  models/           回归模型与预处理器（B）
  evaluation/       回归指标、点预测决策、评估报告、训练编排（B）
  explain/          SHAP 解释（B）
  bundle/           模型包读写（C）
  predict.py        推理入口（C）
  registry/         注册表、门禁、审计（D）
  service/          FastAPI 服务（D）
services/web/       前端页面（D）
tests/              unit / acceptance / e2e / architecture
scripts/ci.py       本地质量门
reports/            评估与解释报告（提交进 Git，作为证据）
```

## 质量门

`scripts/ci.py` 按顺序跑五项检查，任何一项失败立即停止并打印退出码：

1. `ruff check .` 静态检查
2. `ruff format --check .` 格式检查
3. `mypy --strict src tests scripts` 严格类型检查
4. `lint-imports` 分层契约（`pyproject.toml` 的 `[tool.importlinter]`），并核对契约条数
5. `pytest --cov --cov-fail-under=<coverage_min>` 测试与覆盖率

**门槛只有一处**：`configs/base.yaml` 的 `quality` 段（`coverage_min`、`import_contracts_min`、
`ci_steps`、`mypy_strict`）。`scripts/ci.py` 从那里读，`pyproject.toml` 里不重复写覆盖率门槛；
`tests/architecture/test_guards.py` 守住这些值不被悄悄调低、契约不被删、质量门道数不变。
调低门槛会让守门测试变红，而不是让质量门悄悄变松。

### 变异测试（C10）

```bash
uv run python scripts/mutate.py     # 临时改坏 clean.py / decision.py，跑对应单测，再还原
```

两个步骤共 18 个变异体，报告落 `reports/mutation/report.json` 与 `report.md`；
存活的变异体要么补测试、要么在 [`docs/mutation-review.md`](docs/mutation-review.md) 写明理由
（当前 17 个被抓、1 个是等价变异）。

## 复用声明

- 工程骨架（`scripts/ci.py`、守门测试、bundle 契约、配置加载、注册表、服务与页面）由本项目自行实现，
  未复制课程仓库或其他第三方项目代码。
- 使用开源库：pandas、scikit-learn、pydantic、PyYAML、openpyxl、pyarrow、joblib、shap、matplotlib、
  FastAPI、uvicorn；版本锁定在 `uv.lock`。
- 原始数据来源与许可见 `src/boss/data/fetch.py` 的 `RAW_SOURCE_*` 与 `data/manifest.json` 的 `provenance`。
- 报告数字一律由 `uv run boss train` / `uv run boss explain` 生成，文档引用 `reports/eval.json`，不手抄。

## 约定

- 所有阈值、种子、超参只写在 `configs/base.yaml`，代码里不出现魔法数字。
- 训练与推理共用 `features.build.build_features`，服务端不重写特征工程。
- 目标是薪资区间最高值（回归），不输出概率；测试集只评估一次，模型选择只看验证集。