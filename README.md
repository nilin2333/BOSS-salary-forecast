# BOSS 直聘薪资预测

从岗位描述（职位、城市、经验、学历、技能标签、公司规模等）预测**岗位薪资区间内的最高月薪（元/月）**，
并给出可解释的判断依据：每个特征把预测值推高或拉低了多少元。

- 数据来源：<https://github.com/poboll/bosszhipin_spider.git>
- 样本单位：一条去重后的在招职位；目标：连续值 `monthly_salary_max`（薪资区间最高值，元/月）
- 切分方式：按岗位实体去重后，按目标 5 个分位桶分层随机切分 70/15/15（数据无时间字段，理由见 `docs/adr/0001-split.md`）
- 任务类型：回归；**不输出高薪概率、不做档位分类**（口径变更见 `docs/adr/0003-salary-regression.md`、`docs/adr/0004-target-salary-max.md`）

当前进度：`boss prepare`、`boss train`、`boss explain` 已接通，`train` 末尾会写出模型包
`models/bundle-<production>/`（`model.joblib` + `metadata.json`，加载时核对特征清单/依赖/指纹）；
`predict / registry / serve` 仍为占位，调用时明确抛 `NotImplementedError`。

## 环境要求

- Python 3.12（`.python-version` 已固定为 3.12，uv 会自动使用）
- [uv](https://docs.astral.sh/uv/) 0.13 及以上

## 快速开始

```bash
uv sync                      # 建 .venv 并安装依赖（含 dev 组）
uv run boss --help           # 命令行入口
uv run python scripts/ci.py  # 本地质量门：ruff → mypy → import-linter → pytest
```

从原始数据到评估报告：

```bash
uv run boss prepare          # 清洗 + 切分 + manifest；产出 data/processed/*.parquet
uv run boss train            # 训练 dummy/ridge/histgb；产出 reports/eval.json、eval.md、compare.md
uv run boss explain --index 0  # 单条预测的基准值 + 各特征贡献（元/月）
```

预期：`prepare` 打印 R1–R10，train/val/test = 6401/1372/1372；`train` 的主指标 `mae`
在 `reports/eval.json` 中，生产模型默认 `histgb`，并在 `models/bundle-histgb/` 下写出模型包
（`model.joblib` + `metadata.json`，缺文件/特征清单不符/依赖不符/指纹不符都拒绝加载）；
`explain` 的加和校验 `diff` 小于容差。

加载模型包（核对特征清单、依赖与内容指纹）：

```bash
uv run python -c "from boss.bundle import load_bundle; b = load_bundle('models/bundle-histgb'); print(b.name, b.version, b.metadata.dependencies)"
```

## 模型包

`bundle` 的契约（目录结构、`metadata.json` 字段表、核对顺序、错误信息）见
[`docs/specs/bundle.md`](docs/specs/bundle.md)；验收命令 `uv run pytest tests/unit/test_bundle_roundtrip.py -q`。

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
3. `mypy src tests scripts` 严格类型检查
4. `lint-imports` 分层契约（`pyproject.toml` 的 `[tool.importlinter]`）
5. `pytest --cov` 测试与覆盖率（当前门槛 60%，随代码补全上调）

## 约定

- 所有阈值、种子、超参只写在 `configs/base.yaml`，代码里不出现魔法数字。
- 训练与推理共用 `features.build.build_features`，服务端不重写特征工程。
- 目标是薪资区间最高值（回归），不输出概率；测试集只评估一次，模型选择只看验证集。