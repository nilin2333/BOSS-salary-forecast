# BOSS 直聘薪资预测

从岗位描述（职位、城市、经验、学历、技能标签、公司规模等）判断**是否高薪岗位（月薪中位数 ≥ 15,000 元）**，
并给出可解释的判断依据：为什么这条岗位被判成高薪、模型对单个特征的贡献是多少。

- 数据来源：<https://github.com/poboll/bosszhipin_spider.git>
- 样本单位：一条去重后的在招职位；目标：二元标签 `high_salary`（月薪中位数 ≥ 15,000 元）
- 切分方式：按岗位实体去重后，按标签分层随机切分 70/15/15（数据无时间字段，理由见 `docs/adr/0001-split.md`）

当前进度：`boss prepare` 已接通（清洗、切分、manifest）；`train / explain / predict / registry / serve`
仍为占位，调用时明确抛 `NotImplementedError`。

## 环境要求

- Python 3.12（`.python-version` 已固定为 3.12，uv 会自动使用）
- [uv](https://docs.astral.sh/uv/) 0.13 及以上

## 快速开始

```bash
uv sync                      # 建 .venv 并安装依赖（含 dev 组）
uv run boss --help           # 命令行入口
uv run python scripts/ci.py  # 本地质量门：ruff → mypy → import-linter → pytest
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
configs/            base.yaml（阈值、种子、超参）、features.yaml（进模型列 / 禁用列 / 切片列）
src/boss/
  data/             取数、清洗、切分、manifest（A）
  features/         训练与推理共用的特征构造（A）
  models/           候选模型（B）
  evaluation/       指标、决策规则、评估报告、训练编排（B）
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
- 测试集只评估一次；决策阈值的选取只看验证集。