# AGENTS.md

> 写给接手这个仓库的新同事，以及在本仓库里干活的编程智能体。
> 冲突时的优先级：`docs/design.md` 与 `configs/` > 本文件 > 个人习惯。
> 规则宁严勿松；要破例，先改本文件并写清理由（ADR 或提交信息），不要绕过。

## 1. 项目是什么

- 从 BOSS 直聘岗位发布页上可见的结构化字段，预测**岗位薪资区间内的最高月薪**（`monthly_salary_max`，元/月），
  并给出每个特征把预测值推高或拉低了多少（SHAP，单位同为元/月）。
- 输入字段只有 `configs/features.yaml` 的 `input_fields`（职位、地区、公司类型/规模、经验、学历、技能）；
  进模型的列只有该文件的 `model_features`。**不在别处维护第二份字段清单。**
- 不做：高薪概率、薪资档位分类、预测区间、薪资趋势、因果结论。
- 分层：`data` / `features`（A）→ `models` / `evaluation` / `explain`（B）→ `bundle` / `predict`（C）→ `registry` / `service` / `web`（D）。
  推理路径（`predict`、`service`）不得 import 训练路径（`data` / `models` / `evaluation`）。

## 2. 怎么算完成

| 交付 | 验收命令 | 通过标准 |
|---|---|---|
| 质量门 | `uv run python scripts/ci.py` | 最后一行全绿（ruff / format / mypy --strict / import-linter / pytest+覆盖率） |
| 数据准备 | `uv run boss prepare` | 三份 parquet + `data/manifest.json` + 清洗日志；连跑两次 manifest 逐字节一致 |
| 训练评估 | `uv run boss train` | `reports/eval.{json,md}`、`compare.md`、模型包；连跑两次主指标逐位一致 |
| 解释 | `uv run boss explain --index 0` | `expected_value + Σ贡献 == 预测值`，容差取 `explain.additivity_tolerance` |
| 推理 | `uv run boss predict --input samples.csv` | 缺列/类型错/越界时退出码非 0 且指出字段名 |
| 服务 | 见 `docs/specs/serve.md` 验收表 | 缺字段 422 带字段名；批量超限 413；包不符拒绝启动 |
| 注册表 | 见 `docs/specs/registry.md` 验收表 | 门禁不过不晋升、别名不变、审计留痕 |

任何交付都还要满足：**文档写的、配置里的、代码做的三者一致**；报告里的数字一律引用 `reports/eval.json`，不手抄。

## 3. 绝对不要做

1. **数据泄漏**：薪资原始列（`薪酬/薪水/最低/最高/平均/…`）、目标列、目标派生量进特征；测试集参与拟合或调参。
2. **在推理侧重写特征工程**：`predict` / `service` 只能调 `features.build.build_features`，不能自己拼列。
3. **口径数字写第二处**：切分比例/种子/阈值/超参/门禁阈值/质量门槛只能写在 `configs/base.yaml`；
   字段与切片只能写在 `configs/features.yaml`。代码里的魔法数字一律视为缺陷。
4. **数据、模型、密钥进 Git**：`data/`、`models/`、`.env` 不提交；原始文件只记录来源与 sha256。
5. **悄悄放宽检查**：调低覆盖率/契约下限、加 `skip/xfail/noqa/type: ignore` 而不写 ADR，都不允许。
6. **留占位**：TODO、空函数、预留字段、没有调用方的代码，合并前必须删掉或补完。
7. **测试依赖本机真实数据**：单元/端到端测试必须用测试里现造的小数据；`data/raw` 只在手工验收时用。
8. **在测试集上挑模型或调阈值**：模型选择只看验证集，测试集只评估一次。
9. **手抄报告数字进文档**：文档引用 `reports/eval.json`，不复制具体数值。
10. **跨人改文件**：按第 4 节的文件归属改；要改别人的文件，先提需求、同一次提交完成。
11. **服务或页面保存第二份字段清单**：`/schema` 与页面控件必须由 `features.yaml` 推导。
12. **无审计的状态变更**：注册表晋升/回退先写审计再改别名，失败路径也要留痕。

## 4. 仓库约定

- Python 3.12 + uv；src 布局；入口 `boss = "boss.cli:main"`；依赖锁定在 `uv.lock`，不要用 `pip install` 改环境。
- 文件归属：
  - A：`src/boss/data/*`、`src/boss/features/*`、`configs/features.yaml`、A 的测试与 `docs/specs/prepare.md`；
  - B：`configs/base.yaml`、`src/boss/models/*`、`evaluation/*`、`explain/*`、B 的测试与规格卡；
  - C：`pyproject.toml`、`uv.lock`、`.gitignore`、`README.md`、`scripts/*`、`tests/` 骨架、`bundle/*`、`predict.py`、`docs/specs/{bundle,predict}.md`；
  - D：`src/boss/registry/*`、`src/boss/service/*`、`services/web/*`、`docs/specs/{serve,registry,web}.md`、`AGENTS.md`、`docs/ai-log.md`、`docs/self-assessment.md` 汇总。
- 错误信息必须能让使用者定位：配置错误指出**键名**，数据/推理错误指出**列名或字段名**，包错误指出**缺的文件/字段/版本**；缺值不默认填充。
- 日志与报告：清洗每条规则记录影响行数；报告由代码生成，键排序、无时间戳，保证连跑两次逐字节一致。
- 测试分层：`tests/unit`（纯函数）、`tests/e2e`（合成数据跑 prepare→train→predict）、`tests/architecture`（守门规则）、`tests/acceptance`（服务/注册表）。
- 提交：至少 8 次有意义的提交，说明「改了什么 + 为什么」；规格卡与验收测试先行打 `spec-*`，里程碑打 `step-*`，最后 `final`；`main` 只接受 `ci.py` 全绿。
- 提交物：`reports/`（纯文本报告）与 `data/manifest.json` 提交；`data/` 其余、`models/` 不提交。

## 5. 和编程智能体协作

- 提示词必须含四要素：**目标、只做、不做、完成标准**；模糊指令先补规格卡再动手。
- 智能体交回后先跑命令核对，不靠读代码下结论：**函数存在 ≠ 被调用**，文档写了 ≠ 验收过。
- 每次核对结果写进 `docs/ai-log.md`：真实提示词、核对清单，以及「AI 写错了、我发现了」的具体实例。
- `docs/design.md`、`docs/adr/*`、`docs/specs/*` 与本文件的判断题（口径、取舍、验收标准）由人定稿；
  智能体可以起草，但必须逐条核对后由人负责。

## 6. 常用命令

```powershell
uv sync                          # 按 uv.lock 建环境
uv run python scripts/ci.py      # 一条命令质量门
uv run boss prepare              # 清洗 + 切分 + manifest
uv run boss train                # 训练 + 评估 + 打模型包
uv run boss explain --index 0    # 单条解释（含加和校验）
uv run boss predict --input samples.csv [--explain]
```

`samples.csv` 的表头就是 `features.yaml` 的 7 个 `input_fields`；删一列再跑，必须报错并指出列名。
`公司类型` 只能填 13 个大类，`技能要求` 的每个标签必须在 `allowed_tokens` 词表内。
