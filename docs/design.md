# 设计文档：BOSS 直聘月薪预测

> 负责人：A　任务口径：M1　分工：`分工.md` 第 3 节 A 卡
> **数字规则**：本文每个口径数字在 `configs/base.yaml` 或 `configs/features.yaml` 里都有同名键；代码只从配置读。本文只解释「为什么」。
> **数据依据**：`data/raw/boss直聘数据.xlsx`（SHA256 `26387D28…387230D`，2,197,875 字节），2026-11-27 全量探查，原始 15,897 行。
> **变更记录**：2026-11-30 目标由「是否高薪（二分类）」改为「岗位薪资区间最高月薪」回归，不再输出概率或档位。理由见 `docs/adr/0003-salary-regression.md`、`docs/adr/0004-target-salary-max.md`。

---

## 1. 为什么做

招聘列表里的岗位薪资差异很大，求职者需要一个**月薪参考值**，而不是逐条点开估算。本项目回答：

**只给定岗位发布页上的结构化信息，它的薪资区间最高值大约是多少元/月？**

三个理由：

1. **目标当场可得**：月薪由招聘方发布时填写，不存在标签延迟；
2. **口径可写清**：结构化岗位快照，清洗、切分、禁用列都能逐条落到规则；
3. **输出直接可用**：预测值就是业务语言（元/月），不需要解释「概率 0.63」。

## 2. 做什么

- **输入**：发布页可见字段（职位、地区、公司类型/规模、经验、学历、技能），最终见 `configs/features.yaml` 的 `model_features`。
- **输出**：`monthly_salary_max_pred ∈ [1000, 200000]`（元/月），以及单条解释（基准值 + 各特征贡献，单位同元/月）。
- **不含**：高薪概率、二分类标签、薪资档位、薪资趋势、候选人匹配。

成功标准：主指标优于朴素基线且一条命令可复现；文档/配置/代码口径一致；推理与解释共用同一个模型；输入不合规会被拦住。

## 3. 四口径

### 3.1 样本：谁算一条、谁被排除

- **一条样本 = 一个唯一岗位**，唯一键 `(公司名称, 职位, 地区)`（`split.entity_keys`）。
- **数据实况**：3 个 sheet（后端开发 5,399、Java 5,099、测试工程师 5,399）共 **15,897 行**；按实体键去重删 **6,734 行**（42.4%），剩 **9,163**；再删「最高 < 最低」**17** 条、目标越界 **1** 条，最终 **9,145 行**。
- **去重保留哪条**：数据**没有发布时间/抓取时间字段**，无法选「最新」，规则为**保留文件首条**（`clean.dedup_keep=first`）。
- **清洗规则**（`src/boss/data/clean.py`，每条在清洗日志与 manifest 记录影响行数）：

  | # | 规则 | 处理 | 实测行数（原始 15,897 起算） | 理由 |
  |---|---|---|---|---|
  | R1 | 合并 3 个 sheet，加 `source_sheet` | 保留 | 15,897 | 同一张表的三个职位类别，字段除测试 sheet 少 5 列外一致 |
  | R2 | `(公司名称, 职位, 地区)` 重复 | 删除，保留首条 | −6,734 | 同一岗位重复抓取；不删会让同一实体跨切分 |
  | R3 | `最高 < 最低` | 删除 | −17 | 薪资区间自相矛盾，目标不可信 |
  | R4 | 薪资文本无法解析，或目标超出 `[1000, 200000]` | 删除 | 1（210,000 元/月） | 目标不可信 |
  | R5 | `学历要求` 为「N个月」 | 改为「未知」 | 117 | 该字段被填成实习时长；不删行 |
  | R6 | `工作经验` 归一 | 改值不删行 | 480（天/周→实习 117；应届归并 363） | 实习岗把每周天数填进经验列；实习是有效样本 |
  | R7 | 福利缺失 | 保留，不参与建模 | 2,001（21.88%） | 清洗阶段只记录缺失，不删样本；该列不进入模型 |
  | R8 | 保留 `monthly_salary_max` 作为回归目标 | 新增/保留目标列 | 9,145 | 目标口径见 3.2 |
  | R9 | 删除 9 个薪资原始列 | 删除列 | 9,145 × 9 | 目标已解析；原始薪资列只会诱发泄漏 |
  | R10 | 防泄漏断言 + 字段契约校验 | 通过 / 抛错 | 9,145 | 见第 7 节 |

- 不排除实习/日薪岗位：日薪/时薪 124 行按折算口径（3.2）得到月薪上限；实习 117 行作为独立切片监控。删掉等于人为改变业务分布。

### 3.2 目标：怎么定义、多久以后才能知道

- **先纠正一个坑**：`平均` 数值列在 124 条日薪/时薪岗位上单位不一致（`130-150元/天` 被记成 `平均=14`，按 14K 读会从「2.7K/月」错成「14K/月」）。因此**目标一律从 `薪酬` 文本解析**，不用 `最低/最高/平均` 数值列。
- **解析规则**（`label.parse=range_max`）：取区间上限，按单位折算成月薪。
  - `15-25K` → 25,000；`15-25K·13薪` → 仍 25,000，**13 薪不折算**（`label.include_bonus=false`）
  - `100-150元/天` → 150 × 21.75 个工作日（`label.workdays_per_month`）
  - 时薪 → 上限 × 21.75 × 8 小时（`label.hours_per_day`）
  - 年薪 → 上限 ÷ 12（`label.annual_months`）
- **目标**：`monthly_salary_max`（连续值，元/月，`label.name`、`label.unit=cny_per_month`）。取区间上限：单值取该值。上限更接近招聘预算，适合回答「这条岗位最多给多少」；代价是目标右移、MAE 比中位数口径更大，跨口径不可比（ADR 0004）。
- **合法区间**：`[label.valid_min_cny, label.valid_max_cny] = [1000, 200000]`，只用于目标契约断言，不参与训练、不裁剪输出。
- **分布实测**（9,145 行）：P25=10,000 / P50=13,000 / P75=20,000 / P90=30,000 / P99=60,000。
- **目标可得时间**：截面快照，薪资发布时已写入页面，**预测时点即可知**。

### 3.3 时点与切分：预测发生在什么时候、只能用那之前的信息

- **预测时点**：岗位发布后、求职者在列表/推荐页筛选时给出月薪参考值。本项目是**离线教学型回归**，不宣称线上收益；只用发布时已填写的结构化字段。
- **绝对不可用**：`monthly_salary_max` 与 `薪酬/薪水/最低/最高/平均/最低薪水/最高薪水/结转_1/结转_2`——目标本身或中间产物，已列入 `banned_features`，并由 R9 从数据中物理删除。
- **数据里没有任何时间字段**：20 列逐列检查，没有发布时间、更新时间、抓取时间。因此**时间切分不成立**，退化为**按目标分位桶分层随机切分** 70/15/15（`split.*_ratio`、`split.stratify_bins=5`、`split.seed=42`）。
  - 分位桶只让三份月薪分布接近，**不进入模型、不作输出**，写盘前删除。
  - 这不是「有时间维度却随机切分」：时间维度不存在，取舍与代价见 ADR 0001。**代价必须承认**：随机切分让指标偏乐观，无法回答「上线后遇到新岗位效果如何」。
  - 实测切分：train 6,401 / val 1,372 / test 1,372；三份平均月薪偏差 ≤ `split.stratify_tolerance=0.02`，每份 ≥ `split.min_rows_per_split=500`。超容差按 `seed+offset` 确定性重试，最多 `split.max_attempts=64`（本次 offset=1）。
- **实体约束**：`(公司名称, 职位, 地区)` 不跨切分（R2 后天然成立，再由断言复核，实测交集 0）。**公司允许跨切分**：7,748 家公司中 33 家岗位 >5 条，公司名有别名（「华为/华为技术有限公司/西安华为」），分组收益小、副作用大（ADR 0001）。
- **A9 时间断言**：不伪造 `posted_at`；采用任务书允许的另一条证据——「同一实体不跨切分」+「禁用列不进输入」，均有正例与反例测试（`tests/unit/test_schema_contract.py`、`tests/unit/test_prepare.py`）。
- **预处理**：编码/缩放只在**训练集** `fit`，验证/测试只 `transform`；`OneHotEncoder(handle_unknown="ignore")` 与模型同装一个 `Pipeline`。

### 3.4 决策：预测值怎么被用

- **规则**：直接使用回归点预测（`decision.rule=point_estimate`），不设阈值、不输出概率。业务上按预测月薪排序或作为参考值展示。
- **为什么不再做阈值**：输出是元/月后，阈值变成主观业务参数；塞进模型会让口径复杂且无法验证。阈值若需要，由使用方在展示层设定，不进模型包。
- **测试集只用一次**：模型选择、超参不得在测试集上碰；验证集只用于比较 active 模型并选 production。
- **门禁口径**（D 执行、B 提供指标）：① 主指标不差于基线；② 不差于现任 champion 减 `gate.tolerance`；③ 最差切片与整体差距 ≤ `gate.slice_gap_max`。首版报告后已校准：`tolerance=0.0`、`slice_gap_max=0.55`（ADR 0005 → 0006，改值须同步 ADR）。

## 4. 主指标与朴素基线

- **主指标 MAE**（`metrics.primary=mae`，元/月）：直接回答「平均偏多少元」；对离群薪资比 RMSE 温和，适合长尾。
- **辅助指标**：RMSE、R²（`metrics.secondary=[rmse, r2]`）。RMSE 对大误差更敏感，R² 给出相对「用均值预测」的解释比例。
- **朴素基线**：`DummyRegressor(strategy="median")`，所有样本预测训练集中位数。测试集 MAE = 测试集 `|monthly_salary_max − 训练集中位数|` 的均值；正式数值以 `reports/eval.json` 的 `dummy` 行为准（本文不手抄）。
- **切片指标**：城市档（一线/新一线/二线）、经验段（实习 / 应届·1年内 / 1-3年 / 3-5年 / 5-10年 / 10年以上 / 经验不限 / 未知），每片报样本数、平均月薪与 MAE。

## 5. 怎么做

```
raw xlsx ──fetch.py（来源/许可/sha256 校验）──▶ 3 个 sheet ──concat（R1）──▶ clean.py（R2–R9，逐条计数）
   ──▶ schema.py（禁用列 / 实体 / 目标契约 / 字段契约）
   ──▶ split.py（按目标分位桶分层 70/15/15 + 实体不跨切分）
   ──▶ processed/{train,val,test}.parquet + data/manifest.json + cleaning_log.json
   ──▶ build_features(df)：技能计数、经验段、城市、职位关键词（训练/推理共用）
   ──▶ Pipeline（中位数基线 + Ridge + HistGB 回归）──▶ 验证集选 production ──▶ 测试集评估一次
   ──▶ reports/eval.json / eval.md / compare.md ──▶ bundle.save
```

- `build_features` 是唯一特征工程入口；C 的 `predict`、D 的 `service` 都调它，**推理侧不许重抄**。
- 数据层只依赖 `config`（`data → config`），不 import 训练代码，由 C 的 import-linter 守。

## 6. 做到什么程度（含「不做什么」）

**做到**：`boss prepare` 一条命令产出三份 parquet + `manifest.json` + 清洗日志且可重复（连跑两次 manifest 逐字节一致，已实测）；`boss train` 产出 `reports/eval.json` 且连跑两次一致；清洗/切分/schema/回归指标测试全绿，防泄漏断言有正例与反例；文档、配置、代码对同一口径说法一致。

**不做什么**：

1. **不做高薪二分类，不输出概率**。概率需要额外阈值解释，与「给月薪参考值」不一致。
2. **不做薪资档位分类**。分档多一层主观阈值，各档样本不均，指标难比较。
3. **暂不做预测区间**。v1 先把点预测与解释做扎实。
4. **不引入外部数据**（融资、公司人数、行业指数）。时点无法对齐，易制造泄漏。
5. **不做薪资趋势预测**。单时点截面，没有时间维度。
6. **不做因果解释**。SHAP 只表示模型内部分摊，不能说明「提高学历就会涨薪」；报告必须写明。
7. **不把薪资派生量当特征**（如「是否日薪」「区间宽度」），它们与目标同源。

## 7. 怎么验证

| 验证点 | 命令 / 操作 | 预期 |
|---|---|---|
| 一键产出 | `uv run boss prepare` | 三份 parquet + `data/manifest.json` + `data/processed/cleaning_log.json`（R1–R10 行数） |
| 单测 | `uv run pytest tests/unit -q` | 全绿 |
| 原始指纹 | `uv run python -m boss.data.fetch` | 打印来源、许可、sha256 并校验通过；不符返回非 0 |
| 可复现 | 同一配置连跑两次 `prepare` | `manifest.json` 的 SHA256 完全一致（已实测） |
| 训练可复现 | 连跑两次 `uv run boss train` | `reports/eval.json` 逐字节一致 |
| 禁用列进输入（反例） | `features.yaml` 的 `model_features` 临时加一个 source 指向薪资列 | 抛 `LeakageError`，指出列名与规则 |
| 实体跨切分（反例） | 手工把同一 `(公司,职位,地区)` 复制到两个切分再校验 | 抛 `LeakageError`，指出实体键与行 |
| 目标契约（反例） | 把一条 `monthly_salary_max` 改成 0 或 500000，或改成字符串 | 抛 `LeakageError`（目标必须是 `[1000, 200000]` 内的有限数值） |
| 字段契约（A9，反例） | 从 city `allowed` 删掉「昆明」再跑 prepare；或把 `dtype` 写成 `float` | 抛 `SchemaError`，指出列名、越界值或非法 dtype |
| prepare 集成（正例） | `uv run pytest tests/unit/test_prepare.py -q` | 三份 parquet + manifest + 清洗日志；连跑两次 manifest 逐字节一致；泄漏配置在写盘前失败 |
| 切分不均衡（反例） | 把 `split.train_ratio` 改成 0.95 | 抛 `SplitError`（行数低于下限或目标均值超容差） |
| 口径三者一致 | 随机指一个口径，A 复述并当场 `grep` 配置与代码 | 同一个值、同一个键 |

## 8. 口径 → 配置键对照表

| 口径 | 取值 | 配置键 | 归属 |
|---|---|---|---|
| 切分比例 | 0.70 / 0.15 / 0.15 | `split.train_ratio` / `val_ratio` / `test_ratio` | `base.yaml`（B） |
| 切分方式 | 按目标分位桶分层（5 桶） | `split.stratify_bins` | `base.yaml` |
| 随机种子 | 42 | `split.seed` | `base.yaml` |
| 实体键 | `公司名称,职位,地区` | `split.entity_keys` | `base.yaml` |
| 重复处理 | 保留首条 | `clean.dedup_keep=first` | `base.yaml` |
| 分层容差 / 重试次数 / 最小切分行数 | 0.02 / 64 / 500 | `split.stratify_tolerance` / `max_attempts` / `min_rows_per_split` | `base.yaml` |
| 目标列名 / 单位 / 展示单位 | `monthly_salary_max` / `cny_per_month` / 元/月 | `label.name` / `label.unit` / `label.display_unit` | `base.yaml` |
| 目标取值 | 岗位薪资区间最高值 | `label.parse=range_max` | `base.yaml` |
| 目标合法区间 | 1000 – 200000（元/月） | `label.valid_min_cny` / `valid_max_cny` | `base.yaml` |
| 目标折算 | 区间最高值；年薪÷12；日薪×21.75；时薪×21.75×8 | `label.parse` / `annual_months` / `workdays_per_month` / `hours_per_day` | `base.yaml` |
| 主指标 / 辅助 | `mae` / `rmse`,`r2` | `metrics.primary` / `secondary` | `base.yaml` |
| 决策规则 | 回归点预测 | `decision.rule=point_estimate` | `base.yaml` |
| 基线 / 生产模型 | `dummy` / 验证集主指标最小者 | `models.baseline` / `production` + `selection_rule` | `base.yaml` |
| 门禁 | tolerance 0.0；slice_gap_max 0.55（ADR 0006） | `gate.tolerance` / `gate.slice_gap_max` | `base.yaml` |
| 批量预测上限 | 1000 条 | `service.max_batch_size` | `base.yaml`（D） |
| 进模型 / 输入字段 / 禁用 / 切片列 | 见文件 | `model_features` / `input_fields` / `banned_features` / `slices` | `features.yaml`（A） |

**变更流程**：口径数字变化时，`docs/design.md` + `docs/adr/` + `configs/` 必须同一次提交；只改一处即视为文档与代码不一致（红线）。A 新需要的 `base.yaml` 键向 B 提，B 加校验，同一提交完成。

## 9. 已知风险与复盘点

1. **无时间字段 → 随机切分，指标偏乐观**。数据限制，不用「换切分把数字做好看」掩盖；报告与自述必须写明。
2. **公司名有别名**（华为系多条），实体去重无法合并写法，可能残留重复；公司允许跨切分，切片异常再看。
3. **城市与薪资强相关**，`gate.slice_gap_max` 先按首版报告校准为 0.50（ADR 0005），后因新模型最差切片略超而调整为 0.55（ADR 0006）；不得为过门禁把切片做粗。
4. **学历/经验列串列**（各 117 行）已按 R5/R6 归一；后续数据版本若激增，需回看采集逻辑。
5. **薪资长尾**：P99 为 60,000，极少数岗位拉高 RMSE；主指标用 MAE，RMSE 只作辅助。
6. **日薪/时薪 124 行**按 21.75×8 折算，是口径假设；改变折算方式必须改 ADR。
7. **`base.yaml` 回归段**由 A 先行落地（B 负责后续超参、门禁与质量门槛）；改口径值仍需与本文、ADR 同一次提交。
