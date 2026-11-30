# 与编程智能体协作记录（docs/ai-log.md）

> 按人分节，只追加自己那节；D 汇总时从这里抽取 ≥5 段提示词与 ≥3 个「AI 写错了、我发现了」。
> 本文件只记录真实发生过的对话与核对，不补写「想象中的提示词」。

## A｜数据与口径

### 提示词 1（定角色与范围）

> 实际提示词：`读取分工.md，我扮演的是角色A`

- **目标**：确认 A 的交付边界（M1 + M4 + 数据契约），不在别人的文件上动手。
- **只做**：读 `任务.md`、`分工.md`，复述 A 的交付物、验收命令与依赖。
- **不做**：不改 `configs/base.yaml`（B）、不改 `pyproject.toml` / `cli.py`（C）、不写训练与服务代码。
- **完成标准**：A 的每项交付都能对应到一个文件 + 一条验收命令；跨人依赖（B 的配置键、C 的入口）列清楚。
- **AI 交回后先核对**：有没有把不属于 A 的文件算进来；验收命令是否真的能跑。

### 提示词 2（口径落文档）

> 实际提示词：`先定口径写 design.md + ADR`

- **目标**：把四口径（样本/标签/时点与切分/决策）、主指标与基线写进 `docs/design.md` 和两条 ADR。
- **只做**：写文档 + 把每个数字映射到配置键；有争议的取舍写进 ADR 的「代价」。
- **不做**：不写清洗代码、不填 `features.yaml`（列名还没探明）、不替 B 定超参与门禁。
- **完成标准**：随机指一个口径，文档说法、配置键、代码读取三处能对上；≥3 条「不做什么」。
- **AI 交回后先核对**：数字有没有第二处手抄；ADR 是不是只写了「决定」没写「代价」。

### 提示词 3（清洗与 prepare）

> 实际提示词：`再读取任务.md，明确作为A成员的任务，并完成数据集清洗`

- **目标**：按 `docs/design.md` 的口径实现 R1–R9 清洗、三条防泄漏断言、分层切分与 manifest。
- **只做**：`src/boss/data/*`、`src/boss/features/*`、A 自己的 3 个测试文件；口径数字从配置读。
- **不做**：不训练、不写报告、不改 `base.yaml`；缺键/缺列一律报错，不静默补默认值。
- **完成标准**：真实数据一条命令产出三份 parquet + manifest + 清洗日志；单测全绿；连跑两次 manifest 逐字节一致。
- **AI 交回后先核对**：清洗日志行数是否与数据实况一致；断言是否真的会红（跑反例）；输出里还有没有薪资列。

### 提示词 4（按验收标准补全 A 的交付）

> 实际提示词：`按照如上的任务要求，请帮我完成`

- **目标**：让 A1–A9 真正达到验收状态，而不是「代码写了一半、命令跑不通」。
- **只做**：修 `configs/features.yaml`、`src/boss/data/*`、`src/boss/features/*`、A 自己的测试与文档；补齐 `prepare` 需要的最小 `base.yaml` 与 CLI 挂载。
- **不做**：不实现 train/explain/predict/registry/serve；不改口径数字；不为通过测试放宽断言。
- **完成标准**：`boss prepare` 连跑两次 manifest 逐字节一致；A 的测试全绿；每个防泄漏断言都有反例。
- **AI 交回后先核对**：`features.yaml` 的模型列是否与 `build_features` 输出一致；标签断言能否拒绝 1.9；失败时是否在写盘前停止。

### AI 写错了、我发现了

1. **凭想象写了「按 posted_at 时间切分」**
   - 错在哪：AI 在 `design.md` 和 ADR 里设计了按发布时间切分、时间泄漏断言。
   - 怎么发现：拿到原始 xlsx 后逐列核对，20 列里没有任何发布时间/抓取时间字段。
   - 怎么防止再犯：先探查数据再定口径；ADR 改成「无时间字段 → 分层随机切分」并写明指标偏乐观的代价；`prepare` 的切分参数改为 `stratify_by`，不再有 `time_col`。

2. **用 `平均` 数值列当标签依据**
   - 错在哪：AI 默认数值列可靠，直接拿 `平均 >= 15`（K）构造标签。
   - 怎么发现：探查发现 124 行是日薪/时薪岗位，`130-150元/天` 被采集成了 `平均=14`，按 14K 读会把「2.7K/月」错标成「14K/月」。
   - 怎么防止再犯：目标一律从 `薪酬` 文本解析（区间最高值 + 单位折算），并把 9 个薪资原始列在 R9 物理删除；单测覆盖日薪/时薪/13 薪。

3. **清洗日志的 R6 行数写错**
   - 错在哪：AI 把 R6 记为「天/周 → 实习，117 行」，但归一化同时合并了「在校/应届、应届生、1年以内」。
   - 怎么发现：对比实际运行日志是 480 行，与文档 117 对不上。
   - 怎么防止再犯：R6 的 detail 拆成「天/周 117 + 应届归并 363」；文档与代码用同一份实测数字；把核对流程写进 `specs/prepare.md` 的完成标准。

4. **首版清洗结果写 parquet 直接失败**
   - 错在哪：`域` 列在原始表里混了数字和文本，pyarrow 报 `Expected bytes, got a 'int' object`。
   - 怎么发现：第一次跑 `prepare` 在 `to_parquet` 处抛 `ArrowTypeError`。
   - 怎么防止再犯：清洗末尾把保留的文本列统一 `astype("string")`；`schema.validate_frame` 按 `features.yaml` 的 dtype 校验，类型不对在数据层就报错。

5. **安装 uv 时把二进制落进了仓库根目录**
   - 错在哪：安装脚本的安装目录为空，`uv.exe / uvx.exe / uvw.exe` 被写到了项目根。
   - 怎么发现：`git status` 出现三个未跟踪的 exe。
   - 怎么防止再犯：已删除；提醒 C 在 `.gitignore` 补 `uv.exe` 一类工具产物，安装工具时显式指定工作区外的目录。

6. **`features.yaml` 与 `build_features` 各写一份列清单**
   - 错在哪：`features.yaml` 的 `model_features` 写的是 8 个原始字段（职位/地区/…），而 `build_features` 实际输出 12 个派生列（title_len/city/skill_count/…）；两边都自称「唯一真相」，训练矩阵、服务输入和解释可读名会各对一份。
   - 怎么发现：按验收要求逐项核对「配置声明的列 == 模型实际输入」，发现 8 ≠ 12；随后新增 `test_features_yaml_is_single_source_of_model_columns`，把 YAML、`MODEL_COLUMNS`、`READABLE_NAMES` 三者钉在一起。
   - 怎么防止再犯：YAML 拆成 `input_fields`（原始输入，供 /schema）与 `model_features`（最终模型列，供训练/打包）；`prepare` 在写盘前调用 `validate_model_features`；测试不一致即红。

7. **标签校验用 `astype("int8")` 把 1.9 静默截成 1**
   - 错在哪：`assert_label_consistency` 直接对标签做 `astype("int8")` 再比较，脏标签 1.9 / 0.9 会被截断成 1 / 0 而放行。
   - 怎么发现：写反例测试时喂入 1.9，期望报错但实际通过；确认是 `astype` 的截断行为。
   - 怎么防止再犯：先校验原始取值严格属于 `{0,1}` 再比较，并把该反例固化为参数化测试。

8. **回归化改造时把两个新口径写死在代码里**
   - 错在哪：为让真实数据通过切分，AI 在 `split.py` 里写死「最多重试 64 次」；为通过目标区间断言，又在 `clean.py` 里直接删掉 205,000 元/月的那 1 行，两处都没进 `base.yaml`，也没写进设计文档。
   - 怎么发现：核对「配置是唯一数字真相」时 `grep` 到 `64` 与 `valid_max` 的隐式默认值；再对照 `design.md`，发现行数仍是旧的 9,146 与 6,402，和实际 9,145 / 6,401 不一致。
   - 怎么防止再犯：重试次数提为 `split.max_attempts`，超区间样本删在 R4 并写进 design 的清洗表；行数、切分数全部按实际重跑结果更新，避免文档与代码不一致。

## B｜模型、评估与解释（M3 + M5 + M6 + X1）

### 提示词 1（核对分工与现状）

> 实际提示词：`根据README任务分工结构md查看该项目是否完成'B'部分`

- **目标**：确认 B 的 13 项交付（B1–B13）各自落在哪个文件、哪条验收命令，找出缺口。
- **只做**：读 `分工.md` 的 B 节、`README.md`，逐项打开对应源码；跑单测、跑 `scripts.check_base` 的等价检查、实际跑 `boss train` / `boss explain` 取证。
- **不做**：不先改代码，先给「达标 / 未达标」结论；不改 A 的 `features/*` 与 C 的 `cli.py` 之外的东西。
- **完成标准**：每项要么给出文件+行号+实测输出，要么明确写出缺什么；缺口要定位到具体函数。
- **AI 交回后先核对**：AI 说的「已实现」是否真的被调用（不只是定义了函数）。

### 提示词 2（补 B8 与插件一致性）

> 实际提示词：`需要`

- **目标**：把 `permutation_importance_df` 真正接进训练流程，SHAP 与置换重要性的对照表和差异原因写进 `eval.md`；顺手修掉 `compare.md` 里硬编码的模型类型表。
- **只做**：改 `evaluation/train.py`（新增 `compare_global_importance` + 报告字段）、`evaluation/report.py`（渲染对照段、`_model_kind`）、`models/registry.py`（`kind` 登记）、三个模型工厂的装饰器、新增 1 个测试文件。
- **不做**：不动 A 的 `explain/local.py` 加和逻辑；不碰 `global_.py` 里已有的 SHAP 函数；不改配置文件口径。
- **完成标准**：`boss train` 产出的 `eval.md` 有对照表 + 差异原因；新增测试全绿；`boss train` 连跑两次三份报告逐字节一致（B7 不能因新增 SHAP 采样而退化）。
- **AI 交回后先核对**：对照用的背景数据是否只取训练集；新增的随机采样有没有引入不可复现性。

### AI 写错了、我发现了

1. **`permutation_importance_df` 写了但没人调用（B8 假达标）**
   - 错在哪：`explain/global_.py` 里定义了置换重要性函数，`eval.md` 里却只有一句「见 SHAP 段」的占位，既没对照表也没差异原因。函数存在 ≠ 需求满足。
   - 怎么发现：逐项核对时 grep 了 `permutation|对照|重要性`，发现该函数在 `evaluation/` 下零引用；又读了 `render_eval_md` 的尾部，确认是占位文本。
   - 怎么防止再犯：新增 `compare_global_importance` 并把结果塞进 `eval.json` 的 `explain_compare`，报告从数据渲染而不是手写；新增测试断言对照表行数 = 特征数、排名连续、跑两次结果相同。

2. **`compare.md` 的模型类型表是硬编码**
   - 错在哪：`kind_map = {"dummy": "基线", "logistic": "线性", "histgb": "树模型"}`，与 B13「加模型只加一个文件、调用方不改」直接冲突——新模型会退化成显示模型名。
   - 怎么发现：核对 B13 时顺着插件原则反查所有消费模型名的地方，发现报告里有一张手抄映射表。
   - 怎么防止再犯：`@register(name, *, kind=None)` 让插件自带类型标签，`_model_kind` 优先读结果里的 `kind`、缺失再回退、未知原样显示；测试覆盖「插件标签优先 / 无标签回退 / 未知名原样」。

3. **`strict=False` 的 zip 位置对不齐风险**
   - 错在哪：首版把 `perm_imp["feature"]` 与 `["permutation_mean"]` 直接 zip，两列若长度不一致会静默错位，不会报错。
   - 怎么发现：写代码时意识到 `permutation_importance_df` 的列顺序由它自己决定，不能假设。
   - 怎么防止再犯：显式按列名取值构字典（`perm_rank.get(feature)`），并对缺失特征给兜底排名，避免依赖列顺序。

### 提示词 3（按三项模块逐条复核 B）

> 实际提示词：`模型、评估与解释 | M3 + M5 + M6 | 多模型对比 + 插件注册表对照任务分工结构README.md中的内容查看是否完成`

- **目标**：不只核对 B1–B13 编号，而是按 M3 模型 / M5 评估 / M6 解释 / X1 插件注册表四块，逐条对照 `分工.md` 的验收口径与丢分点自查。
- **只做**：读原文要求 → 打开源码 → 用真实场景做破坏性验证（新建插件文件、把 seed 拼成 sead、不看文件只看运行结果）。
- **不做**：不因为「函数存在」就判完成；命令行跑不通的项一律记为未完成。
- **完成标准**：每条要求都能给出运行证据；插件注册表要实测「只加一个文件」是否真的生效。
- **AI 交回后先核对**：注册表这类「看起来实现了」的交付，必须真的新建一个文件跑一遍，而不是读 `__init__.py` 的 import 列表就下结论。

4. **插件注册表其实是「手工登记」,不是「插件发现」（B13 假达标）**
   - 错在哪：`models/__init__.py` 里写死了 `from . import dummy, linear, tree`。新建 `src/boss/models/extra_probe.py` 后，`available_models()` 仍只有三个，`build_model("probe_rf")` 直接抛 `KeyError: 未知模型 'probe_rf'`。这与 B13「加模型只加一个文件」的验收口径直接矛盾——实际还得改 `__init__.py`。
   - 怎么发现：不是读代码发现的，而是真的新建了一个随机森林插件文件去调用，命令输出里注册列表没变、随后抛错，才暴露出来。之前只看了 `@register` 装饰器存在就判「已实现」。
   - 怎么防止再犯：`__init__.py` 改为用 `pkgutil.iter_modules` 扫描同目录所有非下划线 `.py` 自动导入（幂等，`_LOADED` 防重），注册表因此真正支持「一个文件一个模型」；新增 `tests/unit/test_registry.py`，其中 `test_new_file_is_auto_registered` 在临时目录造一个插件文件并断言它被自动登记，把这条验收固定成回归测试。修完实测 `available_models()` 变为 `['dummy','histgb','logistic','probe_rf']`，删除文件后 `__init__.py` 无需改动。

## C｜工程、模型包与质量（M2 + M7 + M8 + M11）

### 提示词 1（先查清现状，再动手）

> 实际提示词：`读取分工和任务两个文档，严格按照文档要求。检查分工中day1的c是否完成`

- **目标**：确认 Day1 的 C 交到底有没有完成，标准以 `分工.md` 的验收口径为准，不以「文件存在」为准。
- **只做**：读 `任务.md` / `分工.md`，按验收命令逐条跑；**不做**：不顺手改代码、不替别人补模块、不在结论里含糊。
- **完成标准**：每条都给「文件 / 命令 / 输出」三级证据；缺什么明说是缺，不写「基本完成」。
- **AI 交回后先核对**：它先报「沙箱拒绝执行」，没有据此下结论，而是修完权限再跑——这一步必须自己确认，
  否则会把环境问题当成「CI 全绿」。随后 `scripts/ci.py` 实际在第二步（ruff format）变红，
  和 README 里「应该全绿」相反，说明只读文档是会误判的。

### 提示词 2（bundle 最小版，按契约实现，当天能交给 D）

> 实际提示词：`需要`（承接「帮我看下第二天 day2 C：bundle 最小版（save/load + metadata）→ 当天交给 D 是否完成」）

- **目标**：Day2 的 `bundle.save/load + metadata`，产物是「模型 + `metadata.json`」两件套，D 能直接加载。
- **只做**：`src/boss/bundle/` 三个模块 + `docs/specs/bundle.md` 规格卡 + `tests/unit/test_bundle_roundtrip.py`；
  保证 B 的 `train` 调用点一行不改（`_save_bundle_best_effort` 已预留 8 个键）。
- **不做**：不写 `predict`（C4/Day3）、不碰 `registry`/`service`（D 的）、不自创 tag 体系。
- **完成标准**：`uv run pytest tests/unit/test_bundle_roundtrip.py -q` 全绿、`scripts/ci.py` 全绿，
  且「改坏一处就变红」——缺文件、改列、改依赖、改模型字节各有测试。
- **AI 交回后先核对**：看它有没有把 `metadata.json` 的字段和 `docs/specs/serve.md` 第 40–51 行的
  「必需字段」对齐；看 `load_bundle` 的核对顺序是不是「先口径后指纹」；看它有没有偷偷改 B 的文件
  （实际只删了 `train.py` 一行已失效的 `type: ignore`）。

### AI 写错了、我发现了

1. **校验顺序排反：改一列 features 看不到「缺失列」**
   - 错在哪：初版把「内容指纹核对」放在「特征清单核对」之前。D 的验收动作是手删 `metadata.json` 里的一列，
     于是只会得到「指纹不符」，差异表永远不出现——而 `serve.md` 明确要求「打印缺失列，退出码 2」。
   - 怎么发现：`test_feature_list_mismatch_lists_missing_columns` 变红，报错文本是 pydantic 字段错误而不是列名。
   - 怎么防止再犯：核对顺序写进 `docs/specs/bundle.md` 第 5 节（文件 → 解析 → 特征清单 → 依赖 → 指纹 → 反序列化），
     测试里同时断言异常信息含缺失列名。

2. **`feature_readable` 的键集合被写成「必须等于 features」**
   - 错在哪：删一列 `features` 后，可读名里多出一个键，元数据校验先报「有多余的列」，
     同样把真正的差异（缺少哪一列）盖住。
   - 怎么发现：同一条测试第二次变红，错误信息里出现 `feature_readable 有多余的列`。
   - 怎么防止再犯：改成「必须覆盖 features 的每一列，多余的键容忍」，并在规格卡里写明为什么。

3. **给 `metadata.json` 加时间戳**
   - 错在哪：初版想在元数据里写 `created_at`，于是同一份模型两次保存字节不同，`bundle_id` 也不再可比，
     违反「同一输入同一产物」的口径。
   - 怎么发现：设计指纹时追问「两次 `boss train` 打出来的包能不能逐字节比对」，发现时间戳是唯一变量。
   - 怎么防止再犯：包里不放时间戳，`bundle_id` 只覆盖「模型字节 + 元数据内容」；
     `save_bundle` 先写模型、最后写元数据，用后者当「包已完整」的标记。

### 提示词 3（C4：predict 的输入校验与解释）

> 实际提示词：`好的`（承接上一轮末尾「我可以接着把 C4 的 predict + test_predict_validation.py 做掉」）

- **目标**：M7 的推理入口真正可用——拿一条原始岗位数据能出「预测 + 决策 + 逐特征贡献」，
  用错了会被明确拦住。
- **只做**：`src/boss/predict.py`、`src/boss/features/contract.py`（推理侧只读特征契约）、
  `boss predict` 子命令、`tests/unit/test_predict_validation.py`；让包内的背景数据随
  `save_bundle(..., background=...)` 一起交付。
- **不做**：不写 registry/serve（D 的）、不引入 `service.max_batch_size`（D 的 413 归 D）、
  不改 A 的 `data/schema.py`。
- **完成标准**：`uv run pytest tests/unit/test_predict_validation.py -q` 15 passed；
  缺列/类型错/越界/禁用列/空批量各自抛 `PredictError` 且带 `field`；
  `expected_value + Σ贡献 == prediction`（容差取 `base.yaml`）；`scripts/ci.py` 全绿。
- **AI 交回后先核对**：先看它有没有为了读 `features.yaml` 去 import `data`（那是红线），
  再看 `explain=True` 时背景数据从哪来（不能是推理时现采），最后看 import-linter 三条契约是否仍 KEPT。

### AI 写错了、我发现了（C4）

4. **推理侧为了读 `features.yaml` 差点 import `data`**
   - 错在哪：初版直接调 A 的 `data/schema.load_features_config`。这会让 `predict` 依赖训练期代码，
     正好撞上「服务绕过模型包直接 import 训练代码」这条红线，也违反分层契约。
   - 怎么发现：写 import 时对照 `pyproject.toml` 的 forbidden 契约，发现 `boss.predict` 在
     `source_modules` 里、`boss.data` 在 `forbidden_modules` 里；跑 `lint-imports` 立刻变红。
   - 怎么防止再犯：新增 `features/contract.py` 做「只读契约」（input_fields / banned_features /
     model_features），predict 与服务都能用；再加
     `test_input_contract_matches_training_schema` 把「契约加载器」与 A 的加载器、B 的
     `FEATURE_ORDER` 三方对齐，谁改结构谁变红。

5. **`explain=True` 却没有背景数据**
   - 错在哪：初版默认 `explain=True`，但包里没有背景数据。B 的 `explain_one` 明确要求
     background 不能为空，于是解释要么去现采训练集（推理时根本拿不到），要么直接崩。
   - 怎么发现：`test_predict_one_returns_prediction_decision_and_explanation` 变红，
     报的是 `explain_one 需要 background`。
   - 怎么防止再犯：背景数据随包走——`save_bundle(..., background=...)` 写
     `background.parquet` 并计入 `bundle_id`；`train` 末尾用 `sample_background` 采样后传进去；
     包里没有背景时抛 `explain_unavailable`，而不是给一个没有基准值的「解释」。

6. **import-linter 误伤：间接依赖被判违反分层**
   - 错在哪：`predict` 接上 `explain` 后，`explain → models.preprocess` 这条间接依赖
     让「服务与推理不得依赖训练期代码」变红，CI 直接停在第四道门。
   - 怎么发现：`lint-imports` 输出里直接给了链路 `boss.predict → boss.explain → … → boss.models`。
   - 怎么防止再犯：判定「解释读 `FEATURE_ORDER` / `original_feature_slices` 是只读常量与预处理器结构，
     不含训练逻辑」，把该契约改成只禁直接 import（`allow_indirect_imports = true`），
     并在 `pyproject.toml` 里写明理由，而不是悄悄放宽。

### 提示词 4（Day4：e2e 冒烟 + 门槛进配置 + 守门测试）

> 实际提示词：`继续做`（承接「Day4 的 C：e2e 冒烟 + 门槛进配置」）

- **目标**：把「合格不合格由一条命令说了算」做实——门槛只写一处、改坏了真会红、端到端能跑通。
- **只做**：`tests/e2e/test_pipeline.py`（合成数据跑 prepare→train→predict）、
  `configs/base.yaml` 的 `quality` 段 + `src/boss/config.py` 校验、`scripts/ci.py` 从配置读门槛、
  `tests/architecture/test_guards.py`（5 条守门）、两次破坏实验。
- **不做**：不动 A 的清洗逻辑、不碰 D 的 registry/service；变异测试留到下一步。
- **完成标准**：`uv run python scripts/ci.py` 最后一行带出门槛值；把 `coverage_min` 调低 →
  守门测试红；加一个没用的 import → 第 1 道门红；两次实验都要把文件还原干净。
- **AI 交回后先核对**：它有没有把门槛在 `pyproject.toml` 里再抄一份（`fail_under` 必须删掉）、
  ci 有没有真的把 `--cov-fail-under` 传给 pytest、破坏实验有没有留残余 diff。

### AI 写错了、我发现了（Day4）

7. **`importlib` 动态加载 `ci.py` 时 dataclass 直接崩**
   - 错在哪：守门测试用 `spec_from_file_location` 加载 `scripts/ci.py` 数步骤，没把模块塞进
     `sys.modules`；`from __future__ import annotations` 让 dataclass 的注解变成字符串，
     `dataclasses` 回头找不到模块就报错。
   - 怎么发现：`test_ci_step_count_matches_config` 变红，traceback 停在 `dataclasses._process_class`。
   - 怎么防止再犯：加载前 `sys.modules[spec.name] = module`（顺手把这条写进注释，下次别人不用再踩）。

8. **抓到的中文输出把质量门自己搞崩**
   - 错在哪：`ci.py` 用 `capture_output` 抓 `lint-imports` 的输出，契约名是中文；子进程按 GBK 输出、
     父进程按 UTF-8 解码得到替换字符，再打印到 GBK 控制台就 `UnicodeEncodeError`——门没变红，脚本先崩。
   - 怎么发现：改造后第一次跑 `scripts/ci.py` 直接 traceback，而不是通过/失败。
   - 怎么防止再犯：给子进程加 `PYTHONIOENCODING=utf-8`，并把 `sys.stdout/stderr` 的编码错误策略设成
     `replace`（宁可显示成问号，也不让门因为编码问题崩掉）。

9. **守门测试把自己扫成了违规**
   - 错在哪：`test_no_sys_path_hacks` 里直接写了 `sys.path.insert(` 这个字面量，扫描 `src/tests/scripts`
     时命中自己。
   - 怎么发现：第一次跑守门测试就红，offenders 里只有 `tests/architecture/test_guards.py`。
   - 怎么防止再犯：关键词用字符串拼接生成（`"sys.path." + "insert("`），扫描范围收敛到 `src/tests/scripts`
     三个目录。

### 提示词 5（C10 变异测试）

> 实际提示词：`继续做`（承接「Day5 的 C：变异测试」）

- **目标**：证明测试真的抓得住错误——不是看覆盖率，而是看「改坏一处，测试会不会红」。
- **只做**：`scripts/mutate.py`（两个步骤、18 个变异体、只跑本步单测、跑完必还原）、
  `reports/mutation/` 报告、`docs/mutation-review.md`（存活变异体的理由）。
- **不做**：不追求变异体数量堆到几十个；不动 `clean.py` / `decision.py` 的业务逻辑
  （补测试，不改被测代码）。
- **完成标准**：`uv run python scripts/mutate.py` 退出码 0；存活的变异体每个都有「补测试」或
  「写明等价」两种处理之一；跑完 `git status` 干净（源码被还原）。
- **AI 交回后先核对**：跑了两次才达标——第一次 4 个存活，说明「测试存在 ≠ 测试有效」；
  第二次仍留 1 个，才发现是等价变异（R9 的 drop 被后面的列选择覆盖了）。

### AI 写错了、我发现了（C10）

10. **补的测试没杀死变异体，因为用例选错了**
    - 错在哪：为了杀「不剥离 ·13薪」这个变异体，加了一条 `8-10K·16薪 → 10000`。看起来合理，
      但解析器只取前两个数字，`16薪` 里的 16 根本不在取值范围内，剥离与否结果相同——
      测试照常通过，变异体照样活着。
    - 怎么发现：第二次跑变异测试，`clean-split-13` 仍然 survived；把用例和 `parse_monthly_salary_max`
      的 `pairs[:2]` 逐行对了一遍才明白。
    - 怎么防止再犯：换成 `1.5万·13薪 → 15000`（不剥离时 13 会被「万」放大成 130000 顶掉真正的月薪），
      并在 `docs/mutation-review.md` 里写清「这条测试为什么能抓到变异」，而不是只写「补了一条测试」。

11. **等价变异差点被当成「漏测」去硬补**
    - 错在哪：`clean-keep-salary-columns` 一直存活，第一反应是「再写一条断言」。但读代码发现 R9 之后
      紧接着 `keep_cols = [KEPT_COLUMNS ...] + [target_col]` 已经排除了薪资列，这个 drop 不影响输出。
    - 怎么发现：对照 `test_clean_jobs_rules_and_label` 里已有的「输出不含薪酬/最高/平均」断言，
      确认这一层是防御性重复，不是行为。
    - 怎么防止再犯：写进 `docs/mutation-review.md` 的「等价变异」一节，说明为什么保留这层、
      什么情况下它会变成真变异；`SURVIVOR_NOTES` 里也写明理由，脚本据此把退出码判为 0。
