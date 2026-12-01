# 与编程智能体协作记录（docs/ai-log.md）

> 按主题分节，只记录真实发生过的对话与核对，不补写「想象中的提示词」。
> 每段提示词按「目标 / 只做 / 不做 / 完成标准」四要素记录，并附交回后的核对结果。

## 数据与口径

### 提示词 1（定角色与范围）

> 实际提示词：`读取分工.md，我扮演的是角色A`

- **目标**：确认数据模块的交付边界，不跨模块改文件。
- **只做**：读任务要求，复述交付物、验收命令与依赖。
- **不做**：不改 `configs/base.yaml`、`pyproject.toml` / `cli.py`，不写训练与服务代码。
- **完成标准**：每项交付对应一个文件 + 一条验收命令；跨模块依赖列清楚。
- **交回后核对**：有没有把不属于本模块的文件算进来；验收命令是否真能跑。

### 提示词 2（口径落文档）

> 实际提示词：`先定口径写 design.md + ADR`

- **目标**：把四口径（样本/标签/时点与切分/决策）、主指标与基线写进 `docs/design.md` 和 ADR。
- **只做**：写文档 + 把每个数字映射到配置键；有争议的取舍写进 ADR 的「代价」。
- **不做**：不写清洗代码、不填 `features.yaml`（列名还没探明）、不替模型模块定超参与门禁。
- **完成标准**：随机指一个口径，文档、配置键、代码三处能对上；≥3 条「不做什么」。
- **交回后核对**：数字有没有第二处手抄；ADR 是否只写「决定」没写「代价」。

### 提示词 3（清洗与 prepare）

> 实际提示词：`再读取任务.md，明确作为A成员的任务，并完成数据集清洗`

- **目标**：按 `docs/design.md` 的口径实现 R1–R9 清洗、三条防泄漏断言、分层切分与 manifest。
- **只做**：`src/boss/data/*`、`src/boss/features/*`、本模块测试；口径数字从配置读。
- **不做**：不训练、不写报告、不改 `base.yaml`；缺键/缺列一律报错，不静默补默认值。
- **完成标准**：真实数据一条命令产出三份 parquet + manifest + 清洗日志；单测全绿；连跑两次 manifest 逐字节一致。
- **交回后核对**：清洗日志行数是否与数据实况一致；断言是否真的会红（跑反例）；输出里还有没有薪资列。

### 提示词 4（按验收标准补全数据模块）

> 实际提示词：`按照如上的任务要求，请帮我完成`

- **目标**：让数据模块真正达到验收状态，而不是「代码写了一半、命令跑不通」。
- **只做**：修 `configs/features.yaml`、`src/boss/data/*`、`src/boss/features/*`、本模块测试与文档；补齐 `prepare` 需要的最小 `base.yaml` 与 CLI 挂载。
- **不做**：不实现 train/explain/predict/registry/serve；不改口径数字；不为通过测试放宽断言。
- **完成标准**：`boss prepare` 连跑两次 manifest 逐字节一致；数据模块测试全绿；每个防泄漏断言都有反例。
- **交回后核对**：`features.yaml` 的模型列是否与 `build_features` 输出一致；标签断言能否拒绝 1.9；失败时是否在写盘前停止。

### AI 写错了、我发现了

1. **凭想象写了「按 posted_at 时间切分」**
   - 错在哪：AI 在 `design.md` 和 ADR 里设计了按发布时间切分、时间泄漏断言。
   - 怎么发现：拿到原始 xlsx 后逐列核对，20 列里没有任何发布时间/抓取时间字段。
   - 防止再犯：先探查数据再定口径；ADR 改成「无时间字段 → 分层随机切分」并写明指标偏乐观；`prepare` 的切分参数改为 `stratify_by`，不再有 `time_col`。

2. **用 `平均` 数值列当标签依据**
   - 错在哪：AI 默认数值列可靠，直接拿 `平均 >= 15`（K）构造标签。
   - 怎么发现：124 行是日薪/时薪岗位，`130-150元/天` 被采集为 `平均=14`，按 14K 读会把「2.7K/月」错标成「14K/月」。
   - 防止再犯：目标一律从 `薪酬` 文本解析（区间最高值 + 单位折算），R9 物理删除 9 个薪资原始列；单测覆盖日薪/时薪/13 薪。

3. **清洗日志的 R6 行数写错**
   - 错在哪：AI 把 R6 记为「天/周 → 实习，117 行」，但归一化同时合并了「在校/应届、应届生、1年以内」。
   - 怎么发现：实际运行日志是 480 行，与文档 117 对不上。
   - 防止再犯：R6 的 detail 拆成「天/周 117 + 应届归并 363」；文档与代码用同一份实测数字；核对流程写进 `specs/prepare.md`。

4. **首版清洗结果写 parquet 直接失败**
   - 错在哪：`域` 列在原始表里混了数字和文本，pyarrow 报 `Expected bytes, got a 'int' object`。
   - 怎么发现：第一次跑 `prepare` 在 `to_parquet` 处抛 `ArrowTypeError`。
   - 防止再犯：清洗末尾把保留的文本列统一 `astype("string")`；`schema.validate_frame` 按 `features.yaml` 的 dtype 校验。

5. **安装 uv 时把二进制落进了仓库根目录**
   - 错在哪：安装脚本的安装目录为空，`uv.exe / uvx.exe / uvw.exe` 被写到项目根。
   - 怎么发现：`git status` 出现三个未跟踪的 exe。
   - 防止再犯：已删除；`.gitignore` 补工具产物；安装工具时显式指定工作区外的目录。

6. **`features.yaml` 与 `build_features` 各写一份列清单**
   - 错在哪：YAML 的 `model_features` 写的是 8 个原始字段，而 `build_features` 实际输出 12 个派生列；训练矩阵、服务输入和解释可读名会各对一份。
   - 怎么发现：逐项核对「配置声明的列 == 模型实际输入」，发现 8 ≠ 12；新增 `test_features_yaml_is_single_source_of_model_columns` 把 YAML、`MODEL_COLUMNS`、`READABLE_NAMES` 钉在一起。
   - 防止再犯：YAML 拆成 `input_fields`（原始输入，供 `/schema`）与 `model_features`（最终模型列）；`prepare` 写盘前调用 `validate_model_features`；测试不一致即红。

7. **标签校验用 `astype("int8")` 把 1.9 静默截成 1**
   - 错在哪：`assert_label_consistency` 直接 `astype("int8")` 再比较，脏标签 1.9 / 0.9 被截断成 1 / 0 而放行。
   - 怎么发现：写反例测试时喂入 1.9，期望报错但实际通过；确认是 `astype` 的截断行为。
   - 防止再犯：先校验原始取值严格属于 `{0,1}` 再比较，并把该反例固化为参数化测试。

8. **回归化改造时把两个新口径写死在代码里**
   - 错在哪：为让真实数据通过切分，AI 在 `split.py` 写死「最多重试 64 次」；为通过目标区间断言，又在 `clean.py` 直接删掉 210,000 元/月的那 1 行，两处都没进 `base.yaml` 与设计文档。
   - 怎么发现：核对「配置是唯一数字真相」时 `grep` 到 `64` 与 `valid_max` 的隐式默认值；对照 `design.md` 发现行数仍是旧的 9,146 / 6,402，与实际 9,145 / 6,401 不符。
   - 防止再犯：重试次数提为 `split.max_attempts`，超区间样本删在 R4 并写进 design 的清洗表；行数、切分数按实际重跑结果更新。

## 模型、评估与解释

### 提示词 1（核对现状）

> 实际提示词：`根据README任务分工结构md查看该项目是否完成'B'部分`

- **目标**：确认模型、评估与解释的交付项各自落在哪个文件、哪条验收命令，找出缺口。
- **只做**：读 README 与源码，逐项打开实现；跑单测、实际跑 `boss train` / `boss explain` 取证。
- **不做**：不先改代码，先给「达标 / 未达标」结论；不改 `features/*` 与 `cli.py`。
- **完成标准**：每项要么给出文件+行号+实测输出，要么明确写出缺什么；缺口定位到具体函数。
- **交回后核对**：AI 说的「已实现」是否真的被调用（不只是定义了函数）。

### 提示词 2（补 SHAP 对照与插件一致性）

> 实际提示词：`需要`

- **目标**：把 `permutation_importance_df` 接进训练流程，SHAP 与置换重要性的对照表和差异原因写进 `eval.md`；修掉 `compare.md` 里硬编码的模型类型表。
- **只做**：改 `evaluation/train.py`（新增 `compare_global_importance` + 报告字段）、`evaluation/report.py`（渲染对照段、`_model_kind`）、`models/registry.py`（`kind` 登记）、三个模型工厂的装饰器、新增 1 个测试文件。
- **不做**：不动 `explain/local.py` 加和逻辑；不碰 `global_.py` 里已有的 SHAP 函数；不改配置口径。
- **完成标准**：`eval.md` 有对照表 + 差异原因；新增测试全绿；`boss train` 连跑两次三份报告逐字节一致。
- **交回后核对**：对照用的背景数据是否只取训练集；新增随机采样有没有引入不可复现性。

### AI 写错了、我发现了

1. **`permutation_importance_df` 写了但没人调用（假达标）**
   - 错在哪：`explain/global_.py` 定义了置换重要性函数，`eval.md` 却只有一句「见 SHAP 段」的占位，既无对照表也无差异原因。
   - 怎么发现：grep `permutation|对照|重要性`，发现该函数在 `evaluation/` 下零引用；读 `render_eval_md` 尾部确认是占位文本。
   - 防止再犯：新增 `compare_global_importance` 并把结果塞进 `eval.json` 的 `explain_compare`，报告从数据渲染；新增测试断言对照表行数 = 特征数、排名连续、跑两次结果相同。

2. **`compare.md` 的模型类型表是硬编码**
   - 错在哪：`kind_map = {"dummy": "基线", "logistic": "线性", "histgb": "树模型"}`，与「加模型只加一个文件」冲突——新模型会退化成显示模型名。
   - 怎么发现：按插件原则反查所有消费模型名的地方，发现报告里有一张手抄映射表。
   - 防止再犯：`@register(name, *, kind=None)` 让插件自带类型标签，`_model_kind` 优先读 `kind`、缺失回退、未知原样显示；测试覆盖三种情况。

3. **`strict=False` 的 zip 位置对不齐风险**
   - 错在哪：首版把 `perm_imp["feature"]` 与 `["permutation_mean"]` 直接 zip，两列长度不一致会静默错位。
   - 怎么发现：写代码时意识到列顺序不能假设。
   - 防止再犯：显式按列名取值构字典（`perm_rank.get(feature)`），并对缺失特征给兜底排名。

### 提示词 3（按模块逐条复核模型与评估）

> 实际提示词：`模型、评估与解释 | M3 + M5 + M6 | 多模型对比 + 插件注册表对照任务分工结构README.md中的内容查看是否完成`

- **目标**：按模型 / 评估 / 解释 / 插件注册表四块，逐条对照验收口径与丢分点自查。
- **只做**：读原文要求 → 打开源码 → 用真实场景做破坏性验证（新建插件文件、把 seed 拼成 sead、只看运行结果）。
- **不做**：不因「函数存在」就判完成；命令行跑不通的项一律记为未完成。
- **完成标准**：每条要求都有运行证据；插件注册表要实测「只加一个文件」是否生效。
- **交回后核对**：注册表这类「看起来实现了」的交付，必须真的新建文件跑一遍，而不是读 import 列表就下结论。

4. **插件注册表其实是「手工登记」,不是「插件发现」（假达标）**
   - 错在哪：`models/__init__.py` 写死了 `from . import dummy, linear, tree`。新建 `src/boss/models/extra_probe.py` 后，`available_models()` 仍只有三个，`build_model("probe_rf")` 抛 `KeyError`——实际还得改 `__init__.py`。
   - 怎么发现：真的新建一个随机森林插件文件去调用，注册列表没变、随后抛错；之前只看了 `@register` 存在就判「已实现」。
   - 防止再犯：`__init__.py` 改为用 `pkgutil.iter_modules` 扫描同目录非下划线 `.py` 自动导入（`_LOADED` 防重）；新增 `test_new_file_is_auto_registered`，在临时目录造插件并断言自动登记；修后 `available_models()` 变为 `['dummy','histgb','logistic','probe_rf']`。

## 工程、模型包与质量

### 提示词 1（先查清现状，再动手）

> 实际提示词：`读取分工和任务两个文档，严格按照文档要求。检查分工中day1的c是否完成`

- **目标**：确认工程模块是否完成，标准以验收口径为准，不以「文件存在」为准。
- **只做**：读任务要求，按验收命令逐条跑。
- **不做**：不顺手改代码、不顺手补其他模块、不在结论里含糊。
- **完成标准**：每条都给「文件 / 命令 / 输出」三级证据；缺什么明说，不写「基本完成」。
- **交回后核对**：AI 先报「沙箱拒绝执行」，没有据此下结论，而是修完权限再跑；随后 `scripts/ci.py` 实际在第二步（ruff format）变红，和 README 里「应该全绿」相反——只读文档会误判。

### 提示词 2（bundle 最小版，按契约实现）

> 实际提示词：`需要`（承接「帮我看下第二天 day2 C：bundle 最小版（save/load + metadata）→ 当天交给 D 是否完成」）

- **目标**：`bundle.save/load + metadata`，产物是「模型 + `metadata.json`」两件套，服务能直接加载。
- **只做**：`src/boss/bundle/` 三个模块 + `docs/specs/bundle.md` 规格卡 + `tests/unit/test_bundle_roundtrip.py`；保证 `train` 调用点一行不改。
- **不做**：不写 `predict`、不碰 `registry`/`service`、不自创 tag 体系。
- **完成标准**：`test_bundle_roundtrip` 全绿、`ci.py` 全绿，且「改坏一处就变红」——缺文件、改列、改依赖、改模型字节各有测试。
- **交回后核对**：`metadata.json` 字段是否对齐 `serve.md` 的必需字段；`load_bundle` 是否「先口径后指纹」；有没有偷改其他模块的文件。

### AI 写错了、我发现了

1. **校验顺序排反：改一列 features 看不到「缺失列」**
   - 错在哪：初版把「内容指纹核对」放在「特征清单核对」之前。服务的验收动作是手删一列，于是只得到「指纹不符」，差异表永远不出现。
   - 怎么发现：`test_feature_list_mismatch_lists_missing_columns` 变红，报错文本是 pydantic 字段错误而不是列名。
   - 防止再犯：核对顺序写进 `specs/bundle.md` 第 5 节（文件 → 解析 → 特征清单 → 依赖 → 指纹 → 反序列化），测试同时断言异常信息含缺失列名。

2. **`feature_readable` 的键集合被写成「必须等于 features」**
   - 错在哪：删一列 `features` 后，可读名里多出一个键，元数据校验先报「有多余的列」，把真正的差异盖住。
   - 怎么发现：同一条测试第二次变红，错误信息出现 `feature_readable 有多余的列`。
   - 防止再犯：改成「必须覆盖 features 的每一列，多余的键容忍」，并在规格卡写明为什么。

3. **给 `metadata.json` 加时间戳**
   - 错在哪：初版想在元数据里写 `created_at`，同一份模型两次保存字节不同，`bundle_id` 不再可比。
   - 怎么发现：设计指纹时追问「两次 `boss train` 的包能不能逐字节比对」，时间戳是唯一变量。
   - 防止再犯：包里不放时间戳，`bundle_id` 只覆盖「模型字节 + 背景 + 元数据」；先写模型、最后写元数据，用后者当「包已完整」标记。

### 提示词 3（predict 的输入校验与解释）

> 实际提示词：`好的`（承接「我可以接着把 C4 的 predict + test_predict_validation.py 做掉」）

- **目标**：推理入口可用——一条原始岗位数据出「预测 + 决策 + 逐特征贡献」，用错了会被拦住。
- **只做**：`src/boss/predict.py`、`src/boss/features/contract.py`（推理侧只读特征契约）、`boss predict` 子命令、`tests/unit/test_predict_validation.py`；背景数据随 `save_bundle(..., background=...)` 交付。
- **不做**：不写 registry/serve、不引入 `service.max_batch_size`、不改 `data/schema.py`。
- **完成标准**：15 passed；缺列/类型错/越界/禁用列/空批量各自抛 `PredictError` 且带 `field`；加和不变量成立；`ci.py` 全绿。
- **交回后核对**：有没有为读 `features.yaml` 去 import `data`（红线）；`explain=True` 的背景数据从哪来；import-linter 三条契约是否仍 KEPT。

### AI 写错了、我发现了

4. **推理侧为了读 `features.yaml` 差点 import `data`**
   - 错在哪：初版直接调 `data/schema.load_features_config`，会让 `predict` 依赖训练期代码，撞上分层红线。
   - 怎么发现：写 import 时对照 `pyproject.toml` 的 forbidden 契约，`boss.predict` 在 `source_modules`、`boss.data` 在 `forbidden_modules`；跑 `lint-imports` 立刻变红。
   - 防止再犯：新增 `features/contract.py` 做只读契约（`input_fields` / `banned_features` / `model_features`）；加 `test_input_contract_matches_training_schema` 把契约加载器与训练侧加载器、`FEATURE_ORDER` 三方对齐。

5. **`explain=True` 却没有背景数据**
   - 错在哪：初版默认 `explain=True`，但包里没有背景数据；`explain_one` 要求 background 不能为空。
   - 怎么发现：`test_predict_one_returns_prediction_decision_and_explanation` 变红，报 `explain_one 需要 background`。
   - 防止再犯：背景数据随包走——`save_bundle(..., background=...)` 写 `background.parquet` 并计入 `bundle_id`；`train` 末尾 `sample_background` 采样传入；包里没有背景时抛 `explain_unavailable`。

6. **import-linter 误伤：间接依赖被判违反分层**
   - 错在哪：`predict` 接上 `explain` 后，`explain → models.preprocess` 的间接依赖让 CI 停在第四道门。
   - 怎么发现：`lint-imports` 输出链路 `boss.predict → boss.explain → … → boss.models`。
   - 防止再犯：确认「解释读 `FEATURE_ORDER` / `original_feature_slices` 是只读常量与预处理器结构」，把契约改成只禁直接 import（`allow_indirect_imports = true`），并在 `pyproject.toml` 写明理由，而不是悄悄放宽。

### 提示词 4（e2e 冒烟 + 门槛进配置 + 守门测试）

> 实际提示词：`继续做`（承接「Day4 的 C：e2e 冒烟 + 门槛进配置」）

- **目标**：把「合格不合格由一条命令说了算」做实——门槛只写一处、改坏了真会红、端到端能跑通。
- **只做**：`tests/e2e/test_pipeline.py`；`base.yaml` 的 `quality` 段 + `src/boss/config.py` 校验；`scripts/ci.py` 从配置读门槛；`tests/architecture/test_guards.py`（守门）；两次破坏实验。
- **不做**：不动清洗逻辑、不碰 registry/service；变异测试留到下一步。
- **完成标准**：`ci.py` 最后一行带出门槛值；调低 `coverage_min` → 守门红；加无用 import → 第 1 道门红；实验后还原干净。
- **交回后核对**：门槛有没有在 `pyproject.toml` 再抄一份（`fail_under` 必须删）；ci 是否真的把 `--cov-fail-under` 传给 pytest；破坏实验有无残余 diff。

### AI 写错了、我发现了

7. **`importlib` 动态加载 `ci.py` 时 dataclass 直接崩**
   - 错在哪：守门测试用 `spec_from_file_location` 加载 `ci.py`，没把模块塞进 `sys.modules`；`from __future__ import annotations` 让 dataclass 注解变成字符串，找不到模块就报错。
   - 怎么发现：`test_ci_step_count_matches_config` 变红，traceback 停在 `dataclasses._process_class`。
   - 防止再犯：加载前 `sys.modules[spec.name] = module`，并写进注释。

8. **抓到的中文输出把质量门自己搞崩**
   - 错在哪：`ci.py` 用 `capture_output` 抓 `lint-imports` 的中文输出；子进程按 GBK 输出、父进程按 UTF-8 解码得到替换字符，打印到 GBK 控制台就 `UnicodeEncodeError`。
   - 怎么发现：改造后第一次跑 `ci.py` 直接 traceback，而不是通过/失败。
   - 防止再犯：给子进程加 `PYTHONIOENCODING=utf-8`，并把 `sys.stdout/stderr` 的错误策略设为 `replace`。

9. **守门测试把自己扫成了违规**
   - 错在哪：`test_no_sys_path_hacks` 里直接写了 `sys.path.insert(` 字面量，扫描时命中自己。
   - 怎么发现：第一次跑守门测试就红，offenders 里只有 `tests/architecture/test_guards.py`。
   - 防止再犯：关键词用字符串拼接生成，扫描范围收敛到 `src/tests/scripts`。

### 提示词 5（变异测试）

> 实际提示词：`继续做`（承接「Day5 的 C：变异测试」）

- **目标**：证明测试真的抓得住错误——不是看覆盖率，而是看「改坏一处，测试会不会红」。
- **只做**：`scripts/mutate.py`（两个步骤、18 个变异体、只跑本步单测、跑完必还原）、`reports/mutation/` 报告、`docs/mutation-review.md`。
- **不做**：不追求变异体数量堆到几十个；不动 `clean.py` / `decision.py` 的业务逻辑（补测试，不改被测代码）。
- **完成标准**：`mutate.py` 退出码 0；存活变异体每个都有「补测试」或「写明等价」；跑完 `git status` 干净。
- **交回后核对**：跑了两次才达标——第一次 4 个存活；第二次仍留 1 个，才发现是等价变异。

### AI 写错了、我发现了

10. **补的测试没杀死变异体，因为用例选错了**
    - 错在哪：为杀「不剥离 ·13薪」加了 `8-10K·16薪 → 10000`。解析器只取前两个数字，`16薪` 的 16 不在取值范围内，剥离与否结果相同，测试照常通过。
    - 怎么发现：第二次跑变异测试，`clean-split-13` 仍 survived；把用例和 `parse_monthly_salary_max` 的 `pairs[:2]` 逐行对照才明白。
    - 防止再犯：换成 `1.5万·13薪 → 15000`（不剥离时 13 会被「万」放大成 130000），并在 `mutation-review.md` 写清「这条测试为什么能抓到变异」。

11. **等价变异差点被当成「漏测」去硬补**
    - 错在哪：`clean-keep-salary-columns` 一直存活，第一反应是「再写一条断言」。但 R9 之后 `keep_cols = [KEPT_COLUMNS ...] + [target_col]` 已排除薪资列，这个 drop 不影响输出。
    - 怎么发现：对照 `test_clean_jobs_rules_and_label` 里已有的「输出不含薪酬/最高/平均」断言，确认是防御性重复。
    - 防止再犯：写进 `mutation-review.md` 的「等价变异」一节，说明为什么保留、什么情况下会变成真变异；`SURVIVOR_NOTES` 写明理由，脚本据此把退出码判为 0。

### 提示词 6（限制预测输入取值）

> 实际提示词：`修改模型，对预测时填入公司类型和技能要求的值进行限制，需符合现实情况的要求，而不是有值即可（例如输入1，2这些不符合现实的无意义值时也会被判定为条件）`

- **目标**：让 `公司类型` 与 `技能要求` 只接受真实取值，拒绝 `1`、`2` 这类无意义输入，并在错误信息里指出字段与标签。
- **只做**：`features.yaml` 的 `allowed` / `allowed_tokens`；`clean.py` 的公司类型归并（R6b）；`contract.py` / `predict.py` / `service/schemas.py` 的校验；相关测试、页面 mock、样例与文档；按新口径重训并更新注册表。
- **不做**：不放宽 `allowed` 去兼容乱填；不在推理侧重写特征工程；不把词表复制到服务或前端；不手抄报告数字。
- **完成标准**：`boss predict` 输入 `公司类型=1` 或 `技能要求=Python 1` 退出码非 0 且指名字段/标签；合法输入照常预测；`ci.py` 全绿。
- **交回后核对**：实际跑了合法与非法 CSV、`explain --index 0`、服务 `/schema` 与 `/predict`；确认错误信息里的字段名与标签正确，且所有产物的配置指纹与当前配置一致。

#### AI 写错了、我发现了

12. **技能词表把引号当成了标签的一部分**
    - 错在哪：第一版生成脚本直接 `json.dumps` 数据里的标签，源数据中带引号的 `"golang"` 被写成词表项，YAML 解析后标签本身带引号；用户输入 `golang` 反而匹配不上。
    - 怎么发现：加载词表后打印前几项，看到 `'"golang"'`；再检查含引号的标签。
    - 防止再犯：生成时先 `strip` 引号与空白，剔除纯数字，再做大小写不敏感去重；YAML 的双引号只用于转义，解析后的标签值不带引号。

13. **以为 13 类归并不会影响指标**
    - 错在哪：把 95 个公司类型归并为 13 类后直接重训，默认 champion 门禁会通过；实际测试 MAE 比上一版高约 2%，`promote` 被拒。
    - 怎么发现：`boss registry promote` 输出 `champion: cand 4460.2563 > champ 4374.6472 + tolerance 0.0000`。
    - 防止再犯：把取舍写进 ADR 0007，只把 `gate.tolerance` 调到 90 元/月，并在文档与自述里写明这 2% 回退；没有偷偷改阈值，也没有反复在测试集上调参。

14. **简化词表时漏掉了刚承诺的常见标签**
    - 错在哪：第一版简化只保留「数据出现 ≥10 次」的标签加旧扩展，实际漏掉了 Kubernetes、PyTorch；上一轮回复却称它们已经在词表里。
    - 怎么发现：简化后用必需标签清单核对，输出 `missing ['Kubernetes', 'PyTorch']`。
    - 防止再犯：把常用技术标签集中在扩展清单，并在 `test_features` 里断言 Java/Python/Rust/Kubernetes/PyTorch 都存在；词表从 2033 项降到 388 项。

15. **388 项仍然太长，用户再次要求简化**
    - 错在哪：上一轮只按频率砍到 388 项，文件仍有近 400 行，维护者打开 `allowed_tokens` 一眼看不到重点；长尾标签与常见标签混在一起。
    - 怎么发现：用户直接打开 `features.yaml` 第 61 行，要求「在此简化技能标签」。
    - 防止再犯：改为按语言/框架/数据库/大数据/机器学习/测试/运维/产品设计等类别精选 139 项，并加分组注释；未收录的长尾标签会在推理侧 422，取舍写入 `design.md` 风险项。

16. **139 项仍嫌多，用户第三次要求只留最常见**
    - 错在哪：上一轮按类别精选后仍有 139 项，用户打开 `features.yaml` 仍觉得长；说明「按类别全留」不等于「只留最常见」。
    - 怎么发现：用户再次要求「只保留最常见的技能」。
    - 防止再犯：压缩到 60 项，只保留语言/框架/数据库/测试/运维/数据/产品/通用能力中的高频代表；`test_features` 仍断言 Java/Python/Rust/Kubernetes/PyTorch，防止误删必需标签；同步重训并晋升 `histgb/v8`。
