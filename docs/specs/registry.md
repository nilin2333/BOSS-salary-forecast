# 规格卡：模型注册表 `boss registry`（D｜M10 注册/门禁/回退）

> 负责人：D　阶段：P0 定稿（Day1 上午，先写卡再写码），实现 P3（Day4–Day5）
> 实现：[registry/store.py](../../src/boss/registry/store.py)、[registry/gate.py](../../src/boss/registry/gate.py)、[registry/audit.py](../../src/boss/registry/audit.py)、[cli.py](../../src/boss/cli.py) 的 `registry` 分支、[tests/acceptance/test_registry_gate.py](../../tests/acceptance/test_registry_gate.py)
> 上位口径：[design.md](../design.md) §3.4（门禁口径）、§4（主指标）；[base.yaml](../../configs/base.yaml) 的 `gate` / `metrics` 段；[ADR 0002](../adr/0002-metric.md)、[ADR 0003](../adr/0003-salary-regression.md)

## 目标

给模型包一个**可追溯的上线通道**：登记即分配版本，晋升必过三条门禁，回退一条命令，所有状态变化先写审计再改别名。
门禁不过时**别名不变、审计留痕、退出码非 0**；门禁阈值只从 `base.yaml` 读，代码里没有常数。

三条规则的可验收形态：

1. 低于基线的模型 `promote` 被拒（退出码 1），`aliases.json` 逐字节不变，`audit.jsonl` 多一条 `promote_rejected`；
2. 切片最差组与整体的差距超过 `gate.slice_gap_max` 被拒，审计里能看到是哪个切片组；
3. `rollback --to v1` 后 `champion` 指回 v1，审计里有 `from_version` / `to_version`。

## 输入

| 输入 | 归属 | 用途 |
|---|---|---|
| 模型包目录（`bundle.save` 产物） | C | `model.joblib` + `metadata.json` + `schema.json`；`--bundle` 指向它 |
| `reports/eval.json` | B | 登记时**快照**进门禁读取的同一目录；提供候选行、基线行、slices 与 `primary_metric` |
| `configs/base.yaml` | B | `paths.models_dir`、`metrics.primary`、`gate.tolerance`、`gate.slice_gap_max` |
| `configs/features.yaml` | A | 登记时核对 `metadata.features` 与 `model_features` 一致 |
| 运行参数 | D | `--actor`、`--reason`、`--version`、`--to` |

`gate.tolerance` / `gate.slice_gap_max` 的取值以 `base.yaml` 为准（初值与校准理由见 design.md §3.4）；本卡不复制数字，改值须同步 design + ADR。

## 目录与文件格式

```text
models/registry/
├── aliases.json                       # 唯一的别名真相
├── audit.jsonl                         # 只追加，不重写
└── <name>/                            # 例：histgb
    └── <version>/                     # 例：v2（版本号全库唯一）
        ├── model.joblib                # 从 --bundle 复制
        ├── metadata.json
        ├── schema.json
        └── eval.json                   # 登记时从 reports/eval.json 快照
```

- 根目录固定为 `resolve_path(cfg.paths.models_dir) / "registry"`（`registry` 是结构常量，不是口径数字，不新增配置键）。
- 版本号从 `v1` 起**全库单调递增**，不复用、不回收；`vN` 在整个注册表里唯一，所以 CLI 用 `--to vN` 就能无歧义引用。
- `aliases.json`（首次任一 registry 命令自动初始化为空别名，**不手写种子文件**）：

```json
{"champion": "histgb/v2", "challenger": "histgb/v3"}
```

- `eval.json` 快照的存在是为了避免「用今天刚训练的另一份报告去评昨天的包」：门禁只读**该版本目录里的快照**，候选与现任都用各自快照，同一份事实只有一个来源。

## 命令规格

### `boss registry add --bundle <dir> [--version vN] [--actor cli] [--reason ""]`

1. 读 `<dir>/metadata.json`，校验必需字段（同 [serve.md](serve.md) 的 metadata 表）与 `metadata.features == features.yaml.model_features`（名称、顺序）；
2. 要求 `reports/eval.json` 存在（否则退出码 2，提示先跑 `boss train`）；快照到版本目录；
3. 校验快照可对齐：`eval.json["models"][metadata.model_name]["test_metrics"]` 与 `metadata.metrics["test_metrics"]` 逐键相等（防止包和报告不是同一次训练）；不等 → 退出码 2；
4. 分配版本（`--version` 缺省取下一个 `vN`；显式给定时必须大于当前最大版本且不存在）；
5. 复制包文件 + 快照；先写审计 `action=register`（`from_version=null`，`to_version=name/vN`），再把 `challenger` 指向新版本；`champion` 不变。

### `boss registry promote --to vN [--actor cli] [--reason ""]`

1. 解析 `--to`（`vN` 或 `name/vN`），版本目录与 metadata 必须完整；
2. 执行三条门禁（见下节），输入全部来自候选快照与现任快照；
3. 全过：**先写审计**（`action=promote`），再原子更新 `aliases.json`：`champion=name/vN`、`challenger=null`；
4. 任一不过：写审计 `action=promote_rejected`（含 `gate_result`），**不碰** `aliases.json`，退出码 1；
5. 门禁输入缺失/损坏（缺基线行、缺主指标、NaN 指标、指标方向未知）：退出码 2，属配置或产物错误，不是「拒绝晋升」。

### `boss registry rollback --to vN [--actor cli] [--reason ""]`

- 目标版本必须已登记且包完整；**不跑门禁**（回退是应急动作，门禁意义是「不许变差」，回退本身就是承认变差）。
- 先写审计 `action=rollback`（`from_version` 为当前 champion），再原子把 `champion` 指向目标；`challenger` 不动。
- 当前没有 champion 时退出码 2（无「回退」语义）。

## 三条门禁（全部只读快照，不重算指标）

记：
- `p` = 快照的 `primary_metric`（当前 `mae`）；方向表 `{mae: 越小越好, rmse: 越小越好, r2: 越大越好}`，未知指标 → 退出码 2；
- `cand` = 候选快照 `models[metadata.model_name].test_metrics[p]`；
- `base` = 候选快照 `models[baseline_model].test_metrics[p]`（`baseline_model` 从快照顶层读，不硬编码模型名）；
- `champ` = 现任版本快照 `models[<champion 的 model_name>].test_metrics[p]`。

| # | 规则 | 判定（以 `mae` 为例） | 无现任 champion 时 |
|---|---|---|---|
| ① 基线 | 主指标不差于朴素基线 | `cand <= base` | 照常执行 |
| ② 现任 | 不差于 champion，允许 `gate.tolerance` | `cand <= champ + gate.tolerance` | 跳过（`skipped=true`），不算失败 |
| ③ 切片差距 | 最差切片与整体的相对差距 ≤ `gate.slice_gap_max` | 见下 | 照常执行 |

切片差距：遍历候选快照 `slices.*.groups.*`，每组取 `group[p]`，`gap = (group[p] - overall) / abs(overall)`（`mae`/`rmse` 越小越好时；越大越好的指标取反），`overall = cand`。`worst_gap = max(gaps)`；`worst_gap <= gate.slice_gap_max` 通过。B 已按 `min_rows` 过滤小样本组，D 不再加第二套过滤；一个可用组都没有时记为通过并写明「无可用切片组」。NaN 指标一律判失败，不放行。

门禁结果结构（同时用于审计与测试断言）：

```json
{
  "passed": false,
  "checks": [
    {"name": "baseline", "skipped": false, "passed": true,  "detail": "cand 4500.10 <= base 6740.84"},
    {"name": "champion", "skipped": false, "passed": false, "detail": "cand 4500.10 > champ 4400.00 + tolerance 0.00"},
    {"name": "slice_gap", "skipped": false, "passed": true, "detail": "worst experience_segment/5-10年 gap 0.38 <= 0.05"}
  ]
}
```

## 审计（write-ahead）

`audit.jsonl` 每行一个 JSON 对象，字段固定（顺序按此写，便于 diff）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `ts` | string | UTC ISO8601 秒级，`2026-11-30T01:23:45Z` |
| `actor` | string | `--actor`，缺省 `cli`；测试固定 `test` |
| `action` | string | `register` / `promote` / `promote_rejected` / `rollback` / `alias_write_failed` |
| `from_version` | string \| null | 变更前 champion（`name/vN`），register 为 `null` |
| `to_version` | string \| null | 目标版本；`alias_write_failed` 沿用原目标 |
| `metrics` | object | `{"primary": "mae", "candidate": ..., "baseline": ..., "champion": ... \| null, "worst_slice_gap": ... \| null}` |
| `gate_result` | object | 上节结构；`register` / `rollback` 写 `{"passed": true, "checks": []}` |
| `reason` | string | `--reason`，缺省 `""`，键必在 |

写序（**先审计、后状态**，失败路径也留痕）：

1. 追加审计行并 `flush` + `fsync`；
2. 用「临时文件 + `os.replace`」原子写 `aliases.json`；
3. 若第 2 步抛错：追加一条 `action=alias_write_failed`（`from_version`/`to_version`/`metrics`/`gate_result` 沿用当次记录，`reason` 带异常摘要），再以退出码 2 结束；别名文件因原子写仍是旧值。

## 只做

1. 版本目录、`aliases.json`、`audit.jsonl` 的读写与初次初始化；
2. 三条门禁与门禁结果结构；
3. `add` / `promote` / `rollback` 三个子命令与退出码 0/1/2；
4. `cli.py` 只增加 `registry` 参数与分发，不改 `COMMANDS` 与其他分支；
5. `tests/acceptance/test_registry_gate.py`：登记、晋升通过、三种拒绝、回退、写别名失败仍留痕、版本重复。

## 不做

- 不在门禁里重算 MAE/slices（读 B 写好的快照，避免第二套指标实现）；
- 不做多模型并发调度、训练、打包（C）、HTTP 服务（[serve.md](serve.md)）；
- 不做 GUI/审批流，不做远程仓库同步；
- 不在 `gate.py` 里写阈值常数，不写死基线模型名；
- 不自动 promote（登记只把版本设为 challenger）；
- 不手写 `aliases.json` 种子或补写历史审计（缺失即初始化，历史只追加）。

## 完成标准与验收命令

| 验收点 | 命令 / 操作 | 预期 |
|---|---|---|
| 登记 | `uv run boss registry add --bundle models/bundle-histgb` | 生成 `models/registry/histgb/v1/{model.joblib,metadata.json,schema.json,eval.json}`；`aliases.json.challenger=="histgb/v1"`；审计多一行 `register` |
| 报告与包对齐 | 篡改 `--bundle` 的 `metadata.json` 里 `test_metrics.mae` 后再 add | 退出码 2，指出与 `reports/eval.json` 不一致；不生成版本目录 |
| 晋升通过 | `uv run boss registry promote --to v1` | 退出码 0；`champion=="histgb/v1"`、`challenger==null`；审计 `promote` 在别名变更之前写入 |
| 基线拒绝 | 用低于基线 MAE 的包（如 `dummy`）add 后 promote | 退出码 1；`aliases.json` 逐字节不变；审计 `promote_rejected`，`checks[0].name=="baseline"` 且 `passed=false` |
| 现任拒绝 | 用比 champion 差、但优于基线的包 promote | 退出码 1；审计 detail 含实际差值与 `gate.tolerance` |
| 切片拒绝 | 构造某切片组 MAE 超 `gate.slice_gap_max` 的 run | 退出码 1；审计 detail 指出切片名与组名 |
| 回退 | `uv run boss registry rollback --to v1` | 退出码 0；`champion` 回到 v1；审计 `rollback` 含 `from_version`/`to_version` |
| 写别名失败仍留痕 | 测试里 monkeypatch `os.replace` 抛错后 promote | 退出码 2；审计同时有 `promote` 与 `alias_write_failed`；别名文件仍是旧值 |
| 版本唯一 | 连续 `add` 两次同一包 | 自动分配 `v1`、`v2`；显式 `--version v1` 再 add → 退出码 2 |
| 门禁输入缺失 | 删掉快照里的 `baseline_model` 后 promote | 退出码 2，指出缺哪个键（不是「拒绝晋升」） |
| 值只在一处 | `grep -n "tolerance\|slice_gap_max" src/boss/registry` | 只读 `cfg.gate.*`，无数字常量 |
| 测试 | `uv run pytest tests/acceptance/test_registry_gate.py -q` | 全绿；用临时目录 + 合成小数据，不读真实 `models/` |

## 错误契约

| 异常 | 退出码 | 场景 |
|---|---|---|
| `GateRejected` | 1 | 三条门禁任一不过；别名不变，审计 `promote_rejected` |
| `VersionConflict` | 2 | 版本已存在、或 `--version` 不大于当前最大值 |
| `BundleIncomplete` | 2 | metadata 缺字段、features 与 `features.yaml` 不一致、包文件缺失 |
| `ReportMismatch` | 2 | `reports/eval.json` 缺失，或快照与包内指标不一致 |
| `GateInputError` | 2 | 缺基线行/主指标、指标方向未知、指标为 NaN |
| `RegistryCorrupt` | 2 | `aliases.json` 非法 JSON 或别名指向不存在的版本 |

## 已知依赖与握手

| 依赖 | 内容 | 谁先谁后 |
|---|---|---|
| C：模型包 | `metadata.metrics` 必须含 `test_metrics` 与 `slices`（与 `reports/eval.json` 的该模型条目逐字段一致）；`features` 为有序清单 | C（Day3 完整版） |
| B：报告 | `reports/eval.json` 顶层 `primary_metric`、`baseline_model`、`models.<name>.test_metrics`、`models.<name>.slices` 保持现有结构；门禁只读，不改结构 | B（已具备） |
| B：门禁阈值 | `base.yaml` 的 `gate.tolerance` / `gate.slice_gap_max` 已存在；调整须改 design + ADR，D 不改这两个键 | B |
| 服务 | `/health` 的 `champion` 与 `/predict` 的 `model.version` 都从本模块的 `aliases.json` 读，不另存一份 | D 内部（[serve.md](serve.md)） |
