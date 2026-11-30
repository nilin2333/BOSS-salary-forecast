# 规格卡：推理页面（D｜`services/web`）

> 负责人：D　阶段：P0 定稿（Day1 上午）；Day2 完成静态骨架与 mock 链路；Day3 接 FastAPI；Day5 四态收尾
> 实现：[services/web/index.html](../../services/web/index.html)、[services/web/app.js](../../services/web/app.js)、[services/web/styles.css](../../services/web/styles.css)、[services/web/mock/](../../services/web/mock/)；由 [service/main.py](../../src/boss/service/main.py) 以静态文件挂在 `/`
> 上游契约：[serve.md](serve.md)（`/schema`、`/predict`、`/predict/batch`、`/health`、错误码表）

## 目标

一个**纯静态单页**，打开就能用：控件全部由 `GET /schema` 运行时生成，提交单条岗位得到预测月薪与逐特征贡献，批量区一次算多条；
四种状态（加载中 / 空 / 出错 / 服务连不上）都有明确、可复现的表现，不靠刷新猜。

三条硬要求：

1. 页面里没有任何手写字段、枚举或按钮文案来源——`features.yaml` 增删字段后刷新页面自动跟随；
2. 422 响应里的 `field` 能定位到具体控件（红框 + 字段名），不是一个笼统的「请求失败」；
3. 停掉服务后提交，页面进入「连不上」态并给重试；服务恢复后重试能回到正常流程，输入不丢。

## 输入（全部来自 HTTP，不读文件、不 import 后端模块）

| 接口 | 用途 |
|---|---|
| `GET /schema` | 生成表单控件、下拉选项、必填标记、`batch_limit`、目标单位 |
| `GET /health` | 判断服务可用与 champion 版本；503 视作「模型不可用」错误态 |
| `POST /predict` | 单条预测 + 决策 + 解释 |
| `POST /predict/batch` | 批量预测（表格展示，不含逐条解释） |

请求一律相对路径（`fetch("/schema")`），不写死 `http://127.0.0.1:端口`。

## 页面结构

```text
┌──────────────────────────────────────────────────────────────┐
│ 顶部：标题 + 状态条（champion 版本 / 连接状态 / 重试）        │
├──────────────────────────┬───────────────────────────────────┤
│ 左栏：单条表单            │ 右栏：结果区                       │
│  · 控件由 /schema 生成    │  · 空态提示                        │
│  · 必填星号、下拉枚举     │  · 预测月薪（大字，元/月）          │
│  · 重置 / 预测按钮        │  · 基准值 + Top-5 贡献条            │
│                          │  · 解释脚注（SHAP 非因果）          │
├──────────────────────────┴───────────────────────────────────┤
│ 底部：批量区（JSON 数组文本域 + 条数提示 + 结果表格）          │
└──────────────────────────────────────────────────────────────┘
```

- 宽度 ≥ 960px 双栏；窄屏单栏纵向排列。只看结构与状态，不引 UI 框架。
- 顶部状态条常驻：已加载时显示 `champion`（来自 `/health`）；离线/错误时显示原因与「重试」。

## Day2 骨架与 mock 链路（当前实现）

服务端要 Day3 才接上，页面先用 `services/web/mock/` 的静态夹具跑通「生成控件 → 提交 → 结果/错误」：

```powershell
uv run python -m http.server 8123 --directory services/web
# 浏览器打开 http://127.0.0.1:8123/?mock=1
```

| 模式 | URL 参数 | 行为 |
|---|---|---|
| 正常 | `?mock=1` | `/schema`、`/health`、`/predict` 读 `mock/*.json`，展示预测与 Top-5 贡献 |
| 校验失败 | `?mock=error` | 提交返回 422 `validation_error`，横幅 + 「城市」下拉框高亮 |
| 服务连不上 | `?mock=offline` | 提交抛网络错误，进入连不上态并给「重试」 |
| 模型不可用 | `?mock=unavailable` | `/health` 返回 503 `bundle_unavailable` |

- 不带 `?mock` 时走真实接口，路径与 [serve.md](serve.md) 完全一致；Day3 FastAPI 挂上后 `app.js` 不用改。
- `mock/schema.json` 是演示夹具，仅为 Day2 能在无服务时验证页面；字段真相仍是 `features.yaml`，两者不一致时以 `features.yaml` 为准，Day3 起以真实 `/schema` 响应为准。
- 页面内置「填入示例」按钮：下拉框取 `allowed` 的第一项，文本框填通用示例值，不写死任何字段名。

## 控件生成规则（唯一来源 `/schema`）

`app.js` 遍历 `schema.fields`，按 `widget` 渲染；**不出现任何字段名、选项或标签的硬编码**：

| `/schema` 字段 | 渲染 |
|---|---|
| `label` | `<label for>` 文本；`required=true` 追加红色 `*` |
| `widget: "text"` | `<input type="text" id=name name=name>` |
| `widget: "select"` | `<select>`，首项 `<option value="">请选择</option>`，其后按 `allowed` 原顺序 |
| `help` | 写到 `title`（悬停提示），不在页面上铺长文案 |
| `dtype` | 只用于 `title` 与调试输出；不据此改校验（校验以服务端为准） |
| 每个控件 | 加 `data-field="<name>"`，供错误定位与验收计数（`document.querySelectorAll("[data-field]")`） |

请求体按 `fields[].name` 组装，**每个字段都带上**（空串合法：`技能要求`/`福利` 缺失即空串）；不传额外键（服务端 `extra="forbid"`）。

## 四态（每态都有可操作、可截图的判定标准）

| 状态 | 触发 | 页面表现 | 复现步骤 |
|---|---|---|---|
| 1. 加载中 | `/schema` 或 `/health` 未返回 | 表单区骨架占位；「预测」与「批量提交」禁用；状态条「正在加载表单…」 | DevTools Network 限速 Slow 3G 后刷新 |
| 2. 空 | 加载完成、尚未提交 | 右栏「填写左侧字段后提交，结果会显示在这里」；批量区「尚未提交批量请求」；提交按钮可用 | 正常打开页面 |
| 3. 出错 | 任一请求返回 4xx/5xx，或 `/health` 为 503 | 顶部 `role="alert"` 横幅：`code` + `message`；422 时对应控件加 `aria-invalid="true"` + 红框 + 字段名，焦点移到第一个出错控件；`/health` 503 时整页进入错误态并给「重试」 | 清空「地区」直接提交（空串不在 `allowed` 内）→ 422 |
| 4. 服务连不上 | `fetch` 抛 `TypeError`（断网/进程已停/跨域失败） | 横幅「无法连接服务：<浏览器错误摘要>」+「重试」；保留已填内容；提交按钮禁用 | 先填好表单，停掉 `boss serve`，再点「预测」 |

补充：

- 「预测中…」是状态 3/4 之外的临时子态：按钮文案换为「预测中…」并禁用，返回后恢复；不得把旧结果留在右栏冒充新结果。
- 重试只重拉 `/health` + `/schema`（不自动重发上次预测，避免重复计费/误操作）；成功后退回状态 2，表单内容保留。
- 批量区的本地校验（JSON 解析失败、条数 > `batch_limit`）按状态 3 处理，错误码用本地 `invalid_json` / `batch_too_large`，不静默截断条数。

## 结果展示口径

- 预测月薪：整数展示 + 千分位 + 「元/月」（单位由 `/schema.target.unit` 的 `cny_per_month` 映射为「元/月」；未知单位原样显示）；**服务端返回的浮点不取整，只在展示层格式化**。
- 解释：`expected_value` 显示为「基准值」；`contributions` 按 `|value|` 降序取前 5，条形宽度按当前最大 `|value|` 归一；`value > 0` 标「推高」（绿），`< 0` 标「拉低」（红），数值带符号 + 「元/月」；用 `readable` 而不是英文列名。
- 脚注固定文案：「解释为模型内部分摊（SHAP），单位为元/月，不代表因果关系。」（对应 [design.md](../design.md) §6 第 6 条与 M6 的局限说明）。
- 批量结果表格列：`序号` / `预测月薪（元/月）` / `决策规则`；不含解释，并在表下提示「需要逐条解释请用单条表单」。

## 只做

1. `index.html` / `app.js` / `styles.css` 三个静态文件，ES2020，无构建链、无第三方 CDN；
2. 由 `/schema` 生成单条表单与批量条数提示；
3. 单条预测 + 解释展示；批量预测 + 表格；
4. 四态 + 两种本地校验错误；
5. 顶部状态条展示 `/health` 的 champion 与连接状态。

## 不做

- 不引 React/Vue/Tailwind/图表库，不写编译步骤；页面必须能被 FastAPI `StaticFiles` 直接托管；
- 不重算特征、不在前端做单位换算以外的数据加工（特征工程只在 `features.build`）；
- 不在 JS 里维护字段清单/枚举/上限——全部读 `/schema`；
- 不做登录、权限、多页路由、历史记录持久化（`localStorage` 也不写）；
- 不做预测结果的自动刷新或轮询；
- 不把错误吞成 `alert("失败")`：必须展示 `code` + `message`（+ `field`）。

## 完成标准与验收命令

| 验收点 | 命令 / 操作 | 预期 |
|---|---|---|
| 静态托管 | `uv run boss serve` 后 `curl.exe -I http://127.0.0.1:8000/` | 200，`content-type: text/html` |
| 控件来源 | 改 `features.yaml` 里 `职位` 的 `label` 为「岗位名称」，刷新页面 | 标签随之变化；`app.js` 无需改动 |
| 字段一致 | 浏览器控制台运行 `document.querySelectorAll("[data-field]").length` 与 `/schema.fields.length` | 两个数字相等 |
| 单条正常 | 选一个合法组合提交 | 右栏显示预测值 + 基准值 + ≤5 条贡献；数值格式带千分位 |
| 422 高亮 | 不选「地区」直接提交 | 状态 3：`code=validation_error`、`field=地区`；该下拉框红框且 `aria-invalid=true`；焦点落在它上面 |
| 批量本地校验 | 文本域填 `[1,2` 或超过 `batch_limit` 条 | 不发起请求；错误横幅分别显示 `invalid_json` / `batch_too_large` 与条数上限 |
| 批量正常 | 粘贴 3 条合法对象提交 | 表格 3 行，列含序号/预测/决策 |
| 服务连不上 | 填表 → 停服务 → 提交 → 重启 → 点「重试」 | 先进入状态 4 且输入保留；重试后回到状态 2，输入仍在 |
| 503 | 用无模型包的测试 app 打开页面 | `/health` 503 → 状态 3，横幅显示 `bundle_unavailable` 与「重试」 |
| 四态截图 | 按上表复现并截图 | `docs/screenshots/web-loading.png`、`web-empty.png`、`web-error.png`、`web-offline.png` 四张，命名固定，进 Git |
| 控制台干净 | 走完四态 | 无未捕获异常、无 404 资源 |

## 错误契约（前端）

| 来源 | 页面处理 |
|---|---|
| `{code, message, field?}` 4xx/5xx | 状态 3；`field` 存在时高亮控件并聚焦；`items[i].字段` 形式在批量区定位到第 `i` 条并展示路径 |
| `code=bundle_unavailable`（503） | 状态 3 + 「重试」；不展示旧预测 |
| `fetch` 抛错（无响应） | 状态 4；不把网络错误伪装成业务错误 |
| 批量本地解析失败 | `invalid_json`，展示出错位置（行/字符索引） |
| 批量条数超限 | `batch_too_large`，展示实际条数与 `batch_limit`（值来自 `/schema`） |

## 已知依赖与握手

| 依赖 | 内容 | 谁先谁后 |
|---|---|---|
| D：服务接口 | `/schema` 必须给 `fields[].{name,label,widget,allowed,required,help}`、`batch_limit`、`target.unit`；`/predict` 返回 `prediction` / `decision` / `explanation`；错误体统一（见 [serve.md](serve.md)） | 本组内部，先接口后页面 |
| D：静态挂载 | FastAPI 先注册 API 路由，再把 `services/web` 挂 `/`（`html=True`），`/predict` 等不被静态文件遮住 | 本组内部 |
| 截图 | 四态截图由手测产生，放 `docs/screenshots/`，提交进 Git 作为证据 | 实现后 |
| 不需要的依赖 | 不新增前端依赖，因此不涉及 `pyproject.toml`（C 的文件） | — |
