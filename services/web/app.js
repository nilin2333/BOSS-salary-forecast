"use strict";

// Day2 页面骨架：接口契约与 docs/specs/serve.md 一致。
// 真实模式直接请求 /schema /health /predict /predict/batch；
// 加 ?mock=1（或 error / offline / unavailable）时走 services/web/mock 下的静态夹具，
// 便于在服务端（Day3）完成前验证页面与四态。字段一律来自 schema，不在前端抄写。

const MOCK_MODE = new URLSearchParams(window.location.search).get("mock");
const UNIT_LABELS = { cny_per_month: "元/月" };
const numberFormat = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 0 });

const state = { schema: null, health: null, ready: false, busy: false };

const $ = (id) => document.getElementById(id);

const DEMO_VALUES = {
  职位: "Python后端开发工程师",
  地区: "杭州",
  公司类型: "互联网",
  公司规模: "1000-9999",
  工作经验: "3-5年",
  学历要求: "本科",
  技能要求: "Python, Go, MySQL, Redis",
  福利: "五险一金, 年终奖, 带薪年假",
};

document.addEventListener("DOMContentLoaded", () => {
  bindEvents();
  init();
});

function bindEvents() {
  $("predict-form").addEventListener("submit", handleSubmit);
  $("predict-form").addEventListener("reset", () => {
    window.setTimeout(() => {
      clearBanner();
      clearInvalidAll();
      clearResult("填写左侧字段后提交，结果会显示在这里。");
    }, 0);
  });
  $("fill-demo-btn").addEventListener("click", fillDemo);
  $("retry-btn").addEventListener("click", handleRetry);
  $("batch-submit").addEventListener("click", handleBatchSubmit);
  $("batch-clear").addEventListener("click", () => {
    $("batch-input").value = "";
    $("batch-result").hidden = true;
    $("batch-empty").hidden = false;
    clearBanner();
  });
}

async function init(savedValues = null) {
  setStatus("loading", "正在加载表单…");
  clearBanner();
  clearInvalidAll();
  clearResult("填写左侧字段后提交，结果会显示在这里。");
  setControlsEnabled(false);
  $("retry-btn").hidden = true;

  try {
    const [schema, health] = await Promise.all([apiGet("/schema"), apiGet("/health")]);
    applySchema(schema, health);
    if (savedValues) restoreValues(savedValues);
    state.ready = true;
    setControlsEnabled(true);
    setStatus("ok", readyStatusText());
  } catch (error) {
    state.ready = false;
    if (isNetworkError(error)) {
      setOfflineState(error);
    } else {
      showRequestError(error);
    }
  }
}

function applySchema(schema, health) {
  state.schema = schema;
  state.health = health;
  renderFields(Array.isArray(schema.fields) ? schema.fields : []);
  $("batch-limit").textContent =
    typeof schema.batch_limit === "number" ? String(schema.batch_limit) : "—";
}

function renderFields(fields) {
  const container = $("fields");
  container.textContent = "";
  fields.forEach((field, index) => {
    const wrapper = document.createElement("div");
    wrapper.className = "field";

    const label = document.createElement("label");
    label.htmlFor = `field-${index}`;
    label.textContent = field.label || field.name;
    if (field.required) {
      const star = document.createElement("span");
      star.className = "required";
      star.textContent = " *";
      label.appendChild(star);
    }

    const control = createControl(field);
    control.id = `field-${index}`;
    control.name = field.name;
    control.dataset.field = field.name;
    control.dataset.label = field.label || field.name;
    if (field.help) {
      control.title = field.help;
    }
    control.addEventListener("input", () => clearInvalid(control));
    control.addEventListener("change", () => clearInvalid(control));

    wrapper.append(label, control);
    container.appendChild(wrapper);
  });
}

function createControl(field) {
  if (field.widget === "select" && Array.isArray(field.allowed)) {
    const select = document.createElement("select");
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = "请选择";
    select.appendChild(placeholder);
    for (const value of field.allowed) {
      const option = document.createElement("option");
      option.value = String(value);
      option.textContent = String(value);
      select.appendChild(option);
    }
    return select;
  }
  const input = document.createElement("input");
  input.type = "text";
  input.autocomplete = "off";
  input.placeholder = `请输入${field.label || field.name}`;
  return input;
}

function collectValues() {
  const payload = {};
  document.querySelectorAll("[data-field]").forEach((control) => {
    payload[control.dataset.field] = control.value;
  });
  return payload;
}

function restoreValues(values) {
  document.querySelectorAll("[data-field]").forEach((control) => {
    const saved = values[control.dataset.field];
    if (typeof saved !== "string") {
      return;
    }
    if (control.tagName === "SELECT") {
      const exists = Array.from(control.options).some((option) => option.value === saved);
      control.value = exists ? saved : "";
    } else {
      control.value = saved;
    }
  });
}

function fillDemo() {
  document.querySelectorAll("[data-field]").forEach((control) => {
    const demo = DEMO_VALUES[control.dataset.field];
    if (control.tagName === "SELECT") {
      const exists = Array.from(control.options).some((option) => option.value === demo);
      control.value = exists ? demo : control.options.length > 1 ? control.options[1].value : "";
    } else {
      control.value = demo ?? `示例${control.dataset.label || "值"}`;
    }
    clearInvalid(control);
  });
}

async function handleSubmit(event) {
  event.preventDefault();
  if (!state.ready || state.busy) {
    return;
  }
  clearBanner();
  clearInvalidAll();
  setBusy(true);
  try {
    const data = await apiPost("/predict", collectValues());
    renderPrediction(data);
    setStatus("ok", readyStatusText());
  } catch (error) {
    handleRequestError(error);
  } finally {
    setBusy(false);
  }
}

async function handleBatchSubmit() {
  if (!state.ready || state.busy) {
    return;
  }
  clearBanner();
  let items;
  try {
    items = JSON.parse($("batch-input").value);
  } catch (error) {
    showLocalError("invalid_json", `JSON 解析失败：${error.message}`);
    return;
  }
  if (!Array.isArray(items) || items.length === 0) {
    showLocalError("invalid_json", "需要一个非空的 JSON 数组，每个元素是一条岗位对象。");
    return;
  }
  const limit = state.schema && state.schema.batch_limit;
  if (typeof limit === "number" && items.length > limit) {
    showLocalError("batch_too_large", `批量条数 ${items.length} 超过上限 ${limit}。`);
    return;
  }

  setBusy(true);
  try {
    const data = await apiPost("/predict/batch", { items });
    renderBatchResult(data);
    setStatus("ok", readyStatusText());
  } catch (error) {
    handleRequestError(error);
  } finally {
    setBusy(false);
  }
}

function renderPrediction(data) {
  const prediction = data.prediction || {};
  const explanation = data.explanation || {};

  $("prediction-value").textContent = formatNumber(prediction.value);
  $("prediction-unit").textContent = unitLabel(prediction.unit);
  $("prediction-target").textContent = prediction.target ? `目标：${prediction.target}` : "";
  $("expected-value").textContent =
    `${formatNumber(explanation.expected_value)} ${unitLabel(explanation.unit || prediction.unit)}`;

  renderContributions(Array.isArray(explanation.contributions) ? explanation.contributions : []);
  $("result-empty").hidden = true;
  $("result-body").hidden = false;
}

function renderContributions(contributions) {
  const container = $("contributions");
  container.textContent = "";
  const top = contributions
    .slice()
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 5);
  const maxAbs = Math.max(...top.map((item) => Math.abs(item.value)), 1);

  for (const item of top) {
    const positive = item.value >= 0;
    const row = document.createElement("div");
    row.className = "contribution";

    const head = document.createElement("div");
    head.className = "contribution-head";
    const name = document.createElement("span");
    name.className = "contribution-name";
    name.textContent = item.readable || item.feature;
    const value = document.createElement("span");
    value.className = `contribution-value ${positive ? "positive" : "negative"}`;
    const signed = `${positive ? "+" : ""}${formatNumber(item.value)} ${UNIT_LABELS.cny_per_month}`;
    value.textContent = `${signed} · ${positive ? "推高" : "拉低"}`;
    head.append(name, value);

    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("div");
    fill.className = `bar-fill ${positive ? "positive" : "negative"}`;
    fill.style.width = `${((Math.abs(item.value) / maxAbs) * 100).toFixed(1)}%`;
    bar.appendChild(fill);

    row.append(head, bar);
    container.appendChild(row);
  }
}

function renderBatchResult(data) {
  const tbody = $("batch-tbody");
  tbody.textContent = "";
  for (const item of data.items || []) {
    const row = document.createElement("tr");
    const index = document.createElement("td");
    index.textContent = String(item.index);
    const value = document.createElement("td");
    value.textContent = formatNumber(item.prediction && item.prediction.value);
    const unit = document.createElement("td");
    unit.textContent = unitLabel(item.prediction && item.prediction.unit);
    const decision = document.createElement("td");
    decision.textContent = (item.decision && item.decision.rule) || "—";
    row.append(index, value, unit, decision);
    tbody.appendChild(row);
  }
  $("batch-empty").hidden = true;
  $("batch-result").hidden = false;
}

function handleRequestError(error) {
  if (isNetworkError(error)) {
    setOfflineState(error);
    return;
  }
  showRequestError(error);
  clearResult("本次请求失败，未产生新结果。");
  if (error.field) {
    const control = findControl(error.field);
    if (control) {
      markInvalid(control);
      control.focus();
    }
  }
}

function showRequestError(error) {
  setStatus("error", "请求失败");
  setBanner("error", error.code, error.message || "请求失败");
  if (error.status === 503) {
    $("retry-btn").hidden = false;
  }
}

function showLocalError(code, message) {
  setBanner("error", code, message);
}

function setOfflineState(error) {
  setStatus("offline", "无法连接服务");
  setBanner(
    "offline",
    "offline",
    `${(error && error.message) || "请求没有响应"}。请确认 boss serve 已启动，然后点「重试」。`,
  );
  $("retry-btn").hidden = false;
  setControlsEnabled(false);
  clearResult("服务恢复后点「重试」，已填写的内容会保留。");
}

async function handleRetry() {
  const saved = collectValues();
  await init(saved);
}

function setBusy(busy) {
  state.busy = busy;
  $("submit-btn").textContent = busy ? "预测中…" : "预测";
  $("batch-submit").textContent = busy ? "处理中…" : "批量预测";
  setControlsEnabled(!busy);
}

function setControlsEnabled(enabled) {
  const effective = enabled && state.ready;
  $("submit-btn").disabled = !effective;
  $("fill-demo-btn").disabled = !effective;
  $("batch-submit").disabled = !effective;
}

function setStatus(kind, text) {
  $("status-dot").className = `dot ${kind}`;
  $("status-text").textContent = text;
}

function setBanner(kind, code, message) {
  const banner = $("banner");
  banner.hidden = false;
  banner.className = `banner ${kind}`;
  banner.textContent = "";
  const codeElement = document.createElement("strong");
  codeElement.textContent = `[${code}]`;
  const messageElement = document.createElement("span");
  messageElement.textContent = message;
  banner.append(codeElement, messageElement);
}

function clearBanner() {
  const banner = $("banner");
  banner.hidden = true;
  banner.className = "banner";
  banner.textContent = "";
}

function clearResult(message) {
  $("result-body").hidden = true;
  $("result-empty").hidden = false;
  $("result-empty").textContent = message;
}

function findControl(fieldPath) {
  if (!fieldPath) {
    return null;
  }
  const normalized = String(fieldPath).replace(/\[(\d+)\]/g, ".$1");
  const segments = normalized.split(".");
  const fieldName = segments[segments.length - 1];
  return document.querySelector(`[data-field="${fieldName}"]`);
}

function markInvalid(control) {
  control.classList.add("invalid");
  control.setAttribute("aria-invalid", "true");
}

function clearInvalid(control) {
  control.classList.remove("invalid");
  control.removeAttribute("aria-invalid");
}

function clearInvalidAll() {
  document.querySelectorAll("[data-field]").forEach(clearInvalid);
}

function formatNumber(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "—";
  }
  return numberFormat.format(Math.round(value));
}

function unitLabel(unit) {
  if (!unit) {
    return "";
  }
  return UNIT_LABELS[unit] || unit;
}

function readyStatusText() {
  const champion = state.health && state.health.champion;
  return `${isMock() ? "mock 数据 · " : ""}已加载 · champion ${champion || "未知"}`;
}

// ---------------------------------------------------------------------------
// HTTP 适配层：真实模式走接口；mock 模式读静态夹具，接口形状与 serve.md 一致。
// ---------------------------------------------------------------------------

function isMock() {
  return MOCK_MODE !== null;
}

async function apiGet(path) {
  if (isMock()) {
    return mockGet(path);
  }
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  if (!response.ok) {
    throw await readError(response);
  }
  return response.json();
}

async function apiPost(path, body) {
  if (isMock()) {
    return mockPost(path, body);
  }
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    throw await readError(response);
  }
  return response.json();
}

async function mockGet(path) {
  await delay(200);
  if (path === "/schema") {
    return fetchJson("./mock/schema.json");
  }
  if (path === "/health") {
    if (MOCK_MODE === "unavailable") {
      throw { status: 503, code: "bundle_unavailable", message: "模型包未加载（mock）" };
    }
    return fetchJson("./mock/health.json");
  }
  throw { status: 404, code: "not_found", message: `mock 未配置 GET ${path}` };
}

async function mockPost(path, body) {
  await delay(350);
  if (MOCK_MODE === "offline") {
    throw new TypeError("Failed to fetch（mock offline）");
  }
  if (MOCK_MODE === "error") {
    throw await mockError("./mock/error-422.json");
  }
  if (path === "/predict") {
    return fetchJson("./mock/prediction.json");
  }
  if (path === "/predict/batch") {
    const base = await fetchJson("./mock/prediction.json");
    const items = (body.items || []).map((_, index) => ({
      index,
      prediction: {
        target: base.prediction.target,
        value: base.prediction.value + index * 137.5,
        unit: base.prediction.unit,
      },
      decision: base.decision,
    }));
    return { model: base.model, count: items.length, items };
  }
  throw { status: 404, code: "not_found", message: `mock 未配置 POST ${path}` };
}

async function mockError(path) {
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  const body = await response.json();
  return {
    status: body.status || 422,
    code: body.code || "validation_error",
    message: body.message || "校验失败",
    field: body.field || null,
  };
}

async function fetchJson(path) {
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  if (!response.ok) {
    throw await readError(response);
  }
  return response.json();
}

async function readError(response) {
  let body = {};
  try {
    body = await response.json();
  } catch (error) {
    body = {};
  }
  return {
    status: response.status,
    code: body.code || `http_${response.status}`,
    message: body.message || `请求失败（HTTP ${response.status}）`,
    field: body.field || null,
  };
}

function isNetworkError(error) {
  return error instanceof TypeError || Boolean(error && error.network);
}

function delay(milliseconds) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, milliseconds);
  });
}
