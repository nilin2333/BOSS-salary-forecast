"""A：数据清洗与目标构造（任务 M4，口径见 docs/design.md 3.1 / 3.2）。

设计原则：
- 每条规则编号 R1–R9，记录影响行数，供清洗日志与 manifest 使用；
- 折算参数由调用方从 configs/base.yaml 传入，本模块不写死口径数字；
- 清洗后的数据里只保留目标列（月薪区间最高值）作为回归目标，不保留任何薪资原始文本列，
  降低下游误用风险。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import pandas as pd

# 薪资文本：数字 + 可选单位（万/K/千）。区间取最高值，忽略「·13薪」。
_NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(万|[kK]|千)?")
_EXP_DAYS_PER_WEEK = re.compile(r"\d+天/周")
_EDU_MONTHS = re.compile(r"\d+个月")

_ALLOWED_EDUCATION = {
    "初中及以下",
    "高中",
    "中专/中技",
    "大专",
    "本科",
    "硕士",
    "博士",
    "学历不限",
    "未知",
}
_ALLOWED_EXPERIENCE = {"1-3年", "3-5年", "5-10年", "10年以上", "经验不限", "未知"}

# 清洗后仍保留的原始列（薪资列全部删除）
KEPT_COLUMNS: tuple[str, ...] = (
    "职位",
    "地区",
    "公司名称",
    "公司类型",
    "公司规模",
    "福利",
    "工作经验",
    "学历要求",
    "技能要求",
    "区",
    "域",
    "source_sheet",
)
SALARY_DERIVED_COLUMNS: tuple[str, ...] = (
    "薪酬",
    "薪水",
    "最低",
    "最高",
    "平均",
    "最低薪水",
    "最高薪水",
    "结转_1",
    "结转_2",
)


@dataclass(frozen=True)
class CleanRule:
    """一条清洗规则的应用结果。"""

    rule_id: str
    description: str
    action: str
    affected_rows: int
    detail: str

    @property
    def log_line(self) -> str:
        return (
            f"[{self.rule_id}] {self.description}｜{self.action}｜"
            f"影响 {self.affected_rows} 行：{self.detail}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "description": self.description,
            "action": self.action,
            "affected_rows": self.affected_rows,
            "detail": self.detail,
            "log_line": self.log_line,
        }


@dataclass
class CleanReport:
    """清洗报告：按规则顺序追加，可写出 JSON 或逐行打印。"""

    rules: list[CleanRule] = field(default_factory=list)

    def add(
        self,
        rule_id: str,
        description: str,
        action: str,
        affected_rows: int,
        detail: str = "",
    ) -> None:
        self.rules.append(CleanRule(rule_id, description, action, int(affected_rows), detail))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rules": [r.to_dict() for r in self.rules],
            "total_input_rows": self.rules[0].affected_rows if self.rules else 0,
        }

    def log_lines(self) -> list[str]:
        return [r.log_line for r in self.rules]


def _unit_multiplier(unit: str) -> float | None:
    if unit == "万":
        return 10000.0
    if unit in ("K", "k", "千"):
        return 1000.0
    return None


def parse_monthly_salary_max(
    text: object,
    *,
    annual_months: int,
    workdays_per_month: float,
    hours_per_day: float,
) -> float:
    """把薪资文本解析为「月薪区间最高值」（元/月）。

    规则（design.md 3.2 / ADR 0004）：
    - 区间取**上限**（15-25K → 25K），单值取该值本身；
    - 「·13薪」等年终奖不折算进月薪；
    - 单位：K/千 = 1000，万 = 10000；
    - 周期：年薪 ÷ annual_months，日薪 × workdays_per_month，时薪 × 工作日 × hours_per_day。
    解析失败返回 NaN。三个折算参数必须由调用方从 base.yaml 传入，本函数不设默认值。
    """
    if not isinstance(text, str):
        return float("nan")
    raw = text.strip()
    if not raw:
        return float("nan")

    base = raw.split("·")[0]  # 去掉「·13薪」
    pairs = _NUM_UNIT.findall(base)
    if not pairs:
        return float("nan")

    global_mult: float | None = None
    if "万" in base:
        global_mult = 10000.0
    elif any(u in base for u in ("K", "k", "千")):
        global_mult = 1000.0
    if global_mult is None:
        global_mult = 1.0

    values: list[float] = []
    for number, unit in pairs[:2]:
        values.append(float(number) * (_unit_multiplier(unit) or global_mult))
    upper = max(values)

    if "年" in base:
        return upper / annual_months
    if "天" in base or "日" in base:
        return upper * workdays_per_month
    if "时" in base:
        return upper * workdays_per_month * hours_per_day
    return upper


def normalize_experience(value: object) -> str:
    """把「工作经验」归一到 7 个经验段 + 未知（design.md 3.3、features.yaml）。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "未知"
    text = str(value).strip()
    if not text:
        return "未知"
    if _EXP_DAYS_PER_WEEK.fullmatch(text):
        return "实习"
    if text in ("在校/应届", "应届生", "1年以内"):
        return "应届/1年内"
    if text in _ALLOWED_EXPERIENCE:
        return text
    return "未知"


def normalize_education(value: object) -> str:
    """把「学历要求」归一；「N个月」是采集串列，归为未知（design.md R5）。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "未知"
    text = str(value).strip()
    if not text:
        return "未知"
    if _EDU_MONTHS.fullmatch(text):
        return "未知"
    return text if text in _ALLOWED_EDUCATION else "未知"


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"清洗所需列缺失：{missing}；实际列：{list(df.columns)}")


def dedupe_jobs(
    df: pd.DataFrame,
    *,
    entity_keys: Sequence[str],
    keep: str,
) -> pd.DataFrame:
    """按实体键去重（R2）。数据无时间字段，keep 只能是 first/last。"""
    if keep not in ("first", "last"):
        raise ValueError(f"clean.dedup_keep 只支持 first/last，收到 {keep!r}")
    _require_columns(df, entity_keys)
    keep_literal = cast("Literal['first', 'last']", keep)
    return df.drop_duplicates(subset=list(entity_keys), keep=keep_literal)


def clean_jobs(
    df: pd.DataFrame,
    *,
    target_col: str,
    entity_keys: Sequence[str],
    dedup_keep: str,
    annual_months: int,
    workdays_per_month: float,
    hours_per_day: float,
    valid_min_cny: float | None = None,
    valid_max_cny: float | None = None,
) -> tuple[pd.DataFrame, CleanReport]:
    """按 R1–R9 清洗并构造回归目标（列名由 ``target_col`` 指定，通常为月薪区间最高值）。

    输入：多个 sheet concat 后的原始表（可选 source_sheet 列）。
    输出：清洗后 DataFrame（含回归目标）+ 清洗报告。
    给出 ``valid_min_cny`` / ``valid_max_cny`` 时，R4 一并删除目标区间外的样本。
    """
    report = CleanReport()
    work = df.copy()
    raw_rows = len(work)

    # R1：合并三个 sheet（调用方 concat，这里只记录）
    sheets = (
        sorted(work["source_sheet"].dropna().unique().tolist()) if "source_sheet" in work else []
    )
    report.add("R1", "合并 sheet", "保留", raw_rows, f"sheets={sheets}")

    # R2：实体去重
    work = dedupe_jobs(work, entity_keys=entity_keys, keep=dedup_keep)
    report.add(
        "R2",
        f"按实体键去重 {list(entity_keys)}",
        f"删除后保留{'首条' if dedup_keep == 'first' else '末条'}",
        raw_rows - len(work),
        f"剩余 {len(work)} 行",
    )

    # R3：薪资区间自相矛盾（最高 < 最低）
    dropped_r3 = 0
    if {"最低", "最高"}.issubset(work.columns):
        low = pd.to_numeric(work["最低"], errors="coerce")
        high = pd.to_numeric(work["最高"], errors="coerce")
        bad = high.notna() & low.notna() & (high < low)
        dropped_r3 = int(bad.sum())
        work = work.loc[~bad].copy()
    report.add("R3", "删除「最高 < 最低」的坏行", "删除", dropped_r3, f"剩余 {len(work)} 行")

    # R4：薪资文本 → 月薪区间最高值；解析失败或越界即删除（目标不可得/不可信）
    if "薪酬" not in work.columns:
        raise KeyError("缺少「薪酬」列，无法构造目标")
    work[target_col] = work["薪酬"].map(
        lambda t: parse_monthly_salary_max(
            t,
            annual_months=annual_months,
            workdays_per_month=workdays_per_month,
            hours_per_day=hours_per_day,
        )
    )
    unparsed = work[target_col].isna() | (work[target_col] <= 0)
    if valid_min_cny is not None:
        unparsed = unparsed | (work[target_col] < float(valid_min_cny))
    if valid_max_cny is not None:
        unparsed = unparsed | (work[target_col] > float(valid_max_cny))
    dropped_r4 = int(unparsed.sum())
    work = work.loc[~unparsed].copy()
    report.add(
        "R4",
        "薪资文本解析为月薪区间最高值",
        "解析失败或超出合法区间删除",
        dropped_r4,
        f"剩余 {len(work)} 行",
    )

    # R5：学历列被填成「N个月」→ 未知
    if "学历要求" in work.columns:
        before = work["学历要求"].astype("string")
        normalized = before.map(normalize_education)
        changed_r5 = int((before.fillna("") != normalized.fillna("")).sum())
        work["学历要求"] = normalized
    else:
        changed_r5 = 0
    report.add("R5", "学历要求「N个月」归一为未知", "改值不删行", changed_r5, "采集串列修复")

    # R6：经验段归一（「N天/周」→ 实习，应届/1年以内 → 应届/1年内）
    if "工作经验" in work.columns:
        before = work["工作经验"].astype("string")
        normalized = before.map(normalize_experience)
        days_rows = int(before.fillna("").str.fullmatch(r"\d+天/周").sum())
        fresh_rows = int(before.isin(["在校/应届", "应届生", "1年以内"]).sum())
        changed_r6 = int((before.fillna("").str.strip() != normalized.fillna("")).sum())
        work["工作经验"] = normalized
    else:
        days_rows = fresh_rows = changed_r6 = 0
    report.add(
        "R6",
        "经验段归一",
        "改值不删行",
        changed_r6,
        f"天/周→实习 {days_rows} 行；应届/1年以内归并 {fresh_rows} 行",
    )

    # R7：福利缺失只记录，不删样本（该列不参与建模）
    missing_benefits = int(work["福利"].isna().sum()) if "福利" in work.columns else 0
    miss_rate = missing_benefits / len(work) if len(work) else 0.0
    report.add(
        "R7",
        "福利缺失",
        "保留，不参与建模",
        missing_benefits,
        f"缺失率 {miss_rate:.2%}",
    )

    # R8：回归目标
    target = work[target_col].astype("float64")
    report.add(
        "R8",
        f"保留 {target_col} 作为回归目标（月薪区间最高值）",
        "新增/保留目标列",
        len(work),
        (
            f"均值 {target.mean():.0f} 元/月，中位数 {target.median():.0f} 元/月"
            if len(work)
            else "空表"
        ),
    )

    # R9：删除薪资原始列（标签已生成，原始列留在数据里只会诱发泄漏）
    dropped_cols = [c for c in SALARY_DERIVED_COLUMNS if c in work.columns]
    work = work.drop(columns=dropped_cols)
    report.add("R9", "删除薪资原始列", "删除列", len(work), f"删除列={dropped_cols}")

    # 文本列统一为 nullable string：原始 xlsx 里「域」等列混有数字，直接写 parquet 会类型冲突
    for col in KEPT_COLUMNS:
        if col in work.columns:
            work[col] = work[col].astype("string")

    keep_cols = [c for c in KEPT_COLUMNS if c in work.columns] + [target_col]
    work = work.loc[:, keep_cols].reset_index(drop=True)
    return work, report
