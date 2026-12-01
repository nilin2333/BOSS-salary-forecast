"""清洗规则与标签口径单测（合成数据，不读真实 data/）。"""

from typing import Any

import pandas as pd
import pytest

from boss.data.clean import (
    COMPANY_TYPE_CATEGORIES,
    CleanReport,
    clean_jobs,
    dedupe_jobs,
    normalize_company_type,
    normalize_education,
    normalize_experience,
    parse_monthly_salary_max,
)

ENTITY_KEYS = ["公司名称", "职位", "地区"]


def _parse(text: object) -> float:
    return parse_monthly_salary_max(
        text, annual_months=12, workdays_per_month=21.75, hours_per_day=8
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("15-25K", 25000.0),
        ("15-25K·13薪", 25000.0),
        # 年终奖不折算进月薪：单值 + 「·N薪」时限的月份数不能被当成薪资
        ("1.5万·13薪", 15000.0),
        ("8-10K·16薪", 10000.0),
        ("8千-1.2万", 12000.0),
        # 年薪要按 annual_months 折算回月薪
        ("18-25万/年", 250000.0 / 12),
        ("100-200元/天", 200 * 21.75),
        ("10-20元/时", 20 * 21.75 * 8),
    ],
)
def test_parse_monthly_salary(text: str, expected: float) -> None:
    assert _parse(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["面议", "", None, "薪资面议"])
def test_parse_monthly_salary_unparsed(text: object) -> None:
    assert pd.isna(_parse(text))


def test_parse_uses_configured_hours_per_day() -> None:
    assert parse_monthly_salary_max(
        "10-20元/时", annual_months=12, workdays_per_month=20, hours_per_day=10
    ) == pytest.approx(20 * 20 * 10)


def test_normalize_education() -> None:
    assert normalize_education("3个月") == "未知"
    assert normalize_education("本科") == "本科"
    assert normalize_education("初中及以下") == "初中及以下"
    assert normalize_education(None) == "未知"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("互联网金融", "金融"),
        ("银行", "金融"),
        ("计算机软件", "互联网/软件"),
        ("计算机硬件", "制造/硬件"),
        ("在线教育", "教育/科研"),
        ("医疗设备/器械", "医疗健康"),
        ("工程施工", "建筑/地产"),
        ("新能源", "能源/环保"),
        ("物流/仓储", "交通/物流"),
        ("广告/公关/会展", "文化传媒"),
        ("餐饮", "生活服务"),
        ("法律", "专业服务"),
        ("政府/公共事业", "政府/公共"),
        ("其他行业", "其他"),
        ("随便写的", "其他"),
        (None, "其他"),
    ],
)
def test_normalize_company_type(raw: object, expected: str) -> None:
    assert normalize_company_type(raw) == expected
    assert expected in COMPANY_TYPE_CATEGORIES


def test_company_type_categories_are_unique() -> None:
    assert len(COMPANY_TYPE_CATEGORIES) == len(set(COMPANY_TYPE_CATEGORIES))


def test_normalize_experience() -> None:
    assert normalize_experience("5天/周") == "实习"
    assert normalize_experience("在校/应届") == "应届/1年内"
    assert normalize_experience("应届生") == "应届/1年内"
    assert normalize_experience("3-5年") == "3-5年"
    assert normalize_experience("随便写的") == "未知"


def _raw_frame() -> pd.DataFrame:
    rows = [
        # 正常高薪
        [
            "A公司",
            "后端工程师",
            "北京",
            "15-25K",
            15,
            25,
            "3-5年",
            "本科",
            "五险一金",
            "Java MySQL",
            "后端开发",
        ],
        # 与上一行同实体（去重删除）
        [
            "A公司",
            "后端工程师",
            "北京",
            "15-25K",
            15,
            25,
            "3-5年",
            "本科",
            "五险一金",
            "Java MySQL",
            "后端开发",
        ],
        # 低薪
        [
            "B公司",
            "测试工程师",
            "上海",
            "8-10K",
            8,
            10,
            "1-3年",
            "大专",
            None,
            "功能测试",
            "测试工程师",
        ],
        # 最高 < 最低（R3 删除）
        [
            "C公司",
            "架构师",
            "杭州",
            "20-30K",
            30,
            20,
            "5-10年",
            "硕士",
            "股票",
            "架构",
            "后端开发",
        ],
        # 日薪 + 串列字段（R5/R6 归一，标签为 0）
        [
            "D公司",
            "实习测试",
            "成都",
            "100-200元/天",
            12,
            15,
            "5天/周",
            "3个月",
            None,
            "测试",
            "测试工程师",
        ],
        # 边界附近高薪
        [
            "E公司",
            "Java",
            "深圳",
            "15-16K",
            15,
            16,
            "3-5年",
            "本科",
            "年终奖",
            "Java",
            "Java",
        ],
    ]
    columns = [
        "公司名称",
        "职位",
        "地区",
        "薪酬",
        "最低",
        "最高",
        "工作经验",
        "学历要求",
        "福利",
        "技能要求",
        "source_sheet",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_dedupe_jobs_keeps_one_per_entity() -> None:
    deduped = dedupe_jobs(_raw_frame(), entity_keys=ENTITY_KEYS, keep="first")
    assert len(deduped) == 5


def _clean(frame: pd.DataFrame, **overrides: object) -> tuple[pd.DataFrame, CleanReport]:
    params: dict[str, Any] = {
        "target_col": "monthly_salary_max",
        "entity_keys": ENTITY_KEYS,
        "dedup_keep": "first",
        "annual_months": 12,
        "workdays_per_month": 21.75,
        "hours_per_day": 8,
    }
    params.update(overrides)
    return clean_jobs(frame, **params)


def test_clean_jobs_rules_and_label() -> None:
    cleaned, report = _clean(_raw_frame())

    # R2 去重删 1 行，R3 删 1 行
    assert len(cleaned) == 4
    # 连续目标（区间上限）：A=25K，B=10K，D=200×21.75，E=16K
    targets = dict(zip(cleaned["公司名称"], cleaned["monthly_salary_max"], strict=True))
    assert targets == pytest.approx(
        {"A公司": 25000.0, "B公司": 10000.0, "D公司": 200 * 21.75, "E公司": 16000.0}
    )

    # 输出含回归目标、不含二分类标签
    assert "monthly_salary_max" in cleaned.columns
    assert "high_salary" not in cleaned.columns

    # 薪资原始列必须被删掉，只留标签
    assert "薪酬" not in cleaned.columns
    assert "最高" not in cleaned.columns
    assert "平均" not in cleaned.columns

    # 串列字段被归一
    row_d = cleaned.loc[cleaned["公司名称"] == "D公司"].iloc[0]
    assert row_d["工作经验"] == "实习"
    assert row_d["学历要求"] == "未知"

    rule_ids = [rule.rule_id for rule in report.rules]
    assert {"R1", "R2", "R3", "R4", "R5", "R6", "R8", "R9"}.issubset(set(rule_ids))

    rules = {rule.rule_id: rule for rule in report.rules}
    assert rules["R2"].affected_rows == 1
    assert "保留首条" in rules["R2"].action
    assert rules["R3"].affected_rows == 1
    assert rules["R5"].affected_rows == 1
    assert rules["R6"].affected_rows == 1
    # R8：记录目标的均值与中位数（元/月；取各自区间上限）
    assert "均值 13838" in rules["R8"].detail
    assert "中位数 13000" in rules["R8"].detail


def test_clean_jobs_logs_last_kept_when_configured() -> None:
    _, report = _clean(_raw_frame(), dedup_keep="last")
    rules = {rule.rule_id: rule for rule in report.rules}
    assert "保留末条" in rules["R2"].action


def test_clean_jobs_rejects_unknown_dedup_keep() -> None:
    with pytest.raises(ValueError, match="first/last"):
        _clean(_raw_frame(), dedup_keep="newest")


def test_clean_jobs_target_is_continuous_range_max() -> None:
    frame = pd.DataFrame(
        {
            "公司名称": ["X", "Y"],
            "职位": ["后端", "后端"],
            "地区": ["北京", "北京"],
            "薪酬": ["15-15K", "14-14K"],
            "最低": [15, 14],
            "最高": [15, 14],
            "工作经验": ["3-5年", "3-5年"],
            "学历要求": ["本科", "本科"],
            "福利": ["无", "无"],
            "技能要求": ["Java", "Java"],
            "source_sheet": ["后端开发", "后端开发"],
        }
    )
    cleaned, _ = _clean(frame)
    # 连续目标：取区间上限，不再按阈值压成 0/1
    assert cleaned["monthly_salary_max"].tolist() == [15000.0, 14000.0]


def test_clean_jobs_drops_targets_outside_valid_range() -> None:
    cleaned, report = _clean(_raw_frame(), valid_min_cny=5000, valid_max_cny=18000)
    # A=25K 高于上限、D=4.35K 低于下限，均被 R4 删除；B/E 取区间上限 10K/16K
    assert cleaned["monthly_salary_max"].tolist() == pytest.approx([10000.0, 16000.0])
    rules = {rule.rule_id: rule for rule in report.rules}
    assert rules["R4"].affected_rows == 2
