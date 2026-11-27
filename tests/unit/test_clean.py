"""A：清洗规则与标签口径单测（合成数据，不读真实 data/）。"""

import pandas as pd
import pytest

from boss.data.clean import (
    clean_jobs,
    dedupe_jobs,
    normalize_education,
    normalize_experience,
    parse_monthly_salary,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("15-25K", 20000.0),
        ("15-25K·13薪", 20000.0),
        ("8千-1.2万", 10000.0),
        ("100-200元/天", 150 * 21.75),
        ("10-20元/时", 15 * 21.75 * 8),
    ],
)
def test_parse_monthly_salary(text: str, expected: float) -> None:
    assert parse_monthly_salary(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["面议", "", None, "薪资面议"])
def test_parse_monthly_salary_unparsed(text: object) -> None:
    assert pd.isna(parse_monthly_salary(text))


def test_normalize_education() -> None:
    assert normalize_education("3个月") == "未知"
    assert normalize_education("本科") == "本科"
    assert normalize_education("初中及以下") == "初中及以下"
    assert normalize_education(None) == "未知"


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
    deduped = dedupe_jobs(_raw_frame(), entity_keys=["公司名称", "职位", "地区"])
    assert len(deduped) == 5


def test_clean_jobs_rules_and_label() -> None:
    cleaned, report = clean_jobs(_raw_frame(), salary_threshold_cny=15000)

    # R2 去重删 1 行，R3 删 1 行
    assert len(cleaned) == 4
    # 标签：A=20K 正例，B=9K 负例，D≈3.26K 负例，E=15.5K 正例
    labels = dict(zip(cleaned["公司名称"], cleaned["high_salary"], strict=True))
    assert labels == {"A公司": 1, "B公司": 0, "D公司": 0, "E公司": 1}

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
    assert rules["R3"].affected_rows == 1
    assert rules["R5"].affected_rows == 1
    assert rules["R6"].affected_rows == 1


def test_clean_jobs_threshold_boundary() -> None:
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
    cleaned, _ = clean_jobs(frame, salary_threshold_cny=15000)
    assert cleaned["high_salary"].tolist() == [1, 0]
