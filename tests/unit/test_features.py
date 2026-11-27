"""A：build_features 单测（合成数据，不读真实 data/）。"""

import pandas as pd

from boss.features.build import MODEL_COLUMNS, build_features


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "职位": ["高级后端架构师", "实习测试工程师", "Java开发", "急招后端"],
            "地区": ["北京", "成都", "杭州", "上海"],
            "公司类型": ["互联网", "企业服务", "计算机软件", "互联网"],
            "公司规模": ["1000-9999", "20-99", "500-999", "10000以上"],
            "工作经验": ["5-10年", "实习", "1-3年", "3-5年"],
            "学历要求": ["本科", "未知", "大专", "本科"],
            "技能要求": ["Java MySQL Redis", "功能测试", None, "Java"],
            "福利": ["五险一金，年终奖，带薪年假", None, "五险一金", "股票，年终奖"],
        }
    )


def test_build_features_columns_and_length() -> None:
    features = build_features(_frame())
    assert tuple(features.columns) == MODEL_COLUMNS
    assert len(features) == 4


def test_title_flags() -> None:
    features = build_features(_frame())
    assert features.loc[0, "is_senior"] == 1
    assert features.loc[0, "is_architect"] == 1
    assert features.loc[1, "is_intern"] == 1
    assert features.loc[2, "is_senior"] == 0
    assert features.loc[3, "is_urgent"] == 1


def test_counts_handle_missing_and_separators() -> None:
    features = build_features(_frame())
    assert features["skill_count"].tolist() == [3, 1, 0, 1]
    assert features["benefit_count"].tolist() == [3, 0, 1, 2]


def test_categorical_passthrough() -> None:
    features = build_features(_frame())
    assert features["city"].tolist() == ["北京", "成都", "杭州", "上海"]
    assert features["experience"].tolist() == ["5-10年", "实习", "1-3年", "3-5年"]


def test_build_features_is_deterministic() -> None:
    assert build_features(_frame()).equals(build_features(_frame()))
