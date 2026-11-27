"""A：特征构建（任务 M4，契约：训练与推理共用同一个 build_features）。

设计约束：
- 只做无状态的行级派生（长度、关键词 flag、计数、分类透传），不在这里学习词表；
  学习型的编码（OneHotEncoder 等）由 B 放进 Pipeline，随模型包保存，推理时复用；
- 输出列名固定，下游 features/names.py 负责映射可读名；
- 输出中不得出现任何薪资派生列（断言兜底）。
"""

from __future__ import annotations

import pandas as pd

from boss.data.schema import SchemaError, assert_no_banned_features

REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "职位",
    "地区",
    "公司类型",
    "公司规模",
    "工作经验",
    "学历要求",
    "技能要求",
    "福利",
)

MODEL_COLUMNS: tuple[str, ...] = (
    "title_len",
    "is_senior",
    "is_architect",
    "is_intern",
    "is_urgent",
    "city",
    "company_type",
    "company_size",
    "experience",
    "education",
    "skill_count",
    "benefit_count",
)


def _text(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("")


def _count_items(series: pd.Series) -> pd.Series:
    """按中文逗号/英文逗号/空白切分计数；缺失或空串记 0。"""

    def count(value: object) -> int:
        if not isinstance(value, str):
            return 0
        text = value.replace("，", " ").replace(",", " ").strip()
        return len(text.split()) if text else 0

    return series.map(count).astype("int16")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """把清洗后的原始字段转成模型输入（无状态、可重复）。"""
    missing = [c for c in REQUIRED_SOURCE_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(
            f"build_features 缺少原始列 {missing}；实际列 {list(df.columns)}"
        )

    title = _text(df["职位"])
    features = pd.DataFrame(index=df.index)

    features["title_len"] = title.str.len().fillna(0).astype("int16")
    features["is_senior"] = title.str.contains("高级|资深", regex=True).astype("int8")
    features["is_architect"] = title.str.contains("架构", regex=False).astype("int8")
    features["is_intern"] = title.str.contains("实习", regex=False).astype("int8")
    features["is_urgent"] = title.str.contains("急招", regex=False).astype("int8")

    features["city"] = df["地区"].astype("string")
    features["company_type"] = df["公司类型"].astype("string")
    features["company_size"] = df["公司规模"].astype("string")
    features["experience"] = df["工作经验"].astype("string")
    features["education"] = df["学历要求"].astype("string")

    features["skill_count"] = _count_items(df["技能要求"])
    features["benefit_count"] = _count_items(df["福利"])

    features = features.loc[:, list(MODEL_COLUMNS)].reset_index(drop=True)
    assert_no_banned_features([str(c) for c in features.columns], [])
    return features
