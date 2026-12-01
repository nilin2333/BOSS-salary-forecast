"""A：特征构建（任务 M4，契约：训练与推理共用同一个 build_features）。

设计约束：
- 只做无状态的行级派生（职位类型、关键词 flag、计数、分类透传），不在这里学习词表；
  学习型的编码（OneHotEncoder 等）由 B 放进 Pipeline，随模型包保存，推理时复用；
- 模型列名与顺序只来自 ``configs/features.yaml`` 的 ``model_features``（经 FeaturesContract 读取），
  代码里不维护第二份清单；下游 features/names.py 负责映射可读名；
- 输出中不得出现任何薪资派生列（断言兜底）。
"""

from __future__ import annotations

import pandas as pd

from boss.data.schema import SchemaError, assert_no_banned_features
from boss.features.contract import load_features_contract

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

#: 模型输入列名与顺序：唯一来源是 configs/features.yaml 的 model_features
MODEL_COLUMNS: tuple[str, ...] = tuple(load_features_contract().model_names)

#: 职位类型枚举；归类规则见 ``_TITLE_KEYWORDS``，无命中记「其他」
TITLE_TYPES: tuple[str, ...] = (
    "后端",
    "前端",
    "算法",
    "测试",
    "运维",
    "数据",
    "产品",
    "设计",
    "其他",
)

#: 顺序即优先级：先匹配到的类型生效（「测试开发」归测试而不是后端）
_TITLE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "算法",
        (
            "算法",
            "机器学习",
            "深度学习",
            "数据挖掘",
            "人工智能",
            "图像",
            "视觉",
            "nlp",
            "推荐",
            "搜索",
        ),
    ),
    ("测试", ("测试", "质量保障", "qa工程师")),
    (
        "前端",
        (
            "前端",
            "web前端",
            "react",
            "vue",
            "小程序",
            "android",
            "安卓",
            "ios",
            "客户端",
            "移动端",
            "flutter",
            "h5",
        ),
    ),
    ("运维", ("运维", "devops", "sre", "实施", "技术支持", "网络工程")),
    ("数据", ("数据", "etl", "数仓", "大数据", "bi工程师")),
    ("产品", ("产品",)),
    ("设计", ("设计", "ui", "ux")),
    (
        "后端",
        (
            "后端",
            "服务端",
            "java",
            "python",
            "golang",
            "c++",
            "php",
            "node",
            ".net",
            "架构",
            "开发工程师",
            "研发工程师",
        ),
    ),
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


def _title_type(series: pd.Series) -> pd.Series:
    """按职位关键词归类为 ``TITLE_TYPES``；无命中或缺失记「其他」。"""

    def classify(value: object) -> str:
        text = value.strip().lower() if isinstance(value, str) else ""
        if not text:
            return "其他"
        for label, keywords in _TITLE_KEYWORDS:
            if any(keyword in text for keyword in keywords):
                return label
        return "其他"

    return series.map(classify).astype("string")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """把清洗后的原始字段转成模型输入（无状态、可重复）。"""
    missing = [c for c in REQUIRED_SOURCE_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"build_features 缺少原始列 {missing}；实际列 {list(df.columns)}")

    title = _text(df["职位"])
    features = pd.DataFrame(index=df.index)

    features["title_type"] = _title_type(df["职位"])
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
