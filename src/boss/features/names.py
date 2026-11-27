"""A：模型列 → 可读名（喂给 SHAP 解释、/schema 与页面）。

唯一真相是 features/build.py 的 MODEL_COLUMNS；本模块必须与它逐列对应，
tests/unit/test_names.py 会在缺列/多列时变红。
"""

from __future__ import annotations

from collections.abc import Iterable

READABLE_NAMES: dict[str, str] = {
    "title_len": "职位名称长度",
    "is_senior": "是否高级/资深岗",
    "is_architect": "是否架构岗",
    "is_intern": "是否实习岗",
    "is_urgent": "是否急招",
    "city": "城市",
    "company_type": "公司类型",
    "company_size": "公司规模",
    "experience": "工作经验",
    "education": "学历要求",
    "skill_count": "技能标签数量",
    "benefit_count": "福利项数量",
}


def readable_name(column: str) -> str:
    """取可读名；未登记的列直接报错，避免解释里出现英文列名却没人发现。"""
    try:
        return READABLE_NAMES[column]
    except KeyError as exc:
        raise KeyError(
            f"特征「{column}」未登记可读名；请同步 features/names.py 与 build.MODEL_COLUMNS"
        ) from exc


def readable_names(columns: Iterable[str]) -> list[str]:
    return [readable_name(column) for column in columns]
