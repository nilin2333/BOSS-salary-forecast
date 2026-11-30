"""A：原始数据获取与校验（任务 M4 / A3）。

原始数据不进 Git；本模块只负责：
- 记录来源与许可；
- 校验原始文件的 sha256（与 README、docs/design.md 引用同一个值）；
- 给出「到哪下载、下完放哪」的可执行说明。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from boss.data.manifest import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[3]

RAW_SOURCE_URL = "https://github.com/poboll/bosszhipin_spider.git"
RAW_SOURCE_LICENSE = "以源仓库 LICENSE 为准；许可未确认前，原始数据不得对外分发，也不得提交进 Git"
RAW_DATA_FILENAME = "boss直聘数据.xlsx"
RAW_DATA_SHA256 = "26387d280015f88509464a8fe2d9c00b66c36089bd87f88b9013c11ee387230d"


class FetchError(RuntimeError):
    """原始文件缺失或指纹不符。"""


def verify_raw_data(path: str | Path, expected_sha256: str = RAW_DATA_SHA256) -> str:
    """校验原始文件存在且 sha256 匹配，返回实际指纹。"""
    file_path = Path(path)
    if not file_path.exists():
        raise FetchError(
            f"原始数据不存在：{file_path}。请从 {RAW_SOURCE_URL} 获取 {RAW_DATA_FILENAME}，"
            f"放到 data/raw/ 后重试（期望 sha256={expected_sha256}）"
        )
    actual = sha256_file(file_path)
    if actual.lower() != expected_sha256.lower():
        raise FetchError(
            f"原始数据指纹不符：实际 {actual}，期望 {expected_sha256}。"
            "数据版本变了就要更新 RAW_DATA_SHA256、README 与 docs/design.md，并重跑 prepare"
        )
    return actual


def provenance(path: str | Path | None = None) -> dict[str, Any]:
    """返回可写进 manifest / README 的来源信息。

    仓库内的原始文件写**仓库相对路径**，保证 manifest 换台机器仍逐字节一致；
    仓库外的文件才退回绝对路径（此时本来也无法跨机器复现）。
    """

    target = Path(path) if path is not None else REPO_ROOT / "data" / "raw" / RAW_DATA_FILENAME
    resolved = target.resolve()
    try:
        display = resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        display = resolved.as_posix()
    return {
        "source_url": RAW_SOURCE_URL,
        "license": RAW_SOURCE_LICENSE,
        "filename": RAW_DATA_FILENAME,
        "sha256": RAW_DATA_SHA256,
        "path": display,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="boss fetch", description="校验原始数据来源与 sha256")
    parser.add_argument(
        "--file",
        default=str(Path("data") / "raw" / RAW_DATA_FILENAME),
        help="原始文件路径（默认 data/raw/）",
    )
    args = parser.parse_args(argv)
    target = Path(args.file)
    if not target.is_absolute():
        target = REPO_ROOT / target

    try:
        actual = verify_raw_data(target)
    except FetchError as exc:
        print(f"[fetch] 失败：{exc}", file=sys.stderr)
        return 2

    print(f"[fetch] 来源：{RAW_SOURCE_URL}")
    print(f"[fetch] 许可：{RAW_SOURCE_LICENSE}")
    print(f"[fetch] 文件：{target}")
    print(f"[fetch] sha256：{actual}（校验通过）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
