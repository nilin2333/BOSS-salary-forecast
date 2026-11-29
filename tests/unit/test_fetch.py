"""A：原始数据 sha256 校验单测（合成临时文件，不读真实 data/）。"""

import hashlib
from pathlib import Path

import pytest

from boss.data.fetch import FetchError, provenance, verify_raw_data


def test_verify_raw_data_passes(tmp_path: Path) -> None:
    target = tmp_path / "raw.xlsx"
    target.write_bytes(b"fake-xlsx-bytes")
    digest = hashlib.sha256(b"fake-xlsx-bytes").hexdigest()

    assert verify_raw_data(target, digest) == digest


def test_verify_raw_data_rejects_wrong_hash(tmp_path: Path) -> None:
    target = tmp_path / "raw.xlsx"
    target.write_bytes(b"fake-xlsx-bytes")

    with pytest.raises(FetchError, match="指纹不符"):
        verify_raw_data(target, "0" * 64)


def test_verify_raw_data_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="不存在"):
        verify_raw_data(tmp_path / "absent.xlsx")


def test_provenance_records_source_and_license() -> None:
    info = provenance()
    assert info["source_url"].startswith("https://github.com/")
    assert info["sha256"] and len(info["sha256"]) == 64
    assert "Git" in info["license"]
