"""B（M3）：配置加载与可复现。

- 真实 base.yaml 能加载且口径正确；
- extra="forbid"：拼错键 / 错类型当场报错并指出位置；
- 配置指纹稳定、64 位十六进制。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml

from boss.config import REPO_ROOT, ConfigError, config_fingerprint, load_config


def test_loads_real_base_config() -> None:
    cfg = load_config()
    assert cfg.seed == 42
    assert cfg.metrics.primary == "mae"
    assert cfg.metrics.secondary == ["rmse", "r2"]
    assert cfg.decision.rule == "point_estimate"
    assert "dummy" in cfg.models.active
    if cfg.models.production is not None:
        assert cfg.models.production in cfg.models.active


def test_fingerprint_is_stable_hex() -> None:
    fp = config_fingerprint(["configs/base.yaml", "configs/features.yaml"])
    assert len(fp) == 64
    int(fp, 16)  # 十六进制合法
    # 同输入同输出（连跑两次一致的前提）
    assert fp == config_fingerprint(["configs/base.yaml", "configs/features.yaml"])


def _dump_bad(extra: dict[str, object]) -> Path:
    raw = yaml.safe_load((REPO_ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    raw.update(extra)
    path = Path(tempfile.gettempdir()) / "boss_bad_base.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return path


def test_extra_key_rejected_with_clear_message() -> None:
    path = _dump_bad({"sead": 42})  # 拼错 seed
    with pytest.raises(ConfigError) as excinfo:
        load_config(path)
    message = str(excinfo.value)
    # 验收：必须点名拼错的键，不能只说「配置错了」——否则使用者不知道改哪
    assert "sead" in message
    assert "Extra inputs are not permitted" in message or "extra_forbidden" in message


def test_wrong_value_type_rejected() -> None:
    path = _dump_bad({"seed": "not-an-int"})
    with pytest.raises(ConfigError):
        load_config(path)


def test_missing_file_raises() -> None:
    with pytest.raises(ConfigError):
        load_config("configs/does_not_exist.yaml")
