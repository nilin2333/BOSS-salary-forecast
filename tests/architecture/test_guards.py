"""C（M11 守门测试）：用测试守住「规则本身」，而不是靠自觉。

守的几条（每条都能被一次「改坏」弄红）：
1. 覆盖率门槛不被调低：``quality.coverage_min`` 不得低于历史基线，且 ci 真的把它传给 pytest；
2. 分层契约不被删/改宽：契约条数不少于配置，forbidden 契约仍覆盖 data/models/evaluation；
3. mypy 必须 strict：pyproject 与 ``quality.mypy_strict`` 两处都得是 true；
4. 质量门道数不变：``scripts/ci.py`` 的步骤数与 ``quality.ci_steps`` 一致；
5. 不许用 ``sys.path`` 花招绕过包结构。

这些断言读的是「配置与脚本」而不是运行时行为，所以跑得很快、也不会因为换机器而漂。
"""

from __future__ import annotations

import importlib.util
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = ROOT / "configs" / "base.yaml"
PYPROJECT = ROOT / "pyproject.toml"
CI_SCRIPT = ROOT / "scripts" / "ci.py"

#: 覆盖率门槛的历史基线：只允许上调，不允许下调（调下来这条就红）。
_COVERAGE_FLOOR = 60


def _quality() -> dict[str, Any]:
    data = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    quality = data["quality"]
    assert isinstance(quality, dict)
    return quality


def _pyproject() -> dict[str, Any]:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def _load_ci_module() -> Any:
    spec = importlib.util.spec_from_file_location("boss_scripts_ci", CI_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclass 与 from __future__ import annotations 需要模块先进 sys.modules 才能解析注解
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_quality_section_is_complete() -> None:
    quality = _quality()
    for key in ("coverage_min", "import_contracts_min", "ci_steps", "mypy_strict"):
        assert key in quality, f"configs/base.yaml 的 quality 段缺少 {key}（门槛不许藏到别处）"


def test_coverage_threshold_cannot_be_lowered() -> None:
    quality = _quality()
    assert int(quality["coverage_min"]) >= _COVERAGE_FLOOR, (
        f"覆盖率门槛被调低到 {quality['coverage_min']}%，历史基线是 {_COVERAGE_FLOOR}%"
    )
    source = CI_SCRIPT.read_text(encoding="utf-8")
    assert "--cov-fail-under" in source, "ci.py 必须把覆盖率门槛传给 pytest，否则门槛形同虚设"
    assert "fail_under" not in PYPROJECT.read_text(encoding="utf-8"), (
        "覆盖率门槛只允许写在 base.yaml 的 quality 段，pyproject 里不许再写一份"
    )


def test_layering_contracts_are_not_weakened() -> None:
    contracts = _pyproject()["tool"]["importlinter"]["contracts"]
    quality = _quality()
    assert len(contracts) >= int(quality["import_contracts_min"]), (
        f"契约只剩 {len(contracts)} 条，"
        f"quality.import_contracts_min={quality['import_contracts_min']}"
    )

    forbidden = [item for item in contracts if item.get("type") == "forbidden"]
    assert any(
        set(item.get("forbidden_modules", [])) >= {"boss.data", "boss.models", "boss.evaluation"}
        and set(item.get("source_modules", [])) >= {"boss.service", "boss.predict"}
        for item in forbidden
    ), "「服务与推理不得依赖训练期代码」这条契约被删掉或改宽了"

    layers = [item for item in contracts if item.get("type") == "layers"]
    assert any(item.get("layers", [])[:2] == ["boss.service", "boss.predict"] for item in layers), (
        "分层契约被删掉或顺序被改了"
    )


def test_mypy_stays_strict() -> None:
    mypy_cfg = _pyproject()["tool"]["mypy"]
    assert mypy_cfg.get("strict") is True, "pyproject 的 mypy 不再是 strict"
    assert _quality()["mypy_strict"] is True, "quality.mypy_strict 被改成了 false"


def test_ci_step_count_matches_config() -> None:
    ci = _load_ci_module()
    steps = tuple(ci.STEP_NAMES)
    assert len(steps) == int(_quality()["ci_steps"]), (
        f"质量门有 {len(steps)} 道，quality.ci_steps={_quality()['ci_steps']}；加门/删门要同步配置"
    )


def test_ci_is_loaded_from_config_not_hardcoded() -> None:
    source = CI_SCRIPT.read_text(encoding="utf-8")
    assert "load_quality" in source and "quality" in source, (
        "ci.py 必须从 base.yaml 的 quality 段读门槛"
    )
    assert re.search(r"coverage_min.*=.*\d+", source) is None, "ci.py 里不许写死覆盖率门槛数字"


def test_no_sys_path_hacks() -> None:
    # 关键词拼出来，避免这条测试把自己也扫进去
    needles = ("sys.path." + "insert(", "sys.path." + "append(")
    offenders: list[str] = []
    for folder in ("src", "tests", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8", errors="replace")
            if any(needle in text for needle in needles):
                offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"这些文件用 sys.path 改了导入路径：{offenders}"
