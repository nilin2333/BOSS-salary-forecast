"""B：配置加载与可复现（任务 M3）。

唯一真相是 configs/base.yaml + configs/features.yaml：
- pydantic ``extra="forbid"``，拼错的键 / 错误的类型当场报错并指出键名，不静默用默认值；
- 配置指纹（base.yaml + features.yaml 内容哈希）写进评估报告与模型包，
  同一份配置连跑两次，指纹与指标逐位一致。
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_BASE_CONFIG: Path = REPO_ROOT / "configs" / "base.yaml"
DEFAULT_FEATURES_CONFIG: Path = REPO_ROOT / "configs" / "features.yaml"


class ConfigError(RuntimeError):
    """配置缺键 / 错键 / 错类型；错误信息必须指出键名，不静默用默认值。"""


# ---------------------------------------------------------------------------
# pydantic 模型：每一段都 extra="forbid"
# ---------------------------------------------------------------------------


class PathsCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_data: str
    processed_dir: str
    manifest: str
    cleaning_log: str
    train_parquet: str
    val_parquet: str
    test_parquet: str
    reports_dir: str
    shap_dir: str
    models_dir: str


class LabelCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    unit: str
    #: 报告/页面里展示的单位写法（如「元/月」），与代码口径 unit 分开维护
    display_unit: str
    transform: str
    parse: str
    valid_min_cny: float
    valid_max_cny: float
    annual_months: int
    workdays_per_month: float
    hours_per_day: float
    include_bonus: bool


class SplitCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_ratio: float
    val_ratio: float
    test_ratio: float
    seed: int
    entity_keys: list[str]
    stratify_bins: int
    stratify_tolerance: float
    max_attempts: int
    min_rows_per_split: int


class CleanCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dedup_keep: str


class MetricsCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary: str
    secondary: list[str]
    slice_min_rows: int
    report_float_precision: int


class DecisionCfg(BaseModel):
    """ADR 0003：点预测，不设阈值、不输出概率；不接受历史遗留的 search 键。"""

    model_config = ConfigDict(extra="forbid")

    rule: str


class GateCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tolerance: float
    slice_gap_max: float


class ModelsCfg(BaseModel):
    """X1 插件注册表。

    - ``active``：全部训练并出现在对比表；
    - ``baseline``：对比与门禁用到的基线模型名，必须在 ``active`` 里；
    - ``production``：打进模型包的模型名；``None`` 表示由验证集主指标自动选出
      （见 ``boss.evaluation.train.select_production``）；
    - ``selection_rule``：选择规则，目前只允许 ``min_val_primary``（验证集主指标最小）。
      写错必须报错，不能被静默忽略。
    - ``params``：按模型名的超参，键名即插件名。
    """

    model_config = ConfigDict(extra="forbid")

    active: list[str]
    baseline: str
    production: str | None = None
    selection_rule: str = "min_val_primary"
    params: dict[str, dict[str, Any]] = {}


class ExplainCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    background_samples: int
    background_seed: int
    background_stratify_bins: int
    permutation_repeats: int
    global_sample_rows: int
    additivity_tolerance: float = 1e-6


class ServiceCfg(BaseModel):
    """推理服务的运行参数（serve.md）：批量上限只写在这里，服务不设默认值。"""

    model_config = ConfigDict(extra="forbid")

    max_batch_size: int


class QualityCfg(BaseModel):
    """质量门门槛（C8）：只写在 base.yaml 的 quality 段，scripts/ci.py 从这里读。"""

    model_config = ConfigDict(extra="forbid")

    coverage_min: int
    import_contracts_min: int
    ci_steps: int
    mypy_strict: bool


class AppConfig(BaseModel):
    """base.yaml 的顶层契约；任何未声明的键都会被拒绝。"""

    model_config = ConfigDict(extra="forbid")

    seed: int
    paths: PathsCfg
    label: LabelCfg
    split: SplitCfg
    clean: CleanCfg
    metrics: MetricsCfg
    decision: DecisionCfg
    gate: GateCfg
    models: ModelsCfg
    explain: ExplainCfg
    service: ServiceCfg
    quality: QualityCfg


# ---------------------------------------------------------------------------
# 加载与指纹
# ---------------------------------------------------------------------------


def resolve_path(path_text: str) -> Path:
    """相对路径以仓库根为基准解析，禁止写死 C:\\Users\\...。"""

    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: str | Path = DEFAULT_BASE_CONFIG) -> AppConfig:
    """加载并校验 base.yaml；拼错键 / 错类型立即抛 ConfigError 并指出位置。"""

    config_path = resolve_path(str(path))
    if not config_path.exists():
        raise ConfigError(f"配置文件不存在：{config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"配置文件顶层必须是映射：{config_path}")
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"configs/base.yaml 校验失败（拼错的键或错误的类型）：\n{exc}") from exc


def config_fingerprint(paths: Sequence[str | Path]) -> str:
    """按给定顺序把配置文件（文件名 + 内容）串起来哈希。

    含量与文件名：避免只改路径（如把 base.yaml 改名）也撞指纹。
    """

    digest = hashlib.sha256()
    for path in paths:
        resolved = resolve_path(str(path))
        digest.update(resolved.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(resolved.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
