"""D：服务启动装载与六项核对（serve.md「启动与版本选择」）。

模型来源优先级：``--bundle`` > registry 的 champion > ``models/bundle-<production>``。
任何一项核对不符都抛 ``BundleStartupError``，由 CLI 打印后以退出码 2 结束，
服务不监听端口、不降级运行。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from boss.bundle import Bundle, BundleError, load_bundle
from boss.config import AppConfig, resolve_path
from boss.features.contract import FeaturesContract, load_features_contract
from boss.registry.errors import RegistryCorrupt, RegistryError
from boss.registry.store import ALIASES_FILENAME, load_aliases, registry_root, resolve_version
from boss.service.errors import BundleStartupError


@dataclass(frozen=True)
class LoadedModel:
    """启动完成后的模型上下文；``source`` 取 registry / explicit / bundle。"""

    bundle: Bundle
    source: str
    champion: str | None
    version: str

    @property
    def name(self) -> str:
        return self.bundle.metadata.model_name

    @property
    def label(self) -> str:
        return f"{self.name}/{self.version}"


def load_startup_bundle(
    cfg: AppConfig,
    explicit_path: str | Path | None = None,
    contract: FeaturesContract | None = None,
) -> LoadedModel:
    """解析来源、加载包并执行六项核对；失败信息必须指出不一致的字段/版本。"""

    spec = contract or load_features_contract()
    path, source, champion, version = _resolve_source(cfg, explicit_path)

    try:
        bundle = load_bundle(path, expected_features=spec.model_names)
    except BundleError as exc:
        raise BundleStartupError(str(exc)) from exc

    if champion is not None:
        ref, _ = resolve_version(registry_root(cfg), champion)
        if ref.model_name != bundle.metadata.model_name:
            raise BundleStartupError(
                f"champion 别名 {champion} 与包内 model_name {bundle.metadata.model_name!r} 不一致"
            )

    mismatches: list[str] = []
    if bundle.metadata.decision.rule != cfg.decision.rule:
        mismatches.append(
            f"decision.rule: 包内 {bundle.metadata.decision.rule!r} / "
            f"base.yaml {cfg.decision.rule!r}"
        )
    if bundle.metadata.contribution_unit != cfg.label.unit:
        mismatches.append(
            f"contribution_unit: 包内 {bundle.metadata.contribution_unit!r} / "
            f"base.yaml label.unit {cfg.label.unit!r}"
        )
    if bundle.metadata.primary_metric != cfg.metrics.primary:
        mismatches.append(
            f"primary_metric: 包内 {bundle.metadata.primary_metric!r} / "
            f"base.yaml metrics.primary {cfg.metrics.primary!r}"
        )
    if mismatches:
        raise BundleStartupError(
            f"模型包 {path} 与当前配置不一致，拒绝启动：\n  - " + "\n  - ".join(mismatches)
        )

    return LoadedModel(
        bundle=bundle,
        source=source,
        champion=champion,
        version=version,
    )


def _resolve_source(
    cfg: AppConfig, explicit_path: str | Path | None
) -> tuple[Path, str, str | None, str]:
    """返回 (包目录, source, champion, version)；找不到来源时指出下一步命令。"""

    if explicit_path is not None:
        return Path(explicit_path), "explicit", None, "unversioned"

    root = registry_root(cfg)
    alias_path = root / ALIASES_FILENAME
    if alias_path.exists():
        try:
            aliases = load_aliases(root)
        except RegistryError as exc:
            raise BundleStartupError(f"读取注册表别名失败：{exc}") from exc
        champion = aliases.get("champion")
        if champion is not None:
            try:
                ref, version_dir = resolve_version(root, champion)
            except RegistryCorrupt as exc:
                raise BundleStartupError(f"champion 别名不可用：{exc}") from exc
            return version_dir, "registry", champion, ref.version

    production = cfg.models.production
    if production is None:
        raise BundleStartupError(
            "没有可用的 champion，且 base.yaml 的 models.production 为空；"
            "请先 `boss train` 生成模型包、`boss registry add/promote` 登记，"
            "或用 --bundle 指定目录"
        )
    bundle_dir = resolve_path(cfg.paths.models_dir) / f"bundle-{production}"
    return bundle_dir, "bundle", None, "unversioned"
