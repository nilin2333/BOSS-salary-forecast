"""命令行入口：一条子命令对应项目生命周期里的一个阶段。

骨架由 C 建立；各成员只挂自己那条子命令的实现：
- A：prepare（本文件已接通）
- B：train / explain（本文件实现）
- C：predict
- D：registry / serve
未实现的分支统一抛 NotImplementedError，避免「看起来能跑、其实什么都没做」。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from boss.config import AppConfig

#: 全部子命令，测试和文档都以这里为准，不要在别处再抄一份
COMMANDS: tuple[str, ...] = ("prepare", "train", "explain", "predict", "registry", "serve")

_HELP: dict[str, str] = {
    "prepare": "清洗原始数据、切分训练/验证/测试集并写 manifest",
    "train": "训练模型、在验证集上定决策规则并产出评估报告",
    "explain": "输出全局 + 单条预测的特征贡献（SHAP 加和到 expected_value）",
    "predict": "用模型包对新样本做预测",
    "registry": "模型注册表：登记、门禁、晋升与回滚",
    "serve": "启动 HTTP 服务，加载 champion 模型",
}


def build_parser() -> argparse.ArgumentParser:
    """构造参数解析器；各人只补自己那条子命令的参数与实现。"""

    parser = argparse.ArgumentParser(
        prog="boss",
        description="BOSS 直聘薪资预测：从岗位描述预测薪资区间内的最高月薪",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    parsers: dict[str, argparse.ArgumentParser] = {}
    for name in COMMANDS:
        parsers[name] = subparsers.add_parser(name, help=_HELP[name], description=_HELP[name])

    # ---- A：prepare ----
    parsers["prepare"].add_argument(
        "--config",
        default="configs/base.yaml",
        help="配置文件路径（只覆盖路径，不改口径）",
    )
    parsers["prepare"].add_argument(
        "--features", default="configs/features.yaml", help="特征清单路径"
    )

    # ---- B：train ----
    parsers["train"].add_argument(
        "--config", default=None, help="base.yaml 路径（默认 configs/base.yaml）"
    )

    # ---- B：explain ----
    parsers["explain"].add_argument(
        "--index",
        type=int,
        default=None,
        help="解释测试集第几条（从 0 开始）；不传则只输出全局解释",
    )
    parsers["explain"].add_argument(
        "--bundle",
        default=None,
        help="模型包目录（models/bundle-<production>）；不给则用训练集现训生产模型",
    )

    # ---- C：predict ----
    parsers["predict"].add_argument(
        "--input",
        required=True,
        help="待预测的 CSV（列名 = features.yaml 的 input_fields，中文列名）",
    )
    parsers["predict"].add_argument(
        "--bundle", default=None, help="模型包目录；默认 models/bundle-<production>"
    )
    parsers["predict"].add_argument(
        "--explain", action="store_true", help="同时输出逐特征贡献（SHAP，逐行较慢）"
    )

    # ---- D：registry ----
    registry_parsers = parsers["registry"].add_subparsers(
        dest="registry_command", metavar="ACTION", required=True
    )
    add_parser = registry_parsers.add_parser("add", help="登记模型包（分配版本、挂 challenger）")
    add_parser.add_argument("--bundle", required=True, help="模型包目录（bundle.save 产物）")
    add_parser.add_argument("--version", default=None, help="显式版本 vN；默认自动取下一个")
    add_parser.add_argument("--actor", default="cli", help="审计里的操作者标识")
    add_parser.add_argument("--reason", default="", help="审计里的原因说明")

    promote_parser = registry_parsers.add_parser("promote", help="过三条门禁后晋升 champion")
    promote_parser.add_argument("--to", required=True, help="目标版本：vN 或 name/vN")
    promote_parser.add_argument("--actor", default="cli", help="审计里的操作者标识")
    promote_parser.add_argument("--reason", default="", help="审计里的原因说明")

    rollback_parser = registry_parsers.add_parser("rollback", help="应急回退 champion")
    rollback_parser.add_argument("--to", required=True, help="目标版本：vN 或 name/vN")
    rollback_parser.add_argument("--actor", default="cli", help="审计里的操作者标识")
    rollback_parser.add_argument("--reason", default="", help="审计里的原因说明")

    # ---- D：serve ----
    parsers["serve"].add_argument("--host", default="127.0.0.1", help="监听地址")
    parsers["serve"].add_argument("--port", type=int, default=8000, help="监听端口")
    parsers["serve"].add_argument(
        "--bundle", default=None, help="模型包目录；默认 registry champion 或 bundle-<production>"
    )
    return parser


def _load_or_train_production(cfg: AppConfig, bundle_path: str | None) -> Any:
    """优先加载模型包；否则现训生产模型（``production=null`` 时按验证集主指标现场选）。

    这样 `boss explain --index 0` 在没有模型包时也能跑通，且选模规则与 `boss train`
    完全一致（只看验证集，不碰测试集）。
    """

    if bundle_path:
        from boss.bundle import load_bundle

        return load_bundle(bundle_path).model
    import pandas as pd

    from boss.config import resolve_path
    from boss.evaluation.train import train_production_model
    from boss.features.build import build_features
    from boss.models import build_model

    train_path = resolve_path(cfg.paths.train_parquet)
    train_df = pd.read_parquet(train_path)
    x_train: Any = build_features(train_df)
    y_train = train_df[cfg.label.name].to_numpy()

    production = cfg.models.production
    if production is not None:
        return build_model(
            production,
            seed=cfg.seed,
            params=cfg.models.params.get(production, {}),
        ).fit(x_train, y_train)

    val_path = resolve_path(cfg.paths.val_parquet)
    val_df = pd.read_parquet(val_path)
    x_val: Any = build_features(val_df)
    y_val = val_df[cfg.label.name].to_numpy()
    model, name, reason = train_production_model(x_train, y_train, x_val, y_val, cfg)
    print(f"[explain] models.production 为空，已按验证集主指标选出 {name}（{reason}）")
    return model


def _run_explain(args: argparse.Namespace) -> int:
    """B：全局 beeswarm +（可选）单条归因。"""

    import pandas as pd

    from boss.config import ConfigError, load_config, resolve_path
    from boss.explain import (
        explain_one,
        global_importance,
        plot_beeswarm,
        sample_background,
        verify_additivity,
    )
    from boss.features.build import build_features

    cfg = load_config()
    train_path = resolve_path(cfg.paths.train_parquet)
    if not train_path.exists():
        raise ConfigError(
            f"缺少训练数据 {train_path}；请先运行 `boss prepare` 生成 data/processed/。"
        )
    train_df = pd.read_parquet(train_path)
    x_train: Any = build_features(train_df)
    y_train = train_df[cfg.label.name]

    background = sample_background(
        x_train,
        cfg.explain.background_samples,
        cfg.explain.background_seed,
        y=y_train,
        stratify_bins=cfg.explain.background_stratify_bins,
    )
    model = _load_or_train_production(cfg, args.bundle)

    # 全局解释：beeswarm 图 + 平均|SHAP| 排序
    shap_dir = resolve_path(cfg.paths.shap_dir)
    fig = plot_beeswarm(model, background, x_train.head(300), shap_dir / "global_beeswarm.png")
    importance = global_importance(model, background, x_train.head(300))
    print(
        f"[explain] 背景数据：训练集按目标 {cfg.explain.background_stratify_bins} "
        f"分位桶分层采样 {len(background)} 条（种子 {cfg.explain.background_seed}）"
    )
    print(f"[explain] 全局 beeswarm 图：{fig}")
    print("Top-5 重要特征（平均|SHAP|，单位 元/月）：")
    for _, row in importance.head(5).iterrows():
        print(f"  {row['readable']:<14} {row['mean_abs_shap']:+.4f}")

    if args.index is None:
        return 0

    # 单条解释
    test_path = resolve_path(cfg.paths.test_parquet)
    if not test_path.exists():
        raise ConfigError(f"缺少测试数据 {test_path}；请先运行 `boss prepare`。")
    test_df = pd.read_parquet(test_path)
    x_test: Any = build_features(test_df)
    if args.index < 0 or args.index >= len(x_test):
        raise ConfigError(f"--index {args.index} 超出范围 [0, {len(x_test)})")
    row = x_test.iloc[[args.index]]
    result = explain_one(model, row, background=background, unit=cfg.label.unit)
    additivity = verify_additivity(
        model, row, background, tolerance=cfg.explain.additivity_tolerance
    )
    print(
        f"\n[explain] 测试集第 {args.index} 条：expected_value="
        f"{result['expected_value']:.4f} ({result['unit']})"
    )
    print(
        f"  加和校验：{'OK' if additivity['ok'] else 'FAIL'} "
        f"(diff={additivity['diff']:.2e}, 容差 {cfg.explain.additivity_tolerance})"
    )
    contributions = result["contributions"]
    name_map = dict(zip(result["feature_names"], result["readable_names"], strict=False))
    ordered = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    print("  主要影响因素（按|贡献|排序）：")
    for feat, value in ordered[:5]:
        direction = "推高" if value > 0 else "拉低"
        print(f"    {name_map[feat]:<12} {value:+.2f} 元/月  （{direction}预测月薪上限）")
    return 0


def _default_bundle_dir(cfg: AppConfig) -> str:
    """定位默认模型包目录：``models/bundle-<production>``。

    ``models.production`` 写死时直接用；为 null（验证集自动选模）时读
    ``reports/eval.json`` 里记录的 ``production_model``，与 ``boss train`` 的选择结论同口径。
    """

    from boss.bundle import BundleError
    from boss.config import resolve_path

    production = cfg.models.production
    if production is None:
        report_path = resolve_path(cfg.paths.reports_dir) / "eval.json"
        if not report_path.is_file():
            raise BundleError(
                f"未找到评估报告 {report_path}，无法确定生产模型；"
                "请先运行 `uv run boss train`，或用 --bundle 指定模型包目录"
            )
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleError(f"评估报告 {report_path} 读不出合法 JSON：{exc}") from exc
        production = report.get("production_model") if isinstance(report, dict) else None
        if not isinstance(production, str) or not production:
            raise BundleError(
                f"评估报告 {report_path} 缺少 production_model；"
                "请重新运行 `uv run boss train`，或用 --bundle 指定模型包目录"
            )
    return str(resolve_path(cfg.paths.models_dir) / f"bundle-{production}")


def _run_predict(args: argparse.Namespace) -> int:
    """C：加载模型包 → 逐条校验 → 预测（可选解释），结果以 JSON 打到 stdout。"""

    import pandas as pd

    from boss.bundle import BundleError, load_bundle
    from boss.config import load_config
    from boss.predict import PredictError, predict_many

    cfg = load_config()
    try:
        bundle_dir = args.bundle or _default_bundle_dir(cfg)
        bundle = load_bundle(bundle_dir)
    except BundleError as exc:
        print(f"[predict] 模型包不可用：{exc}", file=sys.stderr)
        return 2

    # 全列按字符串读入、不把空串当 NaN：缺值与类型问题交给 predict 逐字段报错，
    # 而不是被 pandas 悄悄转成 NaN 再用 0 补上。
    frame = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    records: list[dict[str, Any]] = [
        {str(k): v for k, v in row.items()} for row in frame.to_dict(orient="records")
    ]
    try:
        results = predict_many(bundle, records, explain=bool(args.explain))
    except PredictError as exc:
        field = f"（字段 {exc.field}）" if exc.field else ""
        print(f"[predict] {exc.code}{field}: {exc.message}", file=sys.stderr)
        return 2

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def _run_registry(args: argparse.Namespace) -> int:
    """D：注册表 add / promote / rollback；退出码由错误类型携带。"""

    from boss.config import ConfigError, load_config
    from boss.features.contract import load_features_contract
    from boss.registry import RegistryError, add_bundle, promote, rollback
    from boss.registry.errors import GateRejected

    try:
        cfg = load_config()
        contract = load_features_contract()
    except ConfigError as exc:
        print(f"[registry] 配置错误：{exc}", file=sys.stderr)
        return 2

    try:
        if args.registry_command == "add":
            registered = add_bundle(
                cfg,
                contract,
                args.bundle,
                version=args.version,
                actor=args.actor,
                reason=args.reason,
            )
            print(f"[registry] 已登记 {registered.ref.alias} → {registered.path}")
            return 0

        if args.registry_command == "promote":
            promoted = promote(
                cfg,
                contract,
                args.to,
                actor=args.actor,
                reason=args.reason,
            )
            previous = promoted.previous_champion or "无"
            print(f"[registry] 门禁通过：champion {previous} → {promoted.ref.alias}")
            for check in promoted.gate.checks:
                state = "跳过" if check.skipped else ("通过" if check.passed else "失败")
                print(f"  [{state}] {check.name}: {check.detail}")
            return 0

        if args.registry_command == "rollback":
            rolled = rollback(
                cfg,
                contract,
                args.to,
                actor=args.actor,
                reason=args.reason,
            )
            print(f"[registry] 已回退：champion {rolled.previous_champion} → {rolled.ref.alias}")
            return 0

        raise RegistryError(f"未知 registry 子命令 {args.registry_command!r}")
    except GateRejected as exc:
        print(f"[registry] 拒绝晋升：{exc}", file=sys.stderr)
        return exc.exit_code
    except RegistryError as exc:
        print(f"[registry] {exc}", file=sys.stderr)
        return exc.exit_code


def _run_serve(args: argparse.Namespace) -> int:
    """D：装载 champion 模型包并启动 FastAPI（启动核对失败即退出码 2）。"""

    from boss.config import ConfigError, load_config
    from boss.service.deps import load_startup_bundle
    from boss.service.errors import BundleStartupError
    from boss.service.main import create_app

    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"[serve] 配置错误：{exc}", file=sys.stderr)
        return 2

    try:
        loaded = load_startup_bundle(cfg, args.bundle)
    except BundleStartupError as exc:
        print(f"[serve] 启动失败：{exc}", file=sys.stderr)
        return 2

    meta = loaded.bundle.metadata
    champion = loaded.champion or "null"
    print(
        f"[serve] loaded bundle={loaded.label} source={loaded.source} "
        f"config_fp={meta.config_fingerprint} data_fp={meta.data_fingerprint} "
        f"champion={champion}"
    )

    import uvicorn

    app = create_app(loaded, cfg=cfg)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """解析参数并分发；未实现的分支统一抛 NotImplementedError。"""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "prepare":
        from boss.data.prepare import main as prepare_main

        return prepare_main(["--config", args.config, "--features", args.features])

    if args.command == "train":
        from boss.evaluation.train import run_train

        if args.config:
            run_train(config_path=args.config)
        else:
            run_train()
        return 0

    if args.command == "explain":
        return _run_explain(args)

    if args.command == "predict":
        return _run_predict(args)

    if args.command == "registry":
        return _run_registry(args)

    if args.command == "serve":
        return _run_serve(args)

    msg = f"子命令 {args.command!r} 尚未实现；当前已接通 prepare / train / explain / predict"
    raise NotImplementedError(msg)


if __name__ == "__main__":
    raise SystemExit(main())
