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
        description="BOSS 直聘薪资预测：从岗位描述预测月薪中位数",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    parsers: dict[str, argparse.ArgumentParser] = {}
    for name in COMMANDS:
        parsers[name] = subparsers.add_parser(
            name, help=_HELP[name], description=_HELP[name]
        )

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
        help="模型包目录（C 实现后可用）；默认用训练集现训生产模型",
    )
    return parser


def _load_or_train_production(cfg: AppConfig, bundle_path: str | None) -> Any:
    """优先加载模型包；否则用训练集现训生产模型（保证 explain 可独立演示）。"""

    if bundle_path:
        from boss.bundle.load import load_bundle  # type: ignore[attr-defined]

        return load_bundle(bundle_path)
    import pandas as pd

    from boss.config import resolve_path
    from boss.features.build import build_features
    from boss.models import build_model

    train_path = resolve_path(cfg.paths.train_parquet)
    train_df = pd.read_parquet(train_path)
    x_train = build_features(train_df)
    y_train = train_df[cfg.label.name].to_numpy()
    return build_model(
        cfg.models.production,
        seed=cfg.seed,
        params=cfg.models.params.get(cfg.models.production, {}),
    ).fit(x_train, y_train)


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
    x_train = build_features(train_df)
    y_train = train_df[cfg.label.name].to_numpy()

    background = sample_background(
        x_train, y_train, cfg.explain.background_samples, cfg.explain.background_seed
    )
    model = _load_or_train_production(cfg, args.bundle)

    # 全局解释：beeswarm 图 + 平均|SHAP| 排序
    shap_dir = resolve_path(cfg.paths.shap_dir)
    fig = plot_beeswarm(
        model, background, x_train.head(300), shap_dir / "global_beeswarm.png"
    )
    importance = global_importance(model, background, x_train.head(300))
    print(
        f"[explain] 背景数据：训练集分层采样 {len(background)} 条"
        f"（种子 {cfg.explain.background_seed}）"
    )
    print(f"[explain] 全局 beeswarm 图：{fig}")
    print("Top-5 重要特征（平均|SHAP|，单位 log-odds）：")
    for _, row in importance.head(5).iterrows():
        print(f"  {row['readable']:<14} {row['mean_abs_shap']:+.4f}")

    if args.index is None:
        return 0

    # 单条解释
    test_path = resolve_path(cfg.paths.test_parquet)
    if not test_path.exists():
        raise ConfigError(f"缺少测试数据 {test_path}；请先运行 `boss prepare`。")
    test_df = pd.read_parquet(test_path)
    x_test = build_features(test_df)
    if args.index < 0 or args.index >= len(x_test):
        raise ConfigError(f"--index {args.index} 超出范围 [0, {len(x_test)})")
    row = x_test.iloc[[args.index]]
    result = explain_one(model, row, background=background)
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
        print(f"    {name_map[feat]:<12} {value:+.4f}  （{direction}高薪对数几率）")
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

    msg = f"子命令 {args.command!r} 尚未实现；当前已接通 prepare / train / explain"
    raise NotImplementedError(msg)


if __name__ == "__main__":
    raise SystemExit(main())
