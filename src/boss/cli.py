"""命令行入口：一条子命令对应项目生命周期里的一个阶段。

已实现 `prepare`（A）；其余子命令仍抛 NotImplementedError，避免出现
「看起来能跑、其实什么都没做」的空壳命令。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

#: 全部子命令，测试和文档都以这里为准，不要在别处再抄一份
COMMANDS: tuple[str, ...] = ("prepare", "train", "explain", "predict", "registry", "serve")

_HELP: dict[str, str] = {
    "prepare": "清洗原始数据、切分训练/验证/测试集并写 manifest",
    "train": "训练模型、在验证集上定决策规则并产出评估报告",
    "explain": "输出单条预测的特征贡献（SHAP 加和到 expected_value）",
    "predict": "用模型包对新样本做预测",
    "registry": "模型注册表：登记、门禁、晋升与回滚",
    "serve": "启动 HTTP 服务，加载 champion 模型",
}


def build_parser() -> argparse.ArgumentParser:
    """构造参数解析器；子命令全部挂在这里，各人只补自己那条的实现。"""
    parser = argparse.ArgumentParser(
        prog="boss",
        description="BOSS 直聘薪资预测：从岗位描述预测月薪中位数",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name in COMMANDS:
        subparsers.add_parser(name, help=_HELP[name], description=_HELP[name])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """解析参数并分发；未实现的分支统一抛 NotImplementedError。"""
    parser = build_parser()
    args, rest = parser.parse_known_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "prepare":
        from boss.data.prepare import main as prepare_main

        return prepare_main(rest)
    msg = f"子命令 {args.command!r} 尚未实现；当前只接通 `boss prepare`"
    raise NotImplementedError(msg)


if __name__ == "__main__":
    raise SystemExit(main())
