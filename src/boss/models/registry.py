"""B：模型插件注册表（任务 X1 第二档）。

用法：
    from boss.models.registry import register

    @register("my_model")
    def make_my_model(seed: int, params: dict) -> Pipeline: ...

加一个模型 = 新建一个文件 + 在 base.yaml 的 models.active 加名字，
train 调用方一行不改。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sklearn.pipeline import Pipeline

from boss.config import ConfigError

#: 模型工厂签名：(seed, params) -> 已装配好的 Pipeline（含预处理器）
ModelFactory = Callable[..., Pipeline]

_FACTORIES: dict[str, ModelFactory] = {}
_KINDS: dict[str, str] = {}


def register(name: str, *, kind: str | None = None) -> Callable[[ModelFactory], ModelFactory]:
    """登记一个模型工厂；重名抛错（防止静默覆盖）。

    ``kind`` 是可选的人类可读类型标签（如「树模型」），随报告对比表展示；
    不传时报告按名字回退，不影响登记本身。
    """

    def decorator(factory: ModelFactory) -> ModelFactory:
        if name in _FACTORIES:
            raise ValueError(f"模型 {name!r} 已注册，不能重复登记")
        _FACTORIES[name] = factory
        if kind:
            _KINDS[name] = str(kind)
        return factory

    return decorator


def model_kind(name: str) -> str | None:
    """返回模型登记时的类型标签；未登记 kind 返回 None。"""

    return _KINDS.get(name)


def get_model(name: str) -> ModelFactory:
    """按名字取模型工厂；未知名字抛错并列出已注册模型。"""

    if name not in _FACTORIES:
        raise KeyError(
            f"未知模型 {name!r}；已注册：{available_models()}。"
            f"请在 src/boss/models/ 下新建文件并用 @register 登记，"
            f"或在 base.yaml 的 models.active 里改正名字。"
        )
    return _FACTORIES[name]


def available_models() -> list[str]:
    """返回已登记的模型名（排序后）。"""

    return sorted(_FACTORIES)


def build_model(name: str, *, seed: int, params: dict[str, Any]) -> Pipeline:
    """便捷构造：按名字取工厂并实例化 Pipeline；超参由调用方从配置传入。"""

    return get_model(name)(seed=seed, params=params)


def require_param(model: str, params: dict[str, Any], key: str) -> Any:
    """读取模型超参；缺键直接报错，不在代码里留隐藏默认值。"""

    if key not in params:
        raise ConfigError(
            f"模型 {model!r} 缺少超参 {key!r}；请在 base.yaml 的 models.params.{model}.{key} 配置"
        )
    return params[key]
