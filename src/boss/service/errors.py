"""D：服务统一错误体（serve.md「错误码表」）。

``code`` / ``status`` / ``field`` 是前端与测试断言的三个字段；
``ServiceError`` 由 main.py 的 handler 渲染成 ``{"code","message","field"?}``。
"""

from __future__ import annotations


class ServiceError(RuntimeError):
    """可映射为 HTTP 响应的错误；message 直接展示给调用方。"""

    def __init__(
        self,
        code: str,
        status: int,
        message: str,
        field: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message
        self.field = field


class InvalidInputError(ServiceError):
    """请求体不是合法 JSON，或顶层不是对象（400）。"""

    def __init__(self, message: str) -> None:
        super().__init__("invalid_input", 400, message)


class BatchTooLarge(ServiceError):
    """批量条数超过 service.max_batch_size（413）。"""

    def __init__(self, actual: int, limit: int) -> None:
        super().__init__(
            "batch_too_large",
            413,
            f"批量请求 {actual} 条，超过上限 {limit} 条（service.max_batch_size）",
            "items",
        )


class BundleUnavailableError(ServiceError):
    """运行期没有可用的模型包（503）。"""

    def __init__(self, message: str) -> None:
        super().__init__("bundle_unavailable", 503, message)


class BundleStartupError(RuntimeError):
    """启动核对不通过：打印差异表并退出码 2，不监听端口。"""
