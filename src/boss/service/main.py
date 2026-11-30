"""D：推理服务（serve.md）。

四个业务接口：``/health``、``/schema``、``/predict``、``/predict/batch``；
请求模型与页面控件都由 ``features.yaml`` 运行时推导，服务只调 C 的
``predict_one / predict_many``，不重算特征、不读训练路径。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from boss.bundle import Bundle
from boss.config import REPO_ROOT, AppConfig, load_config
from boss.features.contract import FeaturesContract, load_features_contract
from boss.predict import PredictError, predict_many, predict_one
from boss.service.deps import LoadedModel
from boss.service.errors import (
    BatchTooLarge,
    BundleUnavailableError,
    InvalidInputError,
    ServiceError,
)
from boss.service.schemas import (
    PayloadInvalid,
    build_request_model,
    schema_payload,
    validate_record,
)

MEDIA_TYPE = "application/json; charset=utf-8"


def create_app(
    loaded: LoadedModel | Bundle | None = None,
    *,
    cfg: AppConfig | None = None,
    contract: FeaturesContract | None = None,
) -> FastAPI:
    """构造应用；``loaded=None`` 时所有预测接口返回 503（测试注入用）。"""

    config = cfg or load_config()
    spec = contract or load_features_contract()
    model: LoadedModel | None = _as_loaded(loaded)
    request_model = build_request_model(spec)

    app = FastAPI(title="BOSS 直聘薪资预测", version="0.1.0")
    app.state.loaded = model
    app.state.cfg = config
    app.state.contract = spec

    @app.exception_handler(ServiceError)
    async def _service_error(_request: Request, exc: ServiceError) -> JSONResponse:
        payload: dict[str, Any] = {"code": exc.code, "message": exc.message}
        if exc.field is not None:
            payload["field"] = exc.field
        return JSONResponse(payload, status_code=exc.status, media_type=MEDIA_TYPE)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        first: Any = errors[0] if errors else {}
        location = [str(part) for part in first.get("loc", ()) if str(part) != "body"]
        field = _format_location(location)
        message = str(first.get("msg", "请求校验失败"))
        if field:
            message = f"字段「{field}」{message}"
        return _error_response("validation_error", 422, message, field)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        current = _require_loaded(model)
        meta = current.bundle.metadata
        return {
            "status": "ok",
            "champion": current.champion,
            "model": {
                "name": meta.model_name,
                "version": current.version,
                "source": current.source,
                "config_fingerprint": meta.config_fingerprint,
                "data_fingerprint": meta.data_fingerprint,
                "contribution_unit": meta.contribution_unit,
                "dependencies": meta.dependencies,
            },
        }

    @app.get("/schema")
    async def schema() -> dict[str, Any]:
        return schema_payload(
            spec,
            target_name=config.label.name,
            target_unit=config.label.unit,
            model_version=model.version if model is not None else "unversioned",
            batch_limit=config.service.max_batch_size,
        )

    @app.post("/predict")
    async def predict(request: Request) -> JSONResponse:
        current = _require_loaded(model)
        payload = await _json_object(request)
        record = _validate(request_model, payload, spec)
        try:
            result = predict_one(current.bundle, record, explain=True)
        except PredictError as exc:
            raise _predict_error(exc) from exc
        body = {
            "model": _model_info(current),
            "prediction": _prediction(result, config),
            "decision": result["decision"],
            "explanation": result["explanation"],
        }
        return JSONResponse(body, media_type=MEDIA_TYPE)

    @app.post("/predict/batch")
    async def predict_batch(request: Request) -> JSONResponse:
        current = _require_loaded(model)
        payload = await _json_object(request)
        items = payload.get("items")
        if not isinstance(items, list):
            raise ServiceError(
                "validation_error",
                422,
                "字段「items」必须是对象数组",
                "items",
            )
        if not items:
            raise ServiceError("validation_error", 422, "字段「items」不能为空数组", "items")
        limit = config.service.max_batch_size
        if len(items) > limit:
            raise BatchTooLarge(len(items), limit)

        records: list[dict[str, str]] = []
        for index, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise ServiceError(
                    "validation_error",
                    422,
                    f"字段「items[{index}]」必须是对象",
                    f"items[{index}]",
                )
            records.append(_validate(request_model, item, spec, prefix=f"items[{index}]."))

        try:
            results = predict_many(current.bundle, records, explain=False)
        except PredictError as exc:
            raise _predict_error(exc) from exc

        body = {
            "model": _model_info(current),
            "count": len(results),
            "items": [
                {
                    "index": index,
                    "prediction": _prediction(result, config),
                    "decision": result["decision"],
                }
                for index, result in enumerate(results)
            ],
        }
        return JSONResponse(body, media_type=MEDIA_TYPE)

    web_dir = REPO_ROOT / "services" / "web"
    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")
    return app


def _as_loaded(value: LoadedModel | Bundle | None) -> LoadedModel | None:
    if value is None or isinstance(value, LoadedModel):
        return value
    return LoadedModel(bundle=value, source="explicit", champion=None, version="unversioned")


def _require_loaded(model: LoadedModel | None) -> LoadedModel:
    if model is None:
        raise BundleUnavailableError(
            "服务启动时没有加载模型包；请先 boss train 并用 boss registry promote "
            "登记 champion，或用 --bundle 指定模型包目录"
        )
    return model


async def _json_object(request: Request) -> dict[str, Any]:
    body = await request.body()
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidInputError(f"请求体不是合法 JSON：{exc}") from exc
    if not isinstance(payload, dict):
        raise InvalidInputError("请求体顶层必须是 JSON 对象")
    return payload


def _validate(
    model: type[BaseModel],
    payload: Mapping[str, Any],
    contract: FeaturesContract,
    *,
    prefix: str = "",
) -> dict[str, str]:
    try:
        return validate_record(model, payload, contract, prefix=prefix)
    except PayloadInvalid as exc:
        raise ServiceError("validation_error", 422, exc.message, exc.field) from exc


def _prediction(result: Mapping[str, Any], cfg: AppConfig) -> dict[str, Any]:
    return {
        "target": cfg.label.name,
        "value": result["prediction"],
        "unit": cfg.label.unit,
    }


def _model_info(loaded: LoadedModel) -> dict[str, Any]:
    return {
        "name": loaded.bundle.metadata.model_name,
        "version": loaded.version,
        "config_fingerprint": loaded.bundle.metadata.config_fingerprint,
    }


def _predict_error(exc: PredictError) -> ServiceError:
    if exc.code == "explain_unavailable":
        return BundleUnavailableError(exc.message)
    return ServiceError("validation_error", 422, exc.message, exc.field)


def _format_location(parts: list[str]) -> str | None:
    if not parts:
        return None
    text = parts[0]
    for part in parts[1:]:
        text += f"[{part}]" if part.isdigit() else f".{part}"
    return text


def _error_response(code: str, status: int, message: str, field: str | None) -> JSONResponse:
    payload: dict[str, Any] = {"code": code, "message": message}
    if field is not None:
        payload["field"] = field
    return JSONResponse(payload, status_code=status, media_type=MEDIA_TYPE)
