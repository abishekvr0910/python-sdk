"""Runtime helpers that restore the lenient-deserialization semantics the ACP schema
declares via ``x-deserialize-default-on-error`` and ``x-deserialize-skip-invalid-items``
but that generated Pydantic models cannot express directly.

Referenced by ``field_validator`` methods that ``scripts/gen_schema.py`` injects into
``schema.py``. Mirrors the TypeScript SDK's ``src/schema-deserialize.ts``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel, ValidationError, ValidationInfo
from pydantic_core import PydanticUseDefault

_DEFAULTED_FIELDS = ContextVar[set[str] | None]("_acp_defaulted_fields", default=None)
_LENIENT_DESERIALIZATION = ContextVar[bool]("_acp_lenient_deserialization", default=True)


@contextmanager
def lenient_deserialization(enabled: bool) -> Iterator[None]:
    """Enable or disable lenient error salvaging for schema validation in this context."""
    token = _LENIENT_DESERIALIZATION.set(enabled)
    try:
        yield
    finally:
        _LENIENT_DESERIALIZATION.reset(token)


def _should_salvage(value: Any) -> bool:
    """Whether a validation failure on ``value`` may be salvaged by lenient deserialization."""
    if not _LENIENT_DESERIALIZATION.get():
        return False
    return not (
        isinstance(value, BaseModel)
        or (isinstance(value, list | tuple) and any(isinstance(item, BaseModel) for item in value))
    )


@contextmanager
def track_defaulted_fields() -> Iterator[set[str]]:
    """Record which fields on this model were salvaged to their defaults."""
    fields: set[str] = set()
    token = _DEFAULTED_FIELDS.set(fields)
    try:
        yield fields
    finally:
        _DEFAULTED_FIELDS.reset(token)


def coerce_protocol_version(value: Any, _info: Any = None) -> int:
    """Coerce legacy string protocol versions without rejecting the connection."""
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return 1


def use_default_on_error(value: Any, handler: Callable[[Any], Any], info: ValidationInfo | None = None) -> Any:
    """Ask Pydantic to use the declared field default after validation fails."""
    try:
        return handler(value)
    except ValidationError:
        if not _should_salvage(value):
            raise
        if (
            info is not None
            and (field_name := info.field_name) is not None
            and (fields := _DEFAULTED_FIELDS.get()) is not None
        ):
            fields.add(field_name)
        raise PydanticUseDefault() from None


def empty_list_on_null(value: Any, _info: Any = None) -> Any:
    """Treat explicit null as the empty list for annotated receiver fields."""
    return [] if value is None else value


def skip_invalid_items(value: Any, handler: Callable[[Any], Any], _info: Any = None) -> Any:
    """Drop array items that fail validation instead of failing the whole array.

    Restores ``x-deserialize-skip-invalid-items``. Each item is validated through the field's
    own list handler, so item coercion and salvaging still apply to the survivors.

    Only wire data is skipped. An item that is already a model instance was built in local
    code, so a validation failure there is a programming error (for example passing
    ``McpServerHttp`` where the tagged ``HttpMcpServer`` is expected) and is raised instead of
    being dropped silently.
    """
    if not _LENIENT_DESERIALIZATION.get() or not isinstance(value, list):
        return handler(value)
    salvaged: list[Any] = []
    for item in value:
        try:
            salvaged.append(handler([item])[0])
        except ValidationError:
            if isinstance(item, BaseModel):
                raise
            continue
    return salvaged
