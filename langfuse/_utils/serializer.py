"""@private"""

import datetime as dt
import enum
import math
import sys
from asyncio import Queue
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from json import JSONEncoder
from logging import getLogger
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, SecretBytes, SecretStr

from langfuse.media import LangfuseMedia, LangfuseMediaReference

# Attempt to import Serializable
try:
    from langchain_core.load.serializable import Serializable
except ImportError:
    # If Serializable is not available, set it to a placeholder type
    class Serializable:  # type: ignore
        pass


# Attempt to import numpy
try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore

logger = getLogger(__name__)

_MAX_SAFE_INT = 2**53 - 1
_MIN_SAFE_INT = -(2**53) + 1

_REDACTED_RUNTIME_TYPES: Optional[tuple[type[Any], ...]] = None


def _get_redacted_runtime_types() -> tuple[type[Any], ...]:
    """Lazily resolve SDK/HTTP runtime types that must not be expanded via __dict__."""
    global _REDACTED_RUNTIME_TYPES
    if _REDACTED_RUNTIME_TYPES is not None:
        return _REDACTED_RUNTIME_TYPES

    import httpx
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
        OTLPSpanExporter,
    )

    from langfuse._client.client import Langfuse
    from langfuse._client.resource_manager import LangfuseResourceManager
    from langfuse._client.span_exporter import LangfuseTransformingSpanExporter
    from langfuse._client.span_processor import LangfuseSpanProcessor
    from langfuse.api.client import AsyncLangfuseAPI, LangfuseAPI
    from langfuse.api.core.client_wrapper import BaseClientWrapper
    from langfuse.api.core.http_client import AsyncHttpClient, HttpClient

    _REDACTED_RUNTIME_TYPES = (
        Langfuse,
        LangfuseResourceManager,
        LangfuseSpanProcessor,
        LangfuseTransformingSpanExporter,
        LangfuseAPI,
        AsyncLangfuseAPI,
        BaseClientWrapper,
        HttpClient,
        AsyncHttpClient,
        OTLPSpanExporter,
        httpx.Client,
        httpx.AsyncClient,
    )
    return _REDACTED_RUNTIME_TYPES


_PROVIDER_CLIENT_TYPE_NAMES = {
    "openai": ("OpenAI", "AsyncOpenAI"),
    "anthropic": (
        "Anthropic",
        "AsyncAnthropic",
        "AnthropicBedrock",
        "AsyncAnthropicBedrock",
        "AnthropicVertex",
        "AsyncAnthropicVertex",
    ),
}


def _get_provider_client_types() -> tuple[type[Any], ...]:
    """Return the provider SDK client types whose packages are already imported.

    These clients keep credentials (API keys, AWS secret keys, access tokens) as
    plain attributes. A client can only exist once its package is imported, so
    this never imports one.
    """
    client_types = []
    for module_name, type_names in _PROVIDER_CLIENT_TYPE_NAMES.items():
        module = sys.modules.get(module_name)
        for type_name in type_names:
            client_type = getattr(module, type_name, None)
            if isinstance(client_type, type):
                client_types.append(client_type)

    return tuple(client_types)


class EventSerializer(JSONEncoder):
    _MAX_DEPTH = 20

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.seen: set[int] = set()  # Track seen objects to detect circular references
        self._depth = 0

    def default(self, obj: Any) -> Any:
        # Exact built-in scalars come back unchanged from _default_inner, so skip
        # its isinstance chain. Exact types only: a subclass may match another branch.
        obj_type = type(obj)
        if obj_type is str or obj is None or obj_type is bool:
            return obj
        if obj_type is int and _MIN_SAFE_INT <= obj <= _MAX_SAFE_INT:
            return obj
        if obj_type is float and math.isfinite(obj):
            return obj

        self._depth += 1
        try:
            return self._default_inner(obj)
        finally:
            self._depth -= 1

    def _default_inner(self, obj: Any) -> Any:
        try:
            # Mirrors the depth check and container branches below. No branch
            # before them matches an exact dict, list or tuple.
            obj_type = type(obj)
            if obj_type is dict or obj_type is list or obj_type is tuple:
                if self._depth >= self._MAX_DEPTH:
                    return f"<{obj_type.__name__}>"
                if obj_type is dict:
                    return {self.default(k): self.default(v) for k, v in obj.items()}
                return [self.default(item) for item in obj]

            if isinstance(obj, (SecretStr, SecretBytes)):
                return "<secret>"

            if isinstance(obj, (datetime)):
                # Timezone-awareness check
                return serialize_datetime(obj)

            if isinstance(obj, LangfuseMedia):
                return (
                    obj._reference_string
                    or f"<Upload handling failed for LangfuseMedia of type {obj._content_type}>"
                )

            if (
                isinstance(obj, LangfuseMediaReference)
                and obj.reference_string is not None
            ):
                return obj.reference_string

            # Check if numpy is available and if the object is a numpy scalar
            # If so, convert it to a Python scalar using the item() method
            if np is not None and isinstance(obj, np.generic):
                return self.default(obj.item())

            # Check if numpy is available and if the object is a numpy array
            # If so, convert it to a Python list using the tolist() method
            if np is not None and isinstance(obj, np.ndarray):
                return self.default(obj.tolist())

            if isinstance(obj, float) and math.isnan(obj):
                return "NaN"

            if isinstance(obj, float) and math.isinf(obj):
                return "-Infinity" if obj < 0 else "Infinity"

            if isinstance(obj, (Exception, KeyboardInterrupt)):
                return f"{type(obj).__name__}: {str(obj)}"

            # LlamaIndex StreamingAgentChatResponse and StreamingResponse is not serializable by default as it is a generator
            # Attention: These LlamaIndex objects are a also a dataclasses, so check for it first
            if "Streaming" in type(obj).__name__:
                return str(obj)

            if isinstance(obj, enum.Enum):
                return self.default(obj.value)

            if isinstance(obj, Queue):
                return type(obj).__name__

            if isinstance(obj, UUID):
                return str(obj)

            if isinstance(obj, bytes):
                try:
                    return obj.decode("utf-8")
                except UnicodeDecodeError:
                    return "<not serializable bytes>"

            if isinstance(obj, (date)):
                return obj.isoformat()

            if isinstance(obj, Path):
                return str(obj)

            # 64-bit integers might overflow the JavaScript safe integer range.
            # Since Node.js is run on the server that handles the serialized value,
            # we need to ensure that integers outside the safe range are converted to strings.
            if isinstance(obj, (int)):
                return obj if self.is_js_safe_integer(obj) else str(obj)

            # Standard JSON-encodable types
            if isinstance(obj, (str, float, type(None))):
                return obj

            if self._depth >= self._MAX_DEPTH:
                return f"<{type(obj).__name__}>"

            if is_dataclass(obj):
                return self.default(asdict(obj))  # type: ignore

            if isinstance(obj, BaseModel):
                obj.model_rebuild()

                # For LlamaIndex models, we need to rebuild the raw model as well if they include OpenAI models
                if isinstance(raw := getattr(obj, "raw", None), BaseModel):
                    raw.model_rebuild()

                # Recurse the dumped model back through default() so nested
                # non-finite floats (NaN/Inf) are converted to safe strings.
                # Returning model_dump() directly lets the json C-encoder emit
                # bare NaN/Infinity tokens, which are invalid JSON.
                return self.default(obj.model_dump())

            # if langchain is not available, the Serializable type is NoneType
            if Serializable is not type(None) and isinstance(obj, Serializable):  # type: ignore
                return self.default(obj.to_json())

            if isinstance(obj, (tuple, set, frozenset)):
                return [self.default(item) for item in obj]

            if isinstance(obj, dict):
                return {self.default(k): self.default(v) for k, v in obj.items()}

            if isinstance(obj, list):
                return [self.default(item) for item in obj]

            # Important: this needs to be always checked after str and bytes types
            # Useful for serializing protobuf messages
            if isinstance(obj, Sequence):
                return [self.default(item) for item in obj]

            # Never expand SDK/HTTP runtime objects via __slots__/__dict__, as
            # they hold credentials (secret_key, Basic Auth headers, provider API
            # keys) and large internal state.
            if isinstance(obj, _get_redacted_runtime_types()) or isinstance(
                obj, _get_provider_client_types()
            ):
                return f"<{type(obj).__name__}>"

            if hasattr(obj, "__slots__"):
                return {
                    slot: self.default(getattr(obj, slot, None))
                    for slot in obj.__slots__
                }
            elif hasattr(obj, "__dict__"):
                obj_id = id(obj)

                if obj_id in self.seen:
                    # Break on circular references
                    return type(obj).__name__
                else:
                    self.seen.add(obj_id)
                    result = {k: self.default(v) for k, v in vars(obj).items()}
                    self.seen.remove(obj_id)

                    return result

            else:
                # Return object type rather than JSONEncoder.default(obj) which simply raises a TypeError
                return f"<{type(obj).__name__}>"

        except Exception as e:
            logger.debug(
                "Serialization failed for object of type %s",
                type(obj).__name__,
                exc_info=e,
            )
            return f'"<not serializable object of type: {type(obj).__name__}>"'

    def encode(self, obj: Any) -> str:
        self.seen.clear()  # Clear seen objects before each encode call
        self._depth = 0

        try:
            return super().encode(self.default(obj))
        except Exception:
            return f'"<not serializable object of type: {type(obj).__name__}>"'  # escaping the string to avoid JSON parsing errors

    @staticmethod
    def is_js_safe_integer(value: int) -> bool:
        """Ensure the value is within JavaScript's safe range for integers.

        Python's 64-bit integers can exceed this range, necessitating this check.
        https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Number/MAX_SAFE_INTEGER
        """
        return _MIN_SAFE_INT <= value <= _MAX_SAFE_INT


def serialize_datetime(v: dt.datetime) -> str:
    def _serialize_zoned_datetime(v: dt.datetime) -> str:
        if v.tzinfo is not None and v.tzinfo.tzname(None) == dt.timezone.utc.tzname(
            None
        ):
            # UTC is a special case where we use "Z" at the end instead of "+00:00"
            return v.isoformat().replace("+00:00", "Z")
        else:
            # Delegate to the typical +/- offset format
            return v.isoformat()

    if v.tzinfo is not None:
        return _serialize_zoned_datetime(v)
    else:
        local_tz = dt.datetime.now().astimezone().tzinfo
        localized_dt = v.replace(tzinfo=local_tz)
        return _serialize_zoned_datetime(localized_dt)
