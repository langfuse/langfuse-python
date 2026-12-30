"""Unit tests for numeric value coercion in Langfuse.create_score (#2057)."""

from __future__ import annotations

import decimal
import fractions
import json
from typing import Any

import pytest

from langfuse import Langfuse
from langfuse._utils.serializer import EventSerializer


class _BoolLikeScalar:
    """Minimal stand-in for numpy.bool_(True) without requiring numpy."""

    def __init__(self, flag: bool) -> None:
        self._flag = flag

    def __float__(self) -> float:
        return 1.0 if self._flag else 0.0


def _capture_score_value(value: Any) -> Any:
    lf = Langfuse(
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        base_url="http://127.0.0.1:9",
    )
    sent: list[dict[str, Any]] = []
    lf._resources.add_score_task = lambda score, **kw: sent.append(score)  # type: ignore[assignment]
    try:
        lf.create_score(name="accuracy", value=value, trace_id="0" * 31 + "1")
    finally:
        lf.shutdown()
    assert len(sent) == 1
    return json.loads(json.dumps(sent[0], cls=EventSerializer))["value"]


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (True, 1.0),
        (False, 0.0),
        (3, 3.0),
        (0.5, 0.5),
        (decimal.Decimal("0.75"), 0.75),
        (fractions.Fraction(1, 4), 0.25),
        (_BoolLikeScalar(True), 1.0),
        (_BoolLikeScalar(False), 0.0),
        ("positive", "positive"),
    ],
)
def test_create_score_coerces_numeric_types_to_float(
    raw_value: Any, expected: Any
) -> None:
    result = _capture_score_value(raw_value)
    assert result == expected
    assert type(result) is type(expected)


def test_create_score_coerces_numpy_scalars() -> None:
    np = pytest.importorskip("numpy")
    assert _capture_score_value(np.bool_(True)) == 1.0
    assert type(_capture_score_value(np.bool_(True))) is float
    assert _capture_score_value(np.int64(3)) == 3.0
    assert type(_capture_score_value(np.int64(3))) is float
    assert _capture_score_value(np.float32(0.5)) == 0.5
    assert type(_capture_score_value(np.float32(0.5))) is float
