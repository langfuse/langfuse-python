"""Unit tests for batch evaluation on the v2 observations API."""

import inspect
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import httpx
import pytest

from langfuse import Langfuse
from langfuse.api import LangfuseAPI, ObservationsV2Response, ObservationV2
from langfuse.batch_evaluation import (
    DEFAULT_BATCH_EVALUATION_FIELDS,
    BatchEvaluationResumeToken,
    BatchEvaluationRunner,
    EvaluatorInputs,
)
from langfuse.experiment import Evaluation

BASE_TIME = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_observation(
    index: int,
    *,
    trace_id: Optional[str] = "default",
    is_root: bool = False,
    start_time: Optional[datetime] = None,
    observation_id: Optional[str] = None,
    parent_observation_id: Optional[str] = "default",
) -> ObservationV2:
    return ObservationV2(
        id=observation_id or f"obs-{index}",
        trace_id=f"trace-{index}" if trace_id == "default" else trace_id,
        start_time=start_time or BASE_TIME + timedelta(seconds=index),
        end_time=None,
        project_id="project",
        parent_observation_id=(
            (None if is_root else f"parent-{index}")
            if parent_observation_id == "default"
            else parent_observation_id
        ),
        type="SPAN",
        is_root_observation=is_root,
        input=json.dumps({"question": index}),
        output=f"answer {index}",
    )


class FakeObservationsApi:
    """Serves observations newest first with an index cursor, like the v2 API."""

    def __init__(self, observations: List[ObservationV2]):
        self.observations = sorted(
            observations, key=lambda o: (o.start_time, o.id), reverse=True
        )
        self.calls: List[Dict[str, Any]] = []
        self.fail_on_call: Optional[int] = None
        self.empty_page_on_call: Optional[int] = None

    def get_many(self, **kwargs: Any) -> ObservationsV2Response:
        self.calls.append(kwargs)
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise ConnectionError("fetch failed")
        if len(self.calls) == self.empty_page_on_call:
            # The API returns an empty page with a cursor when its scan deadline
            # passes before it finds matching rows.
            return ObservationsV2Response(data=[], meta={"cursor": kwargs["cursor"]})

        matching = [o for o in self.observations if self._matches(o, kwargs["filter"])]
        start = int(kwargs["cursor"]) if kwargs["cursor"] else 0
        page = matching[start : start + kwargs["limit"]]
        has_more = start + kwargs["limit"] < len(matching)
        meta = {"cursor": str(start + kwargs["limit"])} if has_more else {}
        return ObservationsV2Response(data=page, meta=meta)

    @staticmethod
    def _matches(observation: ObservationV2, filter_json: Optional[str]) -> bool:
        for condition in json.loads(filter_json) if filter_json else []:
            if condition["column"] == "isRootObservation":
                if observation.is_root_observation is not condition["value"]:
                    return False
            elif condition["column"] == "startTime":
                assert condition["operator"] == "<="
                if observation.start_time > datetime.fromisoformat(condition["value"]):
                    return False
        return True


def make_runner(observations: List[ObservationV2]):
    api = FakeObservationsApi(observations)
    client = SimpleNamespace(
        api=SimpleNamespace(observations=api),
        create_score=MagicMock(),
        flush=MagicMock(),
    )
    return BatchEvaluationRunner(client), api, client  # type: ignore[arg-type]


def mapper(*, item: ObservationV2) -> EvaluatorInputs:
    return EvaluatorInputs(input=item.input, output=item.output, metadata={})


def length_evaluator(*, input, output, **kwargs):
    return Evaluation(name="length", value=len(output))


async def run(runner: BatchEvaluationRunner, **kwargs: Any):
    kwargs.setdefault("mapper", mapper)
    kwargs.setdefault("evaluators", [length_evaluator])
    return await runner.run_async(**kwargs)


@pytest.mark.asyncio
async def test_paginates_with_cursor_and_scores_observations():
    runner, api, client = make_runner([make_observation(i) for i in range(5)])

    result = await run(runner, fetch_batch_size=2)

    assert [call["cursor"] for call in api.calls] == [None, "2", "4"]
    assert all("page" not in call for call in api.calls)
    assert all(
        call["fields"] == f"{DEFAULT_BATCH_EVALUATION_FIELDS},time"
        and call["filter"] is None
        for call in api.calls
    )
    assert result.completed is True
    assert result.has_more_items is False
    assert result.resume_token is None
    assert result.total_items_fetched == 5
    assert result.total_items_processed == 5
    assert result.total_scores_created == 5
    assert set(result.item_evaluations) == {f"obs-{i}" for i in range(5)}
    client.create_score.assert_any_call(
        observation_id="obs-3",
        trace_id="trace-3",
        name="length",
        value=len("answer 3"),
        comment=None,
        metadata={},
        data_type=None,
        config_id=None,
    )
    client.flush.assert_called_once()


@pytest.mark.asyncio
async def test_mapper_receives_raw_string_io_and_requested_fields():
    runner, api, _ = make_runner([make_observation(1)])
    seen: List[ObservationV2] = []

    def recording_mapper(*, item):
        seen.append(item)
        return mapper(item=item)

    await run(runner, mapper=recording_mapper, fields="core,io")

    assert api.calls[0]["fields"] == "core,io,time"
    assert isinstance(seen[0], ObservationV2)
    assert seen[0].input == '{"question": 1}'


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [None, ""])
async def test_unset_fields_request_the_api_defaults_plus_time(fields):
    runner, api, _ = make_runner([make_observation(1)])

    await run(runner, fields=fields)

    assert api.calls[0]["fields"] == "core,basic,time"


def test_client_and_runner_share_default_fields():
    client_default = (
        inspect.signature(Langfuse.run_batched_evaluation).parameters["fields"].default
    )
    runner_default = (
        inspect.signature(BatchEvaluationRunner.run_async).parameters["fields"].default
    )

    assert client_default == runner_default == DEFAULT_BATCH_EVALUATION_FIELDS
    assert "io" in DEFAULT_BATCH_EVALUATION_FIELDS.split(",")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"filter": "not json"}, "JSON array"),
        ({"filter": '{"tags": ["a"]}'}, "JSON array"),
    ],
)
async def test_invalid_arguments_raise_before_fetching(kwargs, message):
    runner, api, _ = make_runner([make_observation(1)])

    with pytest.raises(ValueError, match=message):
        await run(runner, **kwargs)

    assert api.calls == []


@pytest.mark.asyncio
async def test_max_items_aligns_pages_and_resume_continues_without_gaps():
    # Shared start times exercise ties that a timestamp-only resume would skip.
    observations = [
        make_observation(i, start_time=BASE_TIME + timedelta(seconds=i // 3))
        for i in range(10)
    ]
    runner, api, _ = make_runner(observations)

    first = await run(runner, max_items=5, fetch_batch_size=3)

    assert [call["limit"] for call in api.calls] == [3, 2]
    assert first.completed is True
    assert first.has_more_items is True
    assert first.total_items_fetched == 5
    token = first.resume_token
    assert token is not None
    assert token.cursor == "5"
    assert token.items_processed == 5

    second = await run(runner, resume_from=token, fetch_batch_size=3)

    assert second.resume_token is None
    assert second.has_more_items is False
    assert set(first.item_evaluations).isdisjoint(second.item_evaluations)
    assert set(first.item_evaluations) | set(second.item_evaluations) == {
        f"obs-{i}" for i in range(10)
    }


@pytest.mark.asyncio
async def test_empty_page_with_cursor_does_not_end_the_run():
    runner, api, _ = make_runner([make_observation(i) for i in range(5)])
    api.empty_page_on_call = 2

    result = await run(runner, fetch_batch_size=2)

    assert [call["cursor"] for call in api.calls] == [None, "2", "2", "4"]
    assert result.completed is True
    assert result.has_more_items is False
    assert result.resume_token is None
    assert set(result.item_evaluations) == {f"obs-{i}" for i in range(5)}


@pytest.mark.asyncio
async def test_max_items_reached_on_last_page_has_no_resume_token():
    runner, _, _ = make_runner([make_observation(i) for i in range(4)])

    result = await run(runner, max_items=4, fetch_batch_size=2)

    assert result.has_more_items is False
    assert result.resume_token is None


@pytest.mark.asyncio
async def test_fetch_failure_returns_resume_token_for_failed_page():
    runner, api, _ = make_runner([make_observation(i) for i in range(6)])
    api.fail_on_call = 2

    failed = await run(runner, fetch_batch_size=2, max_retries=0)

    assert failed.completed is False
    assert failed.total_items_processed == 2
    token = failed.resume_token
    assert token is not None
    assert token.cursor == "2"
    assert token.last_processed_id == "obs-4"

    api.fail_on_call = None
    resumed = await run(runner, fetch_batch_size=2, resume_from=token)

    assert resumed.completed is True
    assert set(resumed.item_evaluations) == {"obs-3", "obs-2", "obs-1", "obs-0"}
    assert api.calls[-1]["request_options"] == {
        "max_retries": 3,
        "timeout_in_seconds": 60,
    }


@pytest.mark.asyncio
async def test_cursor_cycle_preserves_the_last_safe_checkpoint_and_scores():
    runner, api, client = make_runner([make_observation(i) for i in range(6)])
    # A backwards cursor would make later iterations re-score earlier pages.
    pages = [
        ObservationsV2Response(data=[make_observation(i)], meta={"cursor": c})
        for i, c in [(5, "1"), (4, "2"), (3, "3"), (2, "1")]
    ]
    with patch.object(
        api, "get_many", side_effect=[*pages, AssertionError("followed a cycle")]
    ) as fetch:
        failed = await run(runner, fetch_batch_size=1)

    assert [c.kwargs["cursor"] for c in fetch.call_args_list] == [None, "1", "2", "3"]
    assert failed.completed is False
    assert failed.total_items_fetched == failed.total_items_processed == 3
    assert failed.total_scores_created == 3
    assert set(failed.item_evaluations) == {"obs-5", "obs-4", "obs-3"}
    token = failed.resume_token
    assert token is not None
    assert token.cursor == "3"
    assert token.last_processed_id == "obs-3"
    assert token.last_page_ids == ["obs-3"]
    assert token.items_processed == 3

    resumed = await run(runner, fetch_batch_size=1, resume_from=token)
    assert resumed.completed is True
    assert resumed.resume_token is None
    assert [call["cursor"] for call in api.calls] == ["3", "4", "5"]
    assert [c.kwargs["observation_id"] for c in client.create_score.call_args_list] == [
        f"obs-{i}" for i in reversed(range(6))
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("last_cursor", ["", "opaque-position"])
async def test_generated_client_checks_cursor_before_scoring(
    last_cursor: str, caplog: pytest.LogCaptureFixture
):
    runner, _, client = make_runner([])
    requested = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.params.get("cursor"))
        assert len(requested) <= 2, "unexpected extra observation request"
        cursor = "opaque-position" if len(requested) == 1 else last_cursor
        item = make_observation(3 - len(requested))
        return httpx.Response(
            200,
            json={
                "data": [item.model_dump(mode="json", by_alias=True)],
                "meta": {"cursor": cursor},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client.api = LangfuseAPI(
            base_url="http://langfuse.test",
            username="pk",
            password="sk",
            httpx_client=http,
        )
        result = await run(runner, fetch_batch_size=1)

    assert requested == [None, "opaque-position"]
    if last_cursor:
        assert result.completed is False
        assert result.resume_token is not None
        assert result.resume_token.cursor == "opaque-position"
        assert client.create_score.call_count == 1
        assert "repeated cursor" in caplog.text
        assert "opaque-position" not in caplog.text
    else:
        assert result.completed is True
        assert result.resume_token is None
        assert client.create_score.call_count == 2


@pytest.mark.asyncio
async def test_stalled_empty_pages_on_resume_do_not_advance_the_checkpoint():
    runner, api, client = make_runner([make_observation(i) for i in range(3)])
    first = await run(runner, max_items=1)
    token = first.resume_token
    assert token is not None
    stalled = ObservationsV2Response(data=[], meta={"cursor": token.cursor})
    with patch.object(
        api, "get_many", side_effect=[stalled] * 4 + [AssertionError("no progress")]
    ) as fetch:
        failed = await run(runner, resume_from=token, max_items=1)

    assert fetch.call_count == 4
    assert failed.completed is False
    assert failed.total_items_fetched == failed.total_scores_created == 0
    assert failed.resume_token is not None
    assert failed.resume_token.cursor == token.cursor
    assert failed.resume_token.items_processed == token.items_processed
    assert failed.resume_token.last_page_ids == token.last_page_ids
    assert client.create_score.call_count == 1


@pytest.mark.asyncio
async def test_resume_without_cursor_falls_back_to_start_time_bound():
    tied_time = BASE_TIME + timedelta(seconds=3)
    runner, api, _ = make_runner(
        [make_observation(i) for i in range(5)]
        + [make_observation(9, observation_id="obs-tied", start_time=tied_time)]
    )
    token = BatchEvaluationResumeToken(
        filter=None,
        last_processed_timestamp=(BASE_TIME + timedelta(seconds=3)).isoformat(),
        last_processed_id="obs-3",
        items_processed=2,
    )

    result = await run(runner, resume_from=token)

    assert json.loads(api.calls[0]["filter"]) == [
        {
            "type": "datetime",
            "column": "startTime",
            "operator": "<=",
            "value": token.last_processed_timestamp,
        }
    ]
    assert api.calls[0]["cursor"] is None
    assert set(result.item_evaluations) == {"obs-tied", "obs-2", "obs-1", "obs-0"}


@pytest.mark.asyncio
async def test_resume_reuses_the_token_filter_and_rejects_a_different_one():
    runner, api, _ = make_runner([make_observation(i) for i in range(4)])
    token_filter = json.dumps(
        [{"type": "string", "column": "name", "operator": "=", "value": "x"}]
    )
    token = BatchEvaluationResumeToken(
        filter=token_filter,
        cursor="2",
        last_processed_timestamp=BASE_TIME.isoformat(),
        last_processed_id="obs-2",
        items_processed=2,
    )
    api._matches = lambda observation, filter_json: True  # type: ignore[method-assign]

    await run(runner, resume_from=token)
    assert json.loads(api.calls[0]["filter"]) == json.loads(token_filter)

    with pytest.raises(ValueError, match="different filter"):
        await run(runner, resume_from=token, filter="[]")


@pytest.mark.asyncio
async def test_observation_scores_can_be_duplicated_onto_trace():
    runner, _, client = make_runner([make_observation(1)])

    result = await run(runner, _add_observation_scores_to_trace=True)

    assert result.total_scores_created == 2
    targets = [
        (call.kwargs.get("observation_id"), call.kwargs["trace_id"])
        for call in client.create_score.call_args_list
    ]
    assert targets == [("obs-1", "trace-1"), (None, "trace-1")]


@pytest.mark.asyncio
async def test_item_failures_and_evaluator_failures_are_tracked():
    observations = [make_observation(1), make_observation(2, trace_id=None)]
    runner, _, client = make_runner(observations)

    def failing_evaluator(**kwargs):
        raise RuntimeError("boom")

    def composite(*, evaluations, **kwargs):
        return Evaluation(name="composite", value=len(evaluations))

    result = await run(
        runner,
        evaluators=[length_evaluator, failing_evaluator],
        composite_evaluator=composite,
    )

    assert result.total_items_processed == 1
    assert result.failed_item_ids == ["obs-2"]
    assert result.error_summary == {"ValueError": 1}
    assert result.total_evaluations_failed == 1
    assert result.total_composite_scores_created == 1
    assert [e.name for e in result.item_evaluations["obs-1"]] == [
        "length",
        "composite",
    ]
    stats = {s.name: s for s in result.evaluator_stats}
    assert stats["failing_evaluator"].failed_runs == 1
    assert stats["length_evaluator"].successful_runs == 1
    assert client.create_score.call_count == 2


@pytest.mark.asyncio
async def test_async_mapper_and_evaluator_are_awaited():
    runner, _, _ = make_runner([make_observation(1)])

    async def async_mapper(*, item):
        return mapper(item=item)

    async def async_evaluator(*, output, **kwargs):
        return [Evaluation(name="a", value=1), Evaluation(name="b", value=2)]

    result = await run(runner, mapper=async_mapper, evaluators=[async_evaluator])

    assert result.total_scores_created == 2


@pytest.mark.asyncio
async def test_duplicate_rows_for_one_observation_are_evaluated_once():
    # The events table can briefly return several rows for the same observation.
    stale = make_observation(1)
    fresh = make_observation(1).model_copy(
        update={"output": "fresh answer", "updated_at": BASE_TIME + timedelta(hours=1)}
    )
    runner, _, client = make_runner([make_observation(0), stale, fresh])
    seen: List[ObservationV2] = []

    def recording_mapper(*, item):
        seen.append(item)
        return mapper(item=item)

    result = await run(runner, mapper=recording_mapper, fetch_batch_size=2)

    assert sorted(item.id for item in seen) == ["obs-0", "obs-1"]
    assert [item.output for item in seen if item.id == "obs-1"] == ["fresh answer"]
    assert result.total_items_processed == 2
    assert client.create_score.call_count == 2


@pytest.mark.asyncio
async def test_resume_skips_duplicate_rows_split_across_the_page_boundary():
    duplicate = make_observation(2).model_copy(
        update={"updated_at": BASE_TIME + timedelta(hours=1)}
    )
    runner, _, client = make_runner(
        [make_observation(i) for i in range(5)] + [duplicate]
    )

    first = await run(runner, max_items=3, fetch_batch_size=3)
    assert first.resume_token is not None
    assert first.resume_token.last_page_ids == ["obs-2", "obs-3", "obs-4"]

    await run(runner, resume_from=first.resume_token, fetch_batch_size=3)

    scored_ids = [
        call.kwargs["observation_id"] for call in client.create_score.call_args_list
    ]
    assert sorted(scored_ids) == [f"obs-{i}" for i in range(5)]


@pytest.mark.asyncio
async def test_duplicate_rows_split_across_an_empty_page_are_evaluated_once():
    duplicate = make_observation(2).model_copy(
        update={"updated_at": BASE_TIME + timedelta(hours=1)}
    )
    runner, api, client = make_runner(
        [make_observation(i) for i in range(4)] + [duplicate]
    )
    api.empty_page_on_call = 2

    await run(runner, fetch_batch_size=2)

    scored_ids = [
        call.kwargs["observation_id"] for call in client.create_score.call_args_list
    ]
    assert sorted(scored_ids) == [f"obs-{i}" for i in range(4)]
