import asyncio
import json
import os
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from langfuse.experiment import _run_task
from langfuse.throng import create_throng_task


def process(output, status=0):
    return Mock(
        returncode=status,
        communicate=AsyncMock(return_value=(output, None)),
        wait=AsyncMock(),
    )


pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="requires POSIX process groups"
)


@pytest.mark.parametrize("install", [False, True])
def test_run_task(monkeypatch, tmp_path, install):
    prompt = "--edit\n$(echo test)"
    agent = process(
        b'{"type":"session.turn"}\n'
        + json.dumps(
            {
                "type": "result",
                "exit_code": 0,
                "outcome": {"text": "plan", "stopped": None},
            }
        ).encode()
    )
    path = str(tmp_path / "throng") if install else "throng"
    launch = AsyncMock(
        side_effect=[process(b""), process(path.encode()), agent]
        if install
        else [agent]
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    task = create_throng_task(tmp_path, install=install)
    launch.assert_not_called()
    item = {"input": prompt} if install else SimpleNamespace(input=prompt)
    assert asyncio.run(_run_task(task, item)) == "plan"
    if install:
        assert launch.await_args_list[0].args == (
            "mise",
            "--no-config",
            "install",
            "aqua:Mattbusel/throng@0.5.20",
        )
        assert launch.await_args_list[1].args == (
            "mise",
            "--no-config",
            "which",
            "--tool",
            "aqua:Mattbusel/throng@0.5.20",
            "throng",
        )
    assert launch.await_args.kwargs["start_new_session"] is True
    assert launch.await_args.args == (
        path,
        "--repo",
        ".",
        "--mode",
        "plan",
        "--json",
        "-p",
        "-",
    )
    agent.communicate.assert_awaited_once_with(prompt.encode())


@pytest.mark.parametrize(
    "data,status",
    [
        (b"private", 1),
        (b"", 0),
        (b"private", 0),
        (
            b'{"type":"result","exit_code":0,"outcome":{"text":"private","stopped":"budget"}}',
            0,
        ),
    ],
)
def test_failure_does_not_expose_output(monkeypatch, tmp_path, data, status):
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", AsyncMock(return_value=process(data, status))
    )
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(_run_task(create_throng_task(tmp_path), {"input": "Review"}))
    assert "private" not in str(exc.value)


@pytest.mark.parametrize("failure", [asyncio.CancelledError, BufferError])
def test_communication_failure_reaps_process(monkeypatch, tmp_path, failure):
    agent = process(b"", None)
    kill_group = Mock()
    monkeypatch.setattr(os, "killpg", kill_group)
    agent.pid = 123
    agent.communicate.side_effect = failure()
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", AsyncMock(return_value=agent)
    )
    with pytest.raises(failure):
        asyncio.run(_run_task(create_throng_task(tmp_path), {"input": "Review"}))
    kill_group.assert_called_once_with(123, signal.SIGKILL)
    agent.wait.assert_awaited_once()


def test_rejects_configuration_before_install(monkeypatch, tmp_path):
    launch = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    task = create_throng_task(tmp_path, install=True)
    with pytest.raises(ValueError, match="input"):
        asyncio.run(_run_task(task, {"input": 123}))
    (tmp_path / ".mcp.json").write_text("{}")
    with pytest.raises(ValueError, match="MCP"):
        asyncio.run(_run_task(task, {"input": "Review"}))
    launch.assert_not_called()
