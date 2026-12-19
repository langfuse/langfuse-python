"""Asynchronous Throng planning tasks for Langfuse experiments."""

import asyncio
import json
import os
import signal
from pathlib import Path
from typing import Any

from langfuse.experiment import ExperimentItem, TaskFunction

_RELEASE = "aqua:Mattbusel/throng@0.5.20"


async def _execute(root: Path, *args: str, prompt: str | None = None) -> bytes:
    process = await asyncio.create_subprocess_exec(
        *args,
        cwd=root,
        start_new_session=True,
        stdin=asyncio.subprocess.PIPE
        if prompt is not None
        else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await process.communicate(
            prompt.encode() if prompt is not None else None
        )
    except (TimeoutError, asyncio.CancelledError, OSError):
        # A tool can still hold stdout after the CLI exits. Terminate the
        # dedicated group even if the direct child already has a return code.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()
        raise
    if process.returncode:
        raise RuntimeError(
            "Throng task failed. Check the CLI installation and model configuration."
        )
    return stdout


def create_throng_task(
    repository: str | Path, *, install: bool = False, timeout: float = 300
) -> TaskFunction:
    """Evaluate a repository plan for each string input in an experiment.

    Example:
        from langfuse import get_client
        from langfuse.throng import create_throng_task

        get_client().run_experiment(
            name="Migration review",
            data=[{"input": "Plan the schema migration."}],
            task=create_throng_task("/trusted/repo", install=True),
            max_concurrency=1,
        )

    Requires a POSIX environment for process group cleanup.
    Use a trusted isolated checkout. Throng plan mode can use tools, retain
    sessions and send context to the configured model provider, which may bill
    for requests. Langfuse records experiment inputs and outputs. By default
    install Throng on PATH first. Setting install=True lets mise install the
    pinned GitHub release at task execution. Timeout covers setup and inference.
    """
    if os.name != "posix":
        raise NotImplementedError("Throng tasks require POSIX process groups")
    root = Path(repository).resolve(strict=True)
    if not root.is_dir() or timeout <= 0:
        raise ValueError("Expected a repository directory and positive timeout")

    async def task(*, item: ExperimentItem, **kwargs: dict[str, Any]) -> str:
        prompt = item.get("input") if isinstance(item, dict) else item.input
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a non-empty string as the experiment input")
        if any(
            (root / p).exists()
            for p in (".mcp.json", ".throng/config.toml", ".throng/mcp.json")
        ):
            raise ValueError(
                "Use a checkout without repository Throng or MCP configuration"
            )
        try:
            async with asyncio.timeout(timeout):
                executable = "throng"
                if install:
                    # Resolve first so cancellation reaches the agent directly.
                    await _execute(root, "mise", "--no-config", "install", _RELEASE)
                    path = await _execute(
                        root,
                        "mise",
                        "--no-config",
                        "which",
                        "--tool",
                        _RELEASE,
                        "throng",
                    )
                    executable = path.decode().strip()
                    if not Path(executable).is_absolute():
                        raise RuntimeError(
                            "Could not resolve the installed Throng executable"
                        )
                raw = await _execute(
                    root,
                    executable,
                    "--repo",
                    ".",
                    "--mode",
                    "plan",
                    "--json",
                    "-p",
                    "-",
                    prompt=prompt,
                )
        except TimeoutError:
            raise RuntimeError("Throng task timed out") from None
        except (OSError, UnicodeError):
            raise RuntimeError(
                "Could not start Throng. Check the configured tools."
            ) from None

        # Keep raw tool output and partial plans out of experiment results.
        try:
            result = json.loads(raw.rstrip().splitlines()[-1])
            outcome = result["outcome"]
            plan = outcome["text"]
            if (
                result["type"] == "result"
                and result["exit_code"] == 0
                and not outcome.get("stopped")
                and isinstance(plan, str)
                and plan.strip()
            ):
                return plan
        except (IndexError, KeyError, TypeError, ValueError):
            pass
        raise RuntimeError("Throng returned no complete plan")

    return task
