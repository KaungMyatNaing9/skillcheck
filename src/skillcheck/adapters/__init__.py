"""Agent adapters and the factory the CLI uses."""

from __future__ import annotations

import math
from pathlib import Path

from skillcheck.adapters.base import AgentAdapter
from skillcheck.adapters.command import CommandAdapter
from skillcheck.adapters.fake import FakeAdapter, NoisyFakeAdapter, ReplayAdapter
from skillcheck.adapters.openai_agent import build_openai_adapter
from skillcheck.errors import SkillCheckError

_OPENAI_OPTIONS = {
    "model",
    "base_url",
    "api_key",
    "max_turns",
    "temperature",
    "request_timeout",
    "input_usd_per_million",
    "output_usd_per_million",
}


def build_adapter(name: str, options: dict[str, str]) -> AgentAdapter:
    """Construct an adapter. Unknown options are errors so typos do not disappear."""
    key = name.strip().lower()
    if key == "fake":
        _reject_unknown(options, set(), "fake")
        return FakeAdapter()
    if key == "noisy":
        _reject_unknown(options, {"pass_probability", "seed"}, "noisy")
        return NoisyFakeAdapter(
            seed=_parse_seed(options.get("seed", "0")),
            pass_probability=_parse_probability(options.get("pass_probability")),
        )
    if key == "replay":
        _reject_unknown(options, {"script"}, "replay")
        script = options.get("script")
        if not script:
            raise SkillCheckError("The replay adapter needs --agent-opt script=PATH.")
        return ReplayAdapter(Path(script).expanduser().resolve())
    if key == "command":
        _reject_unknown(options, {"command"}, "command")
        command = options.get("command")
        if not command:
            raise SkillCheckError("The command adapter needs --agent-opt command=TEMPLATE.")
        return CommandAdapter(command)
    if key in {"openai", "openai-compatible"}:
        _reject_unknown(options, _OPENAI_OPTIONS, "openai")
        return build_openai_adapter(options)
    raise SkillCheckError(f"Unknown agent adapter {name!r}. Choose fake, noisy, replay, command, or openai.")


def _parse_probability(value: str | None) -> float:
    if value is None or value.strip() == "":
        raise SkillCheckError("The noisy adapter needs --agent-opt pass_probability=P, with P from 0 to 1.")
    try:
        probability = float(value)
    except ValueError as exc:
        raise SkillCheckError(f"pass_probability must be a number from 0 to 1, got {value!r}.") from exc
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise SkillCheckError(f"pass_probability must be a number from 0 to 1, got {value!r}.")
    return probability


def _parse_seed(value: str) -> int:
    try:
        seed = int(value)
    except ValueError as exc:
        raise SkillCheckError(f"The noisy adapter seed must be an integer, got {value!r}.") from exc
    return seed


def _reject_unknown(options: dict[str, str], allowed: set[str], adapter: str) -> None:
    unknown = sorted(set(options) - allowed)
    if unknown:
        raise SkillCheckError(f"The {adapter} adapter does not accept option(s): {', '.join(unknown)}.")
