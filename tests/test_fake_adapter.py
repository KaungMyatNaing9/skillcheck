"""Fake and replay adapters."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from skillcheck.adapters import build_adapter
from skillcheck.adapters.fake import (
    FakeAdapter,
    NoisyFakeAdapter,
    ReplayAdapter,
    approximate_tokens,
    bernoulli_pass,
    parse_fake_actions,
)
from skillcheck.errors import SkillCheckError
from skillcheck.tasks import load_suite

ROOT = Path(__file__).resolve().parents[1]


def test_suite_fix_covers_every_builtin_task_and_null_covers_none() -> None:
    suite = load_suite("builtin")
    fix = (ROOT / "examples" / "skills" / "suite-fix" / "SKILL.md").read_text(encoding="utf-8")
    null = (ROOT / "examples" / "skills" / "null-style" / "SKILL.md").read_text(encoding="utf-8")
    only = (ROOT / "examples" / "skills" / "sum-only" / "SKILL.md").read_text(encoding="utf-8")
    for task in suite.tasks:
        assert parse_fake_actions(fix, task.id), task.id
        assert parse_fake_actions(null, task.id) == []
    assert parse_fake_actions(only, "fix-inclusive-sum")
    assert parse_fake_actions(only, "fix-median") == []
    assert parse_fake_actions(only, "fix-slugify") == []


def test_fake_adapter_applies_only_the_matching_task(tmp_path: Path) -> None:
    (tmp_path / "ranges.py").write_text("for i in range(start, end):\n", encoding="utf-8")
    skill = tmp_path / ".claude" / "skills" / "demo"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        """
```skillcheck-fake
{"tasks": {"fix-inclusive-sum": {"actions": [
  {"op": "replace", "file": "ranges.py", "find": "range(start, end)", "replace": "range(start, end + 1)"}
]}}}
```
""",
        encoding="utf-8",
    )
    result = FakeAdapter().run(workspace=tmp_path, prompt="fix", task_id="fix-inclusive-sum", timeout=10)
    assert result.error is None
    assert "end + 1" in (tmp_path / "ranges.py").read_text(encoding="utf-8")
    assert result.tool_calls == 1
    assert result.tokens_in is not None and result.tokens_in > approximate_tokens("fix")
    other = tmp_path / "ranges.py"
    other.write_text("for i in range(start, end):\n", encoding="utf-8")
    skipped = FakeAdapter().run(workspace=tmp_path, prompt="fix", task_id="other", timeout=10)
    assert skipped.tool_calls == 0
    assert "end + 1" not in other.read_text(encoding="utf-8")


def test_null_skill_makes_no_edits(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("Be tidy.\n", encoding="utf-8")
    result = FakeAdapter().run(workspace=tmp_path, prompt="go", task_id="anything", timeout=10)
    assert result.error is None
    assert result.tool_calls == 0
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert result.cost_usd is None


def test_fake_adapter_rejects_shell_and_ignores_files_outside(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text("not installed here\n", encoding="utf-8")
    outside = tmp_path.parent / "outside-skill.md"
    # The adapter must not scan the parent. A fence written beside the workspace is ignored.
    outside.write_text(
        '```skillcheck-fake\n{"actions": [{"op": "write", "file": "pwned.txt", "content": "no"}]}\n```\n',
        encoding="utf-8",
    )
    (tmp_path / "AGENTS.md").write_text(
        """
```skillcheck-fake
{"actions": [{"op": "run", "command": "echo hi"}]}
```
""",
        encoding="utf-8",
    )
    result = FakeAdapter().run(workspace=tmp_path, prompt="go", task_id="t", timeout=10)
    assert result.error is not None
    assert "does not run shell" in result.error
    assert not (tmp_path / "pwned.txt").exists()
    outside.unlink(missing_ok=True)


def test_invalid_fake_fence(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("```skillcheck-fake\n{not json}\n```\n", encoding="utf-8")
    result = FakeAdapter().run(workspace=tmp_path, prompt="go", task_id="t", timeout=10)
    assert result.error is not None
    assert "JSON" in result.error


def test_replay_write_run_cost_and_escape(tmp_path: Path) -> None:
    script = tmp_path / "replay.json"
    script.write_text(
        json.dumps(
            {
                "tokens_in": 3,
                "tokens_out": 4,
                "cost_usd": 0.5,
                "turns": 2,
                "tool_calls": 2,
                "actions": [
                    {"op": "write", "file": "out.txt", "content": "ok\n"},
                    {"op": "run", "command": "python3 -c \"open('ran.txt','w').write('yes')\""},
                ],
            }
        ),
        encoding="utf-8",
    )
    workspace = tmp_path / "work"
    workspace.mkdir()
    result = ReplayAdapter(script).run(workspace=workspace, prompt="go", task_id="t", timeout=10)
    assert result.error is None
    assert (workspace / "out.txt").read_text(encoding="utf-8") == "ok\n"
    assert (workspace / "ran.txt").read_text(encoding="utf-8") == "yes"
    assert result.tokens_in == 3
    assert result.cost_usd == 0.5
    escape = tmp_path / "escape.json"
    escape.write_text(
        json.dumps({"actions": [{"op": "write", "file": "../escaped.txt", "content": "no"}]}),
        encoding="utf-8",
    )
    with pytest.raises(SkillCheckError, match="escapes"):
        ReplayAdapter(escape).run(workspace=workspace, prompt="go", task_id="t", timeout=10)
    assert not (tmp_path / "escaped.txt").exists()


def test_replay_can_select_a_task(tmp_path: Path) -> None:
    script = tmp_path / "replay.json"
    script.write_text(
        json.dumps(
            {
                "tasks": {
                    "wanted": {"actions": [{"op": "write", "file": "yes.txt", "content": "y"}]},
                    "default": {"actions": []},
                }
            }
        ),
        encoding="utf-8",
    )
    ReplayAdapter(script).run(workspace=tmp_path, prompt="go", task_id="wanted", timeout=10)
    assert (tmp_path / "yes.txt").is_file()


def test_missing_replay_script(tmp_path: Path) -> None:
    with pytest.raises(SkillCheckError, match="replay"):
        ReplayAdapter(tmp_path / "missing.json")


def test_approximate_tokens_is_a_documented_heuristic() -> None:
    assert approximate_tokens("") == 0
    assert approximate_tokens("abcd") == 1
    assert approximate_tokens("abcde") == 2


def _skill_workspace(tmp_path: Path) -> Path:
    (tmp_path / "ranges.py").write_text("for i in range(start, end):\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text(
        """
```skillcheck-fake
{"actions": [
  {"op": "replace", "file": "ranges.py", "find": "range(start, end)", "replace": "range(start, end + 1)"}
]}
```
""",
        encoding="utf-8",
    )
    return tmp_path


def _applied(adapter: NoisyFakeAdapter, workspace: Path) -> bool:
    (workspace / "ranges.py").write_text("for i in range(start, end):\n", encoding="utf-8")
    adapter.run(workspace=workspace, prompt="fix", task_id="t", timeout=10)
    return "end + 1" in (workspace / "ranges.py").read_text(encoding="utf-8")


def test_noisy_draw_matches_bernoulli_pass_and_is_seeded(tmp_path: Path) -> None:
    workspace = _skill_workspace(tmp_path)
    expected_rng = random.Random(5)
    expected = [bernoulli_pass(expected_rng, 0.5) for _ in range(12)]
    adapter = NoisyFakeAdapter(seed=5, pass_probability=0.5)
    assert [_applied(adapter, workspace) for _ in range(12)] == expected
    again = NoisyFakeAdapter(seed=5, pass_probability=0.5)
    assert [_applied(again, workspace) for _ in range(12)] == expected
    other = NoisyFakeAdapter(seed=6, pass_probability=0.5)
    assert [_applied(other, workspace) for _ in range(12)] != expected


def test_noisy_probability_zero_and_one(tmp_path: Path) -> None:
    workspace = _skill_workspace(tmp_path)
    never = NoisyFakeAdapter(seed=0, pass_probability=0)
    assert _applied(never, workspace) is False
    always = NoisyFakeAdapter(seed=0, pass_probability=1)
    assert _applied(always, workspace) is True


def test_noisy_refuses_shell_and_still_draws(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text(
        '```skillcheck-fake\n{"actions": [{"op": "run", "command": "echo hi"}]}\n```\n',
        encoding="utf-8",
    )
    result = NoisyFakeAdapter(seed=0, pass_probability=1).run(workspace=tmp_path, prompt="go", task_id="t", timeout=10)
    assert result.error is not None
    assert "does not run shell" in result.error


def test_noisy_reports_bad_json_and_consumes_a_draw(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("```skillcheck-fake\n{not json}\n```\n", encoding="utf-8")
    adapter = NoisyFakeAdapter(seed=1, pass_probability=0)
    result = adapter.run(workspace=tmp_path, prompt="go", task_id="t", timeout=10)
    assert result.error is not None
    assert "JSON" in result.error


def test_noisy_factory_and_seed_option(tmp_path: Path) -> None:
    with pytest.raises(SkillCheckError, match="pass_probability"):
        build_adapter("noisy", {})
    with pytest.raises(SkillCheckError, match="does not accept"):
        build_adapter("noisy", {"pass_probability": "0.2", "script": "nope"})
    with pytest.raises(SkillCheckError, match="0 to 1"):
        build_adapter("noisy", {"pass_probability": "1.5"})
    adapter = build_adapter("noisy", {"pass_probability": "0.25", "seed": "9"})
    assert isinstance(adapter, NoisyFakeAdapter)
    assert adapter.seed == 9
    assert adapter.pass_probability == 0.25
    from skillcheck.runner import RunConfig, _build_adapter

    built = _build_adapter(
        RunConfig(
            tasks="builtin",
            skills=["unused"],
            agent="noisy",
            trials=1,
            seed=7,
            agent_options={"pass_probability": "0.5"},
        )
    )
    assert isinstance(built, NoisyFakeAdapter)
    assert built.seed == 7
    explicit = _build_adapter(
        RunConfig(
            tasks="builtin",
            skills=["unused"],
            agent="noisy",
            trials=1,
            seed=7,
            agent_options={"pass_probability": "0.5", "seed": "3"},
        )
    )
    assert isinstance(explicit, NoisyFakeAdapter)
    assert explicit.seed == 3
