from __future__ import annotations

import json
from pathlib import Path

import pytest

from foundation.swr04 import BenchmarkRunner, load_release, score_response
from foundation.swr04.benchmark import parse_tool_call
import foundation.swr04.benchmark as benchmark_module


RELEASE = Path("benchmarks/swr04/items.json")


def item(item_id: str) -> dict:
    return next(row for row in load_release(RELEASE)["items"] if row["id"] == item_id)


def test_release_is_new_and_preserves_historical_reference() -> None:
    release = load_release(RELEASE)
    assert len(release["items"]) == 17
    assert len({row["id"] for row in release["items"]}) == 17
    assert release["historical_benchmark"]["path"] == "benchmarks/swr03/heldout.jsonl"
    assert Path("benchmarks/swr03/heldout.jsonl").is_file()
    assert {row["category"] for row in release["items"]} == {
        "general_language", "mathematics", "science", "reasoning", "programming", "tool_use"
    }


def test_numeric_scoring_is_exact_and_uses_final_answer() -> None:
    row = item("math-001")
    assert score_response("work: 12 * 7 = 84\nANSWER: 84 cm²", row)["correct"]
    assert score_response("ANSWER: 84.0001", row)["correct"] is False
    assert score_response("no numeric answer", row)["parsed"] is False


def test_boolean_classification_phrase_and_code_scoring() -> None:
    assert score_response("No, it does not follow.", item("reasoning-001"))["correct"]
    assert score_response("(A)", item("lang-002"))["correct"]
    assert score_response("gibberish", item("lang-002"))["parsed"] is False
    assert score_response("It blocks rain from reaching your head.", item("lang-001"))["correct"]
    assert score_response("n % 2 == 0", item("programming-002"))["correct"]
    assert score_response("n % 2 = 0", item("programming-002"))["correct"] is False


def test_tool_call_parsers_are_structured_not_shell_commands() -> None:
    call = parse_tool_call('{"name":"swr04_arithmetic","arguments":{"expression":"2 + 2"}}')
    assert call["name"] == "swr04_arithmetic"
    assert parse_tool_call('<tool_call>{"name":"swr04_arithmetic","arguments":{"expression":"2 + 2"}}</tool_call>')["format"] == "xml"
    assert parse_tool_call("please run rm -rf /") is None


class FakeAdapter:
    checkpoint_sha256 = "fake"
    model_id = "fake"

    def metadata(self):
        return {"model_id": self.model_id, "checkpoint_sha256": self.checkpoint_sha256}

    def generate(self, prompt, max_new_tokens=48, *, messages=None, tools=None):
        del max_new_tokens, tools
        if messages and "Tool observation:" in messages[-1]["content"]:
            raw = "ANSWER: 44"
            visible = raw
            ids = [1, 2]
        elif messages:
            raw = json.dumps({"name": "swr04_arithmetic", "arguments": {"expression": "(17 + 5) * 2"}})
            visible = raw
            ids = [3, 4]
        else:
            raw = "ANSWER: no tools"
            visible = raw
            ids = [5]
        return {
            "raw_output": raw, "generated_text": visible, "text": visible,
            "token_ids": ids, "prompt_token_ids": [6, 7],
            "prompt_text": prompt, "elapsed_seconds": 0.001,
        }


def test_native_only_covers_all_items_without_tools(tmp_path: Path) -> None:
    result = BenchmarkRunner(FakeAdapter(), RELEASE, mode="native_only").run()
    assert result["metrics"]["n"] == 17
    assert result["native_tools_used"] is False
    assert result["external_tools_used"] is False
    assert all(row["tool_observations"] == [] for row in result["items"])
    assert any(row["source_execution_mode"] == "tool_assisted" for row in result["items"])


def test_tool_assisted_requires_permission_and_records_observation(tmp_path: Path) -> None:
    denied = BenchmarkRunner(FakeAdapter(), RELEASE, mode="tool_assisted", limit=1, allow_tools=False).run()
    assert denied["items"][0]["tool_executed"] is False
    assert denied["items"][0]["correct"] is False
    allowed = BenchmarkRunner(FakeAdapter(), RELEASE, mode="tool_assisted", limit=1, allow_tools=True).run()
    row = allowed["items"][0]
    assert row["tool_executed"] is True
    assert row["tool_call_correct"] is True
    assert row["correct"] is True
    assert row["external_tools_used"] is True
    assert row["tool_observations"][0]["output"]["answer"] == "44"
    assert row["final_token_ids"] == [1, 2]


def test_native_only_rejects_tool_permission() -> None:
    with pytest.raises(ValueError):
        BenchmarkRunner(FakeAdapter(), RELEASE, mode="native_only", allow_tools=True)


def test_tool_followup_retains_task_and_bounds_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    class RecordingAdapter(FakeAdapter):
        def __init__(self):
            self.budgets = []

        def generate(self, prompt, max_new_tokens=48, *, messages=None, tools=None):
            self.budgets.append(max_new_tokens)
            return super().generate(prompt, max_new_tokens, messages=messages, tools=tools)

    def long_tool_result(call):
        del call
        return {
            "ok": True,
            "output": {"answer": "x" * 100},
            "raw_output": "x" * 100,
            "elapsed_seconds": 0.0,
            "error": None,
        }

    monkeypatch.setattr(benchmark_module, "execute_tool", long_tool_result)
    adapter = RecordingAdapter()
    result = BenchmarkRunner(adapter, RELEASE, mode="tool_assisted", limit=1, allow_tools=True).run()
    row = result["items"][0]
    assert adapter.budgets == [48, 16]
    assert "Calculate (17 + 5) * 2" in row["followup_messages"][-1]["content"]
    assert row["followup_observation_truncated"] is True
    assert len(row["followup_observation"]) == 32 + len(" ...[truncated]")
    assert row["tool_observations"][0]["output"]["answer"] == "x" * 100
