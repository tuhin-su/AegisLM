"""Tests for the agentic SFT / tool-use trajectory data pipeline."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from aegislm.data.agent_sft import (
    format_for_aegislm_sft,
    format_for_openai_sft,
    iter_local_records,
    normalize_trajectory,
    prepare_agent_sft_data,
)


def _sample_tool_trajectory(question: str = "Find papers on LoRA") -> dict:
    return {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search_arxiv",
                    "description": "Search arXiv papers",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "You are an autonomous research agent."},
            {"role": "user", "content": question},
            {
                "role": "assistant",
                "content": "Let me search arXiv for relevant papers.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search_arxiv", "arguments": '{"query": "LoRA"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "name": "search_arxiv",
                "tool_call_id": "call_1",
                "content": "Found Hu et al. (2021): LoRA: Low-Rank Adaptation of Large Language Models.",
            },
            {
                "role": "assistant",
                "content": "The foundational paper is Hu et al. (2021) on LoRA.",
            },
        ],
    }


def test_normalize_sharegpt_and_tool_calls() -> None:
    raw = {
        "conversations": [
            {"from": "human", "value": "Search for FlashAttention."},
            {
                "from": "gpt",
                "value": "",
                "tool_calls": [{"name": "web_search", "arguments": {"q": "FlashAttention"}}],
            },
            {"from": "observation", "value": "Dao et al. (2022) introduced IO-aware attention."},
            {"from": "gpt", "value": "FlashAttention was introduced by Dao et al. (2022)."},
        ]
    }
    norm = normalize_trajectory(raw)
    assert norm["tool_call_count"] == 1
    assert [m["role"] for m in norm["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert norm["messages"][1]["tool_calls"][0]["function"]["name"] == "web_search"


def test_normalize_rejects_invalid_records() -> None:
    with pytest.raises(ValueError):
        normalize_trajectory({"messages": []})
    with pytest.raises(ValueError):
        normalize_trajectory({"messages": [{"role": "user", "content": "hi"}]})
    with pytest.raises(ValueError):
        normalize_trajectory({"messages": [{"role": "moderator", "content": "hi"}]})


def test_format_for_aegislm_and_openai() -> None:
    canonical = normalize_trajectory(_sample_tool_trajectory())

    aegis = format_for_aegislm_sft(canonical)
    roles = {m["role"] for m in aegis["messages"]}
    assert roles <= {"system", "user", "assistant"}
    assert "<tools>" in aegis["messages"][0]["content"]
    assert "<tool_call>" in aegis["messages"][2]["content"]
    assert "<tool_result name=\"search_arxiv\">" in aegis["messages"][3]["content"]

    openai = format_for_openai_sft(canonical)
    assert "tools" in openai
    assert openai["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"query": "LoRA"}


def test_pipeline_dedup_filter_and_split(tmp_path: Path) -> None:
    records = [
        _sample_tool_trajectory("Question 1 about transformers"),
        _sample_tool_trajectory("Question 1 about transformers"),  # duplicate
        _sample_tool_trajectory("Question 2 about state space models"),
        _sample_tool_trajectory("Question 3 about retrieval augmented generation"),
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]},  # no tool call
        {"messages": []},  # invalid
    ]
    manifest = prepare_agent_sft_data(
        records=records,
        output_dir=tmp_path / "out",
        output_format="aegislm",
        require_tool_calls=True,
        val_ratio=0.34,
        seed=7,
    )
    stats = manifest["stats"]
    assert stats["total_read"] == 6
    assert stats["invalid_records"] == 1
    assert stats["filtered_quality"] == 1
    assert stats["duplicates_removed"] == 1
    assert stats["kept_records"] == 3
    assert stats["train_records"] + stats["val_records"] == 3
    assert (tmp_path / "out" / "sft_train.jsonl").exists()
    assert (tmp_path / "out" / "sft_val.jsonl").exists()
    assert (tmp_path / "out" / "manifest.json").exists()


def test_script_prepare_agent_sft_compiles_and_processes_local(tmp_path: Path) -> None:
    in_file = tmp_path / "raw_trajectories.jsonl"
    out_dir = tmp_path / "processed"
    rows = [
        _sample_tool_trajectory("Summarize DPO"),
        _sample_tool_trajectory("Summarize GRPO"),
    ]
    in_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    loaded = list(iter_local_records([in_file]))
    assert len(loaded) == 2

    subprocess.run(
        [sys.executable, "-m", "py_compile", "scripts/prepare_agent_sft.py"],
        check=True,
    )
    manifest = prepare_agent_sft_data(
        records=loaded,
        output_dir=out_dir,
        output_format="openai",
        val_ratio=0.5,
    )
    assert manifest["output_format"] == "openai"
    assert manifest["stats"]["kept_records"] == 2
    assert (out_dir / "sft_train.jsonl").exists()
    assert (out_dir / "sft_val.jsonl").exists()
