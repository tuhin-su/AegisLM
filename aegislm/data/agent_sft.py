"""Simple function-based agentic SFT & tool-use trajectory data pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable, Literal, Optional

OutputFormat = Literal["aegislm", "openai"]

_VALID_ROLES = {"system", "user", "assistant", "tool"}
_SHAREGPT_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "observation": "tool",
    "tool": "tool",
    "function": "tool",
}
_WHITESPACE_RE = re.compile(r"\s+")


def _parse_json_or_str(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        if "function" in call and isinstance(call["function"], dict):
            fn = call["function"]
            name = str(fn.get("name", "")).strip()
            arguments = _parse_json_or_str(fn.get("arguments", {}))
        else:
            name = str(call.get("name", "")).strip()
            arguments = _parse_json_or_str(call.get("arguments", {}))

        if not name:
            continue
        if not isinstance(arguments, dict):
            arguments = {"raw": arguments}

        normalized.append(
            {
                "id": str(call.get("id") or f"call_{idx}"),
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    return normalized


def normalize_trajectory(record: dict[str, Any]) -> dict[str, Any]:
    """Convert raw messages or ShareGPT conversations into one clean format."""
    if not isinstance(record, dict):
        raise ValueError("Trajectory record must be a JSON object")

    raw_messages = record.get("messages")
    if raw_messages is None:
        raw_messages = record.get("conversations")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("Record must contain a non-empty 'messages' or 'conversations' list")

    tools = record.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise ValueError("'tools' must be a list when provided")

    canonical_messages: list[dict[str, Any]] = []
    has_assistant = False
    tool_call_count = 0

    for msg in raw_messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be a dict")

        raw_role = str(msg.get("role") or msg.get("from") or "").strip().lower()
        role = _SHAREGPT_ROLE_MAP.get(raw_role, raw_role)
        if role not in _VALID_ROLES:
            raise ValueError(f"Unsupported role: {raw_role!r}")

        content = msg.get("content")
        if content is None:
            content = msg.get("value", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        content = content.strip()

        tool_calls = _normalize_tool_calls(msg.get("tool_calls"))
        if role == "assistant":
            has_assistant = True
            tool_call_count += len(tool_calls)
            if not content and not tool_calls:
                raise ValueError("Assistant message must have non-empty content or tool_calls")
        elif not content:
            raise ValueError(f"Message content for role '{role}' must be non-empty")

        normalized_msg: dict[str, Any] = {"role": role, "content": content}
        if tool_calls:
            normalized_msg["tool_calls"] = tool_calls
        if role == "tool" and msg.get("name"):
            normalized_msg["name"] = str(msg["name"])
        if role == "tool" and msg.get("tool_call_id"):
            normalized_msg["tool_call_id"] = str(msg["tool_call_id"])

        canonical_messages.append(normalized_msg)

    if not has_assistant:
        raise ValueError("Trajectory must contain at least one assistant turn")

    out: dict[str, Any] = {"messages": canonical_messages, "tool_call_count": tool_call_count}
    if tools:
        out["tools"] = tools
    if isinstance(record.get("metadata"), dict):
        out["metadata"] = record["metadata"]
    return out


def format_for_aegislm_sft(trajectory: dict[str, Any]) -> dict[str, Any]:
    """Turn tool calls and results into <tool_call> and <tool_result> text blocks."""
    formatted: list[dict[str, str]] = []

    if trajectory.get("tools"):
        tools_json = json.dumps(trajectory["tools"], ensure_ascii=False)
        tools_prefix = f"Available tools:\n<tools>\n{tools_json}\n</tools>"
        if trajectory["messages"][0]["role"] == "system":
            first_sys = trajectory["messages"][0]["content"]
            formatted.append({"role": "system", "content": f"{first_sys}\n\n{tools_prefix}"})
            start_idx = 1
        else:
            formatted.append({"role": "system", "content": tools_prefix})
            start_idx = 0
    else:
        start_idx = 0

    for msg in trajectory["messages"][start_idx:]:
        role = msg["role"]
        content = msg["content"]

        if role == "assistant":
            parts: list[str] = []
            if content:
                parts.append(content)
            for call in msg.get("tool_calls", []):
                payload = json.dumps(call["function"], ensure_ascii=False)
                parts.append(f"<tool_call>\n{payload}\n</tool_call>")
            formatted.append({"role": "assistant", "content": "\n".join(parts)})
        elif role == "tool":
            tool_name = msg.get("name", "tool")
            obs_text = f"<tool_result name=\"{tool_name}\">\n{content}\n</tool_result>"
            if formatted and formatted[-1]["role"] == "user":
                formatted[-1]["content"] = f"{formatted[-1]['content']}\n\n{obs_text}"
            else:
                formatted.append({"role": "user", "content": obs_text})
        else:
            if formatted and formatted[-1]["role"] == role:
                formatted[-1]["content"] = f"{formatted[-1]['content']}\n\n{content}"
            else:
                formatted.append({"role": role, "content": content})

    result: dict[str, Any] = {"messages": formatted}
    if "metadata" in trajectory:
        result["metadata"] = trajectory["metadata"]
    return result


def format_for_openai_sft(trajectory: dict[str, Any]) -> dict[str, Any]:
    """Keep native tools and tool_calls for standard OpenAI-style SFT."""
    out: dict[str, Any] = {"messages": trajectory["messages"]}
    if "tools" in trajectory:
        out["tools"] = trajectory["tools"]
    if "metadata" in trajectory:
        out["metadata"] = trajectory["metadata"]
    return out


def prepare_agent_sft_data(
    records: Iterable[dict[str, Any]],
    output_dir: str | Path,
    output_format: OutputFormat = "aegislm",
    min_turns: int = 2,
    max_turns: int = 40,
    min_chars: int = 20,
    require_tool_calls: bool = False,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Clean, validate, deduplicate, and split agentic SFT trajectories."""
    if output_format not in ("aegislm", "openai"):
        raise ValueError(f"Unsupported output_format: {output_format}")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0.0, 1.0)")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "total_read": 0,
        "invalid_records": 0,
        "filtered_quality": 0,
        "duplicates_removed": 0,
        "kept_records": 0,
        "train_records": 0,
        "val_records": 0,
        "total_turns": 0,
        "total_tool_calls": 0,
    }
    seen_hashes: set[str] = set()
    kept: list[dict[str, Any]] = []

    for raw in records:
        stats["total_read"] += 1
        try:
            canonical = normalize_trajectory(raw)
        except ValueError:
            stats["invalid_records"] += 1
            continue

        messages = canonical["messages"]
        total_chars = sum(len(m["content"]) for m in messages)
        if not (min_turns <= len(messages) <= max_turns) or total_chars < min_chars:
            stats["filtered_quality"] += 1
            continue
        if require_tool_calls and canonical.get("tool_call_count", 0) == 0:
            stats["filtered_quality"] += 1
            continue

        fp_text = "\n".join(f"{m['role']}:{_WHITESPACE_RE.sub(' ', m['content']).strip()}" for m in messages)
        fp = hashlib.sha256(fp_text.encode("utf-8")).hexdigest()
        if fp in seen_hashes:
            stats["duplicates_removed"] += 1
            continue
        seen_hashes.add(fp)

        stats["kept_records"] += 1
        stats["total_turns"] += len(messages)
        stats["total_tool_calls"] += canonical.get("tool_call_count", 0)
        kept.append(format_for_aegislm_sft(canonical) if output_format == "aegislm" else format_for_openai_sft(canonical))

    rng = random.Random(seed)
    rng.shuffle(kept)

    if val_ratio > 0.0 and len(kept) > 1:
        val_count = max(1, int(round(len(kept) * val_ratio)))
        val_records = kept[:val_count]
        train_records = kept[val_count:]
    else:
        val_records = []
        train_records = kept

    stats["train_records"] = len(train_records)
    stats["val_records"] = len(val_records)

    train_path = out_dir / "sft_train.jsonl"
    val_path = out_dir / "sft_val.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for rec in train_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if val_records:
        with val_path.open("w", encoding="utf-8") as f:
            for rec in val_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "output_format": output_format,
        "seed": seed,
        "val_ratio": val_ratio,
        "stats": stats,
        "files": {
            "train": str(train_path),
            "val": str(val_path) if val_records else None,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def iter_local_records(paths: list[Path]) -> Iterable[dict[str, Any]]:
    """Read trajectory dicts from .jsonl or .json files or folders."""
    resolved_files: list[Path] = []
    for p in paths:
        if p.is_dir():
            resolved_files.extend(sorted(p.glob("*.jsonl")))
            resolved_files.extend(sorted(p.glob("*.json")))
        elif p.is_file():
            resolved_files.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {p}")

    for file_path in resolved_files:
        if file_path.suffix == ".jsonl":
            with file_path.open("r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped:
                        yield json.loads(stripped)
        elif file_path.suffix == ".json":
            data = json.loads(file_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for item in data:
                    yield item
            elif isinstance(data, dict):
                yield data


def iter_hf_records(
    dataset_name: str,
    split: str = "train",
    subset: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> Iterable[dict[str, Any]]:
    """Stream trajectory dicts from a Hugging Face dataset."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Install 'datasets' first: pip install datasets") from exc

    ds = load_dataset(dataset_name, subset, split=split, streaming=True)
    for idx, row in enumerate(ds):
        if max_samples is not None and idx >= max_samples:
            break
        yield dict(row)
