#!/usr/bin/env python3
"""Exact-match evaluation of the answer after the last '=' in LM generation.

Dependencies are imported only for model inference; scoring existing predictions
uses Python's standard library. No arithmetic solver is used during inference.
Without '=' the whole generated text is scored. Whitespace is never stripped.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ANSWER_PATTERN = re.compile(r"(?:0|-?[1-9][0-9]*)\Z", re.ASCII)
EXPRESSION_PATTERN = re.compile(r"[0-9+*/()\-]+\Z", re.ASCII)
OPERATIONS = ("add", "sub", "mul", "div", "mixed")
MAX_NEW_TOKENS = 64
SCORING_PROTOCOL = "after_last_equals_v1"


def extract_answer(text: str) -> str:
    """Return the suffix after the final '=', or the entire text without '='."""
    return text.rsplit("=", 1)[-1]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: empty JSONL line")
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            records.append(item)
    if not records:
        raise ValueError(f"{path}: empty dataset")
    return records


def validate_records(records: list[dict[str, Any]]) -> None:
    if not records:
        raise ValueError("Empty dataset")
    seen = set()
    for record in records:
        example_id = record.get("id")
        if not isinstance(example_id, str) or not example_id or example_id in seen:
            raise ValueError(f"Missing, invalid, or duplicate example id: {example_id!r}")
        seen.add(example_id)
        expression = record.get("expression")
        if not isinstance(expression, str) or not EXPRESSION_PATTERN.fullmatch(expression):
            raise ValueError(f"{example_id}: invalid expression characters")
        if record.get("prompt") != expression + "=":
            raise ValueError(f"{example_id}: prompt must be expression + '='")
        answer = record.get("answer")
        if not isinstance(answer, str) or not ANSWER_PATTERN.fullmatch(answer):
            raise ValueError(f"{example_id}: noncanonical reference answer")
        if record.get("operation") not in OPERATIONS:
            raise ValueError(f"{example_id}: unknown operation")
        if record.get("n_chars") != len(expression):
            raise ValueError(f"{example_id}: n_chars does not match expression")
        if not isinstance(record.get("structure"), str):
            raise ValueError(f"{example_id}: missing structure")


def decode_continuation(
    sequence: list[int], input_width: int, tokenizer: Any, eos_token_ids: set[int]
) -> dict[str, Any]:
    """Remove the entire padded prompt, then inspect EOS before decoding.

    Every special token preceding EOS makes the answer invalid, including a
    special token whose decoded spelling is numeric or empty.
    Pads after EOS are irrelevant, including when pad_token_id == eos_token_id.
    """
    continuation = sequence[input_width:]
    stop = next((i for i, token in enumerate(continuation) if token in eos_token_ids), None)
    answer_tokens = continuation if stop is None else continuation[:stop]
    special_ids = set(tokenizer.all_special_ids)
    return {
        "prediction": tokenizer.decode(
            answer_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "terminated": stop is not None,
        "has_special_tokens": any(token in special_ids for token in answer_tokens),
        "generated_tokens": len(continuation) if stop is None else stop + 1,
    }


def _summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    correct = sum(item["correct"] for item in items)
    invalid = sum(not item["valid_format"] for item in items)
    unfinished = sum(not item["terminated"] for item in items)
    return {
        "n": n,
        "correct": correct,
        "exact_match": correct / n if n else 0.0,
        "invalid_format": invalid,
        "invalid_format_rate": invalid / n if n else 0.0,
        "unfinished": unfinished,
        "unfinished_rate": unfinished / n if n else 0.0,
    }


def score_records(
    records: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score the suffix after the last '=' for exactly the supplied example IDs.

    Keep raw predictions intact and recompute extracted_answer on every call.
    EOS and special-token checks apply to the entire generated continuation.
    """
    validate_records(records)
    by_id = {}
    for item in predictions:
        example_id = item.get("id")
        if not isinstance(example_id, str) or example_id in by_id:
            raise ValueError(f"Invalid or duplicate prediction id: {example_id!r}")
        if not isinstance(item.get("prediction"), str) or type(item.get("terminated")) is not bool:
            raise ValueError(f"{example_id}: prediction string and terminated boolean required")
        if "has_special_tokens" in item and type(item["has_special_tokens"]) is not bool:
            raise ValueError(f"{example_id}: has_special_tokens must be a boolean")
        by_id[example_id] = item
    expected = {record["id"] for record in records}
    if set(by_id) != expected:
        raise ValueError(
            f"Prediction IDs do not match data: {len(expected - set(by_id))} missing, "
            f"{len(set(by_id) - expected)} unexpected"
        )
    scored = []
    grouped: dict[str, dict[str, list]] = {
        "by_operation": defaultdict(list),
        "by_length": defaultdict(list),
        "by_structure": defaultdict(list),
    }
    for record in records:
        prediction = by_id[record["id"]]
        has_special_tokens = prediction.get("has_special_tokens", False)
        extracted_answer = extract_answer(prediction["prediction"])
        valid = not has_special_tokens and ANSWER_PATTERN.fullmatch(extracted_answer) is not None
        item = {
            "id": record["id"],
            "prediction": prediction["prediction"],
            "extracted_answer": extracted_answer,
            "terminated": prediction["terminated"],
            "has_special_tokens": has_special_tokens,
            "valid_format": valid,
            "correct": valid and prediction["terminated"] and extracted_answer == record["answer"],
        }
        if "generated_tokens" in prediction:
            item["generated_tokens"] = prediction["generated_tokens"]
        scored.append(item)
        grouped["by_operation"][record["operation"]].append(item)
        grouped["by_length"][str(record["n_chars"])].append(item)
        grouped["by_structure"][record["structure"]].append(item)
    metrics: dict[str, Any] = {"scoring_protocol": SCORING_PROTOCOL, "overall": _summary(scored)}
    for name, groups in grouped.items():
        keys = sorted(groups, key=int) if name == "by_length" else sorted(groups)
        metrics[name] = {key: _summary(groups[key]) for key in keys}
    metrics["macro_operation_exact_match"] = sum(
        group["exact_match"] for group in metrics["by_operation"].values()
    ) / len(metrics["by_operation"])
    return metrics, scored


def _choose_device(name: str, torch: Any) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _context_limit(config: Any, tokenizer: Any) -> int | None:
    candidates = []
    for name in ("max_position_embeddings", "n_positions", "n_ctx"):
        value = getattr(config, name, None)
        if isinstance(value, int) and 0 < value < 1_000_000:
            candidates.append(value)
    token_limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(token_limit, int) and 0 < token_limit < 1_000_000:
        candidates.append(token_limit)
    return min(candidates) if candidates else None


def generate_predictions(
    records: list[dict[str, Any]], model_name: str, device: str = "auto", batch_size: int = 16
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    validate_records(records)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    chosen_device = _choose_device(device, torch)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define eos_token_id")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=False)
    if getattr(model.config, "is_encoder_decoder", False):
        raise ValueError("This benchmark requires a decoder-only causal LM")
    model.to(chosen_device)
    model.eval()
    # Transformers 5.16 can fill None fields of a supplied config from the
    # model's checkpoint config. Reset both sources so forced EOS, minimum
    # lengths, suppression, or output wrappers cannot leak into the protocol.
    model.generation_config = GenerationConfig()
    generation_config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        return_dict_in_generate=False,
    )
    context_limit = _context_limit(model.config, tokenizer)
    predictions = []
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(records), batch_size):
            batch = records[offset : offset + batch_size]
            # Only prompts enter the tokenizer and model; reference answers are
            # used exclusively by score_records after generation completes.
            encoded = tokenizer(
                [record["prompt"] for record in batch],
                add_special_tokens=False,
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            width = encoded["input_ids"].shape[1]
            if context_limit is not None and width + MAX_NEW_TOKENS > context_limit:
                raise ValueError(
                    f"Prompt ({width} tokens) + {MAX_NEW_TOKENS} generation tokens "
                    f"exceeds context limit {context_limit}; truncation is forbidden"
                )
            if tokenizer.unk_token_id is not None:
                unknown = encoded["input_ids"].eq(tokenizer.unk_token_id) & encoded["attention_mask"].bool()
                if unknown.any().item():
                    raise ValueError("Prompt tokenization produced UNK; use a compatible tokenizer")
            # Some fast tokenizers return token_type_ids; the raw decoder-only
            # protocol needs only input IDs and their explicit padding mask.
            inputs = {key: encoded[key].to(chosen_device) for key in ("input_ids", "attention_mask")}
            output = model.generate(**inputs, generation_config=generation_config)
            for record, sequence in zip(batch, output.tolist(), strict=True):
                decoded = decode_continuation(sequence, width, tokenizer, {tokenizer.eos_token_id})
                predictions.append({"id": record["id"], **decoded})
    run = {
        "model": model_name,
        "device": chosen_device,
        "batch_size": batch_size,
        "seconds": time.perf_counter() - start,
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": MAX_NEW_TOKENS,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "add_special_tokens": False,
            "padding_side": "left",
        },
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__},
    }
    return predictions, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Local save_pretrained directory or Hugging Face model ID")
    source.add_argument("--predictions", type=Path, help="Score existing JSONL: id, prediction, terminated")
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data" / "public.jsonl")
    parser.add_argument("--output", type=Path, default=Path("benchmark_results"), help="Output directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    records = read_jsonl(args.data)
    if args.model:
        predictions, run = generate_predictions(records, args.model, args.device, args.batch_size)
    else:
        predictions = read_jsonl(args.predictions)
        run = {"source": str(args.predictions), "versions": {"python": platform.python_version()}}
    metrics, scored = score_records(records, predictions)
    report = {"benchmark_version": "1.0", "data": str(args.data), "run": run, **metrics}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as target:
        for item in scored:
            target.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(metrics["overall"], ensure_ascii=False, indent=2))
    print(f"Reports: {args.output.resolve()}")


if __name__ == "__main__":
    main()
