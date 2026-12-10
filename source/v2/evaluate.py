"""Shared protocol for rule, base T5 and LoRA support-agent evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

from .agent import run_agent
from .data import load_orders, load_rows, sha256
from .rules import rule_output
from .tools import INTENT_TO_TOOL


MAX_SOURCE_LEN = 256
MAX_NEW_TOKENS = 128
DEFAULT_MODEL = "/path/to/legacy-model-assets/models/google-t5-t5-base"


def load_model(model_dir: str, adapter: Path | None = None):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = T5ForConditionalGeneration.from_pretrained(model_dir, local_files_only=True)
    if adapter is not None:
        from .model_io import load_v2_adapter
        load_v2_adapter(model, tokenizer, adapter)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tokenizer, model, device


def generate(model, tokenizer, device: str, inputs: list[str], batch_size: int) -> tuple[list[str], float]:
    import torch
    outputs = []
    total_s = 0.0
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            texts = inputs[start:start + batch_size]
            encoded = tokenizer(texts, padding=True, truncation=True,
                                max_length=MAX_SOURCE_LEN, return_tensors="pt").to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            tokens = model.generate(**encoded, do_sample=False, num_beams=1,
                                    max_new_tokens=MAX_NEW_TOKENS)
            if device == "cuda":
                torch.cuda.synchronize()
            total_s += time.perf_counter() - t0
            outputs.extend(tokenizer.batch_decode(tokens, skip_special_tokens=True))
    return outputs, total_s


def evaluate_predictions(rows: list[dict], predictions: list[str], orders: dict[str, dict],
                         generation_s: float = 0.0) -> tuple[dict, list[dict]]:
    if len(rows) != len(predictions):
        raise ValueError("Prediction count mismatch")
    records = []
    for row, prediction in zip(rows, predictions):
        agent = run_agent(prediction, orders)
        parsed = agent["parsed_call"]
        schema_valid = agent["parse_status"] == "ok"
        tool = parsed.get("tool") if isinstance(parsed, dict) else None
        intent = parsed.get("intent") if isinstance(parsed, dict) else None
        arguments = parsed.get("arguments") if isinstance(parsed, dict) else None
        try:
            json_valid = isinstance(json.loads(prediction), dict)
        except (TypeError, ValueError):
            json_valid = False
        tool_correct = tool == row["tool"]
        params_correct = arguments == row["arguments"]
        clarification_expected = row["tool"] == "request_clarification"
        clarification_decision_correct = (tool == "request_clarification") == clarification_expected
        success = (schema_valid and intent == row["intent"] and tool_correct and params_correct
                   and agent["observation"] == row["tool_result"]
                   and agent["final_answer"] == row["final_answer"])
        records.append({
            "id": row["id"], "scenario": row["scenario"], "request": row["request"],
            "target": row["target"], "prediction": prediction,
            "parse_status": agent["parse_status"], "json_valid": int(json_valid),
            "schema_valid": int(schema_valid), "intent_correct": int(intent == row["intent"]),
            "tool_correct": int(tool_correct), "params_correct": int(params_correct),
            "task_success": int(success),
            "clarification_decision_correct": int(clarification_decision_correct),
            "hallucinated_tool": int(isinstance(tool, str) and tool not in INTENT_TO_TOOL.values()),
            "wrong_tool_call": int(isinstance(tool, str) and tool != row["tool"]),
            "invalid_tool_call": int(not schema_valid),
            "observation": json.dumps(agent["observation"], ensure_ascii=False),
            "final_answer": agent["final_answer"],
            "expected_observation": json.dumps(row["tool_result"], ensure_ascii=False),
            "expected_answer": row["final_answer"],
        })
    n = len(records)
    fields = ("json_valid", "schema_valid", "intent_correct", "tool_correct", "params_correct",
              "task_success", "clarification_decision_correct", "hallucinated_tool", "wrong_tool_call",
              "invalid_tool_call")
    metrics = {"count": n, **{f + "_rate": sum(r[f] for r in records) / n for f in fields},
               "generation_s": round(generation_s, 3),
               "generation_examples_per_s": round(n / generation_s, 3) if generation_s else None}
    return metrics, records


def write_records(out_dir: Path, metrics: dict, records: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "request_level_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test", "challenge"), required=True)
    parser.add_argument("--mode", choices=("rules", "base", "lora"), required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    path = args.data / f"{args.split}.jsonl"
    if sha256(path) != manifest["sha256"][path.name]:
        raise RuntimeError(f"Frozen split hash mismatch: {path}")
    rows = load_rows(args.data, args.split)
    orders = load_orders(args.data)
    if args.mode == "rules":
        predictions = [rule_output(row["request"]) for row in rows]
        generation_s = 0.0
        peak_mib = 0.0
    else:
        if args.mode == "lora" and args.adapter is None:
            parser.error("--adapter is required for mode=lora")
        tokenizer, model, device = load_model(args.model, args.adapter if args.mode == "lora" else None)
        import torch
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        predictions, generation_s = generate(model, tokenizer, device,
                                              [row["input"] for row in rows], args.batch_size)
        peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == "cuda" else 0.0
    metrics, records = evaluate_predictions(rows, predictions, orders, generation_s)
    metrics.update({"split": args.split, "mode": args.mode,
                    "model": args.model if args.mode != "rules" else None,
                    "adapter": str(args.adapter) if args.adapter else None,
                    "decoding": {"do_sample": False, "num_beams": 1, "max_new_tokens": MAX_NEW_TOKENS},
                    "gpu_peak_torch_allocated_mib": peak_mib})
    write_records(args.output, metrics, records)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
