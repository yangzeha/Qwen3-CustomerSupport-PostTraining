"""Verify an adapter checkpoint reloads to identical deterministic outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from comparison_model import generate
from run_sft import checked_data, load_checkpoint, read_rows


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", default="development")
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    rows = read_rows(checked_data(args.data, args.split + ".jsonl"))[:args.count]
    tokenizer, model = load_checkpoint(args.base, "qwen", args.checkpoint)
    raw_before, parsed_before = generate(model, tokenizer, rows, "qwen")
    del model, tokenizer
    torch.cuda.empty_cache()
    tokenizer, model = load_checkpoint(args.base, "qwen", args.checkpoint)
    raw_after, parsed_after = generate(model, tokenizer, rows, "qwen")
    identical = raw_before == raw_after and parsed_before == parsed_after
    result = {"checkpoint": str(args.checkpoint), "split": args.split,
              "count": len(rows), "raw_outputs_identical": raw_before == raw_after,
              "parsed_outputs_identical": parsed_before == parsed_after,
              "all_identical": identical,
              "adapter_sha256": sha256(args.checkpoint / "adapter.safetensors")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not identical:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
