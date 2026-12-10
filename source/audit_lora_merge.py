"""Measure custom LoRA merge parity in FP32 and BF16 before GRPO adapter stacking."""
import argparse
import json
from pathlib import Path

import torch

from comparison_model import qwen_prefix, generate
from grpo_train import merge_custom_adapter
from run_sft import checked_data, load_checkpoint, read_rows


def logits(model, ids, mask, bf16):
    with torch.inference_mode():
        if bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(input_ids=ids, attention_mask=mask).logits[:, -1].float()
        return model(input_ids=ids, attention_mask=mask).logits[:, -1].float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = read_rows(checked_data(a.data, "development.jsonl"))[:a.count]
    tok, model = load_checkpoint(a.base, "qwen", a.checkpoint)
    batch = tok.pad([{"input_ids": qwen_prefix(tok, row)} for row in rows],
                    padding=True, return_tensors="pt").to("cuda")
    model.eval()
    before32 = logits(model, batch.input_ids, batch.attention_mask, False)
    before16 = logits(model, batch.input_ids, batch.attention_mask, True)
    raw_before, parsed_before = generate(model, tok, rows, "qwen")
    modules = merge_custom_adapter(model)
    model.eval()
    after32 = logits(model, batch.input_ids, batch.attention_mask, False)
    after16 = logits(model, batch.input_ids, batch.attention_mask, True)
    raw_after, parsed_after = generate(model, tok, rows, "qwen")
    result = {
        "count": len(rows), "merged_modules": len(modules),
        "fp32_max_abs_logit_diff": float((before32-after32).abs().max()),
        "fp32_argmax_agreement": float((before32.argmax(-1)==after32.argmax(-1)).float().mean()),
        "bf16_max_abs_logit_diff": float((before16-after16).abs().max()),
        "bf16_argmax_agreement": float((before16.argmax(-1)==after16.argmax(-1)).float().mean()),
        "greedy_raw_output_agreement": sum(x==y for x,y in zip(raw_before,raw_after))/len(rows),
        "greedy_parsed_output_agreement": sum(x==y for x,y in zip(parsed_before,parsed_after))/len(rows),
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
