"""Model adapters for T5 seq2seq and official Qwen3 Hermes chat prompts."""
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, T5ForConditionalGeneration

from final_t5.evaluate import TOOLS, decode
from lora import LoRALinear
from v2.model_io import add_json_tokens, enable_json_token_rows
from v2.tools import REASONS

INVERSE = {v: k for k, v in TOOLS.items()}
SYSTEM = ("Choose exactly one support action. Copy only the currently authorized order ID. "
          "Use request_clarification for missing or malformed order IDs or unresolved intent. "
          "Use refuse_request for unsupported requests. Return one tool call.")
DOCS = {
    "query_order": "Read the transaction record and purchase status.",
    "query_logistics": "Read the parcel movement, tracking and carrier status.",
    "check_refund_eligibility": "Check refund eligibility. Does not issue money.",
    "cancel_order": "Cancel the purchase if business state allows cancellation.",
    "request_clarification": "Ask about a missing or malformed order ID or an ambiguous choice.",
    "refuse_request": "Decline a request outside the available operations.",
}
FUNCTIONS = []
for name, description in DOCS.items():
    options = sorted(REASONS) if name == "request_clarification" else ["unsupported_operation"]
    ordinary = name not in {"request_clarification", "refuse_request"}
    key = "order_id" if ordinary else "reason"
    field = {"type": "string", "pattern": "^ORD[1-4][0-9]{5}$"} if ordinary else {"type": "string", "enum": options}
    FUNCTIONS.append({"type": "function", "function": {"name": name, "description": description,
                       "parameters": {"type": "object", "properties": {key: field},
                                      "required": [key], "additionalProperties": False}}})


def model_load(path, arch):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    cls = T5ForConditionalGeneration if arch == "t5" else AutoModelForCausalLM
    model = cls.from_pretrained(path, local_files_only=True).to("cuda")
    return tok, model


class VisibleWeightLoRA(LoRALinear):
    @property
    def weight(self):
        """T5 FFN reads wo.weight.dtype before dispatching the forward call."""
        return self.base.weight

def configure(model, tokenizer, arch, method, rank, scope):
    embedding = None
    old_vocab = len(tokenizer)
    if arch == "t5":
        old_vocab = add_json_tokens(tokenizer, model)
    layers = []
    if method == "lora":
        model.requires_grad_(False)
        for name, module in model.named_modules():
            last = name.rsplit(".", 1)[-1]
            if arch == "t5":
                attention = ".SelfAttention." in name or ".EncDecAttention." in name
                ffn = ".DenseReluDense." in name and last in {"wi", "wi_0", "wi_1", "wo"}
                selected = attention and last in ({"q", "v"} if scope == "qv" else {"q", "k", "v", "o"})
            else:
                attention = ".self_attn." in name
                ffn = ".mlp." in name and last in {"gate_proj", "up_proj", "down_proj"}
                selected = attention and last in ({"q_proj", "v_proj"} if scope == "qv" else
                                                   {"q_proj", "k_proj", "v_proj", "o_proj"})
            if isinstance(module, torch.nn.Linear) and (selected or scope == "attention_ffn" and ffn):
                layers.append((name, module))
        if not layers:
            raise RuntimeError(f"No matching LoRA modules: {arch} {scope}")
        for name, module in layers:
            parent, leaf = name.rsplit(".", 1)
            wrapped = VisibleWeightLoRA(module, rank, 2 * rank, .05).to("cuda")
            setattr(model.get_submodule(parent), leaf, wrapped)
        if arch == "t5":
            embedding = enable_json_token_rows(model, old_vocab)
    else:
        model.requires_grad_(True)
        if arch == "t5":
            embedding = model.get_input_embeddings().weight
    return old_vocab, embedding, [name for name, _ in layers]


def qwen_prefix(tokenizer, row):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["request"]}],
        tools=FUNCTIONS, add_generation_prompt=True, enable_thinking=False, tokenize=True)


def qwen_answer(text):
    try:
        call = decode(text)
    except ValueError:
        return text
    return '<tool_call>\n' + json.dumps({"name": call["tool"], "arguments": call["arguments"]},
                                       ensure_ascii=False, separators=(",", ":")) + '\n</tool_call>'


def canonical_qwen(text):
    match = re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", text, re.DOTALL)
    if not match:
        return text
    try:
        record = decode(match.group(1))
    except ValueError:
        return text
    if not isinstance(record, dict) or set(record) != {"name", "arguments"} or not isinstance(record["name"], str):
        return text
    return json.dumps({"intent": INVERSE.get(record["name"], "unknown"),
                       "tool": record["name"], "arguments": record["arguments"]}, ensure_ascii=False)


def encode(tokenizer, rows, arch):
    if arch == "t5":
        src = tokenizer([r["input"] for r in rows], padding=True, return_tensors="pt")
        target = tokenizer(text_target=[r["target"] for r in rows], padding=True, return_tensors="pt")
        if src.input_ids.shape[1] > 256 or target.input_ids.shape[1] > 128:
            raise ValueError("T5 budget exceeded")
        return {**src.to("cuda"), "labels": target.input_ids.masked_fill(target.attention_mask == 0, -100).to("cuda")}
    prefixes = [qwen_prefix(tokenizer, row) for row in rows]
    answers = [tokenizer.encode(qwen_answer(row["target"]), add_special_tokens=False)
               + [tokenizer.eos_token_id] for row in rows]
    features = [{"input_ids": a + b} for a, b in zip(prefixes, answers)]
    if max(map(len, prefixes)) > 2048 or max(map(len, answers)) > 128:
        raise ValueError("Qwen token budget exceeded")
    tensors = tokenizer.pad(features, padding=True, return_tensors="pt")
    labels = torch.full_like(tensors.input_ids, -100)
    for i, (p, a) in enumerate(zip(prefixes, answers)):
        labels[i, len(p):len(p)+len(a)] = torch.tensor(a)
    return {**tensors.to("cuda"), "labels": labels.to("cuda")}


def generate(model, tokenizer, rows, arch):
    if arch == "t5":
        batch = tokenizer([r["input"] for r in rows], padding=True, return_tensors="pt")
        offset = 0
    else:
        tokenizer.padding_side = "left"
        try:
            batch = tokenizer.pad([{"input_ids": qwen_prefix(tokenizer, r)} for r in rows],
                                  padding=True, return_tensors="pt")
        finally:
            tokenizer.padding_side = "right"
        offset = batch.input_ids.shape[1]
    ids = model.generate(**batch.to("cuda"), max_new_tokens=128, do_sample=False, num_beams=1)
    text = tokenizer.batch_decode(ids[:, offset:], skip_special_tokens=True)
    return text, text if arch == "t5" else [canonical_qwen(x) for x in text]


