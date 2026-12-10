"""V2 tokenizer adaptation: make JSON braces generatable by T5-base."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from lora import load_adapter, save_adapter


JSON_TOKENS = ("{", "}")


def add_json_tokens(tokenizer, model) -> int:
    old_size = len(tokenizer)
    added = tokenizer.add_tokens(list(JSON_TOKENS))
    if added != 2:
        raise RuntimeError(f"Expected two missing JSON brace tokens, got {added}")
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    for token_id, char in enumerate(JSON_TOKENS, start=old_size):
        ids = tokenizer(char, add_special_tokens=False).input_ids
        if ids != [token_id]:
            raise RuntimeError(f"Unexpected token ID for {char}: {ids}")
    return old_size


def enable_json_token_rows(model, old_size: int):
    """Train only newly added brace rows of T5's tied input/output embedding."""
    embedding = model.get_input_embeddings().weight
    output = model.get_output_embeddings().weight
    if embedding.data_ptr() != output.data_ptr():
        raise RuntimeError("Expected tied T5 input/output embeddings")
    token_ids = tuple(range(old_size, old_size + len(JSON_TOKENS)))
    if embedding.shape[0] < old_size + len(JSON_TOKENS):
        raise RuntimeError("Embedding matrix is shorter than the tokenizer vocabulary")
    embedding.requires_grad_(True)
    trainable_rows = torch.zeros(embedding.shape[0], dtype=torch.bool)
    trainable_rows[list(token_ids)] = True

    def mask_non_added_rows(grad):
        grad = grad.clone()
        grad[~trainable_rows.to(grad.device)] = 0
        return grad

    embedding.register_hook(mask_non_added_rows)
    return embedding


def save_v2_adapter(model, tokenizer, out_dir: Path, config: dict, old_size: int) -> None:
    save_adapter(model, out_dir, config)
    tokenizer.save_pretrained(out_dir / "tokenizer")
    token_ids = list(range(old_size, old_size + len(JSON_TOKENS)))
    rows = model.get_input_embeddings().weight[token_ids].detach().cpu().contiguous()
    save_file({"added_embedding_rows": rows}, str(out_dir / "added_embedding_rows.safetensors"))
    (out_dir / "v2_token_config.json").write_text(
        json.dumps({"base_vocab_size": old_size, "added_tokens": list(JSON_TOKENS),
                    "token_ids": token_ids}, indent=2) + "\n",
        encoding="utf-8")


def load_v2_adapter(model, tokenizer, adapter_dir: Path) -> dict:
    meta = json.loads((adapter_dir / "v2_token_config.json").read_text(encoding="utf-8"))
    if tuple(meta["added_tokens"]) != JSON_TOKENS:
        raise RuntimeError("Unexpected added tokens")
    old_size = add_json_tokens(tokenizer, model)
    if old_size != meta["base_vocab_size"]:
        raise RuntimeError("Base vocabulary size mismatch")
    saved = load_file(str(adapter_dir / "added_embedding_rows.safetensors"))["added_embedding_rows"]
    embedding = model.get_input_embeddings().weight
    token_ids = list(range(old_size, old_size + len(JSON_TOKENS)))
    if meta.get("token_ids", token_ids) != token_ids:
        raise RuntimeError("Added token IDs do not match the saved adapter")
    if tuple(saved.shape) != tuple(embedding[token_ids].shape):
        raise RuntimeError("Added token embedding shape mismatch")
    with torch.no_grad():
        embedding.index_copy_(0, torch.tensor(token_ids, device=embedding.device), saved.to(embedding))
    return load_adapter(model, adapter_dir)
