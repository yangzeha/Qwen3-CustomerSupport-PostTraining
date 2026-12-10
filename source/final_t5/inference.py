"""Inspect one raw prediction with a saved model and the local simulator."""

import argparse
import json
from pathlib import Path

from v2.data import load_orders
from v2.evaluate import generate, load_model
from v2.model_io import add_json_tokens

from .data import PROMPT
from .evaluate import decode, run_call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("base","full","lora","dpo"), required=True)
    parser.add_argument("--root", type=Path, default=Path("../run"))
    parser.add_argument("--data", type=Path, default=Path("../frozen"))
    parser.add_argument("--base", help="Local base model snapshot (required for base or adapter inference)")
    parser.add_argument("request")
    args = parser.parse_args()
    lock = json.loads((args.root/"selection_lock.json").read_text(encoding="utf-8"))
    if args.model == "full":
        tok, model, device = load_model(str(args.root/lock["models"]["full"]))
    else:
        if not args.base:
            parser.error("--base is required for this model")
        relative = lock["models"][args.model]
        tok, model, device = load_model(args.base,args.root/relative if relative else None)
        if args.model == "base":
            add_json_tokens(tok,model)
    prediction = generate(model,tok,device,[PROMPT+args.request],1)[0][0]
    try:
        call = decode(prediction)
    except ValueError:
        call = None
    observation, answer = run_call(call,load_orders(args.data))
    print(json.dumps({"model":args.model,"device":device,"prediction":prediction,
                      "observation":observation,"answer":answer},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
