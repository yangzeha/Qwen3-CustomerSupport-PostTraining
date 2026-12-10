"""Package the V2 source, selected synthetic examples and observed results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .data import load_orders, load_rows


SOURCE_FILES = (
    "lora.py", "THIRD_PARTY.md", "v2/__init__.py", "v2/README.md", "v2/SOURCE_MAP.md",
    "v2/INTERVIEW_FACTS.md", "v2/agent.py", "v2/data.py", "v2/evaluate.py", "v2/model_io.py",
    "v2/report.py", "v2/rules.py", "v2/tools.py", "v2/train_sft.py", "v2/run_cpu_fallback.py",
    "v2/run_eval_jsonrows_20261208.sh", "v2/package_learning.py", "v2/tests/__init__.py", "v2/tests/test_v2.py",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = root / "v2/data_v2"
    run = args.experiment
    files = {name: (root / name).read_bytes() for name in SOURCE_FILES}
    for name in ("metrics.csv", "reproduction_report.md", "failure_cases.md"):
        files[f"reports/{name}"] = (run / "reports" / name).read_bytes()
    files["protocol/frozen_data_manifest.json"] = (data / "manifest.json").read_bytes()
    files["protocol/cpu_subset_manifest.json"] = (run / "data/manifest.json").read_bytes()
    files["protocol/train_config.json"] = (run / "run/config.json").read_bytes()

    examples = {}
    for row in load_rows(run / "data", "train"):
        examples.setdefault(row["scenario"], row)
    orders = load_orders(data)
    observed_orders = {row["order_id"]: orders[row["order_id"]] for row in examples.values()
                       if row["order_id"] in orders}
    files["examples/train_examples.jsonl"] = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in examples.values()).encode("utf-8")
    files["examples/orders.json"] = (json.dumps(observed_orders, indent=2) + "\n").encode("utf-8")
    files["README.md"] = ("# Enterprise Support Agent V2 学习包\n\n"
        "先读 v2/README.md 和 v2/SOURCE_MAP.md，再查看 reports/ 中的实际实验和预测案例。"
        "examples/ 包含合成训练数据示例。\n\n"
        "在解压根目录运行 `python -m v2.data --out v2/data_v2` 可重建冻结全量数据。"
        "利用已有的 T5-base 权重，以 `python -m v2.run_cpu_fallback --model <本地模型路径> "
        "--output <新目录>` 重跑 CPU 对照。\n").encode("utf-8")
    manifest = {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                for name, data in files.items()}
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as archive:
        for name, data_bytes in files.items():
            archive.writestr(name, data_bytes)
        archive.writestr("source_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved {len(files) + 1} files to {args.output}")


if __name__ == "__main__":
    main()
