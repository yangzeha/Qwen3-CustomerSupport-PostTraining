"""Check the completed experiment and publish an archive with SHA-256."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from v2.data import sha256


def verify(root):
    run = root/"run"
    lock = json.loads((run/"selection_lock.json").read_text(encoding="utf-8"))
    names = ("base","full","lora","dpo")
    assert tuple(lock["models"]) == names
    frozen = root/"frozen"
    for path, digest in lock["data_sha256"].items():
        if sha256(frozen/path) != digest:
            raise ValueError(f"Frozen data digest differs: {path}")
    protocol = json.loads((frozen/"scoring_protocol.json").read_text(encoding="utf-8"))
    for path, digest in protocol["sha256"].items():
        if sha256(root/"source"/path)!=digest:
            raise ValueError(f"Scoring implementation digest differs: {path}")
    digest, relative = (root/"full_weights.sha256").read_text(encoding="ascii").split()
    if sha256(root/relative) != digest:
        raise ValueError("Full SFT weights differ from their remote digest")
    for relative in (lock["models"]["lora"],lock["positive_dpo"]):
        if not (run/relative/"adapter.safetensors").is_file():
            raise FileNotFoundError(relative)
    with (run/"formal/request_level_results.csv").open(encoding="utf-8",newline="") as stream:
        counts = Counter((r["model"],r["split"]) for r in csv.DictReader(stream))
    expected = {(name,split):n for name in names for split,n in (("test",400),("challenge",320))}
    if counts != expected:
        raise ValueError(f"Unexpected formal prediction counts: {counts}")
    required=("reproduction_report.md","CORE_CODE_GUIDE.md","INTERVIEW_GUIDE.md","four_model_comparison.csv","learning-source.zip",
              "run/reload_checks.json","historical_seed42_metrics.csv","data_isolation_audit.md","failure_cases.md",
              "curves/loss_and_validation.png","curves/dpo_probability_change.png")
    for relative in required:
        if not (root/relative).is_file():
            raise FileNotFoundError(relative)


def pack(root, dest):
    verify(root)
    manifest=root/"SHA256SUMS.txt"
    files=sorted(p for p in root.rglob("*") if p.is_file() and p!=manifest and "__pycache__" not in p.parts)
    manifest.write_text("".join(f"{sha256(p)}  {p.relative_to(root).as_posix()}\n" for p in files),encoding="utf-8")
    pending=dest.with_suffix(".zip.part")
    if dest.exists():
        raise FileExistsError(dest)
    with ZipFile(pending,"x",ZIP_DEFLATED,compresslevel=4) as archive:
        for path in (*files,manifest):
            archive.write(path,path.relative_to(root).as_posix(),
                          compress_type=ZIP_STORED if path.stat().st_size>300*2**20 else ZIP_DEFLATED)
    with ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC verification failed")
    pending.rename(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{sha256(dest)}  {dest.name}\n",encoding="ascii")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    pack(args.root,args.dest)
