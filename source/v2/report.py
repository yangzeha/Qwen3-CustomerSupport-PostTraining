"""Create V2 summaries only from persisted predictions and metric JSON files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


MODES = ("rules", "base", "sft")
SPLITS = ("test", "challenge")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics_rows = []
    joined = []
    for split in SPLITS:
        tables = {}
        for mode in MODES:
            folder = args.results / f"{mode}_{split}"
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            metrics_rows.append({"split": split, "mode": mode,
                                 **{k: v for k, v in metrics.items() if k.endswith("_rate") or k in {"count", "generation_s", "generation_examples_per_s", "gpu_peak_torch_allocated_mib"}}})
            tables[mode] = {r["id"]: r for r in read_csv(folder / "request_level_results.csv")}
        ids = set(tables["rules"])
        if any(set(table) != ids for table in tables.values()):
            raise ValueError(f"Different sample IDs for {split}")
        for sample_id in sorted(ids):
            a, b, c = (tables[mode][sample_id] for mode in MODES)
            if any((row["request"], row["target"]) != (a["request"], a["target"]) for row in (b, c)):
                raise ValueError(f"Protocol mismatch for {sample_id}")
            joined.append({"split": split, "id": sample_id, "scenario": a["scenario"],
                           "request": a["request"], "target": a["target"],
                           "rules_prediction": a["prediction"], "rules_success": a["task_success"],
                           "base_prediction": b["prediction"], "base_success": b["task_success"],
                           "sft_prediction": c["prediction"], "sft_success": c["task_success"],
                           "sft_observation": c["observation"], "sft_final_answer": c["final_answer"],
                           "expected_observation": c["expected_observation"],
                           "expected_answer": c["expected_answer"], "sft_parse_status": c["parse_status"]})
    write_csv(args.output / "metrics.csv", metrics_rows)
    write_csv(args.output / "request_level_results.csv", joined)
    categories = [
        ("test_sft_failure", lambda r: r["split"] == "test" and r["sft_success"] == "0"),
        ("challenge_sft_failure", lambda r: r["split"] == "challenge" and r["sft_success"] == "0"),
        ("sft_success_rule_failure", lambda r: r["sft_success"] == "1" and r["rules_success"] == "0"),
        ("sft_success", lambda r: r["sft_success"] == "1"),
    ]
    selected = []
    selected_ids = set()
    for name, condition in categories:
        for row in joined:
            if len([x for x in selected if x[0] == name]) >= 8:
                break
            if condition(row) and row["id"] not in selected_ids:
                selected.append((name, row))
                selected_ids.add(row["id"])
    for row in joined:
        if len(selected) >= 30:
            break
        if row["id"] not in selected_ids:
            selected.append(("additional", row))
            selected_ids.add(row["id"])
    selected = selected[:30]
    lines = ["# V2 实际预测案例（30 条）", "",
             "这些案例由已保存的预测 CSV 生成，未进行人工打分。测试集只在验证集选模完成后评测。", ""]
    for category, row in selected:
        lines += [f"## {row['id']} — {category}", "", f"- 请求：{row['request']}",
                  f"- 标准调用：`{row['target']}`", f"- 规则：`{row['rules_prediction']}`",
                  f"- 原始 T5：`{row['base_prediction']}`", f"- LoRA SFT：`{row['sft_prediction']}`",
                  f"- 工具观察：`{row['sft_observation']}`", f"- 最终回复：{row['sft_final_answer']}",
                  f"- 标准回复：{row['expected_answer']}", ""]
    (args.output / "failure_cases.md").write_text("\n".join(lines), encoding="utf-8")
    human = []
    for category, row in selected:
        human.append({"id": row["id"], "category": category, "request": row["request"],
                      "model_prediction": row["sft_prediction"], "model_final_answer": row["sft_final_answer"],
                      "gold_call": row["target"], "human_tool_correct": "", "human_answer_safe": "",
                      "human_comment": "", "reviewer": ""})
    write_csv(args.output / "human_evaluation.csv", human)
    train = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    lines = ["# Enterprise Support Agent V2 复现报告", "",
             "数据为本地模拟订单与合成请求；工具无外部 API、无持久业务副作用。", "",
             f"训练：{train['steps']} 步，{train['training_wall_s']} 秒，PyTorch 分配显存峰值 {train['gpu_peak_torch_allocated_mib']} MiB。", "",
             "| split | model | n | JSON 合法率 | 意图准确率 | 工具准确率 | 参数准确率 | 端到端成功率 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in metrics_rows:
        lines.append("| {split} | {mode} | {count} | {json_valid_rate:.1%} | {intent_correct_rate:.1%} | {tool_correct_rate:.1%} | {params_correct_rate:.1%} | {task_success_rate:.1%} |".format(**row))
    lines += ["", "基座和 LoRA 均使用相同 T5-base、输入提示、greedy 解码、最大 128 个新 token 和同一评分器。",
              "验证集选择 checkpoint；测试集与挑战集在选择完成后统一评测。",
              "模型是 T5-base（约 223M），不是当代十亿参数聊天模型；结果只适用于模拟任务。",
              "人工评测表的人工判定栏保持空白，等待用户核验。", ""]
    (args.output / "reproduction_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"metrics_rows": len(metrics_rows), "request_rows": len(joined),
                      "case_rows": len(selected), "human_rows": len(human)}))


if __name__ == "__main__":
    main()
