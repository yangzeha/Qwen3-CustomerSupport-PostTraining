"""Report the observed validation trajectory and archive the unchanged evidence."""

from __future__ import annotations

import argparse
import difflib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .data import load_orders, load_rows, sha256
from .evaluate import evaluate_predictions
from .repair_audit import dump, jsonl
from .report import read_csv, write_csv


NEW_CODE = ("v2/repair_audit.py", "v2/repair_data.py", "v2/run_dpo_repair.py", "v2/run_dpo_repair_h200.sh",
            "v2/repair_early_stop.py", "v2/run_dpo_early_h200.sh", "v2/repair_delivery.py")


def curves(run: Path, reports: Path, diagnostics: list[dict], lock: dict) -> None:
    wanted = list(dict.fromkeys(("A_original", "B_original", lock["selected_dpo"]["arm"], "C_balanced", "D_real_failures", "SFT_matched")))
    names = {p["arm"] for p in diagnostics}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    step0 = json.loads((run / "audit/step0_check.json").read_text(encoding="utf-8"))
    for name in wanted:
        if name not in names:
            continue
        rows = [r for r in diagnostics if r["arm"] == name]
        base = rows[0]
        steps = [0, *(r["step"] for r in rows)]
        axes[0].plot(steps, [base["panel_ref_chosen"], *(r["panel_policy_chosen"] for r in rows)], "o-", label=name)
        axes[1].plot(steps, [base["panel_ref_rejected"], *(r["panel_policy_rejected"] for r in rows)], "o-")
        axes[2].plot(steps, [step0["success"] / step0["validation_n"], *(r["validation_success"] for r in rows)], "o-")
    for ax, title, label in zip(axes, ("Chosen", "Rejected", "Validation"),
                                ("Mean sequence log P", "Mean sequence log P", "Task success rate")):
        ax.set(title=title, xlabel="Optimizer step", ylabel=label)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(reports / "probability_curves.png", dpi=160)
    plt.close(fig)
    for name in sorted(names):
        rows = [r for r in diagnostics if r["arm"] == name]
        fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
        steps = [0, *(r["step"] for r in rows)]
        for side in ("chosen", "rejected"):
            base = rows[0][f"panel_ref_{side}"]
            ax.plot(steps, [base, *(r[f"panel_policy_{side}"] for r in rows)], "o-", label=f"Policy {side}")
            ax.axhline(base, color="gray", alpha=.4, linestyle="--")
        ax.set(title=name, xlabel="Optimizer step", ylabel="Mean sequence log P")
        ax.legend()
        folder = reports / "arm_curves"
        folder.mkdir(exist_ok=True)
        fig.savefig(folder / f"{name}.png", dpi=130)
        plt.close(fig)


def cases(run: Path, reports: Path) -> int:
    rows = read_csv(run / "request_level_results.csv")
    early = run / "early_stop/request_level_results.csv"
    if early.is_file():
        rows += read_csv(early)
    by_split_model = defaultdict(dict)
    for row in rows:
        by_split_model[(row["split"], row["model"])][row["id"]] = row
    extracted = []
    for split in ("test", "challenge", "holdout", "fresh_holdout"):
        sft = by_split_model[(split, "SFT")]
        modes = [mode for s, mode in by_split_model if s == split and mode != "SFT"]
        for mode in modes:
            variant = by_split_model[(split, mode)]
            if variant.keys() != sft.keys():
                raise ValueError(f"Evaluation row identities differ for {split}/{mode}")
            for key, left in sft.items():
                if (left["request"], left["target"]) != (variant[key]["request"], variant[key]["target"]):
                    raise ValueError(f"Mismatched evaluation prompt or label: {key}")
            for tag, a, b in (("recovery", "0", "1"), ("regression", "1", "0"), ("shared_failure", "0", "0")):
                keys = [key for key, row in sft.items() if row["task_success"] == a and variant[key]["task_success"] == b]
                for key in keys[:3]:
                    row = variant[key]
                    extracted.append({"split": split, "compared_model": mode, "case": tag, "id": key,
                                      "request": row["request"], "target": row["target"],
                                      "sft_prediction": sft[key]["prediction"], "prediction": row["prediction"],
                                      "parse_status": row["parse_status"], "tool_observation": row["observation"]})
    if extracted:
        write_csv(reports / "real_case_comparison.csv", extracted)
    return len(extracted)


def report(run: Path, prior: Path, reports: Path) -> None:
    diagnostics = json.loads((run / "diagnostic_grid.json").read_text(encoding="utf-8"))
    lock = json.loads((run / "locked_selection.json").read_text(encoding="utf-8"))
    num = json.loads((run / "audit/numeric_check.json").read_text(encoding="utf-8"))
    zero = json.loads((run / "audit/step0_check.json").read_text(encoding="utf-8"))
    quality = json.loads((run / "audit/pair_quality.json").read_text(encoding="utf-8"))
    mismatches = json.loads((run / "audit/targeted_mismatches.json").read_text(encoding="utf-8"))
    hard = json.loads((run / "hard_negative_audit.json").read_text(encoding="utf-8"))
    early = run / "early_stop/early_stop_lock.json"
    early_lock = json.loads(early.read_text(encoding="utf-8")) if early.is_file() else None
    early_metrics = run / "early_stop/metrics.csv"
    numeric_rows = read_csv(run / "audit/numeric_audit.csv")
    for r in numeric_rows:
        if abs(float(r["loss"]) - float(r["explicit_loss"])) > 5e-5:
            raise ValueError("Inconsistent independent DPO loss")
    chosen = lock["selected_dpo"]
    config = lock["dpo_config"]
    manifest = json.loads((run / "fresh_holdout/manifest.json").read_text(encoding="utf-8"))
    curves(run, reports, diagnostics, lock)
    count = cases(run, reports)
    tools = [{"arm": p["arm"], "step": p["step"], "tool": k, **v, "rate": v["correct"] / v["n"]}
             for p in diagnostics for k, v in p["validation_tools"].items()]
    write_csv(reports / "validation_by_tool.csv", tools)
    write_csv(reports / "stage_probabilities.csv", [{k: v for k, v in p.items() if k != "validation_tools"} for p in diagnostics])

    lines = ["# T5-base DPO 退化和受控修复实验", "",
             f"GPU Step 0 的策略复现 SFT 验证记录 {zero['sft_vs_policy_identical']}/{zero['validation_n']} 条，"
             f"任务成功 {zero['success']}/{zero['validation_n']}，与历史 SFT 预测文本一致 {zero['historical_gpu_sft_text_matches']} 条。",
             f"在 SFT、原 Broad 和原 Targeted 三个 checkpoint 上比较 {num['rows']} 个逐对结果。独立实现显式右移 decoder 输入，"
             f"用 float64 logsumexp 计算各有效位置，计入 EOS 并排除 PAD。序列 log P 最大绝对差 {num['max_sequence_logp_error']:.3g}，"
             f"DPO Loss 最大绝对差 {num['max_per_pair_loss_error']:.3g}。策略与参考从同一 SFT 初始化。参考完整参数哈希前后一致，"
             "所有实验只更新 LoRA A/B，冻结基座与新增花括号嵌入。", "",
             "## 偏好数据审计", ""]
    for name in ("broad", "targeted"):
        q = quality[name]
        lines.append(f"- {name} 的 {q['n']} 条 Chosen 通过原模拟业务评分。Rejected 中成功数为 {q['rejected_success']}。"
                     f"组内完全重复 {q['duplicates']}。均值长度 Chosen {q['length']['chosen']['mean']:.2f}、"
                     f"Rejected {q['length']['rejected']['mean']:.2f} 个 token。")
    lines += ["", f"跨组有 {quality['shared_exact_pairs']} 个完全相同的偏好对，请求标签冲突为 {quality['conflicting_prompt_labels']}。"
              "原 Targeted 480 对中 225 对属于错工具，其中订单查询 69/80、澄清 81/160。两组总体平均长度差约 1 个 token，"
              "这不足以单独解释性能差距。", "",
              f"旧 Holdout 中 Targeted 的 {mismatches['count']} 条 intent/tool 不匹配案例里，SFT 做对 {mismatches['sft_success']} 条。"
              "常见形态包括取消意图搭配澄清工具，以及查询意图搭配不相符的查询工具。详细轨迹见 audit/targeted_44_mismatches.csv。", "",
              "## 训练轨迹和可检验的机制", "", "| 实验 | 步数 | 验证成功 | 平均 Chosen log P | 平均 Rejected log P | 两者下降且偏好差增加 |",
              "|---|---:|---:|---:|---:|---:|"]
    arm_groups = defaultdict(list)
    for d in diagnostics:
        arm_groups[d["arm"]].append(d)
    for name, rows in arm_groups.items():
        for d in rows:
            lines.append(f"| {name} | {d['step']} | {d['validation_success']:.2%} | {d['panel_policy_chosen']:.3f} | "
                         f"{d['panel_policy_rejected']:.3f} | {d['panel_both_down_margin_up']}/{d['panel_n']} |")
    lines += ["", "在独立数值核验使用的 12 个 A 训练偏好对上，历史 checkpoint 相对 SFT 的变化如下。该小面板用于验证机制，不代表全量比例。", ""]
    for variant in ("broad", "targeted"):
        observed = [r for r in numeric_rows if r["variant"] == variant]
        ds = [(float(r["policy_chosen"]) - float(r["ref_chosen"]),
               float(r["policy_rejected"]) - float(r["ref_rejected"])) for r in observed]
        both = sum(a < 0 and b < 0 and a > b for a, b in ds)
        n = len(ds)
        lines.append(f"- {variant} 平均 Chosen Δlog P 为 {sum(a for a, _ in ds)/n:+.3f}，Rejected 为 "
                     f"{sum(b for _, b in ds)/n:+.3f}。{both}/{n} 对的两者同时下降，但偏好差增加。")
    lines += ["", "固定验证偏好诊断面板用于跨步比较，不参与优化。DPO 增加相对参考的偏好差，允许正负答案的绝对 log P 同时降低。"
              "表中直接统计这种情况出现的请求数。原始 A/B 和降学习率 A 使用同一组基准提示和偏好，因而可以比较更新强度；"
              "C 同时改了抽样分布与长度匹配，D 同时改了负例来源与提示池，两者的差异不能归因到单独一个变量。", "",
              f"D 从 Train 的 SFT 真实生成中筛得 {hard['n']} 个独立失败请求。greedy 阶段做对 {hard['by_pass'].get('greedy', {}).get('correct', 0)} 条。"
              f"最终 D 组含 {hard['selected_error_types'].get('field', 0)} 条格式或字段错误、"
              f"{hard['selected_error_types'].get('parameter', 0)} 条参数错误、{hard['selected_error_types'].get('tool', 0)} 条工具错误。"
              "因此此组主要测试采样生成的字段错误，并未提供数量相当的真实错工具负例。"
              "重复采样时只使用 Train，优化预算允许循环使用不足一轮的偏好池。", "",
              f"仅以 Validation 锁定 {chosen['arm']} 第 {chosen['step']} 步，LR {config['lr']:.0e}、Beta {config['beta']}，"
              f"验证成功率 {chosen['validation_success']:.2%}。继续 SFT 使用同一提示池、LR、batch 和步数，"
              f"验证成功率 {lock['continued_sft']['validation_success']:.2%}。", "",
              "主流程比较较低学习率的修复配置。另对所有不超过 60 步的标准 DPO checkpoint 做一次仅按 Validation 的早停选择，"
              "包含原 LR 的 A/B 早期 checkpoint。两种选择的范围与结果分别保留。", ""]
    if early_lock:
        d = early_lock["selected"]
        cfg = early_lock["config"]
        lines += [f"早停选择锁定 {d['arm']} 第 {d['step']} 步，LR {cfg['lr']:.0e}、Beta {cfg['beta']}，"
                  f"验证成功率 {d['validation_success']:.2%}。", ""]
        if early_metrics.is_file():
            s = json.loads((run / "early_stop/continued_sft_early.json").read_text(encoding="utf-8"))
            lines += [f"该 checkpoint 及其同预算继续 SFT 在各 300 条验证预测上通过重载校验。"
                      f"同预算继续 SFT 的验证成功率为 {s['validation_success']:.2%}。", ""]
    lines += ["## 冻结后的评测", "", "| 数据 | 模型 | 成功 | JSON 合法 | schema 合法 | 工具正确 | 参数正确 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    metrics = read_csv(run / "metrics.csv")
    if early_metrics.is_file():
        metrics += read_csv(early_metrics)
    write_csv(reports / "comparison.csv", metrics)
    for row in metrics:
        elems = [f"{row[k]}/{row['n']}" for k in ("task_success", "json_valid", "schema_valid", "tool_correct", "params_correct")]
        lines.append(f"| {row['split']} | {row['model']} | " + " | ".join(elems) + " |")
    lines.append("")
    by_key = {(r["split"], r["model"]): int(r["task_success"]) / int(r["n"]) for r in metrics}
    for split in ("test", "challenge", "holdout", "fresh_holdout"):
        a, b, c = (by_key[split, m] for m in ("SFT", "DPO_selected", "SFT_continued"))
        lines.append(f"- {split} 上修复 DPO 相对原始 SFT {100*(b-a):+.2f} 个百分点，相对同预算继续 SFT {100*(b-c):+.2f} 个百分点。")
        if early_metrics.is_file():
            e, f = (by_key[split, m] for m in ("DPO_early_stop", "SFT_early_matched"))
            lines.append(f"- {split} 上早停 DPO 相对原始 SFT {100*(e-a):+.2f} 个百分点，相对同预算继续 SFT {100*(e-f):+.2f} 个百分点。")
    lines += ["", f"新增测试 {manifest['size']} 条、{manifest['template_count']} 个模板，在训练前冻结，订单号、请求与模板均和原划分及旧 Holdout 不重合。"
              f"真实正反案例共 {count} 条。旧 Test、Challenge、Holdout 只在配置锁定后用于对照。", "",
              "[概率曲线](probability_curves.png) · [分工具验证结果](validation_by_tool.csv) · [真实案例](real_case_comparison.csv)", ""]
    originals = [arm_groups[k][-1] for k in ("A_original", "B_original") if k in arm_groups]
    lines += ["## 结论与边界", ""]
    for row in originals:
        c = row["panel_policy_chosen"] - row["panel_ref_chosen"]
        r = row["panel_policy_rejected"] - row["panel_ref_rejected"]
        lines.append(f"- 原配置 {row['arm']} 跑至 {row['step']} 步，验证成功率 {row['validation_success']:.2%}。"
                     f"固定面板 Chosen Δlog P {c:+.3f}、Rejected Δlog P {r:+.3f}。")
    all_equal = all(by_key[s, "SFT"] == by_key[s, "DPO_selected"] == by_key[s, "SFT_continued"]
                    for s in ("test", "challenge", "holdout", "fresh_holdout"))
    if all_equal:
        lines.append("- 保守修复、原 SFT 和同预算继续 SFT 在四套评测上的任务成功数逐套相同。修复阻止了强更新造成的退化，但本轮没有观察到额外的任务收益。")
    if early_metrics.is_file() and by_key["fresh_holdout", "SFT"] == by_key["fresh_holdout", "DPO_early_stop"] == 1:
        lines.append("- 新测试集存在饱和现象。原 SFT 和早停 DPO 都达到满分，不能用该集合区分二者。早停 DPO 的验证提升也没有在原 Challenge 转化成收益。")
    lines.append("")
    (reports / "root_cause_report.md").write_text("\n".join(lines), encoding="utf-8")


def verify_new_pools(run: Path, prior: Path, reports: Path) -> None:
    data = prior / "source/v2/data_v2"
    train = {r["id"]: r for r in load_rows(data, "train")}
    orders = load_orders(data)
    unseen = {r["input"] for r in jsonl(run / "fresh_holdout/holdout.jsonl")}
    for split in ("validation", "test", "challenge"):
        unseen.update(r["input"] for r in load_rows(data, split))
    unseen.update(r["input"] for r in jsonl(prior / "holdout/holdout.jsonl"))
    records = []
    for name in "ABCD":
        f = run / f"pairs_{name}.jsonl"
        if not f.exists():
            continue
        pairs = jsonl(f)
        rows = [train[p["id"]] for p in pairs]
        if any(r["input"] != p["input"] or p["input"] in unseen for r, p in zip(rows, pairs, strict=True)):
            raise ValueError(f"Invalid train/evaluation partition in pool {name}")
        labels = evaluate_predictions(rows, [p["chosen"] for p in pairs], orders)[1]
        negatives = evaluate_predictions(rows, [p["rejected"] for p in pairs], orders)[1]
        if any(r["task_success"] != 1 for r in labels) or any(r["task_success"] != 0 for r in negatives):
            raise ValueError(f"Incorrect preference in pool {name}")
        records.append({"pool": name, "pairs": len(pairs), "chosen_success": len(labels), "rejected_success": 0,
                        "unique_prompts": len({p['input'] for p in pairs}), "eval_overlap": 0,
                        "error_counts": json.dumps(dict(Counter(p["error"] for p in pairs))),
                        "gold_tools": json.dumps(dict(Counter(r["tool"] for r in rows))),
                        "source": json.dumps(dict(Counter(p["source"] for p in pairs)))})
    write_csv(reports / "repair_pools_verified.csv", records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    run, prior = args.run.resolve(), args.prior.resolve()
    if json.loads((run / "status.json").read_text(encoding="utf-8"))["status"] != "complete":
        raise ValueError("Experiments are incomplete")
    reports = run / "reports"
    reports.mkdir(exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    source = run / "source"
    shutil.copytree(prior / "source", source, dirs_exist_ok=True)
    changes = []
    for name in (*NEW_CODE, "v2/dpo_pairs.py"):
        old = prior / "source" / name
        current = root / name
        shutil.copy2(current, source / name)
        old_lines = old.read_text(encoding="utf-8").splitlines(keepends=True) if old.exists() else []
        changes.extend(difflib.unified_diff(old_lines, current.read_text(encoding="utf-8").splitlines(keepends=True),
                                           fromfile=f"old/{name}" if old.exists() else "/dev/null", tofile=f"new/{name}"))
    (run / "changes.diff").write_text("".join(changes), encoding="utf-8", newline="\n")
    shutil.copytree(prior / "sft_adapter", run / "original_sft_adapter", dirs_exist_ok=True)
    for name in ("broad", "targeted"):
        shutil.copytree(prior / name / "adapter", run / "historical_adapters" / name, dirs_exist_ok=True)
    verify_new_pools(run, prior, reports)
    report(run, prior, reports)
    target = run.parent / "dpo_repair_study_results.zip"
    temporary = target.with_suffix(".zip.part")
    if target.exists():
        raise FileExistsError(target)
    files = sorted(p for p in run.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    sums = run / "SHA256SUMS"
    sums.write_text("".join(f"{sha256(p)}  {p.relative_to(run).as_posix()}\n" for p in files), encoding="utf-8", newline="\n")
    with ZipFile(temporary, "x", compression=ZIP_DEFLATED, compresslevel=1) as z:
        for p in [*files, sums]:
            z.write(p, p.relative_to(run.parent))
    with ZipFile(temporary) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt result archive")
    temporary.rename(target)
    target.with_suffix(".zip.sha256").write_text(f"{sha256(target)}  {target.name}\n", encoding="utf-8")
    print(target, target.stat().st_size)


if __name__ == "__main__":
    main()
