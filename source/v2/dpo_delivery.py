"""Build the study guide and archive a completed DPO study beside its run directory."""

from __future__ import annotations

import argparse
import ast
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .data import sha256
from .report import read_csv, write_csv


CORE = {
    "v2/dpo_pairs.py": "看验证失败类别如何变成训练负例比例，再追踪每条偏好对的来源",
    "v2/train_dpo.py": "先读 sum_target_logps 和 dpo_loss，再看 train_policy 如何冻结参考与嵌入",
    "v2/run_dpo_study.py": "串联数据冻结、两组训练、重载验证和五组评测",
    "v2/evaluate.py": "追踪 generate、evaluate_predictions 和任务成功的完整判定",
    "v2/model_io.py": "看新增词元、共享嵌入和 LoRA 如何保存及恢复",
    "lora.py": "看低秩增量、A/B 初始化及参数冻结",
    "v2/train_sft.py": "读 teacher forcing、标签 padding 和 SFT checkpoint 选择",
    "v2/data.py": "检查按模板划分、冻结哈希与标准输出的生成",
    "v2/agent.py": "看 JSON 解析、schema 检查和执行入口",
    "v2/tools.py": "看模拟工具和基于观察值的回复",
    "v2/rules.py": "核对规则基线能看到的输入",
    "v2/report.py": "核对评测记录如何读取和导出",
}


def guide(root: Path, reports: Path) -> None:
    rows, functions = [], []
    lines = ["# T5 客服工具调用和 DPO 源码阅读指南", "",
             "按下表顺序读。前 5 个文件贯通本轮 DPO，后 7 个文件用于追溯 SFT、数据和规则评测。",
             "行数按归档内实际文件统计。代码行数去掉空行与整行注释，保留文档字符串。函数统计包含方法和嵌套函数，类本身单独列名。", "",
             "| 文件 | 物理行 | 代码行 | 函数 | 阅读重点 |", "|---|---:|---:|---:|---|"]
    for name, purpose in CORE.items():
        text = (root / name).read_text(encoding="utf-8")
        source = text.splitlines()
        nodes = [node for node in ast.walk(ast.parse(text)) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        code = sum(bool(line.strip()) and not line.lstrip().startswith("#") for line in source)
        rows.append((len(source), code, len(nodes)))
        lines.append(f"| {name} | {len(source)} | {code} | {len(nodes)} | {purpose} |")
        for node in sorted(nodes, key=lambda n: n.lineno):
            functions.append({"file": name, "function": node.name, "start_line": node.lineno,
                              "end_line": node.end_lineno})
    p, c, f = map(sum, zip(*rows))
    dpo_p, dpo_c, dpo_f = map(sum, zip(*rows[:5]))
    lines += ["", f"DPO 主线路共 5 个文件、{dpo_f} 个函数、{dpo_c} 行代码（{dpo_p} 行物理文本）。",
              f"完整阅读范围共 {len(rows)} 个文件、{f} 个函数、{c} 行代码（{p} 行物理文本）。", "",
              "函数的起止行见 [函数索引](source_functions.csv)。源文件放在实验归档的 source 目录。", "",
              "建议先手算一批 DPO 损失。T5 用标签右移得到 decoder 输入，目标 log probability 对有效目标 token 求和。",
              "接着用首步日志确认策略与参考相同，Loss 等于 log(2)。最后对照评测和失败案例，区分偏好准确率与模拟业务成功率。", ""]
    (reports / "CORE_CODE_GUIDE.md").write_text("\n".join(lines), encoding="utf-8")
    write_csv(reports / "source_functions.csv", functions)
    print(f"guide: {len(rows)} files, {f} functions, {c} code lines; DPO: 5 files, {dpo_f} functions, {dpo_c} code lines")


def report(run: Path) -> None:
    reports = run / "reports"
    metrics = read_csv(reports / "metrics.csv")
    audit = json.loads((run / "preferences_audit.json").read_text(encoding="utf-8"))
    reloads = {v: json.loads((run / v / "reload_check.json").read_text(encoding="utf-8")) for v in ("broad", "targeted")}
    lines = ["# T5-base LoRA SFT 与两种 DPO 的实测对照", "",
             "两组 DPO 从同一份 H200 SFT checkpoint 初始化策略和冻结的参考模型。训练仅更新 LoRA A/B，继承并冻结两个花括号对应的共享嵌入行。",
             "两组固定训练一轮，学习率 5e-5，beta 0.1，batch size 4。没有根据 Test、Challenge 或新增 Holdout 调整参数。",
             "Broad 与 Targeted 使用相同训练请求。Broad 均衡构造三类负例。Targeted 从 Validation 的失败类别频次选择负例类型，优先复用同类别的 Train 实际预测。验证请求和预测本身只参与失败类型统计。", ""]
    for v in ("broad", "targeted"):
        info = audit["train_pairs"][v]
        train = json.loads((run / v / "summary.json").read_text(encoding="utf-8"))
        first = json.loads((run / v / "train_log.jsonl").read_text(encoding="utf-8").splitlines()[0])
        lines += [f"- **{v}** 完成 {train['steps']} 步、{info['n']} 对，真实训练集预测负例 {info['sources'].get('sft_train_prediction', 0)} 对。"
                  f"首步 Loss {first['loss']:.6f}，平均 Loss {train['mean_loss']:.6f}，线上训练偏好准确率 {train['preference_accuracy']:.1%}。"
                  f"保存并重载后验证预测 {reloads[v]['identical_rows']}/{reloads[v]['n']} 条相同。"]
    lines += ["", "偏好准确率按当步策略相对冻结参考的偏好 margin 大于零计算，平局单独记录。目标序列按 T5 teacher forcing 计分，计入 EOS 并屏蔽 padding。", "",
              "| 数据 | 模型 | 成功 | JSON 合法 | 正确工具 | 正确参数 |", "|---|---|---:|---:|---:|---:|"]
    table = {(r["split"], r["model"]): r for r in metrics}
    for r in metrics:
        cells = [f"{r[k + '_count']}/{r['n']}" for k in ("task_success", "json_valid", "tool_correct", "params_correct")]
        lines.append(f"| {r['split']} | {r['model']} | " + " | ".join(cells) + " |")
    lines += ["", "## 相对 SFT 的变化", ""]
    for split in ("test", "challenge", "holdout"):
        sft, broad, targeted = (float(table[(split, v)]["task_success_rate"]) for v in ("sft", "broad", "targeted"))
        lines.append(f"- {split} 任务成功率相比 SFT，Broad 为 {(broad-sft)*100:+.2f} 个百分点，Targeted 为 {(targeted-sft)*100:+.2f} 个百分点。Targeted 相比 Broad 为 {(targeted-broad)*100:+.2f} 个百分点。")
    lines += ["", "Holdout 在本轮训练和评测前冻结，包含独立模板及订单号。三套数据均使用模拟工具、同一提示和评分，模型采用 greedy 解码、最多 128 个新 token。",
              "原 Test 和 Challenge 过去已查看，保留用于历史对照。Holdout 衡量同一合成业务环境内的迁移表现。", "",
              "[指标表](metrics.csv) · [全量逐样本预测](predictions.csv) · [对照案例](failure_cases.csv) · [相对 SFT 的样本变化](transitions.csv) · [源码阅读指南](CORE_CODE_GUIDE.md)", ""]
    (reports / "reproduction_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if json.loads((run / "status.json").read_text(encoding="utf-8"))["status"] != "complete":
        raise ValueError("Cannot archive an incomplete study")
    root = Path(__file__).resolve().parents[1]
    source = run / "source"
    files = list(CORE) + ["THIRD_PARTY.md", "v2/__init__.py", "v2/tests/test_dpo.py", "v2/tests/test_v2.py",
                         "v2/run_dpo_h200_20261208.sh", "v2/run_eval_jsonrows_20261208.sh", "v2/dpo_delivery.py"]
    for name in files:
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, p)
    frozen = root / "v2/data_v2"
    manifest = json.loads((run / "parent_data_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if sha256(frozen / name) != expected:
            raise ValueError(f"Local frozen data differs from GPU input: {name}")
        p = source / "v2/data_v2" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(frozen / name, p)
    shutil.copy2(frozen / "manifest.json", source / "v2/data_v2/manifest.json")
    guide(source, run / "reports")
    report(run)
    metrics = read_csv(run / "reports/metrics.csv")
    if len(metrics) != 15 or len(read_csv(run / "reports/predictions.csv")) != sum(int(row["n"]) for row in metrics):
        raise ValueError("Wrong final evaluation row count")
    files = sorted(p for p in run.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    manifest_path = run / "SHA256SUMS"
    manifest_path.write_text("".join(f"{sha256(p)}  {p.relative_to(run).as_posix()}\n" for p in files),
                             encoding="utf-8", newline="\n")
    target = run.with_name(run.name + "_results.zip")
    temporary = target.with_suffix(".zip.part")
    if target.exists():
        raise FileExistsError(target)
    with ZipFile(temporary, "x", compression=ZIP_DEFLATED) as archive:
        for p in [*files, manifest_path]:
            archive.write(p, p.relative_to(run.parent))
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid output archive")
    temporary.rename(target)
    target.with_suffix(".zip.sha256").write_text(f"{sha256(target)}  {target.name}\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
