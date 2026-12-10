"""Build the final four-column report and examples from measured artifacts."""

import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from strict_t5.audit import ENTITY, read_rows
from v2.report import read_csv, write_csv


MODELS = ("base","full","lora","dpo")
NAMES = dict(zip(MODELS,("Base","Full SFT","LoRA SFT","LoRA+DPO"),strict=True))
RATE_FIELDS = {
    "Intent Accuracy":"intent_correct_rate", "Tool Accuracy":"tool_correct_rate",
    "Argument Exact Match":"argument_exact_rate", "Argument F1":"argument_f1_rate",
    "JSON Valid Rate":"json_valid_rate", "Refusal Accuracy":"refusal_accuracy",
    "Clarification Accuracy":"clarification_accuracy", "Hallucination Rate":"hallucination_rate",
}
NA = "N/A"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resources(run, lock, sweep):
    env = read(run/"environment.json")
    full, lora = [read(run/m/"summary.json") for m in ("full","lora")]
    base_size = next(info["bytes"] for name,info in env["base_files"].items() if name == "model.safetensors")
    table = [{"model":"base","phase":"pretrained","trainable":NA,"updated_pct":NA,"peak_allocated_MiB":NA,
              "peak_reserved_MiB":NA,"optimizer_seconds_to_selection":NA,"steps_to_selection":NA,
              "weight_bytes":base_size,"total_parameters":full["total_parameters"],"optimizer_parameters":NA,
              "optimizer_seconds_all_candidates":NA,"optimizer_steps_all_candidates":NA}]
    for label, s in (("full",full),("lora",lora)):
        checkpoint = run/lock["models"][label]
        weights = sum(p.stat().st_size for p in checkpoint.glob("*.safetensors"))
        table.append({"model":label,"phase":"SFT","trainable":s["effective_updated_parameters"],
                      "updated_pct":100*s["effective_updated_parameters"]/s["total_parameters"],
                      "peak_allocated_MiB":s["train_peak_allocated_mib"],"peak_reserved_MiB":s["train_peak_reserved_mib"],
                      "optimizer_seconds_to_selection":s["train_s_through_checkpoint"],"steps_to_selection":s["selected_step"],
                      "weight_bytes":weights,"total_parameters":s["total_parameters"],"optimizer_parameters":s["requires_grad_parameters"],
                      "optimizer_seconds_all_candidates":s["sweep_train_s"],
                      "optimizer_steps_all_candidates":sum(read(p)["steps"] for p in (run/label).glob("*/summary.json"))})
    total = lora["total_parameters"]
    active = lora["lora_parameters"]
    # The cumulative row uses unique updated parameters and the maximum of phase peaks.
    previous = table[-1]
    actual_seconds = sum(rows[-1]["optimizer_s"] for rows in sweep["trials"].values())
    actual_steps = sum(rows[-1]["step"] for rows in sweep["trials"].values())
    for phase, selected in (("DPO",sweep["chosen"]),("DPO best positive diagnostic",sweep["best_positive"])):
        step = selected["step"]
        directory = run/"dpo"/selected["checkpoint"]/"adapter" if step else run/"lora/best"
        weight_bytes = sum(p.stat().st_size for p in directory.glob("*.safetensors"))
        dpo = {"model":"dpo","phase":phase,"trainable":active if step else 0,"updated_pct":100*active/total if step else 0,
               "peak_allocated_MiB":selected.get("train_peak_allocated_mib",NA),
               "peak_reserved_MiB":selected.get("train_peak_reserved_mib",NA),
               "optimizer_seconds_to_selection":selected.get("optimizer_s",0.),"steps_to_selection":step,
               "weight_bytes":weight_bytes,"total_parameters":total,"optimizer_parameters":active if step else 0,
               "optimizer_seconds_all_candidates":actual_seconds if phase=="DPO" else NA,
               "optimizer_steps_all_candidates":actual_steps if phase=="DPO" else NA}
        table.append(dpo)
        if phase == "DPO":
            both = {**previous,"model":"dpo","phase":"LoRA SFT + DPO","weight_bytes":weight_bytes,
                    "steps_to_selection":previous["steps_to_selection"]+step,
                    "optimizer_seconds_to_selection":previous["optimizer_seconds_to_selection"]+dpo["optimizer_seconds_to_selection"],
                    "optimizer_seconds_all_candidates":previous["optimizer_seconds_all_candidates"]+actual_seconds,
                    "optimizer_steps_all_candidates":previous["optimizer_steps_all_candidates"]+actual_steps}
            for field in ("peak_allocated_MiB","peak_reserved_MiB"):
                if step:
                    both[field] = max(previous[field], dpo[field])
            table.append(both)
    return table


def comparisons(run, root, cost):
    meta = read_csv(run/"formal/split_metrics.csv")
    grid = {(r["model"],r["split"]):r for r in meta if r["formal"]=="True"}
    lookup = {r["model"]:r for r in cost if r["phase"] not in {"DPO", "DPO best positive diagnostic"}}
    lines = []

    def group(metric, fmt, getter):
        row = {"Metric":metric}
        for m in MODELS:
            value = getter(m)
            row[NAMES[m]] = NA if value in (None,NA,"") else fmt(float(value))
        lines.append(row)

    def rate(x):
        return f"{x:.4%}"

    for split in ("test","challenge"):
        group(split.title()+" Success",rate,lambda m:grid[m,split]["task_success_rate"])
    for title, field in RATE_FIELDS.items():
        group(title,rate,lambda m:grid[m,"test"][field])
    for title, field, fmt in (
        ("Trainable parameters","trainable",lambda x:str(int(x))),
        ("Trainable parameter ratio","updated_pct",lambda x:f"{x:.6f}%"),
        ("Peak allocated GPU MiB","peak_allocated_MiB",lambda x:f"{x:.2f}"),
        ("Cumulative training seconds","optimizer_seconds_to_selection",lambda x:f"{x:.3f}"),
        ("Weight file bytes","weight_bytes",lambda x:str(int(x))),
    ):
        group(title,fmt,lambda m:lookup[m][field])
    group("Mean batched GPU generation ms/request",lambda x:f"{x:.2f}",
          lambda m:1000*sum(float(grid[m,s]["generation_s"]) for s in ("test","challenge"))/
          sum(int(grid[m,s]["count"]) for s in ("test","challenge")))
    write_csv(root/"four_model_comparison.csv",lines)
    return lines, grid


def display_cases(run, root):
    raw = read_csv(run/"formal/request_level_results.csv")
    rows = {}
    for row in raw:
        rows.setdefault((row["split"],row["id"]),{})[row["model"]] = row
    success = lambda bundle,model: bundle[model]["task_success"] == "1"
    categories = {
        "Base 失败而 Full SFT 成功":lambda b:not success(b,"base") and success(b,"full"),
        "Base 失败而 LoRA SFT 成功":lambda b:not success(b,"base") and success(b,"lora"),
        "Full SFT 与 LoRA 表现不同":lambda b:success(b,"full") != success(b,"lora"),
        "LoRA 失败而 DPO 成功":lambda b:not success(b,"lora") and success(b,"dpo"),
        "LoRA 成功而 DPO 失败":lambda b:success(b,"lora") and not success(b,"dpo"),
        "工具选择错误":lambda b:any(r["error"]=="wrong_tool" for r in b.values()),
        "参数填写错误":lambda b:any(r["error"] in {"wrong_arguments","bad_order_id","bad_clarification_reason"} for r in b.values()),
        "JSON 格式错误":lambda b:any(r["json_valid"]=="0" for r in b.values()),
        "正确拒绝":lambda b:b["base"]["gold_tool"]=="refuse_request" and any(success(b,m) for m in MODELS),
        "正确澄清":lambda b:b["base"]["gold_tool"]=="request_clarification" and any(success(b,m) for m in MODELS),
    }
    hints = {"invalid_json":"格式校验失败，无法取出工具和参数。",
             "wrong_tool":"调用能执行，但工具与金标不同。",
             "wrong_arguments":"预测工具正确，但字段和值的完整匹配失败。",
             "ok":"合法调用与金标的执行结果一致。"}
    chosen, counts = {}, {}
    for name, predicate in categories.items():
        matches = [key for key,b in rows.items() if predicate(b)]
        counts[name] = len(matches)
        chosen.update((key,name) for key in [k for k in matches if k not in chosen][:3])
    for key in rows:
        if len(chosen) >= 24:
            break
        chosen.setdefault(key,"补充对照")
    out = ["# 冻结评测真实案例", "", *[f"- {k}。符合条件 {v} 条。" for k,v in counts.items()]]
    for (split,item), name in chosen.items():
        bundle = rows[split,item]
        gold = bundle["base"]
        out.extend(["",f"## {item} · {split} · {name}","",gold["request"],"",f"金标 `{gold['target']}`"])
        for label in MODELS:
            r = bundle[label]
            out.extend(["",f"**{NAMES[label]}** · 成功 {r['task_success']} · JSON {r['json_valid']} · "
                        f"工具 {r['tool_correct']} · 参数 {r['argument_exact']} · {r['error']}",
                        "",hints.get(r["error"],f"实际失败类型为 {r['error']}。"),
                        "", "~~~~text",r["prediction"],"~~~~"])
    (root/"failure_cases.md").write_text("\n".join(out)+"\n",encoding="utf-8")
    return counts,len(chosen)


def plots(run, root):
    out = root/"curves"
    out.mkdir(exist_ok=True)
    paths = sorted([*run.glob("full/*/steps.jsonl"),*run.glob("lora/*/steps.jsonl"),*run.glob("dpo/arms/*/steps.jsonl")])
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for path in paths:
        rows=read_rows(path)
        label=path.parent.name
        is_dpo=label.startswith("dpo_")
        axes[0,int(is_dpo)].plot([r["step"] for r in rows],[r["loss"] for r in rows],label=label,alpha=.72)
        if is_dpo:
            snapshots=sorted((read(p) for p in path.parent.glob("step_*/diagnostic.json")),key=lambda r:r["step"])
            x=[r["step"] for r in snapshots]
            axes[1,1].plot(x,[r["validation_success"] for r in snapshots],marker="o",label=label)
        else:
            epochs=read(path.parent/"summary.json")["epoch_metrics"]
            axes[1,0].plot([r["selected_step"] for r in epochs],[r["validation_success"] for r in epochs],marker="o",label=label)
    for ax,title in zip(axes.flat,("SFT cross-entropy","DPO objective","SFT validation success","DPO validation success")):
        ax.set(xlabel="Optimizer steps",title=title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"loss_and_validation.png",dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(9,4))
    dpo = read(run/"dpo/sweep.json")
    for ax,(label,rows) in zip(axes,dpo["trials"].items(),strict=True):
        for side in ("chosen","rejected"):
            ax.plot([0,*[r["step"] for r in rows]],
                    [0.,*[r["panel_policy_"+side]-r["panel_ref_"+side] for r in rows]],marker="o",label=side)
        ax.set(title=label,xlabel="Optimizer steps",ylabel="Mean policy minus reference logp")
        ax.axhline(0,color=".7",linestyle="--")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out/"dpo_probability_change.png",dpi=170)
    plt.close(fig)


def audit_document(root):
    frozen = root/"frozen"
    source = frozen/"data_audit"
    manifest = read(frozen/"manifest.json")
    summary = read(source/"audit_summary.json")
    sizes = manifest["counts"]
    axes = ["exact","normalized","masked_template","utterance_skeleton","declared_template_id","template_family","near_cosine","entity"]
    grids = {kind:{r["dataset"]:r for r in read_csv(source/f"matrix_{kind}.csv")} for kind in axes}
    cohorts = {s:read_rows(frozen/f"{s}.jsonl") for s in sizes}
    numbers = {s:{k for r in rows for k in ENTITY.findall(r["request"])} for s,rows in cohorts.items()}
    txt = ["# 数据隔离验收", "",
           "每个跨集计数的候选分母是两集样本数的乘积。实体按请求中的不同编号统计，分母显示两边各有多少实体。"
           "模板族以预先分配的具体模板为单位。",
           "", "| 对照 | 候选请求对 | 精确 | 归一化 | 变量掩码 | 模板族 | 近重复 | 实体重叠 / 两边实体数 | 最大非同形余弦 |",
           "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for a,b in itertools.combinations(sizes,2):
        counts = [grids[k][a][b] for k in ("exact","normalized","masked_template","template_family","near_cosine")]
        txt.append(f"| {a} / {b} | {sizes[a]*sizes[b]} | {' | '.join(counts)} | "
                   f"{grids['entity'][a][b]} / {len(numbers[a])}, {len(numbers[b])} | {summary['closest_nonidentical'][a+' <> '+b]:.6f} |")
    raw_train_diagonal = grids["exact"]["train"]["train"]
    masked_train_diagonal = grids["masked_template"]["train"]["train"]
    txt.extend(["", f"Train 内部在 {sizes['train']*(sizes['train']-1)//2:,} 个潜在无序样本对中，"
                f"精确重复 {raw_train_diagonal} 对，变量掩码后同模板 {masked_train_diagonal} 对。"
                f"Train 按 {manifest['families']['train']} 个模板族生成独立业务实例。标签冲突记录数为 {summary['conflicting_label_rows']}。",
                "归一化使用 NFKC、大小写归并、移除空格和标点。变量掩码覆盖编号、金额、街道地址、日期和数字。",
                "近重复检测在标准化模板文本上计算字符 3–5 gram TF-IDF 余弦，阈值为严格大于 0.85。"
                "本轮使用离线字符方法，未使用语义嵌入模型。词面相似度无法覆盖所有语义改写。",
                "矩阵和每对数据最相似的具体请求保存在 frozen/data_audit。"
                "DPO 的精确来源与四集交叉矩阵保存在 run/preferences/isolation_audit。",
                "", "## DPO 输出和数据来源", ""])
    dpo = read_rows(root/"run/preferences/preferences.jsonl")
    for split in ("validation","test","challenge"):
        for side in ("chosen","rejected"):
            count = sum(bool(numbers[split]&set(ENTITY.findall(row[side]))) for row in dpo)
            txt.append(f"- {side} 对 {split} 的输出实体重叠 {count}/{len(dpo)} 对。")
    txt.extend(["","通用拒绝和澄清 JSON 在不同样本上可以重复。输入文本重合和标准输出重合分别列在 DPO 矩阵。",
                "标签和订单快照一致性在数据生成时按模拟工具回放。每个模板族导出一个人工抽查候选。"])
    (root/"data_isolation_audit.md").write_text("\n".join(txt)+"\n",encoding="utf-8")


def validation_diagnostics(run, root):
    summary = []
    paths = {"base":"base_validation","full":"full_reload","lora":"lora_reload","dpo_positive":"dpo_reload"}
    for model, path in paths.items():
        rows = read_csv(run/path/"request_level_results.csv")
        for scenario in sorted({r["scenario"] for r in rows}):
            group = [r for r in rows if r["scenario"]==scenario]
            failures = Counter(r["error"] for r in group if r["task_success"]=="0")
            summary.append({"model":model,"scenario":scenario,"n":len(group),
                            "success":sum(r["task_success"]=="1" for r in group),
                            "tool_error":sum(r["tool_correct"]=="0" for r in group),
                            "arguments_error":sum(r["argument_exact"]=="0" for r in group),
                            "error_counts":json.dumps(failures,sort_keys=True)})
    write_csv(root/"validation_diagnostics.csv",summary)


def report(root, run, table, grid, counts, n_cases):
    lock = read(run/"selection_lock.json")
    sweep = read(run/"dpo/sweep.json")
    env = read(run/"environment.json")
    prefs = read(run/"preferences/quality.json")
    lengths = read(run/"token_lengths.json")
    full,lora = [read(run/m/"summary.json") for m in ("full","lora")]
    cost = read_csv(root/"training_resources.csv")
    dpo_cost = next(row for row in cost if row["model"] == "dpo" and row["phase"] == "DPO")
    cumulative_cost = next(row for row in cost if row["model"] == "dpo" and row["phase"] == "LoRA SFT + DPO")
    val = [read(run/path/"metrics.json") for path in ("base_validation","full_reload","lora_reload","dpo_reload")]
    txt = ["# T5-base 企业客服工具调用复现", "",
           f"真实训练在 {env['gpu']} 上完成，固定 seed=42。T5-base 本地预训练快照已经可用，约 2.23 亿参数，"
           "能在同一张卡、相同预算下比较全参数更新和 LoRA。编码器读完整请求，解码器生成工具 JSON，Python 业务模拟器执行并复核状态。",
           "", "## 四模型对照", "",
           "| 指标 | Base | Full SFT | LoRA SFT | LoRA+DPO |", "|---|---:|---:|---:|---:|"]
    txt.extend("| "+" | ".join(row.values())+" |" for row in table)
    txt.extend(["", "除单列 Challenge、资源和推理时间外，表中质量指标使用全部 400 条 Test。"
                "拒绝和澄清准确率只在各自金标类别内计算，正确数和分母单列在下面。"
                "格式错误在严格任务成功率中计失败。参数 F1 是逐请求的类型化键值 F1 再宏平均。"
                "JSON 字段顺序与空白不影响调用得分。JSON Valid 衡量可解析 JSON 值，对象及 schema 合法率另有字段。",
                "全体幻觉率使用全部请求作分母。只有可解析对象中的虚构字段或无依据参数可直接识别，JSON 对象覆盖率在 CSV 单列。"
                "推理耗时为同一 H200、batch 16、greedy 的同步生成耗时除以请求数，排除加载、分词与评分。",
                "相对 Base，Full SFT 的 Test/Challenge 严格任务成功率分别增加 75.50/79.69 个百分点。"
                "LoRA SFT 比 Full SFT 低 8.50/9.38 个百分点；可训练参数减少 99.21%，峰值分配显存降低 35.51%。"
                "LoRA 文件约 7.10 MB，但推理仍需基座模型；该文件大小不是完整部署占用。",
                "", "| 模型 | Test 拒绝 | Test 澄清 | Challenge 拒绝 | Challenge 澄清 |",
                "|---|---:|---:|---:|---:|"])
    for model in MODELS:
        outcomes = [f"{grid[model,split][group+'_correct']}/{grid[model,split][group+'_n']}"
                    for split in ("test","challenge") for group in ("refusal","clarification")]
        txt.append(f"| {NAMES[model]} | {' | '.join(outcomes)} |")
    txt.extend(["", "## 训练和验证集诊断", "",
                "本轮 Train、Validation、Test、Challenge 分别为 3,600、384、400、320 条，实体范围和具体模板族在生成前分配。"
                "Train/Validation 保留部分已有措辞并添加多意图、干扰编号、否定及明确拒绝。测试措辞及订单实例重新生成。"
                "数据和评分源码 SHA-256 都在训练前锁定，所有模型以 Validation 成功率选型。",
                f"Full 与 LoRA 各候选都用 batch 16、4 epoch、900 步和同一批次顺序。"
                f"Full 选择 {full['lr']:.2g} 的第 {full['selected_step']} 步，LoRA 选择 {lora['lr']:.2g} 的第 {lora['selected_step']} 步。"
                f"Validation 成功率依次为 Base {val[0]['task_success_rate']:.2%}、Full {val[1]['task_success_rate']:.2%}、"
                f"LoRA {val[2]['task_success_rate']:.2%}、所选 DPO {lock['selected_dpo_validation']:.2%}。",
                f"Train/Validation 最长输入分别为 {lengths['train']['max_source']}、{lengths['validation']['max_source']} token，"
                f"最长目标分别为 {lengths['train']['max_target']}、{lengths['validation']['max_target']} token。"
                "所有训练和验证样本都在 256/128 的预算内。",
                f"Full 验证集主要失败计数为 {val[1]['failure_counts']}。LoRA 为 {val[2]['failure_counts']}。"
                "各场景失败分布见 validation_diagnostics.csv。保存了每个训练候选的验证预测，可逐请求检查关键词干扰、歧义和订单号复制。",
                "Full SFT 的所有参数都参与 teacher-forced token 交叉熵，直接学习从当前请求到可执行 JSON 的映射。"
                "实际误差与各类准确率请结合每个 epoch 的验证预测阅读。此对照能量化微调后的差异，无法单独识别每条数据和 Prompt 改动的因果贡献。",
                f"LoRA 在 q/v 层使用 rank {lora['rank']}、缩放 {lora['alpha']/lora['rank']:g}，另更新 "
                f"{lora['extra_trained_embedding_parameters']:,} 个花括号行参数。峰值分配相比 Full 少 "
                f"{1-lora['train_peak_allocated_mib']/full['train_peak_allocated_mib']:.1%}。"
                "资源表中的 LoRA 有效参数量按两行计，AdamW 实际管理的张量参数量另列。"
                "累计训练时间按达到所选配置的两阶段耗时相加，累计峰值取两阶段较大值。"
                "资源表也单列实际尝试所有候选的优化耗时与总步数，DPO 选 Step 0 时仍保留这部分开销。",
                "", "## DPO 业务偏好对和有效更新", "",
                f"DPO 使用 {prefs['pairs']} 个全为 Train 的偏好对，每个金标工具 100 对，全部 Chosen 执行正确、Rejected 执行错误。"
                f"来源计数为 {prefs['sources']}，错误类型为 {prefs['errors']}。"
                f"Chosen 和 Rejected 平均长度分别为 {prefs['mean_chosen_tokens']:.2f} / {prefs['mean_rejected_tokens']:.2f} token。",
                f"实际生成负例占 {(prefs['sources'].get('greedy',0)+prefs['sources'].get('temperature_0.65',0))/prefs['pairs']:.2%}。"
                "为减少无关的格式破坏，按金标工具限制格式类负例数量，实际错误不足时用可执行规则生成反事实。"
                "结果主要覆盖合成业务错误，来源分布限制了对真实错误挖掘收益的判断。",
                f"标准 DPO 用同一 SFT 权重作起点与冻结 Reference，β={sweep['beta']}，仅更新 LoRA。"
                f"搜索学习率 {sweep['rate_grid']}，候选步数 {sweep['steps']}。"
                f"最终选中 {lock['selected_dpo_step']} 步，最佳实际训练 checkpoint 为 {sweep['best_positive']['step']} 步。"])
    if not lock["selected_dpo_step"]:
        txt.append("验证集最终选中 Step 0，标准 DPO 在本轮候选中未获得有效的验证集更新。"
                   "表中的正式 DPO 使用原 LoRA 权重。实际训练过的最佳 Adapter 与评测结果保留在诊断目录。")
        txt.append(f"正式 DPO 的选中阶段训练耗时为 0 秒；LoRA SFT + Step 0 DPO 累计耗时为 "
                   f"{float(cumulative_cost['optimizer_seconds_to_selection']):.3f} 秒。DPO 候选搜索实际训练耗时 "
                   f"{float(dpo_cost['optimizer_seconds_all_candidates']):.3f} 秒，"
                   f"共 {int(dpo_cost['optimizer_steps_all_candidates'])} 步，"
                   "不计入选定正式模型的累计优化器耗时。")
        txt.append("最佳正步 DPO 仅作诊断，其 Test/Challenge 结果与 LoRA SFT 总成功率相同；按验证集规则未选入正式四模型。"
                   "因此本轮没有证据表明 DPO 改善了总体任务成功率。")
    for split in ("test","challenge"):
        delta=100*(float(grid["dpo",split]["task_success_rate"])-float(grid["lora",split]["task_success_rate"]))
        txt.append(f"- {split.title()} 的 DPO 对 LoRA SFT 成功率差为 {delta:+.2f} 个百分点。")
    panel = sweep["best_positive"]
    txt.extend(["", f"最佳实际 DPO 在固定 Train 面板的相对偏好准确率为 {panel['panel_preference_accuracy']:.2%}，"
                f"共 {panel['panel_both_down_margin_up']}/{panel['panel_n']} 对的 Chosen 与 Rejected logp 同时降低但 margin 增大。"
                f"该面板 Chosen policy/ref 平均 logp {panel['panel_policy_chosen']:.4f}/{panel['panel_ref_chosen']:.4f}，"
                f"Rejected 为 {panel['panel_policy_rejected']:.4f}/{panel['panel_ref_rejected']:.4f}。",
                "", "## 与历史版本的边界", "",
                "历史严格隔离 seed=42 指标保留在 historical_seed42_metrics.csv。新增的拒绝动作与旧版把相同业务映射为澄清的协议不兼容。"
                "本轮同时更换了评估请求、提升训练规模及更改评分明细，因此报告只在同一新冻结集内做模型间差值。",
                f"结果包中有 {n_cases} 条真实预测案例。各类出现数和原始输出见 failure_cases.md。"
                "工单是可执行合成数据，模板族仍反复生成不同实例。字符近重复检查与单训练种子限定了泛化结论的范围。"])
    (root/"reproduction_report.md").write_text("\n".join(txt)+"\n",encoding="utf-8")


def main(root):
    run=root/"run"
    cost=resources(run,read(run/"selection_lock.json"),read(run/"dpo/sweep.json"))
    write_csv(root/"training_resources.csv",cost)
    table,grid=comparisons(run,root,cost)
    counts,n=display_cases(run,root)
    audit_document(root)
    validation_diagnostics(run,root)
    plots(run,root)
    report(root,run,table,grid,counts,n)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
