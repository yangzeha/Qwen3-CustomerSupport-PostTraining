"""Export exact core excerpts and link them to the runnable project."""

import argparse
import ast
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROUTE = {
    "final_t5/data.py": ("build", "freeze"),
    "lora.py": ("LoRALinear", "install_lora"),
    "v2/model_io.py": ("add_json_tokens", "enable_json_token_rows", "save_v2_adapter", "load_v2_adapter"),
    "strict_t5/sft.py": ("schedule", "start_model", "sweep_sft"),
    "v2/train_sft.py": ("tokenize_batch",),
    "final_t5/preferences.py": ("corrupt", "construct"),
    "v2/train_dpo.py": ("encode_preferences", "sum_target_logps", "conditional_logps", "dpo_loss"),
    "v2/run_dpo_repair.py": ("train_arm",),
    "final_t5/train_dpo.py": ("train",),
    "final_t5/evaluate.py": ("decode", "typed_fields", "run_call", "score_one", "evaluate_predictions"),
    "v2/evaluate.py": ("generate",),
    "final_t5/run_experiment.py": ("formal",),
}


def effective(lines):
    return sum(bool(line.strip()) and not line.lstrip().startswith("#") for line in lines)


def guide(root):
    source = root/"source"
    entries, excerpt_files = [], {}
    functions = physical = code = 0
    entries.extend(["# 一天核心代码指南", "", "函数行号对应成果包中可运行的 source。学习 ZIP 按原文件组织精读片段，"
                    "保留这些函数完整实现。精读片段用于阅读，完整复现实验从 source 运行。",
                    "", "| 核心文件 | 文件物理行 | 文件有效行 | 精读定义（原始起止行） | 精读有效行 |",
                    "|---|---:|---:|---|---:|"])
    for path, names in ROUTE.items():
        text=(source/path).read_text(encoding="utf-8-sig")
        lines=text.splitlines()
        nodes={node.name:node for node in ast.parse(text).body if isinstance(node,(ast.FunctionDef,ast.ClassDef))}
        labels, excerpts, count=[],[],0
        for name in names:
            node=nodes[name]
            start=min([node.lineno,*[d.lineno for d in node.decorator_list]])
            end=node.end_lineno
            original=lines[start-1:end]
            labels.append(f"`{name}` {start}–{end}")
            excerpts.extend([f"# {path}:{start}–{end}",*original,""])
            count+=effective(original)
            physical+=len(original)
            functions+=1
        code+=count
        entries.append(f"| `{path}` | {len(lines)} | {effective(lines)} | {' · '.join(labels)} | {count} |")
        excerpt_files["core/"+path]="\n".join(excerpts)
    entries.extend(["", f"精读共 {functions} 个定义、{code} 个有效行、{physical} 个物理行。"
                    "有效行排除纯注释与空行。完整工程还包括模板库、数据审计、输入检查、CLI、报告和归档代码。",
                    "", "## 调用关系与一天安排", "",
                    "1. 数据及金标，60 分钟。读 `data.build → run_call`，再看 `freeze → run_audit`。"
                    "先划分实体和模板，再生成请求与模拟状态，回放金标后固化 SHA-256。",
                    "2. T5 和 LoRA，95 分钟。读 `start_model → add_json_tokens → install_lora → enable_json_token_rows`。"
                    "Full 更新全部参数，LoRA 冻结基座后仅放开低秩分支及两行共享 Embedding。",
                    "3. SFT，75 分钟。读 `schedule → sweep_sft → tokenize_batch → model(...).loss`。"
                    "labels 中 PAD 置为 −100。T5 在内部右移 decoder 输入，并返回 token 交叉熵。"
                    "严格业务成功率只从 Validation 选 checkpoint。",
                    "4. 偏好构建和 DPO，115 分钟。读 `construct → train_dpo.train → train_arm → conditional_logps → dpo_loss`。"
                    "Teacher forcing 求和非 PAD token 的序列 logp，log-sigmoid 在 `v2/train_dpo.py`。"
                    "核对 policy/reference 两边冻结、起点一致和两者的绝对概率变化。",
                    "5. 评测和案例，85 分钟。读 `formal → generate → evaluate_predictions → score_one → run_call`。"
                    "确认全体和真值子集的分母、参数类型检查和严格成功，再过一遍对照案例。",
                    "6. 结果复述，50 分钟。用复现报告的四模型指标和实际失败案例回答 INTERVIEW_GUIDE.md。"])
    summary="\n".join(entries)+"\n"
    (root/"CORE_CODE_GUIDE.md").write_text(summary,encoding="utf-8")
    with ZipFile(root/"learning-source.zip","w",ZIP_DEFLATED) as archive:
        for name, body in excerpt_files.items():
            archive.writestr(name, body)
        archive.writestr("CORE_CODE_GUIDE.md",summary)
        archive.write(root/"INTERVIEW_GUIDE.md","INTERVIEW_GUIDE.md")
        archive.write(root/"frozen/scoring_protocol.json","examples/scoring_protocol.json")
        sample=(root/"frozen/manual_review_queue.csv").read_text(encoding="utf-8").splitlines()[:9]
        archive.writestr("examples/train_samples.csv","\n".join(sample)+"\n")


def interview(root):
    run=root/"run"
    lock=json.loads((run/"selection_lock.json").read_text(encoding="utf-8"))
    lora=json.loads((run/"lora/summary.json").read_text(encoding="utf-8"))
    lines=["# 面试快速复习", "",
           "## 数据与隔离", "",
           "**怎样证明新测试没有复用训练模板？** `data.build` 在采样前指定各 split 模板族和编号范围。"
           "`strict_t5.audit` 检查精确、归一化、变量掩码、模板族、实体和字符近似，冻结后核对哈希。"
           "字符近似发现词面重复，对同义语义改写有局限。",
           "**缺参和拒绝怎么区别？** 缺少可执行参数或当前意图冲突走 `request_clarification`。明确请求业务工具之外的动作时用 `refuse_request`。",
           "", "## T5、SFT 和 LoRA", "",
           "**Full SFT 的损失在哪里？** `strict_t5/sft.py` 的 `sweep_sft` 调用 T5 forward。"
           "目标 token 中的 PAD 在 `tokenize_batch` 设为 −100，T5 右移 labels 后计算交叉熵。",
           "**LoRA 为什么省参数、显存下降比例却更小？** `LoRALinear.forward` 在已有 q/v 投影上加低秩增量，"
           f"本轮有效更新 {lora['effective_updated_parameters']:,} 个参数。冻结基座仍驻留显存，"
           "激活、矩阵运算和 AdamW 管理的嵌入张量也需要空间。",
           "**为什么加花括号？** 先验证原 tokenizer 的两个字符独立编码，再添加对应词元。"
           "LoRA SFT 通过梯度 hook 只保留这两行的梯度，Adapter 保存共享嵌入行，DPO 冻结它们。",
           "", "## DPO 与结果", "",
           "**DPO 的 logp 如何算？** `conditional_logps` 给 encoder 输入同一 Prompt，再对 chosen/rejected 标签 teacher forcing。"
           "`sum_target_logps` 对非 PAD 标签（含 EOS）求和，`dpo_loss` 优化 policy 相对 frozen reference 的偏好差。",
           "**DPO loss 变低能说明任务更好吗？** 还要看冻结成功率及拒绝/澄清子类。"
           f"本轮 Validation 选中第 {lock['selected_dpo_step']} 步。Chosen 和 Rejected 的绝对 logp 都可能降低，"
           "Rejected 降得更多时仍能增加相对偏好。完整证据见复现报告。",
           "", "## 评测", "",
           "**格式错怎么算？** `score_one` 会把不可解析、非对象及非法 schema 的严格任务成功设为 0。"
           "字段位置和空白不参与匹配，字符串、数字、布尔等类型参与键值匹配。"
           "拒绝、澄清按真实类别分别算，其余整体指标使用全部请求。",
           "**旧实验和本轮能直接比较百分比吗？** 旧版把不支持的业务映射为澄清，本轮改成明确拒绝。"
           "数据、训练预算和评分也变化，所以主结论从同一冻结数据的公平对照得出。"]
    (root/"INTERVIEW_GUIDE.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    interview(root)
    guide(root)
