# 文件目录与源码行数

物理行数含空行和注释。Python 与 shell 均计为源码，包含历史 T5 兼容目录和测试。文档和 JSON 配置不计入。

- Python：56 个文件，6,698 行。
- Shell：8 个文件，297 行。
- 源码合计：6,995 行。

## 核心源码

| 文件 | 行数 |
|---|---:|
| [source/build_v2_data.py](../source/build_v2_data.py) | 273 |
| [source/comparison_model.py](../source/comparison_model.py) | 150 |
| [source/lora.py](../source/lora.py) | 77 |
| [source/run_sft.py](../source/run_sft.py) | 260 |
| [source/run_dpo.py](../source/run_dpo.py) | 240 |
| [source/grpo_train.py](../source/grpo_train.py) | 306 |
| [reward_functions/support_rewards.py](../reward_functions/support_rewards.py) | 124 |
| [source/evaluate_models.py](../source/evaluate_models.py) | 162 |
| [source/final_t5/evaluate.py](../source/final_t5/evaluate.py) | 115 |
| [source/v2/tools.py](../source/v2/tools.py) | 93 |

## 全部源码行数

| 文件 | 行数 |
|---|---:|
| [commands.sh](../commands.sh) | 121 |
| [reward_functions/__init__.py](../reward_functions/__init__.py) | 1 |
| [reward_functions/support_rewards.py](../reward_functions/support_rewards.py) | 124 |
| [simulator/__init__.py](../simulator/__init__.py) | 1 |
| [simulator/support_simulator.py](../simulator/support_simulator.py) | 20 |
| [source/audit_lora_merge.py](../source/audit_lora_merge.py) | 57 |
| [source/build_comparison.py](../source/build_comparison.py) | 263 |
| [source/build_frozen_eval_reports.py](../source/build_frozen_eval_reports.py) | 113 |
| [source/build_v2_data.py](../source/build_v2_data.py) | 273 |
| [source/comparison_model.py](../source/comparison_model.py) | 150 |
| [source/evaluate_models.py](../source/evaluate_models.py) | 162 |
| [source/final_t5/__init__.py](../source/final_t5/__init__.py) | 1 |
| [source/final_t5/archive.py](../source/final_t5/archive.py) | 69 |
| [source/final_t5/commands.sh](../source/final_t5/commands.sh) | 21 |
| [source/final_t5/data.py](../source/final_t5/data.py) | 108 |
| [source/final_t5/evaluate.py](../source/final_t5/evaluate.py) | 115 |
| [source/final_t5/finish.sh](../source/final_t5/finish.sh) | 20 |
| [source/final_t5/inference.py](../source/final_t5/inference.py) | 44 |
| [source/final_t5/learn.py](../source/final_t5/learn.py) | 122 |
| [source/final_t5/preferences.py](../source/final_t5/preferences.py) | 121 |
| [source/final_t5/report.py](../source/final_t5/report.py) | 359 |
| [source/final_t5/run_experiment.py](../source/final_t5/run_experiment.py) | 97 |
| [source/final_t5/templates.py](../source/final_t5/templates.py) | 111 |
| [source/final_t5/train_dpo.py](../source/final_t5/train_dpo.py) | 95 |
| [source/final_t5/train_sft.py](../source/final_t5/train_sft.py) | 77 |
| [source/final_t5/transport.py](../source/final_t5/transport.py) | 97 |
| [source/grpo_train.py](../source/grpo_train.py) | 306 |
| [source/lora.py](../source/lora.py) | 77 |
| [source/package_results.py](../source/package_results.py) | 77 |
| [source/run_dpo.py](../source/run_dpo.py) | 240 |
| [source/run_sft.py](../source/run_sft.py) | 260 |
| [source/select_dpo.py](../source/select_dpo.py) | 91 |
| [source/select_sft.py](../source/select_sft.py) | 59 |
| [source/summarize_grpo_runs.py](../source/summarize_grpo_runs.py) | 37 |
| [source/v2/__init__.py](../source/v2/__init__.py) | 1 |
| [source/v2/agent.py](../source/v2/agent.py) | 28 |
| [source/v2/commands.sh](../source/v2/commands.sh) | 19 |
| [source/v2/data.py](../source/v2/data.py) | 221 |
| [source/v2/dpo_delivery.py](../source/v2/dpo_delivery.py) | 141 |
| [source/v2/dpo_pairs.py](../source/v2/dpo_pairs.py) | 156 |
| [source/v2/evaluate.py](../source/v2/evaluate.py) | 161 |
| [source/v2/model_io.py](../source/v2/model_io.py) | 81 |
| [source/v2/package_learning.py](../source/v2/package_learning.py) | 62 |
| [source/v2/repair_audit.py](../source/v2/repair_audit.py) | 184 |
| [source/v2/repair_data.py](../source/v2/repair_data.py) | 95 |
| [source/v2/repair_delivery.py](../source/v2/repair_delivery.py) | 292 |
| [source/v2/repair_early_stop.py](../source/v2/repair_early_stop.py) | 85 |
| [source/v2/report.py](../source/v2/report.py) | 118 |
| [source/v2/rules.py](../source/v2/rules.py) | 37 |
| [source/v2/run_cpu_fallback.py](../source/v2/run_cpu_fallback.py) | 129 |
| [source/v2/run_dpo_early_h200.sh](../source/v2/run_dpo_early_h200.sh) | 14 |
| [source/v2/run_dpo_h200_20261208.sh](../source/v2/run_dpo_h200_20261208.sh) | 20 |
| [source/v2/run_dpo_repair.py](../source/v2/run_dpo_repair.py) | 326 |
| [source/v2/run_dpo_repair_h200.sh](../source/v2/run_dpo_repair_h200.sh) | 14 |
| [source/v2/run_dpo_study.py](../source/v2/run_dpo_study.py) | 176 |
| [source/v2/run_eval_jsonrows_20261208.sh](../source/v2/run_eval_jsonrows_20261208.sh) | 68 |
| [source/v2/tests/__init__.py](../source/v2/tests/__init__.py) | 0 |
| [source/v2/tests/test_dpo.py](../source/v2/tests/test_dpo.py) | 39 |
| [source/v2/tests/test_v2.py](../source/v2/tests/test_v2.py) | 136 |
| [source/v2/tools.py](../source/v2/tools.py) | 93 |
| [source/v2/train_dpo.py](../source/v2/train_dpo.py) | 121 |
| [source/v2/train_sft.py](../source/v2/train_sft.py) | 160 |
| [source/verify_roundtrip.py](../source/verify_roundtrip.py) | 53 |
| [tests/test_reward_functions.py](../tests/test_reward_functions.py) | 76 |

## 完整文件目录树

~~~text
Qwen3-CustomerSupport-PostTraining/
├── adapters/
│   ├── lora_dpo_best/
│   │   ├── selection.json
│   │   └── SHA256SUMS.txt
│   ├── lora_dpo_sft_aux_best/
│   │   ├── selection.json
│   │   └── SHA256SUMS.txt
│   └── lora_sft_final/
│       ├── selection.json
│       └── SHA256SUMS.txt
├── configs/
│   ├── base_model_provenance.json
│   ├── observed_requirements.txt
│   └── sft_search.json
├── datasets/
│   ├── frozen_v2/
│   │   ├── confirmation.jsonl
│   │   ├── development.jsonl
│   │   ├── isolation_audit.json
│   │   ├── manifest.json
│   │   ├── orders.json
│   │   ├── scoring_protocol.json
│   │   └── train.jsonl
│   ├── frozen_v2_complete/
│   │   ├── confirmation.jsonl
│   │   ├── development.jsonl
│   │   ├── final_blind.jsonl
│   │   ├── isolation_audit.json
│   │   ├── manifest.json
│   │   ├── orders.json
│   │   ├── scoring_protocol.json
│   │   └── train.jsonl
│   ├── dpo_preference_audit.json
│   ├── dpo_train_preferences.jsonl
│   ├── grpo_logged_train_prompt_index.json
│   ├── historical_train.jsonl
│   └── sft_train_rollouts.jsonl
├── docs/
│   ├── CODE_WALKTHROUGH_CN.md
│   ├── EXPERIMENTS_CN.md
│   ├── FILE_INDEX.md
│   ├── PACKAGE_AUDIT_CN.md
│   ├── PROJECT_ARCHITECTURE_CN.md
│   ├── REPRODUCIBILITY_CN.md
│   ├── RESUME_EVIDENCE_CN.md
│   └── SNAPSHOT_REDACTIONS.json
├── licenses/
│   ├── ACCELERATE-LICENSE
│   ├── DATASETS-LICENSE
│   ├── PEFT-LICENSE
│   ├── Qwen3-APACHE-2.0.txt
│   ├── TRANSFORMERS-LICENSE
│   └── TRL-LICENSE
├── logs/
│   ├── dpo_standard_steps.jsonl
│   ├── eval_confirmation_locked_20261210.log
│   ├── eval_final_blind_locked_20261210.log
│   ├── grpo_dpo_lr3e7_t1p2_g8_30.log
│   ├── grpo_dpo_smoke_nested_fix.log
│   └── grpo_sft_lr3e7_t1p2_g8_20.log
├── metrics/
│   ├── frozen_split_model_metrics_20261210.csv
│   ├── frozen_split_paired_comparisons_20261210.csv
│   ├── grpo_development_steps_20261210.csv
│   ├── grpo_run_summary_20261210.csv
│   └── grpo_training_curves_20261210.csv
├── predictions/
│   ├── confirmation_locked_20261210/
│   │   ├── base/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_dpo/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_dpo_grpo/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_dpo_grpo_nonzero/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_dpo_sft_aux/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_sft/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_sft_grpo/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── metrics.csv
│   │   ├── metrics.json
│   │   └── paired_bootstrap.json
│   ├── final_blind_locked_20261210/
│   │   ├── base/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_dpo/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_dpo_grpo/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_dpo_grpo_nonzero/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_dpo_sft_aux/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_sft/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── lora_sft_grpo/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── metrics.csv
│   │   ├── metrics.json
│   │   └── paired_bootstrap.json
│   ├── grpo_dpo_lr3e7_t1p2_g8_30/
│   │   ├── step_000/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── step_0010/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── step_0020/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── step_0030/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   └── development_metrics.jsonl
│   ├── grpo_dpo_smoke_nested_fix/
│   │   ├── step_000/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   ├── step_0010/
│   │   │   ├── metrics.json
│   │   │   └── predictions.jsonl
│   │   └── development_metrics.jsonl
│   └── grpo_sft_lr3e7_t1p2_g8_20/
│       ├── step_000/
│       │   ├── metrics.json
│       │   └── predictions.jsonl
│       ├── step_0010/
│       │   ├── metrics.json
│       │   └── predictions.jsonl
│       ├── step_0020/
│       │   ├── metrics.json
│       │   └── predictions.jsonl
│       └── development_metrics.jsonl
├── reports/
│   ├── dataset_isolation.md
│   ├── dpo_diagnosis.md
│   ├── environment.md
│   ├── final_blind_casebook_20261210.csv
│   ├── final_blind_failure_cases_20261210.md
│   ├── final_model_lock_20261210.json
│   ├── grpo_diagnostics_20261210.md
│   ├── grpo_merge_diagnosis.md
│   ├── HISTORICAL_README_20261210.md
│   ├── preference_quality_audit.md
│   ├── reproduction_report_20261210.md
│   ├── resume_project_audit_20261210.md
│   ├── sft_development_search.md
│   └── SHA256SUMS_20261210.txt
├── reward_functions/
│   ├── __init__.py
│   └── support_rewards.py
├── runs/
│   ├── grpo_dpo_lr3e7_t1p2_g8_30/
│   │   ├── adapter/
│   │   │   ├── adapter_config.json
│   │   │   └── README.md
│   │   ├── step_000/
│   │   │   ├── adapter_config.json
│   │   │   └── README.md
│   │   ├── trainer/
│   │   │   ├── checkpoint-10/
│   │   │   │   ├── adapter_config.json
│   │   │   │   ├── README.md
│   │   │   │   └── trainer_state.json
│   │   │   ├── checkpoint-20/
│   │   │   │   ├── adapter_config.json
│   │   │   │   ├── README.md
│   │   │   │   └── trainer_state.json
│   │   │   ├── checkpoint-30/
│   │   │   │   ├── adapter_config.json
│   │   │   │   ├── README.md
│   │   │   │   └── trainer_state.json
│   │   │   └── README.md
│   │   ├── group_advantages.jsonl
│   │   ├── initialization_check.json
│   │   ├── rollout_rewards.jsonl
│   │   ├── run_config.json
│   │   ├── summary.json
│   │   ├── trainer_log_history.json
│   │   └── trainer_state.json
│   ├── grpo_dpo_smoke_nested_fix/
│   │   ├── adapter/
│   │   │   ├── adapter_config.json
│   │   │   └── README.md
│   │   ├── step_000/
│   │   │   ├── adapter_config.json
│   │   │   └── README.md
│   │   ├── trainer/
│   │   │   ├── checkpoint-10/
│   │   │   │   ├── adapter_config.json
│   │   │   │   ├── README.md
│   │   │   │   └── trainer_state.json
│   │   │   └── README.md
│   │   ├── group_advantages.jsonl
│   │   ├── initialization_check.json
│   │   ├── rollout_rewards.jsonl
│   │   ├── run_config.json
│   │   ├── summary.json
│   │   ├── trainer_log_history.json
│   │   └── trainer_state.json
│   └── grpo_sft_lr3e7_t1p2_g8_20/
│       ├── adapter/
│       │   ├── adapter_config.json
│       │   └── README.md
│       ├── step_000/
│       │   ├── adapter_config.json
│       │   └── README.md
│       ├── trainer/
│       │   ├── checkpoint-10/
│       │   │   ├── adapter_config.json
│       │   │   ├── README.md
│       │   │   └── trainer_state.json
│       │   ├── checkpoint-20/
│       │   │   ├── adapter_config.json
│       │   │   ├── README.md
│       │   │   └── trainer_state.json
│       │   └── README.md
│       ├── group_advantages.jsonl
│       ├── initialization_check.json
│       ├── rollout_rewards.jsonl
│       ├── run_config.json
│       ├── summary.json
│       ├── trainer_log_history.json
│       └── trainer_state.json
├── simulator/
│   ├── __init__.py
│   └── support_simulator.py
├── source/
│   ├── final_t5/
│   │   ├── __init__.py
│   │   ├── archive.py
│   │   ├── commands.sh
│   │   ├── data.py
│   │   ├── evaluate.py
│   │   ├── finish.sh
│   │   ├── inference.py
│   │   ├── learn.py
│   │   ├── preferences.py
│   │   ├── report.py
│   │   ├── run_experiment.py
│   │   ├── templates.py
│   │   ├── train_dpo.py
│   │   ├── train_sft.py
│   │   └── transport.py
│   ├── v2/
│   │   ├── data_v2/
│   │   │   ├── manifest.json
│   │   │   └── orders.json
│   │   ├── reports/
│   │   │   ├── cpu_sft_20261208/
│   │   │   │   ├── failure_cases.md
│   │   │   │   └── reproduction_report.md
│   │   │   ├── dpo_repair_study_20261208/
│   │   │   │   └── root_cause_report.md
│   │   │   └── dpo_study_20261208/
│   │   │       ├── CORE_CODE_GUIDE.md
│   │   │       └── reproduction_report.md
│   │   ├── runs/
│   │   │   └── rules_validation/
│   │   │       └── metrics.json
│   │   ├── tests/
│   │   │   ├── __init__.py
│   │   │   ├── test_dpo.py
│   │   │   └── test_v2.py
│   │   ├── __init__.py
│   │   ├── agent.py
│   │   ├── commands.sh
│   │   ├── data.py
│   │   ├── dpo_delivery.py
│   │   ├── dpo_pairs.py
│   │   ├── evaluate.py
│   │   ├── INTERVIEW_FACTS.md
│   │   ├── model_io.py
│   │   ├── package_learning.py
│   │   ├── README.md
│   │   ├── repair_audit.py
│   │   ├── repair_data.py
│   │   ├── repair_delivery.py
│   │   ├── repair_early_stop.py
│   │   ├── report.py
│   │   ├── rules.py
│   │   ├── run_cpu_fallback.py
│   │   ├── run_dpo_early_h200.sh
│   │   ├── run_dpo_h200_20261208.sh
│   │   ├── run_dpo_repair.py
│   │   ├── run_dpo_repair_h200.sh
│   │   ├── run_dpo_study.py
│   │   ├── run_eval_jsonrows_20261208.sh
│   │   ├── SOURCE_MAP.md
│   │   ├── TASK_STATE.md
│   │   ├── tools.py
│   │   ├── train_dpo.py
│   │   └── train_sft.py
│   ├── audit_lora_merge.py
│   ├── build_comparison.py
│   ├── build_frozen_eval_reports.py
│   ├── build_v2_data.py
│   ├── comparison_model.py
│   ├── evaluate_models.py
│   ├── grpo_train.py
│   ├── lora.py
│   ├── package_results.py
│   ├── run_dpo.py
│   ├── run_sft.py
│   ├── select_dpo.py
│   ├── select_sft.py
│   ├── summarize_grpo_runs.py
│   └── verify_roundtrip.py
├── tests/
│   └── test_reward_functions.py
├── .gitattributes
├── .gitignore
├── commands.sh
├── CORE_CODE_GUIDE_20261210.md
├── INTERVIEW_GUIDE_20261210.md
├── README.md
├── SHA256SUMS.txt
├── TASK_STATE.md
└── THIRD_PARTY_NOTICES.md
~~~
