# LoRA SFT candidate search (Development only)

All candidates started from the same Qwen3-1.7B base, trained on the same 7,200 frozen Train rows with seed 42, and were evaluated on the same 800-row Development split. Test/Confirmation/Final Blind were not used. The primary comparison used task success, then tool accuracy, exact arguments, JSON validity, then lower completion-token loss.

| Candidate | LoRA targets | Rank | LR | Epochs / steps | Task success | Tool | Args exact | JSON | Clarification | Refusal | Train seconds | Peak allocated MiB | Trainable params | Checkpoint bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qkvo_r32_lr1e4 | attention q/k/v/o | 32 | 1e-4 | 1 / 450 | 0.97000 (776/800) | 0.97000 | 0.97000 | 1.000 | 0.9200 | 1.000 | 186.14 | 42,806.27 | 12,845,056 | 67,293,174 |
| qkvo_r64_lr1e4 | attention q/k/v/o | 64 | 1e-4 | 1 / 450 | 0.96875 (775/800) | 0.96875 | 0.97125 | 1.000 | 1.0000 | 1.000 | 185.94 | 43,055.87 | 25,690,112 | 118,673,457 |
| qkvo_r128_lr1e4 | attention q/k/v/o | 128 | 1e-4 | 1 / 450 | 0.94500 (756/800) | 0.94500 | 0.94500 | 1.000 | 0.9167 | 1.000 | 186.77 | 43,549.45 | 51,380,224 | 221,434,376 |
| qkvo_r64_lr5e5 | attention q/k/v/o | 64 | 5e-5 | 1 / 450 | 0.96125 (769/800) | 0.99250 | 0.96125 | 1.000 | 0.8967 | 1.000 | 186.34 | 43,055.87 | 25,690,112 | 118,673,456 |
| attention_ffn_r64_lr1e4 | attention + gate/up/down | 64 | 1e-4 | 1 / 450 | 0.96875 (775/800) | 0.96875 | 1.00000 | 1.000 | 1.0000 | 1.000 | 212.43 | 52,879.68 | 69,730,304 | 294,855,739 |
| qkvo_r32_3ep | attention q/k/v/o | 32 | 1e-4 | 3 / 1,350 | **0.97375 (779/800)** | **0.97750** | **0.97375** | **1.000** | 0.9300 | **1.000** | **556.60** | **42,816.63** | **12,845,056** | **67,293,177** |

The 3-epoch qkvo rank32 run was an additional Development-only continuation from the base, not a continuation of the earlier LoRA adapter. It is the selected SFT adapter, SHA-256 `1e44d3ca376233f4ae0f0c7d98ad76709448f0e38475cf03b5ce43e5a9a99219`. Its 779/800 Development result is not a Test or blind result.
