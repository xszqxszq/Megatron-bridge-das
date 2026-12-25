# GLM-4 Dense (GLM-4-9B-0414 / GLM-4-32B-0414)

## Supported Recipes

| Model | Hardware | Recipe | Precision | Parallelism |
|---|---|---|---|---|
| GLM-4-9B-0414 | BW1000, 8 GPUs | `glm4_9b_pretrain_8gpu_bw1000_bf16_config` | BF16 | TP=2, PP=1, DP=4 |
| GLM-4-9B-0414 | BW1000, 8 GPUs | `glm4_9b_sft_8gpu_bw1000_bf16_config` | BF16 | TP=2, PP=1, DP=4 |
| GLM-4-9B-0414 | BW1000, 8 GPUs | `glm4_9b_pretrain_8gpu_bw1000_bf16_perf_config` | BF16 | TP=2, PP=2 (`Et*21\|t*19L`), DP=2, seq 8192, no recompute |
| GLM-4-9B-0414 | BW1000, 16 GPUs | `glm4_9b_pretrain_16gpu_bw1000_bf16_config` | BF16 | TP=2, PP=1, DP=8, seq 4096, no recompute |
| GLM-4-32B-0414 | BW1000, 8 GPUs | `glm4_32b_pretrain_8gpu_bw1000_bf16_config` | BF16 | TP=2, PP=4 (`Et*15\|t*16\|t*15\|t*15L`) |
| GLM-4-32B-0414 | BW1000, 8 GPUs | `glm4_32b_sft_8gpu_bw1000_bf16_config` | BF16 | TP=2, PP=4 (`Et*15\|t*16\|t*15\|t*15L`) |
| GLM-4-32B-0414 | BW1000, 16 GPUs | `glm4_32b_pretrain_16gpu_bw1000_bf16_config` | BF16 | TP=2, PP=8 (`Et*7\|t*8\|t*8\|t*8\|t*8\|t*8\|t*7\|t*7L`) |
| GLM-4-32B-0414 | BW1000, 16 GPUs | `glm4_32b_sft_16gpu_bw1000_bf16_config` | BF16 | TP=2, PP=8 (`Et*7\|t*8\|t*8\|t*8\|t*8\|t*8\|t*7\|t*7L`) |

## BW1000 Throughput Tuning (GLM-4-9B-0414)

Measured with BF16, random initialization and an indexed Chinese UltraFineWeb corpus on BW1000 64 GiB cards with DTK 26.04 and PyTorch 2.10. Each throughput run took 15 steps, and the table averages steps 4–15. Benchmark overrides used seed 1234, peak LR `3e-5`, minimum LR `3e-6`, 100 warmup steps and disabled checkpoint saving. Throughput changes are relative to the reference row of the same context length and GPU count.

| Context | GPUs | Configuration | Tokens/s | Same-context change | Step time (s) | TFLOP/s/GPU | Peak HBM (GiB) |
|---|---:|---|---:|---:|---:|---:|---:|
| 4096 | 8 | TP2 PP1 DP4, selective recompute | 21,412 | Reference | 6.121 | 151.76 | 48.41 |
| 4096 | 8 | TP2 PP1 DP4, no recompute | 21,860 | +2.09% | 5.996 | 154.93 | 46.53 |
| 4096 | 8 | TP2 PP1 DP4, no recompute, fused RoPE | 22,676 | +5.90% | 5.780 | 160.71 | 47.61 |
| 8192 | 8 | TP2 PP2 DP2, no recompute | 22,170 | Reference | 11.824 | 168.29 | 55.64 |
| 8192 | 8 | TP2 PP2 DP2, no recompute, fused RoPE | 22,853 | +3.08% | 11.471 | 173.47 | 55.47 |
| 4096 | 16 | TP2 PP1 DP8, selective recompute | 42,681 | Reference | 6.142 | 151.25 | 45.18 |
| 4096 | 16 | TP2 PP1 DP8, no recompute | 43,662 | +2.30% | 6.004 | 154.72 | 43.38 |

- For a 4K context on 8 GPUs, use the base pretrain recipe with `model.recompute_granularity=null`. Fused RoPE adds 3.73% tokens/s over that configuration.
- For an 8K context on 8 GPUs, the `perf_config` uses PP2 with the `Et*21|t*19L` layout. In a same-node comparison without recompute, `Et*21|t*19L` (22,217 tokens/s, 11.799 s/step, 168.64 TFLOP/s/GPU, 55.65 GiB) improves throughput by +3.78% over `Et*20|t*20L` (21,408 tokens/s, 12.245 s/step, 162.50 TFLOP/s/GPU, 53.30 GiB).
- At 4K, scaling the global batch from 32 on 8 GPUs to 64 on 16 GPUs delivers 99.67% weak-scaling efficiency with selective recompute and 99.87% without recompute. Loss and grad norm match bit for bit in the recorded float32 scalars across all 15 steps of the two 16-GPU configurations.

TFLOP/s/GPU estimates use Megatron's FLOPs formula with the actual GQA and SwiGLU settings. For each context, use tokens/s to compare configurations.

### 100-step RoPE check

The 16-GPU no-recompute configuration was run twice for 100 steps on the same indexed data, with fused RoPE as the only training change. Both runs completed all steps without skipped or NaN iterations. Errors use the recorded float32 scalars and the unfused run as the reference.

| Metric | Mean relative error | Max relative error | Max limit |
|---|---:|---:|---:|
| Loss | 0.4401% | 2.9331% | 0.5% |
| Grad norm | 50.3037% | 542.9657% | 2% |

Fused RoPE exceeds both maximum-error limits. The recipes default to unfused RoPE.

### H200 reference and 1000-step alignment

- **Relative MFU**: Against an H200 reference on the same code version (423.09 TFLOP/s/GPU), the 8K `Et*21|t*19L` no-recompute configuration reaches 82.00% relative MFU under the 480 TFLOP/s BF16 peak spec and 80.08% under the 491.5 TFLOP/s spec (>80% under both).
- **1000-step cross-platform alignment (4K no-recompute, BW1000 vs H200)**: Mean relative loss deviation is 0.7702% on the 52.4M-token corpus, and 0.3308% (final step 0.3768%) on a 1.2B-token single-epoch non-repeating corpus.

## Architecture Notes

- Both `GLM-4-9B-0414` and `GLM-4-32B-0414` use `Glm4ForCausalLM` (`model_type="glm4"`), adapted via `hcu_megatron.bridge.models.glm.GLM4Bridge` and `GLM4ModelProvider`:
  - Four RMSNorms per layer (sandwich norm): `input_layernorm`, `post_self_attn_layernorm`, `post_attention_layernorm`, `post_mlp_layernorm`.
  - Interleaved 50% partial RoPE (`rotary_interleaved=True`, `rotary_percent=0.5`, `apply_rope_fusion=False`).
  - Fused HF `mlp.gate_up_proj.weight` with TP-aware SwiGLU sharding (`FusedGatedMLPMapping`).
  - `num_key_value_heads=2`, so `TP <= 2`. `attention_bias=True` on 9B and `False` on 32B (handled automatically by `GLM4Bridge`).

## Quick Start

### Checkpoint Conversion / Roundtrip Verification

```bash
source env/env.sh
torchrun --nproc_per_node=2 scripts/conversion/run_conversion.py roundtrip \
  --device gpu --hf-model /path/to/GLM-4-9B-0414 --tp 2 --pp 1
```

### Pretrain & SFT

```bash
# GLM-4-9B Pretrain (8x BW1000)
LOCAL_HF_PATH=/path/to/GLM-4-9B-0414 \
  ./examples/glm/train_glm4_pretrain.sh glm4_9b_pretrain_8gpu_bw1000_bf16_config train

# GLM-4-9B SFT (8x BW1000, local-jsonl)
LOCAL_HF_PATH=/path/to/GLM-4-9B-0414 DATA_PATH=/path/to/sft_jsonl_dir \
  ./examples/glm/train_glm4_sft.sh glm4_9b_sft_8gpu_bw1000_bf16_config sft

# GLM-4-32B Pretrain (8x BW1000)
LOCAL_HF_PATH=/path/to/GLM-4-32B-0414 \
  ./examples/glm/train_glm4_pretrain.sh glm4_32b_pretrain_8gpu_bw1000_bf16_config train
```

### External RL Integration (e.g., slime)

Ensure `hcu_megatron.bridge.models` is imported (or `hcu_megatron_bridge.megatron_adaptor`) before calling `AutoBridge.from_hf_pretrained(...)` so `GLM4Bridge` is registered in `MegatronModelBridge`.

## Standard Chat Template SFT (`local-chat-jsonl`)

`Megatron-Bridge-das` automatically patches GLM chat template tokenization (`hcu_megatron.bridge.data.glm_chat`) and registers the `--dataset local-chat-jsonl` preset:

- Input format (`training.jsonl`): standard OpenAI multi-turn `messages` schema:
  ```json
  {"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
  ```
- Renders `[gMASK]<sop><|system|>...<|user|>...<|assistant|>...`, automatically appends trailing `eos_token` (`<|user|>`), and masks all non-assistant tokens (`loss_mode=assistant` or `last_turn`) while keeping turn-ending `<|user|>` supervised so the model stops cleanly at inference time.
- Launch script defaults to `DATASET=local-chat-jsonl` (override with `DATASET=local-jsonl` for raw `{"input", "output"}` prompt-completion JSONL).
