# From the paper to the code

This page maps each part of the model described in the paper (Methods, "Model
implementation" and "Causal Swin-DPM"; Supplementary Information §1) to the code
that implements it. Line numbers refer to this release.

## GLP components

The paper's rollout equations (4)–(6):

```
ŝ_1     = h(o_1)
ŝ_{t+1} ~ p_f( · | ŝ_≤t, a_≤t)
ô_{t+1} ~ p_g( · | ŝ_{t+1}, a_t, ô_t)
```

| Paper | Implementation | Code |
|---|---|---|
| Encoder *h*: vision tower of Qwen2.5-VL-7B-Instruct, frozen | Qwen2.5-VL vision transformer with a sequence-parallel forward pass | `pan/qwen2_5_vl_model_patch.py:80` (`Qwen2_5_VisionTransformerPretrainedModel_forward`) |
| Backbone *f*: Qwen2.5-VL-7B language model, frozen | `Qwen2_5_VLQueryModel`, a subclass of the Hugging Face `Qwen2_5_VLModel` | `pan/qwen2_5_vl_model_patch.py:401` |
| "256 learnable query embeddings" | `self.query_embedding = nn.Embedding(query_length, hidden_size)`; the only trained weights in *f* | `pan/qwen2_5_vl_model_patch.py:413` |
| Query tokens placed in the input | Token ids ≥ `query_token_id` (151665) are replaced by the query embeddings | `pan/qwen2_5_vl_model_patch.py:462–463` |
| Output: 256 continuous tokens = ŝ_{t+1} | Last hidden states at the query positions of the selected round | `pan/qwen2_5_vl_model_patch.py:549–550` |
| Multi-turn `<user>` / `<assistant>` format | Chat built from the initial frame, actions, generated clips and query tokens | `pan/inference.py:200` (`build_vlm_inputs`) |
| History limited to the most recent rounds | `vlm_history_limit` rounds are kept (3 in the released checkpoint) | `pan/inference.py:226` |
| Decoder *g*: Wan2.1-T2V-14B DiT | `PanWanTransformer3DModel`, a subclass of the diffusers `WanTransformer3DModel` | `pan/wan_model_patch.py:305` |
| "ŝ_{t+1} is linearly projected" | `vlm_proj` (3584 → 4096), followed by `vlm_condition_embedder` (Linear–GELU–Linear, as for the text stream) | `pan/wan_model_patch.py:362–363`; applied at `pan/xdit_context_parallel.py:109–110` |
| "newly added cross-attention stream in each transformer block" | `attn3`, created in every block | `pan/wan_model_patch.py:194` |
| "zero-initialized output projection" | `vlm_attn_linear`, initialised to zero | `pan/wan_model_patch.py:213–214` |
| "the two streams are summed" | `attn_output = attn2(text) + vlm_attn_linear(SiLU(attn3(ŝ)))` | `pan/wan_model_patch.py:248–261` |
| Action text encoded with umT5 into the original text cross-attention | Wan's UMT5 encoder, one embedding per action, assigned to that action's latent frames | `pan/inference.py:135` (`encode_text`), `attn2` in `pan/wan_model_patch.py:248` |
| Full model and checkpoint loading | `PanWanModel` | `pan/model.py:18` |

## Causal Swin-DPM

| Paper | Implementation | Code |
|---|---|---|
| Sliding window holding two chunks at different noise levels | Window = 1 conditioning latent frame + 2 chunks of 10 latent frames (21 in total) | `pan/swin_dpm.py` |
| Earlier chunk at noise level K/2, later chunk at K | Each step, the previous chunk is replayed from half a denoising pass later in its own trajectory | `pan/swin_dpm.py` (`next_round_contexts`) |
| After K/2 steps the earlier chunk is dequeued and a noise chunk enqueued | Each round starts a new pure-noise chunk; for the last half of its steps only the conditioning frame precedes it | `pan/swin_dpm.py`, `pan/inference.py` (main loop) |
| Per-frame noise levels inside one forward pass | Scheduler step with one timestep per latent frame | `pan/flow_match_scheduler.py:54` (`step_diff_noise_level`) |
| Chunk-wise causal attention mask | Block mask so a chunk attends only to itself and earlier frames | `pan/wan_model_patch.py:528` (`_get_causal_block_mask`) |
| Conditioning-frame noise augmentation (SI §1.3) | Clean context frames are noised to `history_timestep` = 20 steps before the end of the 1000-step schedule, i.e. noise level 0.058 | `pan/inference.py:162` (`add_stabilizing_noise`) |
| Flow-matching objective and schedule | Rectified-flow scheduler with shift 3.0 | `pan/flow_match_scheduler.py` |
| Classifier-free guidance | Scale 4.0 on the text stream; the world-state stream is kept in both branches | `pan/inference.py:626–643` |

`tests/test_swin_dpm.py` runs the window logic for several rounds on the CPU and
checks the properties above: the window never exceeds 21 latent frames, the
previous chunk is always exactly half a pass ahead of the new chunk, every frame
keeps the action it was generated for, and the conditioning frame comes from
the end of the previous chunk.

## Configuration of the released checkpoint

`pan inspect-checkpoint` prints these from the checkpoint's `config.json`:

| Key | Value | Meaning |
|---|---|---|
| `denoising_chunk_size` | 10 | Latent frames per chunk (40 video frames) |
| `denoising_chunk_count` | 2 | Chunks in the window |
| `causal` | true | Chunk-wise causal attention mask |
| `history_timestep` | 20 | Conditioning-frame noise level (see above) |
| `vlm_query_length` | 256 | Query embeddings per round |
| `vlm_history_limit` | 3 | Rounds kept in the backbone's context |
| `vlm_fuse` | `linear` | Zero-initialised linear fusion of `attn3` |
| `vlm_freeze` | true | Qwen2.5-VL weights frozen |

## Not included

* **Training code.** The paper's training setup (Stage 1 and Stage 2, optimiser,
  parallelism) is described in Methods and SI §2.
* **Evaluation code.** WR-Arena is released separately:
  <https://github.com/MBZUAI-IFM/WR-Arena>.
* **Multi-GPU inference.** The attention code supports sequence parallelism
  (xDiT / Ulysses), but `pan rollout` runs on one GPU.
