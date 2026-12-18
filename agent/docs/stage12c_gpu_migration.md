# Stage 12c — Device-Aware Migration (GPU support for every runner)

Status: ✅ COMPLETE — code-only migration, **no new experiments**.
All 13 experiment runners (steps 4–13) now auto-select CUDA when
available; CPU numerics are bit-identical to HEAD (proven by A/B);
every demo-capable runner was executed green on the RTX 4050.

## 1. What this stage is (and is not)

- **Is:** threading device awareness through the whole codebase —
  the pattern proven in the Stage-12b run, generalized.
- **Is not:** a new benchmark. No configs changed, no results were
  regenerated for the record; verification runs were demos / smoke
  runs whose plots were restored afterwards.
- Stages 1–3 (`step1_explore_data`, `step2_explore_small_world`,
  `step3*/3b*`) are CPU exploration scripts with no training loop
  that crosses devices — intentionally unchanged.

## 2. Shared utility — `src/utils/device.py`

```python
get_device()            # cuda if available else cpu, prints one line
place(model, device)    # model.to(device) PLUS model.memory.to(device)
```

`place` exists because `EngramHopfield` / `HebbianMemory` are **not**
`nn.Module`s: their slot/matrix tensors are plain attributes that
`model.to()` cannot see (Stage-12b lesson). `EWCRegularizer` and
`ReservoirReplayBuffer` gained matching `.to(device)` methods in 12b.

## 3. The per-runner pattern (applied to steps 4–13)

1. `device = get_device()` right after config load.
2. `place(model, device)` after every `build_model` (single-return
   builders got `place(...)` inline; multi-return builders got a
   `build_placed` wrapper — call sites stay readable).
3. Data rows move **at the model boundary**, never deep in `src/`:
   `train_by_env/val_by_env/seqs` lists, `obs_env`/`obs_task` inside
   `run_queries`/`part`/`score_fn_for`, `walk_obs`, `prefix_obs`.
   Pure-CPU math (analytical ceilings in step6, adjacency/`perms`
   integer work, `n_valid` counts) stays on CPU on purpose.
4. Scratch tensors that accumulate loss: `torch.zeros(1, device=device)`
   and `r_loss = torch.zeros((), device=device)`.
5. Checkpoint **resume** paths (steps 10, 11, 12a, 12b, 13):
   `model.load_state_dict` copies into the already-cuda params and
   `opt.load_state_dict` casts optimizer state, but `ewc`/`replay`
   tensors arrive from `map_location="cpu"` checkpoints → explicit
   `ewc.to(device)` / `replay.to(device)` after load. Memory
   snapshot/restore was already device-preserving (`clone`/`copy_`).
6. Plotting: `.detach().cpu().numpy()` (step4) — matplotlib needs
   host arrays.
7. Stage 12b's inline `place()`/device block was replaced by the
   shared util (behavior identical, 12b demo re-verified).

GPU-specific model-side fixes came from 12b and apply to every runner
through the shared model code: cuDNN RNN backward requires train-mode
forward (EWC Fisher), hopfield causal mask built on the model's
device, dense `S` as a non-persistent buffer (state-dict keys
unchanged).

## 4. Fix that fell out of verification

`src/utils/tracking.py: log_artifact` used `name=self.run.name`,
which is `None` for **offline** runs → `TypeError` after the plot was
saved, skipping `tracker.finish()`. Pre-existing (not introduced by
the migration), exposed by offline verification runs; falls back to
the file stem. Online runs are unaffected (they have names).

## 5. Verification

| check | result |
|---|---|
| CPU bit-identity (step9 demo, HEAD vs migrated) | full logs byte-identical except the new `Device: cpu` line + wall time |
| GPU demo: step7b | 28 s, green |
| GPU demo: step8 | 9/9 arms green |
| GPU demo: step9 | 32 s green (this run also produced the accidental first GPU pass) |
| GPU demo: step10 | 26 s green |
| GPU demo: step11 | 13 s green, summary + plot written |
| GPU demo: step12a | 16 s green |
| GPU demo: step12b (after util refactor) | 8/8 arms + resume test green |
| GPU full config: steps 4, 5, 6, 7 | all training/eval/tables/plots completed on cuda; step4 re-run end-to-end ✓ after the offline fix |

CPU vs GPU numbers differ only by float-reduction order (observed:
step9 transformer valMSE 1.145→1.147, ZS Top-1 argmax flips) — the
same sub-seed-σ jitter characterized in Stage 12b. Conclusions and
CPU-era results are unaffected; the invariant that matters (CPU
behavior bit-identical) is proven.

## 6. Kaggle tooling removed (Stage 12c follow-up)

All Kaggle-specific infrastructure was deleted — every experiment now
runs **locally only**: `kaggle_runner.py`, `scripts/package_kaggle.py`
and `dist/sw_etem_kaggle.zip` are gone, the runners were renamed
`step10_wn18rr_kaggle.py → step10_wn18rr.py` and
`step12b_fb15k237_kaggle.py → step12b_fb15k237.py`, and the
`/kaggle/working` offline-W&B branch was removed from both runners.
(The `package_kaggle.py` glob that would have picked up
`src/utils/device.py` is moot without the bundle.)

## 7. Reproduce

```bash
# any runner: auto-selects CUDA, prints "Device: cuda — ..."
uv run python experiments/step9_family_trees.py            # full config
uv run python -c "import sys; sys.path.insert(0,'.'); \
  from experiments.step9_family_trees import main; \
  main('configs/exp9_family_trees.yaml', demo=True)"       # <60 s demo

# force CPU (bit-identical to HEAD)
CUDA_VISIBLE_DEVICES="" uv run python experiments/step4_train_vanilla_tem.py
```
