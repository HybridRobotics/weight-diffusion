# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`wdiff` — weight diffusion: generate RL policy **actor** weights (mjlab / RSL-RL checkpoints of the Unitree G1) by training a DiT in the latent space of a split-head MLP autoencoder. This is the code release of the paper (arXiv 2610.20606): the training path (AE -> DiT -> sampling), the HF download helper, and `analysis/`, which reproduces the paper's weight-space analysis figures. Exploratory research scripts (ablation launchers, unused plots, legacy pipelines) stay out.

## Environment

`uv`, Python 3.10–3.12, PyTorch `2.7.1` from the CUDA 12.8 index, PyPI on macOS (`[tool.uv.sources]` in [pyproject.toml](pyproject.toml)). `uv sync` to install. Always run via `uv run python …` and pin a GPU (`CUDA_VISIBLE_DEVICES` / `GPU=` for the scripts) — the machines are shared.

There is no test suite in this repo. For changes to the training or model code, compare a short real run (`scripts/train.py --steps 150`) bit-for-bit with the previous commit.

## Commands

```bash
uv run python scripts/download.py data walking  # data/walking.pt (packed actor weights)
GPU=<gpu_id> bash scripts/run_all.sh walking    # AE -> DiT -> 100 samples
GPU=<gpu_id> bash scripts/run_ae.sh walking  [train_ae.py args]
GPU=<gpu_id> bash scripts/run_dit.sh walking [train.py args]
GPU=<gpu_id> bash scripts/run_sample.sh walking [sample.py args]
```

## Design rules

- **The final recipe lives only in the argparse defaults** of `scripts/train_ae.py` and `scripts/train.py`. The `scripts/run_*.sh` launchers hold no hyperparameters (GPU + pass-through only). Don't reintroduce per-task copies of settings.
- **Nothing dataset-specific is hardcoded.** The AE head split is `PolicyDataset.default_input_splits()` = [first MLP layer (weight+bias), rest] — derived from the checkpoint layout. `model_dim` = heads × n_embd is derived from the AE checkpoint.
- **Checkpoints are self-describing** (format in [model/pipeline.py](model/pipeline.py)): the AE checkpoint carries `arch` + `dataset`; the DiT checkpoint carries `config` (AE arch, `WDiff.config`), `dataset`, and `policy_template` (actor layout + `std`). `sample.py` and `--resume` need only the checkpoint. Any new architecture knob must be added to `Autoencoder.arch` / `WDiff.config`, or it will be lost on reload.
- **Checkpoints load with `weights_only=True`** (`load_checkpoint`), so a downloaded file cannot run code. Only put tensors and plain Python containers in them; never switch to `weights_only=False`.
- Only the release format is supported. Checkpoints from the pre-release research code do not load.
- Published files predate some simplifications: their AE `arch` has extra keys (depth, activation, bias), their config has `latent_norm` and `sampler`, and the normalizer has min/max buffers. The loaders ignore these; keep it that way.
- `WDiff.net`, the attribute names of `DiTDenoiser` layers with weights, and `Autoencoder` module names (`encoders.{i}.{j}`, `decoders.{i}.{j}`) are part of the checkpoint format. `WDiff.load_weights` loads `net.*` only (the noise schedule is recomputed and not saved). DDPM is the only sampler.

## Data

`dataset/__init__.py`: one `PolicyDataset` and three tasks: `walking`, `spinkick`, `dancing`. HF repo `huixuanc/weight-diffusion` holds, per task, `actors.pt` (packed), `ae.pt`, `dit.pt`; the full PPO checkpoints are not published. Training reads the packed `data/{name}.pt`: `{"files", "layout", "std", "data": [N, L]}`. If it is missing it is packed from full checkpoints in `data/{name}/` (e.g. your own). Each row is the raw concatenation of the actor MLP tensors in state_dict order, with no normalization and `std` excluded (restored from the template on save). Rows follow sorted file names, so the seeded 90/10 split is machine-independent.

## Reproducibility contract

`train_ae.py` reproduces the pre-release research code's AE training step-for-step under the same seed and file order (verified). `train.py` reproduces the research code's DiT training up to its first `--save-every` step; after that they differ only because the old script also sampled a preview policy at each save, which drew from the RNG (removed in release). Keep the RNG-consuming order in `train.py` intact: build `WDiff` **before** the `Autoencoder`, latent stats pass over `train_loader`, the 5-batch latent check, then the loop with validation every `--validate-every` steps (validation draws timesteps / noise from the global RNG). Training uses bf16 autocast; `sample.py` samples in fp32.

`--resume` is exact: `rng` in `dit.pt` holds the CPU state at the start of the epoch (to replay the shuffle), the number of batches used, and the current CPU / CUDA states. New per-step randomness must come from those generators.

## Analysis (`analysis/`)

- Only figures that appear in the paper; each script writes PNG (plus a JSON of the plotted numbers where there are numbers) to `outputs/analysis/`. `analysis/reproduce_all.sh` runs them all. Run as modules from the repo root (`uv run python -m analysis....`); matplotlib is in the `analysis` dependency group.
- It uses its own data, not the DiT training data: 50 PPO actors per task trained **with** observation normalization (`rl/`) and 50 BC students distilled from them (`il/`). HF `analysis/<task>/{rl,il}/seed_<k>.pt`, fetched by `download.py analysis` into `data/analysis/`. The seeds are the 50 lowest available per task (dancing and spinkick have gaps), the same set for rl and il.
- `distillation/collect_buffer.py` needs mjlab and is not run by `reproduce_all.sh`. The reference motions are not redistributed (LAFAN1 is CC BY-NC-ND): `analysis/README.md` rebuilds both from public sources; `motions/extend_motion.py` appends the ramp and hold to the dancing clip.

## Deployment (`deploy/`)

- `export_onnx.py` writes the ONNX format mjlab exports (same inputs, outputs, metadata), without mjlab: policy from the `.pt`, robot settings from `g1.json`, and for spinkick / dancing the motion `.npz` stored as buffers. `sample.py` calls it for unflagged samples; a failed export never loses the `.pt` files.
- `g1.json` holds what the real robot runs with (joint order, gains, action scale, observation order), copied from mjlab's own exports. Never edit it to make something fit. Select motion bodies by name: waist and torso origins coincide, so indices cannot be inferred from positions.
- The controllers (`unitree_bringup` for walking, `motion_tracking_controller` for tracking) are separate repos and are not vendored.

## Conventions

- Training is single-GPU, plain PyTorch (no accelerate / DDP); `training_device()` refuses `WORLD_SIZE > 1`.
- Code, comments, logs and help strings are English.
- **One folder per run, one file per stage:** `outputs/{dataset}/` (or `--out-dir`) holds `ae.pt`, `dit.pt`, `samples/`. Checkpoints are overwritten in place via `save_atomic`; there are no step-numbered copies and no hyperparameter-named subfolders. File names and the default folder live in `model/pipeline.py` (`AE_FILE`, `DIT_FILE`, `task_dir`); don't hardcode them elsewhere.
- `data/`, `outputs/`, `wandb/` and all `*.pt` are gitignored.
