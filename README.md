# Modeling and Understanding Neural Weights of Humanoid Policies with Diffusion

[![arXiv](https://img.shields.io/badge/arXiv-2610.20606-b31b1b.svg)](https://arxiv.org/abs/2610.20606)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-data%20%26%20models-yellow.svg)](https://huggingface.co/datasets/huixuanc/weight-diffusion)
[![Website](https://img.shields.io/badge/website-project%20page-blue.svg)](https://humanoid-weight-diffusion.github.io/)
[![Python](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](https://www.python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Website](https://humanoid-weight-diffusion.github.io/) | [Paper](https://arxiv.org/abs/2610.20606) | [Data & models](https://huggingface.co/datasets/huixuanc/weight-diffusion)

Weight Diffusion generates the weights of humanoid control policies. An autoencoder
compresses each trained policy into a short latent, and a diffusion transformer (DiT)
learns to generate those latents. Decoded samples are ordinary policies that run in
[mjlab](https://github.com/mujocolab/mjlab) and on a real Unitree G1.

| Walking | Dancing | Spin kick |
|:---:|:---:|:---:|
| ![Walking](assets/walking.gif) | ![Dancing](assets/dancing.gif) | ![Spin kick](assets/spinkick.gif) |

## Installation

Install [uv](https://docs.astral.sh/uv/), then:

```bash
git clone https://github.com/HybridRobotics/weight-diffusion.git
cd weight-diffusion
uv sync
```

Training needs one NVIDIA GPU. Sampling also runs on the CPU, slowly.

## Usage

Replace `walking` with `spinkick` or `dancing` for the other tasks.

**Generate policies from a pre-trained model:**

```bash
uv run python scripts/download.py dit walking      # -> outputs/walking/dit.pt
uv run python scripts/sample.py --dataset walking  # -> outputs/walking/samples/
```

**Train from scratch:**

```bash
uv run python scripts/download.py data walking  # -> data/walking.pt (<1 GB)
GPU=<gpu_id> bash scripts/run_all.sh walking    # autoencoder -> DiT -> 100 policies
```

or one stage at a time:

```bash
GPU=<gpu_id> bash scripts/run_ae.sh walking      # -> outputs/walking/ae.pt
GPU=<gpu_id> bash scripts/run_dit.sh walking     # -> outputs/walking/dit.pt  (--resume continues a stopped run)
GPU=<gpu_id> bash scripts/run_sample.sh walking  # -> outputs/walking/samples/
```

The defaults are the paper's settings. Extra arguments go to the Python script
(`--help` lists them).

<details>
<summary>Training settings</summary>

| | |
|---|---|
| Autoencoder | linear, 2 heads (first actor layer, remaining layers), 1024-d latent per head; noise 1e-4 (input) / 1e-3 (latent); AdamW, lr 1e-3, weight decay 5e-3, batch 512, 1000 steps |
| Latent | 2048-d, z-score normalized |
| DiT | 8 layers, width 1024, 8 heads, patch size 16 |
| Diffusion | DDPM, T = 1000, linear beta 1e-4 to 2e-2, predicts x_0 |
| Optimization | AdamW, lr 2e-4, 10k warmup + cosine decay, batch 256, 100k steps, gradient clip 1.0, EMA 0.9999, bf16 |
| Data split | 90/10 train/validation, seed 42 |

</details>

## Evaluation

Policies are evaluated in [mjlab](https://github.com/mujocolab/mjlab), tested with
**v1.6.2**. Our policies are smaller than mjlab's default and use no observation
normalization, so change those two settings after cloning:

```bash
# next to weight-diffusion/
git clone --branch v1.6.2 https://github.com/mujocolab/mjlab.git
cd mjlab
sed -i 's/(512, 256, 128)/(128, 128)/; s/obs_normalization=True/obs_normalization=False/' \
    src/mjlab/tasks/*/config/g1/rl_cfg.py
uv sync
```

Play a policy:

```bash
# walking
uv run play Mjlab-Velocity-Flat-Unitree-G1 \
    --checkpoint-file ../weight-diffusion/outputs/walking/samples/sample_000.pt

# spinkick, dancing
uv run play Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation \
    --checkpoint-file ../weight-diffusion/outputs/dancing/samples/sample_000.pt \
    --motion-file dancing.npz
```

Spinkick and dancing need their reference motion. We do not redistribute the motions;
[analysis/README.md](analysis/README.md#reference-motions) shows how to build both files
from public sources.

## Sim-to-real

`sample.py` also exports each policy to ONNX for the Unitree G1. Our real-robot
experiments use these controllers, unchanged:

| Task | Controller |
|---|---|
| `walking` | [unitree_bringup](https://github.com/qiayuanl/unitree_bringup) with [legged_control2](https://qiayuanl.github.io/legged_control2_doc/) |
| `spinkick`, `dancing` | [motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller) |

For spinkick and dancing, the reference motion is stored in the ONNX file:

```bash
uv run python scripts/sample.py --dataset dancing --motion-file dancing.npz
```

See [deploy/README.md](deploy/README.md) for running policies in simulation and on the robot.

## Weight analysis

Reproduce the paper's weight-space analysis: which inputs the first layer attends to,
how reinforcement and imitation learning differ, and how similar the policies are
across motions.

```bash
uv sync --group analysis
uv run python scripts/download.py analysis              # 300 networks, ~46 MB
uv run --group analysis bash analysis/reproduce_all.sh  # figures -> outputs/analysis/
```

See [analysis/README.md](analysis/README.md) for the figure-by-figure commands.

## Code Structure

- **`dataset/`**: loads the policy weights.
- **`model/`**: autoencoder, DiT, diffusion process, checkpoints.
- **`scripts/`**: download, train the autoencoder, train the DiT, generate policies.
- **`deploy/`**: ONNX export and robot instructions.
- **`analysis/`**: the paper's analysis figures.

## Citation

```bibtex
@misc{cheng2026modelingunderstandingneuralweights,
      title={Modeling and Understanding Neural Weights of Humanoid Policies with Diffusion},
      author={Huixuan Cheng and Bike Zhang and Shankar Sastry and Koushil Sreenath},
      year={2026},
      eprint={2610.20606},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2610.20606},
}
```

## License

Released under the [MIT License](LICENSE).
