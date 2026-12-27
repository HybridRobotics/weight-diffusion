# Weight Analysis

## Usage

```bash
uv sync --group analysis
uv run python scripts/download.py analysis
uv run --group analysis bash analysis/reproduce_all.sh   # -> outputs/analysis/
```

or one figure at a time:

```bash
uv run --group analysis python -m analysis.kinematic_prior.first_layer_heatmap        # Fig. 4a, 10
uv run --group analysis python -m analysis.kinematic_prior.joint_importance           # Fig. 4b
uv run --group analysis python -m analysis.rl_vs_il.rl_vs_il_heatmap                  # Fig. 5, 11
uv run --group analysis python -m analysis.rl_vs_il.rl_vs_il_joint_importance         # Fig. 6
uv run --group analysis python -m analysis.subspace_similarity.cka                    # Fig. 9
```

## Distillation

The IL students are already included. To distill them again (needs [mjlab](https://github.com/mujocolab/mjlab)):

```bash
python analysis/distillation/collect_buffer.py --motion walking \
    --teacher data/analysis/walking/rl/seed_0.pt --out buffers/walking/seed_0.pt
uv run python -m analysis.distillation.distill --motion walking \
    --teacher data/analysis/walking/rl/seed_0.pt --buffer buffers/walking/seed_0.pt
```

Dancing and spinkick also need `--motion-file`.

## Reference Motions

Run in the `mjlab` folder.

**Dancing:**

```bash
curl -LO https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/dance1_subject2.csv
WANDB_MODE=offline uv run -m mjlab.scripts.csv_to_npz --input-file dance1_subject2.csv \
    --output-name dance1s2 --input-fps 30 --output-fps 50 --line-range "(151,611)"
uv run python ../weight-diffusion/analysis/motions/extend_motion.py --input /tmp/motion.npz --output dancing.npz
```

**Spinkick:** copy `motions/g1/g1_spinkick.pkl` from [MimicKit](https://github.com/xbpeng/MimicKit) here, then:

```bash
curl -LO https://raw.githubusercontent.com/mujocolab/g1_spinkick_example/f1c4b230bd1a76c44e801e49f079212b6c6487da/pkl_to_csv.py
uv run pkl_to_csv.py --pkl-file g1_spinkick.pkl --csv-file g1_spinkick.csv --duration 2.65 \
    --add-start-transition --add-end-transition --transition-duration 0.5 --pad-duration 1.0
WANDB_MODE=offline uv run -m mjlab.scripts.csv_to_npz --input-file g1_spinkick.csv \
    --output-name spinkick --input-fps 60 --output-fps 50
cp /tmp/motion.npz spinkick.npz
```

`csv_to_npz` ends with a W&B upload error in offline mode; the file is already saved.
