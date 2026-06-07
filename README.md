# GEAR

This folder is a cleaned open-source copy for the old GEAR-style paper built on top of the Resonance backbone.

It keeps the old story only:

- Resonance backbone
- linear base + self-bias + social/resonance-bias
- step-wise bias composition gates

It intentionally excludes:

- the later CVPR-oriented history-conditioned interaction idea
- the old INTraJ / planning-reaction line

## Folder Layout

- `Re_cp/`: runnable project code
- `abstract.md`: current abstract draft for this paper line
- `COPY_NOTES.md`: notes about what was included and excluded

## Environment

Python `3.10` is recommended.

Install dependencies:

```bash
cd Re_cp
pip install -r requirements.txt
```

## Dataset Preparation

This copy does not include raw datasets.

You should prepare datasets following the original Resonance/Q-Pid data pipeline, then make sure the processed dataset folders are available to `Re_cp`.

The included codebase already contains:

- `dataset_configs/`
- the runtime framework under `qpid/`

## Main Idea in This Release

GEAR does not change the Resonance backbone structure itself. It keeps:

- `Y_base`
- `B_self`
- `B_soc`

and adds two step-wise activation gates before final composition:

\[
\hat{Y}(t) = Y_{base}(t) + g_{self}(t) B_{self}(t) + g_{soc}(t) B_{soc}(t)
\]

In code, this corresponds to enabling:

- `--use_bias_composition_gate 1`

while keeping the later new ideas disabled.

## Training

Run commands from `Re_cp/`.

### SDD

```bash
python main.py \
  --model re \
  --split sdd \
  --model_name re_sdd_gear_bias_comp_gate \
  --restore_args ./weights/resdd \
  --restore ./weights/resdd \
  --load_part 1 \
  --use_bias_composition_gate 1 \
  --lr 0.00005 \
  --re_bias_gate_lr_scale 0.1
```

### NBA

```bash
python main.py \
  --model re \
  --split nba50k \
  --model_name re_nba50k_gear_bias_comp_gate \
  --restore_args ./weights/renba50k \
  --restore ./weights/renba50k \
  --load_part 1 \
  --use_bias_composition_gate 1 \
  --lr 0.00005 \
  --re_bias_gate_lr_scale 0.1
```

### ETH-UCY

Replace `--split` and weight path with the target subset:

- `eth`
- `hotel`
- `univ13`
- `zara1`
- `zara2`

Example:

```bash
python main.py \
  --model re \
  --split eth \
  --model_name re_eth_gear_bias_comp_gate \
  --restore_args ./weights/reeth \
  --restore ./weights/reeth \
  --load_part 1 \
  --use_bias_composition_gate 1 \
  --lr 0.00005 \
  --re_bias_gate_lr_scale 0.1
```

## Testing

Test a saved experiment:

```bash
python main.py --load ./logs/YOUR_EXPERIMENT_DIR
```

If you want the best-of-20 evaluation protocol at test time:

```bash
python main.py \
  --load ./logs/YOUR_EXPERIMENT_DIR \
  --K 20
```

## Gate Activation Analysis

The repository includes the qualitative analysis script used for the old GEAR story.

Example:

```bash
python scripts/plot_gate_activation_curves.py \
  --load ./logs/YOUR_EXPERIMENT_DIR \
  --density-split-mode quantile \
  --density-quantile 0.3
```

This will export activation plots and grouped metadata under:

```bash
./logs/YOUR_EXPERIMENT_DIR/gate_activation_curves/
```

If you also want grouped baseline comparison:

```bash
python scripts/plot_gate_activation_curves.py \
  --load ./logs/YOUR_EXPERIMENT_DIR \
  --baseline-load ./weights/BASELINE_DIR \
  --density-split-mode quantile \
  --density-quantile 0.3
```

## Recomputing Density-Wise ADE/FDE

To recompute grouped official-metric ADE/FDE on CPU:

```bash
python scripts/recompute_density_gain_official.py \
  --load ./logs/YOUR_EXPERIMENT_DIR \
  --baseline-load ./weights/BASELINE_DIR
```

## Notes

- This open-source copy was cleaned for the old GEAR paper only.
- The later `_interaction` branch and related arguments were intentionally removed from this release copy.
- The original larger Resonance README is still available at `Re_cp/README.md`, but it describes the broader upstream project rather than this focused release.
