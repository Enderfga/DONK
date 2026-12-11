# Training Guide

DONK follows a four-stage pipeline: video codec training, single-player world-model pretraining, multiplayer shared-state training, and two-stage shared-state distillation. All Hydra configs live under `configs/`.

## 1. Environment and Data

1. Install dependencies with `pixi run setup`.
2. Download the official DINOv3-L weights (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`) and set:
   ```bash
   export RS_DINO_WEIGHTS_DIR=/path/to/dinov3
   ```
3. Download MIRA's public Rocket League dataset (15,769 training matches and 62 test matches) to a local directory `<DATA_ROOT>` containing `train/index.json` and `test/index.json`.

## 2. Stage 0: Representation Autoencoder Codec

```bash
torchrun --nproc_per_node=8 scripts/train_codec.py \
  dataset.train_index=<DATA_ROOT>/train \
  dataset.test_index=<DATA_ROOT>/test \
  run.output_dir=./outputs/rl_codec
```

## 3. Stage 1: Single-Player Pretraining (with Shared State Stream)

Pretrain the 5B model with the joint video-and-state diffusion objective (`configs/train_world_model_5b_paper_state.yaml`):

```bash
torchrun --nproc_per_node=8 scripts/train_world_model.py \
  --config-name train_world_model_5b_paper_state \
  model.architecture.config.codec_checkpoint=./outputs/rl_codec/checkpoint-250000/checkpoint.pth \
  dataset.train_index=<DATA_ROOT>/train \
  dataset.test_index=<DATA_ROOT>/test \
  run.steps=30001 \
  run.output_dir=./outputs/rl_sp_state
```

To recompute state normalization statistics on a custom split, run `scripts/compute_state_stats.py`.

## 4. Stage 2: Four-Player Multiplayer World Model

Warm-start the 4-player tiled model (`MultiWrapperWorldModel`) from the single-player checkpoint via `run.finetune_from` (never `continue_from`, which would restore the single-player optimizer state). Pass `player_action_mode=concat` (or `player_action_mode=local` with `player_order_binding=true` and `wm_config.state_entity_views=[-1,0,1,2,3]` for per-view/per-car local action routing):

```bash
torchrun --nproc_per_node=8 scripts/train_world_model.py \
  --config-name train_world_model_multi_5b_paper_state \
  model.architecture.config.player_action_mode=concat \
  model.architecture.config.wm_config.codec_checkpoint=./outputs/rl_codec/checkpoint-250000/checkpoint.pth \
  run.finetune_from=./outputs/rl_sp_state/checkpoint-30000/checkpoint.pth \
  dataset.train_index=<DATA_ROOT>/train \
  dataset.test_index=<DATA_ROOT>/test \
  run.steps=100001 \
  run.output_dir=./outputs/rl_mp_teacher
```

## 5. Stage 3: Two-Stage Shared-State Distillation

### Stage 3a: Flow-Map Distillation (AnyFlow Semigroup)

```bash
torchrun --nproc_per_node=8 scripts/train_world_model.py \
  --config-name train_distill_stage1_rl \
  model.architecture.config.wm_config.codec_checkpoint=./outputs/rl_codec/checkpoint-250000/checkpoint.pth \
  run.finetune_from=./outputs/rl_mp_teacher/checkpoint-100000/checkpoint.pth \
  dataset.train_index=<DATA_ROOT>/train \
  dataset.test_index=<DATA_ROOT>/test \
  run.output_dir=./outputs/rl_distill_stage1
```

### Stage 3b: On-Policy Refinement

Train the frozen state readout probe first (`scripts/train_state_probe.py`), then launch Stage 3b against the frozen 10-step teacher:

```bash
torchrun --nproc_per_node=8 scripts/train_world_model.py \
  --config-name train_distill_stage2_rl \
  model.architecture.config.wm_config.codec_checkpoint=./outputs/rl_codec/checkpoint-250000/checkpoint.pth \
  run.finetune_from=./outputs/rl_distill_stage1/checkpoint-6000/checkpoint.pth \
  opd.teacher_checkpoint=./outputs/rl_mp_teacher/checkpoint-100000/checkpoint.pth \
  opd.readout_probe=./outputs/state_probe/probe_best.pth \
  dataset.train_index=<DATA_ROOT>/train \
  dataset.test_index=<DATA_ROOT>/test \
  run.output_dir=./outputs/rl_student_1step
```
