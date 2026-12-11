# Counter-Strike 2 Models and Data Format

DONK applies the same shared-state world-model architecture to two-player Counter-Strike 2 on Dust II at 576×1024 resolution and 30 FPS.

## 1. Codec and Architecture Differences from Rocket League

| Component | Rocket League | Counter-Strike 2 |
|---|---|---|
| Players / Views | 4 | 2 |
| Resolution & FPS | 288×512 @ 20 FPS | 576×1024 @ 30 FPS |
| Codec Compression | 2× temporal, 32× spatial, 32 channels | 1× temporal, 32× spatial, 64 channels |
| Actions | 9 keyboard keys (`configs/actions/rocket_league.yaml`) | 13 keys + mouse delta (`configs/actions/opencs2.yaml`) |
| Shared World State | Ball + 4 cars (15 dims/entity) | 10 players (19 dims/entity, ordered around view 0) |

Because fast mouse flicks rotate the camera significantly between adjacent frames, the CS2 codec keeps every frame (`patch_size_t = 1`, no temporal downsampling) with 64 latent channels.

## 2. Shared Entity State Schema (19 Dimensions per Player)

Each of the 10 player slots carries a 19-dimensional vector (`donk.world_model.state_stream`, `state_schema: cs2`):

- 3D world position `(x, y, z)` (3)
- 3D linear velocity `(vx, vy, vz)` (3)
- Camera yaw `(sin yaw, cos yaw)` and pitch (3)
- Health and armor (2)
- Alive and airborne flags (2)
- Held-weapon class one-hot across 6 categories (6)

Slot 0 is view 0's player, slots 1–4 are their teammates, and slots 5–9 are the opposing team.

## 3. Weights and Inference

Pretrained CS2 weights (`cs2/codec`, `cs2/teacher_10step`, `cs2/student_1step`) are included in the [Hugging Face model repository](https://huggingface.co/Enderfga/DONK). Note that raw CS2 Dust II gameplay recordings are not redistributed; to run training or evaluation on your own CS2 WebDataset shards, configure `configs/dataset/opencs2.yaml` with your bucket/prefix or local shards.

Interactive two-player server (requires CS2 WebDataset shards configured via `DONK_S3_BUCKET` or `configs/dataset/opencs2.yaml`):

```bash
python scripts/play_cs2.py weights/cs2/student_1step --steps 1
```

## 4. Training and Distillation Configs

- Single-player pretraining: `configs/train_world_model_5b_cs2_state.yaml`
- Two-player shared-state teacher: `configs/train_world_model_multi_5b_cs2_state.yaml`
- Stage 1 flow-map distillation: `configs/train_distill_stage1_cs2.yaml`
- Stage 2 on-policy refinement: `configs/train_distill_stage2_cs2.yaml`
- State normalization statistics: `scripts/compute_cs2_state_stats.py`
