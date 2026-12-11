# Evaluation Guide

This guide reproduces the Rocket League quantitative tables in the DONK paper on the fixed evaluation clip lists shipped in `eval/lists/rocket_league/`:

- **Video quality**: `gFID`, `gFVD`, `gFDD`, and per-second drift curves (4-second and 60-second horizons).
- **Control & player binding**: Action Recovery Rate (`ARR`) and multiplayer action attribution.
- **Physical & multi-view consistency**: cross-view ball consensus error (`cross-view`) and post-contact ball prediction error (`contact`).
- **State editing**: directional compliance and displacement under ball velocity kicks (`eval/lists/rocket_league/clips_edit_64.json`).

## 1. Prerequisites

1. Download MIRA's public Rocket League test split (62 matches) to `<DATA_ROOT>` (containing `test/index.json` and `test/*.tar`).
2. Download the DONK weights to `./weights` and set `RS_DINO_WEIGHTS_DIR` to the directory holding `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` and `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` (DINOv3-B is used for `gFDD` and probes).
3. For `gFVD`, provide the StyleGAN-V TorchScript I3D weights via `--fvd-i3d /path/to/i3d_torchscript.pt`.
4. Train (or supply) the frozen evaluation probes on the public Rocket League training split:
   - Action probe (`scripts/train_action_probe.py`) for `ARR` and `attribution`.
   - State probe (`scripts/train_state_probe.py`) for `cross-view`, `contact`, and editing metrics.

## 2. Unified 4-Second Evaluation (gFID, gFVD, gFDD, ARR, Attribution, Cross-View, Contact)

Run `eval_world_model_offline.py` on the fixed 256-clip list (`eval/lists/rocket_league/clips_4s.json`, 38 context frames + 80 generated frames at 20 FPS). With `--arr-probe` and `--state-probe`, every metric is computed from the exact same generated rollouts:

```bash
torchrun --nproc_per_node=8 scripts/eval_world_model_offline.py \
  weights/rocket_league/student_1step \
  --data-dir <DATA_ROOT> \
  --manifest eval/lists/rocket_league/clips_4s.json \
  --long-eval --no-repeat --max-windows-per-match 0 \
  --skip-validation --skip-speed --viz 0 --no-compile \
  --num-samples 256 --eval-seed 38 --dino-model-size base \
  --n-diffusion-steps 1 --noise-level 0.2 \
  --n-context-frames 38 --num-unrolled-frames 40 \
  --fdd-slice-frames 10 --drift-metric-frames 10 \
  --fvd-i3d /path/to/i3d_torchscript.pt \
  --arr-probe /path/to/action_probe_best.pth \
  --state-probe /path/to/state_probe_best.pth \
  --output-dir ./eval_out/student_4s
```

For the 10-step teacher, pass `weights/rocket_league/teacher_10step` with `--n-diffusion-steps 10`.

Then compute multiplayer **action attribution**, **cross-view error**, and **contact error** directly from the saved probe dumps (CPU only, no extra rollouts):

```bash
python scripts/attribution_from_arr.py ./eval_out/student_4s \
  --out ./eval_out/student_4s/attribution.json \
  --save-scores ./eval_out/student_4s/attribution_scores.npz

python scripts/state_metrics_from_dump.py ./eval_out/student_4s \
  --context-frames 38 \
  --out ./eval_out/student_4s/state_metrics.json \
  --save-curves ./eval_out/student_4s/crossview_curves.npz \
  --save-events ./eval_out/student_4s/contact_events.npz
```

## 3. One-Minute (60-Second) Rollout Evaluation

Evaluate 64 replay-free 60-second clips (38 context frames + 600 latent frames = 1,200 generated frames at 20 FPS, scored in 10-second windows):

```bash
torchrun --nproc_per_node=8 scripts/eval_world_model_offline.py \
  weights/rocket_league/student_1step \
  --data-dir <DATA_ROOT> \
  --long-eval --no-repeat --max-windows-per-match 0 \
  --skip-validation --skip-speed --viz 0 --no-compile \
  --num-samples 64 --eval-seed 38 --dino-model-size base \
  --n-diffusion-steps 1 --noise-level 0.2 \
  --n-context-frames 38 --num-unrolled-frames 600 \
  --fdd-slice-frames 100 --drift-metric-frames 100 \
  --fvd-i3d /path/to/i3d_torchscript.pt \
  --output-dir ./eval_out/student_60s
```

## 4. State-Editing Evaluation (Ball Velocity Kicks)

Evaluate impulse levels `dv = 0, 750, 1500, 3000` on the 64-clip subset `eval/lists/rocket_league/clips_edit_64.json`:

```bash
for dv in 0 750 1500 3000; do
  python scripts/demo_intervention.py weights/rocket_league/student_1step \
    --data-dir <DATA_ROOT> \
    --manifest eval/lists/rocket_league/clips_edit_64.json \
    --manifest-first 64 --clips 64 --dv "$dv" --dx 0 --nfe 1 \
    --probe /path/to/state_probe_best.pth \
    --out "./eval_out/edits/kick_${dv}" > "./eval_out/edits/kick_${dv}.log"
done
```
