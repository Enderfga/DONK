# Inference, Interactive Play, and State Editing

DONK distributes each model as a folder containing `model.safetensors` and `config.yaml`, paired with a shared `codec/` folder whose trained weights are stored separately from the frozen DINOv3-L encoder.

## 1. Prerequisites

1. Install the environment (`pixi run setup`).
2. Download the official DINOv3-L pretrained checkpoint (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`) and point `RS_DINO_WEIGHTS_DIR` to the directory holding it:
   ```bash
   export RS_DINO_WEIGHTS_DIR=/path/to/dinov3
   ```
3. Download the DONK weights:
   ```bash
   hf download Enderfga/DONK --local-dir ./weights
   ```
4. Download the public Rocket League test split from [MIRA](https://github.com/mira-wm/mira) to a local directory (for example `./data/rocket_league`, containing `test/index.json` and `test/*.tar`).

## 2. Interactive Four-Player Play

Launch the browser server with the one-step student:

```bash
python scripts/play.py weights/rocket_league/student_1step \
  --steps 1 \
  --data-dir ./data/rocket_league \
  --port 8765
```

Open `http://localhost:8765/1` to drive player 1 with the keyboard (`W/S` throttle, `A/D` steer, `Space` jump, `Left Shift` boost, `Left Ctrl` powerslide, `Q/E` air roll) while the model generates all four views jointly. Open `/2`, `/3`, `/4`, or `/12` in additional tabs to drive other seats; seats listed in `--replay-seats` (default `3,4`) replay recorded match inputs.

For the 10-step teacher, pass `--steps 10`:

```bash
python scripts/play.py weights/rocket_league/teacher_10step \
  --steps 10 \
  --data-dir ./data/rocket_league
```

To benchmark end-to-end throughput without starting the web server:

```bash
python scripts/play.py weights/rocket_league/student_1step \
  --steps 1 \
  --data-dir ./data/rocket_league \
  --bench 50
```

## 3. Offline Rollouts and Video Rendering

Generate held-out 4-second or 60-second rollouts and save side-by-side comparison videos:

```bash
# 4-second rollouts on the fixed 256-clip list (first 8 rendered to MP4)
python scripts/eval_world_model_offline.py weights/rocket_league/student_1step \
  --data-dir ./data/rocket_league \
  --manifest eval/lists/rocket_league/clips_4s.json \
  --long-eval --viz-only --viz 8 \
  --n-diffusion-steps 1 --noise-level 0.2 \
  --n-context-frames 38 --num-unrolled-frames 40 \
  --output-dir ./eval_out/rl_viz_4s

# 60-second rollouts
python scripts/eval_world_model_offline.py weights/rocket_league/student_1step \
  --data-dir ./data/rocket_league \
  --long-eval --viz-only --viz 4 \
  --n-diffusion-steps 1 --noise-level 0.2 \
  --n-context-frames 38 --num-unrolled-frames 600 \
  --output-dir ./eval_out/rl_viz_60s
```

Set `DONK_VIZ_NO_HUD=1` to render clean frames without the keyboard overlay.

## 4. World-State Readout and Editing

Because DONK denoises one shared entity-state row (ball + four cars: position, velocity, 6D rotation, angular velocity) jointly with the four views, you can inject a velocity impulse into the generated ball state mid-rollout and continue generation:

```bash
python scripts/demo_intervention.py weights/rocket_league/student_1step \
  --data-dir ./data/rocket_league \
  --manifest eval/lists/rocket_league/clips_edit_64.json \
  --clips 16 --dv 1500 --dx 0 --nfe 1 \
  --out ./eval_out/edits_dv1500
```

Passing `--probe <state_probe.pth>` also measures directional compliance and ball displacement across all four views.
