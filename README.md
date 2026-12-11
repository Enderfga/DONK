<p align="center"><img src="assets/teaser.gif" width="100%"/></p>

<h1 align="center">DONK: Multiplayer World Models with Generative World State</h1>

<p align="center">
  🌐 <a href="https://enderfga.cn/DONK">Project Page</a> •
  🎮 <a href="https://huggingface.co/spaces/Enderfga/DONK">Online Demo</a> •
  📄 <a href="https://arxiv.org/abs/2612.17162">Paper</a> •
  🤗 <a href="https://huggingface.co/Enderfga/DONK">Weights</a>
</p>

**DONK** generates the views of every player in a multiplayer game together with one shared row of entity states, the ball and the cars with their position, velocity, rotation and angular velocity, from the players' actions. The state can be read and edited at every step, and a one-step student generates all four Rocket League views in real time.

## News

- **[2026-12]** Paper, code, weights and the evaluation clip lists released.

## Highlights

- 🧩 **One world state for all views**: entity tokens are denoised in the same network and at the same noise level as the four views, so every view follows the same ball and cars.
- ✏️ **Editable**: a kick written into the generated ball state reaches all four views, with 97% directional compliance.
- ⚡ **Real time in one step**: shared-state distillation brings the model to one step and 26.7 frames per second per view, with all four views generated together.
- ⏱️ **One-minute rollouts**: the one-step model gives the best gFID and gFVD at the end of 60-second rollouts, ahead of its 10-step teacher.
- 🎮 **Two games**: four-player Rocket League and two-player Counter-Strike 2 with the same design.

## Gallery

<table>
<tr>
<td width="50%" align="center"><img src="assets/onestep.gif" width="100%"><br><sub>Four views from one step</sub></td>
<td width="50%" align="center"><img src="assets/minute.gif" width="100%"><br><sub>The last seconds of a one-minute rollout</sub></td>
</tr>
<tr>
<td width="50%" align="center"><img src="assets/edit.gif" width="100%"><br><sub>All four views after a kick written into the ball state</sub></td>
<td width="50%" align="center"><img src="assets/cs2.gif" width="100%"><br><sub>Counter-Strike 2</sub></td>
</tr>
</table>

Comparisons with other multiplayer world models are on the [project page](https://enderfga.cn/DONK/#comparison).

## Quick Start

```bash
git clone https://github.com/Enderfga/DONK && cd DONK
pixi run setup
```

```bash
hf download Enderfga/DONK --local-dir ./weights
```

```bash
python scripts/play.py weights/rocket_league/student_1step \
  --steps 1 \
  --data-dir ./data/rocket_league
```

This opens a browser page where you drive one car with the keyboard while the model renders all four views; the other seats replay recorded matches from MIRA's public Rocket League test split (see [inference guide](docs/inference.md) for DINOv3 and dataset setup).

- 🎬 **Rollouts and state editing** ([guide](docs/inference.md)).
- 🏋️ **Training**: single player, multiplayer with the shared state, then distillation ([guide](docs/training.md)).
- 📊 **Evaluation**: the fixed clip lists and the metrics, gFID, gFVD, gFDD, ARR, attribution, cross-view and contact ([guide](docs/evaluation.md)).
- 🎮 **Counter-Strike 2** data and models ([guide](docs/cs2.md)).

## Citation

```bibtex
@misc{fang2026donk,
  title  = {DONK: Multiplayer World Models with Generative World State},
  author = {Fang, Guian and Lu, Dongyue and Qian, Shengju and
            Wang, Xin and Shou, Mike Zheng},
  year   = {2026},
  eprint = {2612.17162},
  archivePrefix = {arXiv}
}
```

## Acknowledgement

DONK builds on the code and the public Rocket League data of [MIRA](https://github.com/mira-wm/mira), and its codec follows MIRA's representation autoencoder on a frozen [DINOv3](https://github.com/facebookresearch/dinov3) encoder.

## License

Code: Apache 2.0, including the parts that come from MIRA. Weights: see the [model card](https://huggingface.co/Enderfga/DONK). The Rocket League evaluation lists live in this repository under `eval/lists/`.
