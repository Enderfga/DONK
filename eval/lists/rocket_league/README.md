# Rocket League Evaluation Clip Lists

These files define the exact held-out clip windows from MIRA's public 62-match Rocket League test split used in the DONK paper:

- `clips_4s.json`: 256 replay-free 4-second windows (`clip_len = 118` frames = 38 context frames + 80 generated frames at 20 FPS, 4 players), spread round-robin across the 62 test matches. Used for `gFID`, `gFVD`, `gFDD`, `ARR`, `attribution`, `cross-view`, and `contact`.
- `clips_edit_64.json`: the first 64 clips of `clips_4s.json`, used for the ball-kick state editing table.

No video files are included here; each entry stores `(match_id, shard, start, clip_len, n_context_frames, player_ids, clip_id)` pointing into MIRA's public dataset. Pass `--data-dir <path_to_mira_dataset>` to `scripts/eval_world_model_offline.py` or `scripts/demo_intervention.py` (see [`docs/evaluation.md`](../../../docs/evaluation.md)).
