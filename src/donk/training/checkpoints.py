"""Resolving checkpoint paths (local path or W&B run URL)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

_WANDB_URL_RE = re.compile(r"https://wandb\.ai/([^/]+)/([^/]+)/runs/([^/]+)")

logger = logging.getLogger(__name__)


def _find_latest_checkpoint(output_dir: Path) -> Path:
    """Find the latest ``checkpoint-{step}/checkpoint.pth`` in an output directory."""
    checkpoint_dirs = sorted(
        output_dir.glob("checkpoint-*/checkpoint.pth"),
        key=lambda p: int(p.parent.name.split("-")[1]),
    )
    if not checkpoint_dirs:
        raise FileNotFoundError(f"No checkpoints found in {output_dir}")
    checkpoint_path = checkpoint_dirs[-1]
    logger.info(f"Resolved to latest checkpoint: {checkpoint_path}")
    return checkpoint_path


def resolve_checkpoint(checkpoint: str | Path) -> Path:
    """Resolve a checkpoint path from a local path or W&B run URL."""
    if not isinstance(checkpoint, Path):

        match = _WANDB_URL_RE.match(checkpoint)
        if match:
            entity, project, run_id = match.groups()

            import wandb

            api = wandb.Api()
            run = api.run(f"{entity}/{project}/{run_id}")
            output_dir = Path(run.config["run"]["output_dir"])
            logger.info(f"W&B run output_dir for {checkpoint}: {output_dir}")
            return _find_latest_checkpoint(output_dir)

        path = Path(checkpoint)
    else:

        path = checkpoint


    if path.suffix in (".pth", ".safetensors"):
        return path


    if (path / "model.safetensors").is_file():
        return path


    if (path / "checkpoint.pth").is_file():
        return path / "checkpoint.pth"


    return _find_latest_checkpoint(path)
