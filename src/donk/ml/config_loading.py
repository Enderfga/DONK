"""Helpers for loading model configs saved alongside checkpoints."""

from __future__ import annotations

from typing import Mapping


def strip_hydra_targets(node: object) -> object:
    """Return ``node`` with Hydra-only keys recursively removed from nested dicts/lists."""
    if isinstance(node, dict):
        return {k: strip_hydra_targets(v) for k, v in node.items() if k not in {"_target_", "_recursive_"}}
    if isinstance(node, list):
        return [strip_hydra_targets(v) for v in node]
    return node


def drop_removed_fields(node: object, removed: Mapping[str, object]) -> object:
    """Recursively drop known removed fields, tolerating them only at their no-op value."""
    if isinstance(node, dict):
        cleaned: dict = {}
        for key, value in node.items():
            if key in removed:
                noop = removed[key]
                if value != noop:
                    raise ValueError(
                        f"Config sets dropped field {key!r}={value!r}, which is only tolerated at "
                        f"its no-op value {noop!r}. This checkpoint used a feature that has since "
                        f"been removed and cannot be loaded."
                    )
                continue
            cleaned[key] = drop_removed_fields(value, removed)
        return cleaned
    if isinstance(node, list):
        return [drop_removed_fields(v, removed) for v in node]
    return node
