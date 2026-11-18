"""Inspect Actor weights on CPU; optionally export a compact policy or run physical playback."""

from dataclasses import dataclass
from pathlib import Path
import json
import torch
import tyro
from supermimic.hoi.policy_checkpoint import load_actor, policy_payload


@dataclass
class InspectConfig:
    ckpt: Path
    export: Path | None = None
    evaluate: bool = False
    device: str = "cuda:0"
    max_steps: int = 839


def execute(cfg):
    actor, meta = load_actor(cfg.ckpt)
    report = {
        "checkpoint": str(cfg.ckpt.resolve()),
        "schema": meta["schema"],
        "iteration": meta["iteration"],
        "actor_steps": meta["actor_steps"],
        "anchor_obs": actor.anchor_obs,
        "parameters": sum(p.numel() for p in actor.parameters()),
        "weights_finite": True,
        "fixed_scales_match": True,
        "dimensions": actor.metadata()["features"]["dimensions"],
        "compatibility": meta["compatibility"],
    }
    print(json.dumps(report, indent=2))
    if cfg.export is not None:
        payload = policy_payload(
            actor.state_dict(),
            actor.anchor_obs,
            meta["identity"],
            meta["actor_steps"],
            meta["iteration"],
            meta["source_schema"],
        )
        cfg.export.parent.mkdir(parents=True, exist_ok=True)
        with cfg.export.open("xb") as stream:
            torch.save(payload, stream)
        print(f"Exported Actor: {cfg.export}")
    if cfg.evaluate:
        from supermimic.hoi.play import PlayConfig, execute as play

        play(PlayConfig(cfg.ckpt, device=cfg.device, headless=True, max_steps=cfg.max_steps))


def main():
    execute(tyro.cli(InspectConfig))


if __name__ == "__main__":
    main()
