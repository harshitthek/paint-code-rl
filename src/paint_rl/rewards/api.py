"""Reward API — lazy factory pattern, config-driven, no eager singletons.

This module provides get_rewards() as the main entrypoint for the reward pipeline.
All providers are lazily instantiated on first use and cached.
Weights come from ACTIVE_CONFIG.reward.weights — never hardcoded.
"""
import os
import time
from typing import Optional

from .validation import validate_reward_bundle, RewardValidationError
from .components import (
    RewardResult,
    CompileRewardComponent,
    AestheticRewardComponent,
    PromptAlignmentRewardComponent,
    VisualRichnessRewardComponent,
    BrushUtilizationRewardComponent,
)
from .composer import RewardComposer

# Lazy singletons — NOT instantiated at import time
_composer: Optional[RewardComposer] = None
_renderer = None


def _get_config():
    """Safely get config, returning None if not loaded."""
    try:
        from paint_rl.config.core import ACTIVE_CONFIG
        return ACTIVE_CONFIG
    except Exception:
        return None


def _get_renderer():
    """Lazily create renderer client."""
    global _renderer
    if _renderer is not None:
        return _renderer

    config = _get_config()
    if config is None:
        return None

    from paint_rl.renderer.manager import RendererService
    _renderer = RendererService(
        port=config.renderer.port,
        timeout=max(1, config.renderer.timeout_ms // 1000),
    )
    return _renderer


def make_training_composer(config, scorer=None):
    """One scoring contract for both single renders and GRPO groups."""
    if scorer is None:
        import torch
        from .aesthetic import CLIPAestheticScorer
        device = config.aesthetic.device
        if device == "auto" and torch.cuda.device_count() > 1:
            device = ("cuda:" + os.environ.get("LOCAL_RANK", "0")
                      if int(os.environ.get("WORLD_SIZE", "1")) > 1 else "cuda:1")
        scorer = CLIPAestheticScorer(device=device, model_id=config.aesthetic.model)
    w = config.reward.weights
    return RewardComposer([
        CompileRewardComponent(w.compile),
        VisualRichnessRewardComponent(w.visual_richness or 0.0),
        BrushUtilizationRewardComponent(w.brush_utilization or 0.0),
        PromptAlignmentRewardComponent(w.prompt_alignment or 0.0, scorer),
        AestheticRewardComponent(w.aesthetic or 0.0, scorer),
    ], gate_on_alignment=True, min_coverage=config.reward.min_coverage)


def _get_composer():
    global _composer
    if _composer is None:
        _composer = make_training_composer(_get_config())
    return _composer


def get_rewards(prompt: str, code: str, reference_path: str, seed: int) -> dict:
    """Main reward entrypoint. Renders code, computes all reward components.

    Returns:
        dict with keys: total, compile, hps, pair, len, error_class, img_path,
        judge_status, components (list of per-component details), reward_version.
    """
    start_t = time.time()

    # 1. Render the code
    renderer = _get_renderer()
    if renderer is None:
        return {
            "total": 0.0, "compile": 0.0, "hps": 0.0, "pair": 0.0,
            "len": len(code), "error_class": "RENDERER_UNAVAILABLE",
            "img_path": None, "judge_status": "none", "reward_version": "3.0"
        }

    render_result = renderer.render(code, seed=seed, prompt=prompt, strict=True)

    # 2. Get composer and compute rewards
    composer = _get_composer()
    bundle = composer.compute(
        render_result=render_result,
        image_path=render_result.get("image_path"),
        prompt=prompt,
        reference_path=reference_path,
        code=code,
    )

    # 3. Build backward-compatible output dict
    component_map = {r.component_name: r for r in bundle.get("components", [])}

    output = {
        "total": bundle["total"],
        "compile": component_map.get("compile", RewardResult(0, 0, 0, "compile", 0)).raw_score,
        "hps": component_map.get("aesthetic", RewardResult(0, 0, 0, "aesthetic", 0)).raw_score,
        "pair": component_map.get("pairwise", RewardResult(0, 0, 0, "pairwise", 0)).raw_score,
        "len": len(code),
        "error_class": bundle.get("error_class"),
        "img_path": render_result.get("image_path"),
        "judge_status": component_map.get("pairwise", RewardResult(0, 0, 0, "pairwise", 0, metadata={"judge_status": "none"})).metadata.get("judge_status", "none"),
        "reward_version": "3.0",
        "latency_ms": (time.time() - start_t) * 1000,
        "components": [
            {
                "name": r.component_name,
                "raw_score": r.raw_score,
                "weight": r.weight,
                "weighted_score": r.weighted_score,
                "latency_ms": r.latency_ms,
                "error_state": r.error_state,
            }
            for r in bundle.get("components", [])
        ],
    }

    try:
        return validate_reward_bundle(output)
    except RewardValidationError:
        output["total"] = 0.0
        output["error_class"] = "REWARD_VALIDATION_ERROR"
        return output
