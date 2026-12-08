#!/usr/bin/env python3
"""Run the supervised drawing baseline and an optional bounded GRPO comparison."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def study_prompts(examples):
    prompts = [r for r in examples if r["split"] == "validation"]
    with (ROOT / "datasets" / "test.jsonl").open(encoding="utf8") as f:
        prompts.extend(
            {"id": "transfer-" + p["prompt_id"], "prompt": p["prompt"]}
            for p in map(json.loads, f)
            if p
        )
    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument(
        "--grpo", action="store_true", help="Also compare the SFT adapter after visual GRPO"
    )
    parser.add_argument(
        "--adapter", type=Path, help="Reuse a drawing study adapter for a new prompt"
    )
    parser.add_argument("--prompt")
    parser.add_argument(
        "--template",
        metavar="FAMILY-PALETTE-COUNT",
        help="Render a specific authored drawing study without policy inference",
    )
    parser.add_argument(
        "--guided",
        action="store_true",
        help="Use two examples and a fixed setup with the saved adapter",
    )
    parser.add_argument("--renderer-port", type=int)
    parser.add_argument(
        "--continue-from",
        type=Path,
        help="Resume an interrupted comparison using its saved adapter and attempts",
    )
    args = parser.parse_args()
    if args.template is not None:
        if (
            args.adapter
            or args.prompt is not None
            or args.continue_from
            or args.guided
            or args.grpo
            or args.references_only
        ):
            parser.error(
                "--template selects an authored drawing and takes no training or inference flags"
            )
        from paint_rl.data.studies import select_study

        try:
            template = select_study(args.template)
        except ValueError as exc:
            parser.error(str(exc))
    if args.continue_from:
        if args.adapter or args.prompt is not None or args.grpo or args.references_only:
            parser.error("--continue-from accepts only evaluation options")
        args.adapter = args.continue_from / "sft_adapter"
    if args.adapter is not None or args.prompt is not None or args.guided:
        if not args.adapter or args.grpo or args.references_only:
            parser.error("For inference supply --adapter without training flags")
        if (
            not (args.prompt or "").strip()
            and not args.continue_from
            and (not args.guided or args.prompt is not None)
        ):
            parser.error("Supply a nonempty --prompt or use --guided for the full comparison")
    from paint_rl.config.core import ACTIVE_CONFIG as config, CONFIG_HASH, CONFIG_JSON
    from paint_rl.data.reference_set import build_reference_set
    from paint_rl.renderer.manager import RendererService
    from paint_rl.trainer.drawing_study import (
        evaluate,
        load_study_adapter,
        restore_attempts,
        train_studies,
        write_comparison,
    )
    from paint_rl.trainer.grpo import PaintGRPOTrainer
    import torch

    if (
        os.environ.get("ENV") == "kaggle"
        and not args.references_only
        and args.template is None
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("Enable a GPU accelerator in the Kaggle notebook settings")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run = args.output / run_id
    run.mkdir(parents=True)
    renderer = RendererService(
        port=args.renderer_port or config.renderer.port,
        timeout=max(1, config.renderer.timeout_ms // 1000),
    )
    if not renderer.ensure_started():
        raise RuntimeError("Renderer startup failed; check artifacts/logs/renderer.log")
    # Verify the strict protocol before accepting a reference from an existing daemon.
    invalid = renderer.render(
        "function setup(){createCanvas(64,64);background(missingPigment);}", strict=True
    )
    if invalid.get("error_classification") != "RUNTIME_ERROR":
        raise RuntimeError(
            f"Strict renderer preflight failed: {invalid.get('error_classification')}"
        )
    state = {
        "run_id": run_id,
        "config_hash": CONFIG_HASH,
        "seed": config.run.seed,
        "torch": str(torch.__version__),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    (run / "config.json").write_text(CONFIG_JSON, encoding="utf8")
    if args.template is not None:
        (row,) = build_reference_set(
            renderer,
            run / "template",
            config.run.seed,
            config.reward.min_coverage,
            samples=[template],
        )
        (run / "sketch.js").write_text(row["code"] + "\n", encoding="utf8")
        state.update(mode="authored_template", template=row["id"])
        (run / "experiment_state.json").write_text(json.dumps(state, indent=2), encoding="utf8")
        metrics = {
            "template": {
                "id": row["id"],
                "image": "template/" + row["image"],
                "coverage": row["coverage"],
            }
        }
        (run / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        print(metrics, flush=True)
        return
    if args.adapter:
        policy = PaintGRPOTrainer(config=config, renderer_service=renderer)
        policy.load_model()
        saved = load_study_adapter(policy, args.adapter)
        state.update(
            guided=args.guided,
            parent_run_id=saved["run_id"],
            adapter_sha256=saved["adapter_sha256"],
            base=saved["base"],
            base_revision=saved["base_revision"],
        )
        (run / "experiment_state.json").write_text(json.dumps(state, indent=2), encoding="utf8")
        if args.continue_from:
            from paint_rl.data.studies import drawing_studies

            previous = args.continue_from
            previous_state = json.loads(
                (previous / "experiment_state.json").read_text(encoding="utf8")
            )
            if any(
                previous_state.get(k) != saved[k]
                for k in ("base", "base_revision", "config_hash", "corpus_sha256")
            ):
                raise ValueError("Saved evaluation and adapter provenance differ")
            if saved["run_id"] != previous_state.get("parent_run_id", previous_state["run_id"]):
                raise ValueError("Saved evaluation refers to another training run")
            from shutil import copytree

            copytree(args.adapter, run / "sft_adapter")
            state.update(
                base=saved["base"],
                corpus_sha256=saved["corpus_sha256"],
                resumed_from=previous_state["run_id"],
            )
            (run / "experiment_state.json").write_text(json.dumps(state, indent=2), encoding="utf8")
            prompts = study_prompts(drawing_studies())
            (run / "base").mkdir()
            runs = {
                "base": restore_attempts(
                    previous / "base",
                    run / "base",
                    prompts,
                    config.supervised.eval_seeds,
                    complete=True,
                )
            }
            for stage in ["sft", "guided"] if args.guided else ["sft"]:
                prior = previous / stage
                runs[stage] = evaluate(
                    policy,
                    renderer,
                    prompts,
                    run / stage,
                    guided=stage == "guided",
                    prior=prior if (prior / "samples.jsonl").is_file() else None,
                )
                print(write_comparison(run, runs), flush=True)
            print(f"Open {run / 'comparison.html'}", flush=True)
            return
        if args.prompt:
            prompts = [{"id": "custom", "prompt": args.prompt.strip()}]
            stage = "custom"
        else:
            from paint_rl.data.studies import drawing_studies

            prompts = study_prompts(drawing_studies())
            stage = "guided"
        samples = evaluate(policy, renderer, prompts, run / stage, guided=args.guided)
        print(write_comparison(run, {stage: samples}), flush=True)
        print(f"Open {run / 'comparison.html'}", flush=True)
        return
    examples = build_reference_set(
        renderer, run / "references", config.run.seed, config.reward.min_coverage
    )
    manifest = run / "references" / "examples.jsonl"
    state["corpus_sha256"] = sha256(manifest.read_bytes()).hexdigest()
    print(f"Verified {len(examples)} drawing studies in {run}", flush=True)
    if args.references_only:
        return
    policy = PaintGRPOTrainer(config=config, renderer_service=renderer)
    torch.manual_seed(config.run.seed)
    policy.load_model()
    state.update(
        base=policy._resolve_model_id(),
        base_revision=getattr(policy.model.config, "_commit_hash", None),
        dtype=str(policy._get_dtype()),
        device=str(policy.device),
    )
    (run / "experiment_state.json").write_text(json.dumps(state, indent=2), encoding="utf8")
    prompts = study_prompts(examples)
    runs = {"base": evaluate(policy, renderer, prompts, run / "base")}
    train_studies(policy, examples, run / "sft_adapter", state)
    runs["sft"] = evaluate(policy, renderer, prompts, run / "sft")
    print(write_comparison(run, runs), flush=True)
    if args.grpo:
        from datasets import Dataset
        from paint_rl.trainer.drawing_study import conversation

        dataset = Dataset.from_list(
            [{"prompt": conversation(r["prompt"])} for r in examples if r["split"] == "train"]
        )
        policy.train(
            max_steps=config.training.max_steps,
            checkpoint_dir=str(run / "grpo"),
            dataset=dataset,
            experiment_state=state,
        )
        policy.model = policy.trainer.accelerator.unwrap_model(policy.trainer.model)
        runs["grpo-samples"] = evaluate(policy, renderer, prompts, run / "grpo-samples")
        print(write_comparison(run, runs), flush=True)
    print(f"Open {run / 'comparison.html'}", flush=True)


if __name__ == "__main__":
    main()
